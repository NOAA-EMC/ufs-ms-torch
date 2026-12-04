"""Global tripolar halo exchange with PyTorch gather operations.

Selected MOM6/FMS topology: cyclic x, closed south, folded north, northeast
staggering, and one complete global tensor. This is not distributed exchange.
See SOURCE_NOTICE.md for the selected native reference provenance.
Translated from MOM6 and FMS (Apache-2.0) with modifications.
"""

import contextlib

import torch
from . import _torch_compat
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from .regions import apply, primal_region


# One compiled pass per exchange: run eagerly, the gather writes the whole field and each mask is another
# full-field pass, outside the compiled regions.
# Inside traces and under AD the plain function runs (primal_region).
@primal_region
def _exchange(field, halo, width, position, directional, symmetric=False):
    if field.ndim < 2 or halo < 1:
        raise ValueError("Expected at least two spatial axes and a positive halo")
    east = position in ("east", "corner")
    north = position in ("north", "corner")
    sx, sy = int(symmetric and east), int(symmetric and north)
    nx, ny = field.shape[-1] - 2 * halo - sx, field.shape[-2] - 2 * halo - sy
    if nx % 2 or nx <= 2 * halo or ny <= halo or not 0 <= width <= halo:
        raise ValueError("Invalid global tripolar dimensions or halo width")
    if width == 0:
        return field
    index, inverse, flipped, poles, active = _plan(nx, ny, halo, width, east, north, sx, sy, field.device)
    values = apply(_Gather,field.flatten(-2), index, inverse).reshape(field.shape)
    if directional:
        # A product, not a negation: Triton lowers float negation to 0-x, which turns +0.0 into +0.0 where the eager
        # sign flip gives -0.0 (for example at the fold row). x*-1 is exact
        # and keeps the sign bit rule for every non-NaN value, eager and compiled.
        values = torch.where(flipped, values*-1., values)
        if east and north:
            # FMS zeros both B-grid components at the fold poles after exchange.
            values = torch.where(poles, torch.zeros_like(values), values)
    return torch.where(active, values, field)


class _Gather(torch.autograd.Function):
    """index_select on the last axis whose backward gathers through the inverse table instead of
    index_add: every write has one destination, so the backward is deterministic on CUDA.
    The table lists each source's outputs in ascending order, the order of the CPU index_add."""
    generate_vmap_rule = True

    @staticmethod
    def forward(x, index, inverse):
        return x.index_select(-1, index)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, index, inverse = inputs
        ctx.save_for_backward(inverse)
        ctx.save_for_forward(index)

    @staticmethod
    def backward(ctx, grad):
        inverse, = ctx.saved_tensors
        padded = torch.cat((grad, grad.new_zeros(grad.shape[:-1] + (1,))), -1)
        total = torch.zeros_like(grad)
        for k in range(inverse.shape[1]):
            total = total + padded.index_select(-1, inverse[:, k])
        return total, None, None

    @staticmethod
    def jvp(ctx, tangent, *_):
        index, = ctx.saved_tensors
        return tangent.index_select(-1, index)


torch.compiler.allow_in_graph(_Gather)


# Outputs per source in the inverse table: identity, cyclic copy, fold copy and fold corner.
_SHARED = 4

# Gather index, inverse table and masks per exchange geometry and device, built once outside traces.
_PLANS = {}


def _plan(nx, ny, halo, width, east, north, sx, sy, device):
    key = (nx, ny, halo, width, east, north, sx, sy, device)
    found = _PLANS.get(key)
    if found is not None:
        return found
    if torch.compiler.is_compiling():
        return _build(*key)
    # The plan depends only on the geometry: inside a torch.func transform it is built with the
    # transform disabled, as a plain constant.
    with (_torch_compat.disable_functorch() if _torch_compat.functorch_active()
          else contextlib.nullcontext()):
        found = _build(*key)
    # Tensors made inside inference mode or a fake, functional or proxy trace are not reusable constants.
    if not (torch.is_inference_mode_enabled() or get_proxy_mode() is not None or
            isinstance(found[0], (FakeTensor, FunctionalTensor)) or torch._is_functional_tensor(found[0])):
        _PLANS[key] = found
    return found


def _build(nx, ny, halo, width, east, north, sx, sy, device):
    x = torch.arange(-halo, nx + halo + sx, device=device)
    y = torch.arange(-halo, ny + halo + sy, device=device)[:, None]
    folded = y >= ny + sy
    fold_row = (y == ny - 1 + sy) & north
    duplicate = fold_row & (x >= nx // 2) & (x < nx - int(east) + 2*sx)
    west_fold = fold_row & (x < -int(east) + sx)
    source_x_raw = torch.where(folded | duplicate | west_fold, nx - 1 - int(east) + 2*sx - x, x)
    source_x = source_x_raw.remainder(nx)
    if sx:
        source_x = torch.where(source_x_raw == nx, nx, source_x)
    source_y = torch.where(folded, 2 * ny - 1 - int(north) + 2*sy - y, y).clamp(0, ny - 1 + sy)
    index = (source_y + halo) * (nx + 2*halo + sx) + source_x + halo
    flipped = folded | duplicate | (fold_row & (x >= nx + sx))
    poles = fold_row & ((x == -1 + sx) | (x == nx // 2 - 1 + sx) | (x == nx - 1 + sx))
    active = (y >= 0) & (y < ny + width + sy) & (x >= -width) & (x < nx + width + sx)
    # Inactive outputs keep the field, so they read their own position (the same forward values).
    index = torch.where(active, index, (y + halo) * (nx + 2*halo + sx) + x + halo).flatten()
    # inverse[j, k]: the k-th output (ascending) that reads source j, or the zero slot n. A source
    # with more than _SHARED outputs is out of bounds and raises.
    n = index.numel()
    order = torch.argsort(index, stable=True)
    source = index[order]
    position = torch.arange(n, device=device)
    first = torch.cat((torch.ones(1, dtype=torch.bool, device=device), source[1:] != source[:-1]))
    rank = position - torch.cummax(torch.where(first, position, 0), 0).values
    inverse = torch.full((n, _SHARED), n, dtype=index.dtype, device=device).index_put((source, rank), order)
    return index, inverse, flipped, poles, active


def tripolar_scalar_halos(field, halo=4, width=None, position="center", symmetric=False, inner_halo=None):
    """Exchange one padded scalar; retain untouched closed/surplus halos.

    Last axes are (y, x), including halo cells. Leading axes are independent.
    position and halo sizes are static metadata, not tensor-valued controls.
    """
    if position not in ("center", "east", "north", "corner"):
        raise ValueError("Unknown scalar staggering")
    values = _exchange(field, halo, halo if width is None else width, position, False, symmetric)
    if inner_halo is not None:
        if inner_halo != 0 or position != "corner" or not symmetric:
            raise ValueError("Only symmetric CORNER inner_halo=0 is implemented")
        nx, ny = field.shape[-1] - 2*halo - 1, field.shape[-2] - 2*halo - 1
        x = torch.arange(-halo, nx+halo+1, device=field.device)
        y = torch.arange(-halo, ny+halo+1, device=field.device)[:, None]
        saved = (((x <= 1) | (x >= nx)) & (y >= 0) & (y <= ny)) | \
                (((y <= 1) | (y >= ny)) & (x >= 0) & (x <= nx))
        values = torch.where(saved & (x >= 0) & (x <= nx) & (y >= 0) & (y <= ny), field, values)
    return values


def tripolar_vector_halos(u, v, halo=4, width=None, stagger="C", scalar_pair=False, symmetric=False):
    """Exchange centered A or northeast C/B-grid pairs on a global tensor."""
    if stagger not in ("A", "C", "B") or u.shape[:-2] != v.shape[:-2]:
        raise ValueError("Expected matching padded A or northeast C/B-grid components")
    if symmetric and (stagger != "C" or not scalar_pair):
        raise ValueError("Only the selected symmetric C-grid scalar pair is implemented")
    if u.shape != v.shape and not (symmetric and stagger == "C" and
                                  u.shape[-1] == v.shape[-1]+1 and u.shape[-2]+1 == v.shape[-2]):
        raise ValueError("Vector component extents do not match the selected staggering")
    width = halo if width is None else width
    positions = ("center", "center") if stagger == "A" else \
                ("east", "north") if stagger == "C" else ("corner", "corner")
    return (_exchange(u, halo, width, positions[0], not scalar_pair, symmetric),
            _exchange(v, halo, width, positions[1], not scalar_pair, symmetric))
