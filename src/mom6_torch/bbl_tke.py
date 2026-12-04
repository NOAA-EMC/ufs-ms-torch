"""Boussinesq bottom-energy production with no open boundaries.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_set_diffusivity.F90:set_BBL_TKE. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .bottom_boundary import _sqrt
from .bottom_initialization import HELD_FIELDS
from .regions import primal_region


GRID_FIELDS = ("mask2dCu", "mask2dCv", "areaCu", "areaCv", "IareaT")
DRAG_FIELDS = ("Kv_bbl_u", "Kv_bbl_v", "bbl_thick_u", "bbl_thick_v")
CONTROL_FIELDS = ("cdrag", "H_to_Z", "BBL_EFFIC", "EPBL_BBL_EFFIC")


def _face_energy(h, speed, mask, viscosity, depth, conversion, root, enabled, region, dy, dx):
    target = region(depth)
    denominator = root * target
    running = enabled & (region(mask) > 0.) & (denominator > 0.)
    piston = torch.where(running, region(viscosity), torch.zeros_like(target)) / \
        torch.where(running, denominator, torch.ones_like(target))
    total = torch.zeros_like(target)
    integral = torch.zeros_like(target)
    # Retain the original bottom-up additions and partial-layer stopping rule.
    for k in range(h.shape[-3] - 1, -1, -1):
        first = torch.where(running, region(h[..., k, :, :]), torch.zeros_like(target))
        second = torch.where(running, region(h[..., k, :, :], dy, dx), torch.zeros_like(target))
        layer = 0.5 * (conversion * first + conversion * second)
        velocity = torch.where(running, region(speed[..., k, :, :]), torch.zeros_like(target))
        reached = running & ((total + layer) >= target)
        weight = torch.where(reached, target - total, layer)
        integral = torch.where(running, integral + weight * velocity, integral)
        total = torch.where(running, torch.where(reached, target, total + layer), total)
        running = running & ~reached
    valid = (region(mask) > 0.) & (total > 0.)
    squared = (integral * integral) / torch.where(valid, total * total, torch.ones_like(total))
    return piston, torch.where(valid, squared, torch.zeros_like(total))


def set_bbl_tke(h, u, v, grid, controls, state, *, bottomdraglaw=True,
                epbl_bbl_mstar=False, boussinesq=True, obc=None, halo=4):
    """Produce the three bottom-energy allocations, retaining their halos.

    Supply exchanged FP64 (...,layer,y,x) state, padded grid/drag planes and
    scalar tensor controls from set_diffusivity_init. BBL_EFFIC includes the
    constructor's L_to_Z**2 scale. Require nonnegative thickness/drag, positive
    conversions and valid metrics. Open boundaries and non-Boussinesq volume
    conversion are not implemented. No halo exchange occurs here.
    AD applies within smooth active branches; exact layer cuts, zero roots
    and changes in activation are not classical-derivative claims.
    """
    if any(type(x) is not bool for x in (bottomdraglaw, epbl_bbl_mstar, boussinesq)):
        raise ValueError("Bottom-energy structural controls require booleans")
    if not boussinesq or obc is not None:
        raise NotImplementedError("Unselected bottom-energy volume or open-boundary path")
    if halo != 4 or h.ndim < 3 or h.shape[-3] < 1 or min(h.shape[-2:]) <= 2 * halo:
        raise ValueError("Bottom energy requires layers and halo=4")
    plane = h.shape[:-3] + h.shape[-2:]
    if u.shape != h.shape or v.shape != h.shape:
        raise ValueError("Bottom-energy velocity allocation differs")
    if any(grid[n].shape != plane for n in GRID_FIELDS) or \
            any(state[n].shape != plane for n in (*DRAG_FIELDS, *HELD_FIELDS)):
        raise ValueError("Bottom-energy grid or persistent allocation differs")
    if any(controls[n].ndim != 0 for n in CONTROL_FIELDS):
        raise ValueError("Bottom-energy controls require scalar tensors")
    values = (h, u, v, *(grid[n] for n in GRID_FIELDS), *(controls[n] for n in CONTROL_FIELDS),
              *(state[n] for n in (*DRAG_FIELDS, *HELD_FIELDS)))
    if any(x.dtype != MODEL_DTYPE or x.device != h.device for x in values):
        raise ValueError("Bottom-energy tensors require matching FP64 devices")
    return _produce(h, u, v, {n: grid[n] for n in GRID_FIELDS}, {n: controls[n] for n in CONTROL_FIELDS},
                    {n: state[n] for n in (*DRAG_FIELDS, *HELD_FIELDS)}, bottomdraglaw, epbl_bbl_mstar, halo)


@primal_region
def _produce(h, u, v, grid, controls, state, bottomdraglaw, epbl_bbl_mstar, halo):
    """The set_bbl_tke numerics as one primal-only region."""
    enabled = bottomdraglaw & ((controls["BBL_EFFIC"] > 0.) | (controls["EPBL_BBL_EFFIC"] > 0.) |
                              epbl_bbl_mstar)
    root = _sqrt(torch.where(enabled, controls["cdrag"], torch.zeros_like(controls["cdrag"])))
    conversion = torch.where(enabled, controls["H_to_Z"], torch.ones_like(controls["H_to_Z"]))
    ny, nx = h.shape[-2:]
    faces = {}
    for suffix, dy, dx, speed in (("u", 0, 1, u), ("v", 1, 0, v)):
        y0, x0, y1, x1 = halo - dy, halo - dx, ny - halo, nx - halo
        def region(value, row=0, column=0):
            return value[..., y0 + row:y1 + row, x0 + column:x1 + column]
        faces[suffix] = _face_energy(h, speed, grid["mask2dC" + suffix],
            state["Kv_bbl_" + suffix], state["bbl_thick_" + suffix], conversion, root, enabled, region, dy, dx)
    us, u2 = faces["u"]
    vs, v2 = faces["v"]
    def metric(name, row=0, column=0):
        value = grid[name][..., halo + row:ny - halo + row, halo + column:nx - halo + column]
        return torch.where(enabled, value, torch.zeros_like(value))
    aw, ae = metric("areaCu", column=-1), metric("areaCu")
    ass, an = metric("areaCv", row=-1), metric("areaCv")
    inverse = metric("IareaT")
    uw, ue, vss, vn = us[..., :-1], us[..., 1:], vs[..., :-1, :], vs[..., 1:, :]
    magnitude = ((aw * (uw * uw) + ae * (ue * ue)) +
                 (ass * (vss * vss) + an * (vn * vn)))
    mean = ((aw * (uw * u2[..., :-1]) + ae * (ue * u2[..., 1:])) +
            (ass * (vss * v2[..., :-1, :]) + an * (vn * v2[..., 1:, :]))) * inverse
    produced = (_sqrt((0.5 * inverse) * magnitude), root * mean, mean)
    result = {}
    for name, value in zip(HELD_FIELDS, produced):
        output = state[name].clone()
        output[..., halo:ny - halo, halo:nx - halo] = value
        result[name] = output
    return result


def advance_bbl_tke(previous, grid, controls, **options):
    """Consume the completed live handoff and preserve unrelated owners.

    The caller rejects an invalid handoff schedule outside numerics. This cut
    requires the selected parent no-extra-halo branch and held drag fields.
    It ends before the first make_frazil call, not after thermodynamics.
    """
    live = previous["tracer_handoff"]
    if live["SpV_avg"] is not None or live["diabatic_halo"] != 0:
        raise NotImplementedError("Unselected thermodynamic entry halo or volume path")
    held = previous["prefix"]["bottom"]
    produced = set_bbl_tke(live["h"], live["u"], live["v"], grid, controls, held["fields"], **options)
    return {**previous, "bbl_tke":{**live, "bottom":{**held, "fields":{**held["fields"], **produced}}}}
