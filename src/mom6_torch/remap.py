"""Selected PPM_H4/OM4 conservative remapping in PyTorch.

Translated from NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/ALE/MOM_remapping.F90. See SOURCE_NOTICE.md for attribution.
This preserves the selected legacy subcell endpoints and ordered arithmetic.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .ppm import ppm_h4_reconstruction
from .regions import apply,primal_region,region


class _Extremum(torch.autograd.Function):
    """Preserve source extrema and the complete unequal-operand tangent."""

    generate_vmap_rule = True

    @staticmethod
    def forward(a,b,minimum):
        return torch.minimum(a,b) if minimum else torch.maximum(a,b)

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs[:2]);ctx.save_for_forward(*inputs[:2])
        ctx.minimum=inputs[2]

    @staticmethod
    def backward(ctx,gradient):
        a,b=ctx.saved_tensors
        first=a<b if ctx.minimum else a>b
        second=a>b if ctx.minimum else a<b
        zero=torch.zeros_like(gradient)
        ga=torch.where(first,gradient,torch.where(second,zero,.5*gradient))
        gb=torch.where(second,gradient,torch.where(first,zero,.5*gradient))
        return ga.sum_to_size(a.shape),gb.sum_to_size(b.shape),None

    @staticmethod
    def jvp(ctx,a_dot,b_dot,minimum_dot):
        a,b=ctx.saved_tensors
        first=a<b if ctx.minimum else a>b
        second=a>b if ctx.minimum else a<b
        return torch.where(first,a_dot,torch.where(second,b_dot,.5*(a_dot+b_dot)))


torch.compiler.allow_in_graph(_Extremum)


def _minimum(a,b):return apply(_Extremum,a,b,True)


def _maximum(a,b):return apply(_Extremum,a,b,False)


def _get(values, index):
    return values.gather(-1, index[..., None]).squeeze(-1)


def _put(values, index, value, active=None):
    selected = torch.arange(values.shape[-1], device=values.device) == index[..., None]
    if active is not None:
        selected = selected & active[..., None]
    return torch.where(selected, value[..., None], values)


def _stacked(values):
    """torch.stack(values, -1) stored level-major: the stacked (subcell) axis outermost in memory, as the model's
    (layer, y, x) state. The per-column gathers along the last axis then read neighbouring columns at neighbouring
    addresses; with the subcell axis innermost each one would read a separate memory sector per column (uncoalesced on
    the GPU). Values and logical shape are those of torch.stack(values, -1)."""
    return torch.stack(values, 0).movedim(0, -1)


def _at(values, sub):
    """values[..., sub] for a one-element index tensor."""
    return values.index_select(-1, sub).squeeze(-1)


def _subcells(count, like):
    """One-element index tensors 0..count-1, made on the device once per call."""
    return [x.clone() for x in torch.arange(count, device=like.device).split(1)]


def _blocks(first, stop, like):
    """Bounded unrolling shares one compiled variant across subcell blocks."""
    size = 16
    bases = torch.arange(first, stop, size, device=like.device).split(1)
    return ((min(size, stop-start), base.clone())
            for start, base in zip(range(first, stop, size), bases))


# Each subcell iteration below runs as one primal-only region (regions.py): compiled for the
# forward, inline under any AD transform, so both AD modes keep the plain code. The iteration index
# enters as a one-element tensor, so all iterations share one compiled variant.
_INTERSECT_STATE = ("i0", "i1", "start0", "start1", "imax", "dhmax", "effective", "supply0", "supply1",
                    "live0", "live1")


@region(primal_only=True)
def _intersect_step(_, v):
    # A 0-d index broadcasts as the native Python integer did, also for 0-d column state.
    h, h_new, sub = v["h"], v["h_new"], v["sub"].reshape(())
    i0, i1, start0, start1, imax, dhmax, effective, supply0, supply1, live0, live1 = (v[n] for n in _INTERSECT_STATE)
    n0, n1 = h.shape[-1], h_new.shape[-1]
    zero = torch.zeros_like(h[..., 0])
    dh = _minimum(supply0, supply1)
    effective = effective + _minimum(dh, supply0)
    largest = dh >= dhmax
    imax = torch.where(largest, sub, imax)
    dhmax = torch.where(largest, dh, dhmax)
    consume0 = (supply0 <= supply1) & live0
    consume1 = ~consume0 & (supply0 >= supply1) & live1
    exhausted1 = ~consume0 & ~consume1 & live0
    exhausted0 = ~consume0 & ~consume1 & ~exhausted1 & live1
    advance0, advance1 = consume0 | exhausted1, consume1 | exhausted0
    width = torch.where(exhausted1, supply0, torch.where(exhausted0, supply1, dh))
    writes = dict(source_advance=advance0, target_advance=advance1,
                  source_starts=start0, target_starts=start1, maxima=imax, effectives=effective)
    start0 = torch.where(advance0, sub + 1, start0)
    start1 = torch.where(advance1, sub + 1, start1)
    imax = torch.where(advance0, sub + 1, imax)
    dhmax = torch.where(advance0, zero, dhmax)
    next0, next1 = torch.clamp_max(i0 + 1, n0 - 1), torch.clamp_max(i1 + 1, n1 - 1)
    more0, more1 = i0 < n0 - 1, i1 < n1 - 1
    supply0 = torch.where(consume1, supply0 - dh, supply0)
    supply1 = torch.where(consume0, supply1 - dh, supply1)
    supply0 = torch.where(advance0, torch.where(more0, _get(h, next0), zero), supply0)
    supply1 = torch.where(advance1, torch.where(more1, _get(h_new, next1), zero), supply1)
    effective = torch.where(advance0 & more0, zero, effective)
    live0 = live0 & ~(advance0 & ~more0)
    live1 = live1 & ~(advance1 & ~more1)
    i0 = torch.where(advance0 & more0, next0, i0)
    i1 = torch.where(advance1 & more1, next1, i1)
    return dict(width=width, i0=i0, i1=i1, start0=start0, start1=start1, imax=imax, dhmax=dhmax,
                effective=effective, supply0=supply0, supply1=supply1, live0=live0, live1=live1,
                writes=writes)


@region(primal_only=True)
def _intersect_block(count, v):
    state = {n: v[n] for n in _INTERSECT_STATE}
    widths, sources, targets = [], [], []
    writes = {n: [] for n in ('source_advance', 'target_advance', 'source_starts', 'target_starts', 'maxima', 'effectives')}
    for offset in range(count):
        sources.append(state['i0'])
        targets.append(state['i1'])
        state = _intersect_step.__wrapped__(None,
            dict(h=v['h'], h_new=v['h_new'], sub=v['base']+offset, **state))
        widths.append(state.pop('width'))
        for name, value in state.pop('writes').items():
            writes[name].append(value)
    return dict(state=state, widths=_stacked(widths),
        sources=_stacked(sources), targets=_stacked(targets),
        writes={n: _stacked(values) for n, values in writes.items()})


def _advance_ends(advance, cells):
    """Subcell of each cell's advance, 0 for a cell without one: the last-writer index of the native loop.

    A cell advances at most once and the cells advance in order (intersect_step: i0 moves only on an advance with a
    next cell, and the last cell's advance ends live0), so cell i's advance is the (i+1)-th True along the subcells.
    The integer result equals scatter_reduce(amax) of where(advance, sub, 0) at the cell indices, which deterministic
    CUDA runs as a slow ATen fallback; here it is a scan and a search."""
    if cells == 1:
        # The one advance is the first True (argmax returns the first maximum, and 0 without a True). A searched value
        # of arange(1, 2) is a constant that Triton's bucketize loop rejects (torch 2.8 on CUDA).
        return advance.to(torch.uint8).argmax(-1, keepdim=True)
    count = torch.cumsum(advance.to(torch.long), -1)
    wanted = torch.arange(1, cells+1, device=advance.device).expand(*advance.shape[:-1], cells).contiguous()
    end = torch.searchsorted(count, wanted)
    return torch.where(end < advance.shape[-1], end, torch.zeros_like(end))


@region(primal_only=True)
def _intersect_write(_, v):
    # Integer last-writer selection preserves repeated terminal/zero-width writes.
    source_end = _advance_ends(v['source_advance'], v['h'].shape[-1])
    target_end = _advance_ends(v['target_advance'], v['h_new'].shape[-1])
    return dict(source_start=v['source_starts'].gather(-1, source_end), source_end=source_end,
                source_max=v['maxima'].gather(-1, source_end),
                h_effective=v['effectives'].gather(-1, source_end),
                target_start=v['target_starts'].gather(-1, target_end), target_end=target_end)


@primal_region
def _joined(pieces):
    """Each list of block pieces as one tensor along the subcell axis, in one compiled pass (eagerly one cat per list,
    each a strided copy). Under the module's cat limit (regions.FUSION)
    a join of up to 16 region outputs is one copy kernel; the values are the pieces' bytes either way."""
    return {n: torch.cat([p.movedim(-1, 0) for p in x], 0).movedim(0, -1) for n, x in pieces.items()}


def intersect_grids(h, h_new):
    """Intersect nonnegative widths with native source-first tie handling.

    Return zero-based indices, including both retained endpoint subcells.
    Fixed loop length follows the native grid sizes; no tensor reaches the host.
    """
    n0, n1 = h.shape[-1], h_new.shape[-1]
    zero = torch.zeros_like(h[..., 0])
    i0 = torch.zeros_like(zero, dtype=torch.long)
    i1 = torch.zeros_like(i0)
    start0, start1, imax = i0, i0, i0
    dhmax, effective = zero, zero
    supply0, supply1 = h[..., 0], h_new[..., 0]
    live0, live1 = torch.ones_like(i0, dtype=torch.bool), torch.ones_like(i0, dtype=torch.bool)
    widths, sources, targets = [zero[..., None]], [i0[..., None]], [i1[..., None]]
    writes = {n: [torch.zeros_like(zero, dtype=dtype)[..., None]] for n, dtype in (
        ('source_advance', torch.bool), ('target_advance', torch.bool), ('source_starts', torch.long),
        ('target_starts', torch.long), ('maxima', torch.long), ('effectives', h.dtype))}
    state = dict(i0=i0, i1=i1, start0=start0, start1=start1, imax=imax, dhmax=dhmax, effective=effective,
                 supply0=supply0, supply1=supply1, live0=live0, live1=live1)
    for count, base in _blocks(1, n0+n1+1, h):
        out = _intersect_block(count, dict(h=h, h_new=h_new, base=base, **state))
        widths.append(out['widths'])
        sources.append(out['sources'])
        targets.append(out['targets'])
        for name, value in out['writes'].items():
            writes[name].append(value)
        state = out['state']
    joined = _joined(dict(widths=widths, sources=sources, targets=targets, **writes))
    sources, targets = joined["sources"], joined["targets"]
    written = _intersect_write(None, dict(h=h, h_new=h_new, sources=sources, targets=targets,
        **{n: joined[n] for n in writes}))
    return {"h_sub": joined["widths"], **written, "sub_source": sources, "sub_target": targets}


def average_ppm(q, left, right, xa, xb):
    """Native PPM average, including the zero-width point evaluation."""
    mx = 0.5 * (xa + xb)
    ac = 0.5 * ((q - left) + (q - right))
    square = (xa * xa + xb * xb) + xa * xb
    from_left = left + ((right - left) * mx + ac * (3.0 * (xb + xa) - 2.0 * square))
    ya, yb = 1.0 - xa, 1.0 - xb
    my = 0.5 * (ya + yb)
    square_y = (ya * ya + yb * yb) + ya * yb
    from_right = right + ((left - right) * my + ac * (3.0 * (yb + ya) - 2.0 * square_y))
    ac_point = 3.0 * ((q - left) + (q - right))
    point_left = left + xa * ((right - left) + ac_point * ya)
    point_right = right + ya * ((left - right) + ac_point * xa)
    return torch.where(xb > xa, torch.where(mx < 0.5, from_left, from_right),
                       torch.where(xa < 0.5, point_left, point_right))


@region(primal_only=True)
def _subcell_average(_, v):
    """One source-to-subcell average (the first loop of _source_to_subcells)."""
    hs, he, source, q, edges, sub, following = (v[n] for n in ("hs", "he", "source", "q", "edges", "sub", "following"))
    xa, width = v["xa"], v["width"]
    zero = torch.zeros_like(q[..., 0])
    i0 = _at(source, sub)
    width = width + _at(hs, sub)
    denom = _get(he, i0)
    active = denom > 0.0
    safe = torch.where(active, denom, torch.ones_like(denom))
    xb = torch.where(active, _minimum(torch.ones_like(width), width / safe), torch.ones_like(width))
    qc = _get(q, i0)
    value = torch.where(active, average_ppm(qc, _get(edges[..., 0], i0),
                                            _get(edges[..., 1], i0), xa, xb), qc)
    integral = _at(hs, sub) * value
    same = _at(source, following) == i0
    return dict(value=value, integral=integral, width=torch.where(same, width, zero), xa=torch.where(same, xb, zero))


@region(primal_only=True)
def _subcell_other(_, v):
    """One subcell's contribution to the other-subcell sums of its source."""
    sub = v["sub"].reshape(())
    included = ((v["source_start"] <= sub) & (sub <= v["source_end"]) & (v["source_max"] != sub))
    return dict(other=torch.where(included, v["other"] + _at(v["uhs"], v["sub"])[..., None], v["other"]))


@region(primal_only=True)
def _other_sum(_, v):
    other = torch.zeros_like(v['q'])
    for sub in range(v['uhs'].shape[-1]):
        included = ((v['source_start'] <= sub) & (sub <= v['source_end']) & (v['source_max'] != sub))
        other = torch.where(included, other+v['uhs'][..., sub, None], other)
    return dict(other=other)


@region(primal_only=True)
def _average_block(count, v):
    width, xa = v['width'], v['xa']
    averages, integrals = [], []
    for offset in range(count):
        sub = v['base']+offset
        out = _subcell_average.__wrapped__(None, dict(hs=v['hs'], he=v['he'], source=v['source'],
            q=v['q'], edges=v['edges'], sub=sub, following=sub+1, width=width, xa=xa))
        width, xa = out['width'], out['xa']
        averages.append(out['value'])
        integrals.append(out['integral'])
    return dict(width=width, xa=xa, averages=_stacked(averages), integrals=_stacked(integrals))


@region(primal_only=True)
def _subcell_correction(_, v):
    """One source's largest-subcell integral correction and error estimate."""
    i, hs, q, h, other, uhs, error = (v[n] for n in ("i", "hs", "q", "h", "other", "uhs", "error"))
    imax = _at(v["source_max"], i)
    active = (i.reshape(()) <= v["last_thick"]) & (_get(hs, imax) > 0.0)
    original = _at(q, i) * _at(h, i)
    corrected = original - _at(other, i)
    uhs = _put(uhs, imax, corrected, active)
    estimate = _maximum(_maximum(corrected.abs(), original.abs()), _at(other, i).abs())
    return dict(uhs=uhs, error=torch.where(active, error + estimate, error))


@region(primal_only=True)
def _subcell_corrections(_, v):
    """Every source's largest-subcell integral correction and the error estimate, as _subcell_correction per source.

    An active source writes a positive-width subcell, which no other source owns, and no correction reads uhs, so
    all writes are one gather through each subcell's source (one full-axis masked write
    per source would be O(n0*nsub) per column). The error estimate keeps the source order of its additions."""
    hs, q, h, other, uhs, source_max, sub_source = (v[n] for n in ("hs", "q", "h", "other", "uhs", "source_max",
                                                                   "sub_source"))
    index = torch.arange(h.shape[-1], device=h.device)
    active = (index <= v["last_thick"][..., None]) & (hs.gather(-1, source_max) > 0.)
    original = q * h
    corrected = original - other
    estimate = _maximum(_maximum(corrected.abs(), original.abs()), other.abs())
    error = v["error"]
    for i in range(h.shape[-1]):
        error = torch.where(active[..., i], error + estimate[..., i], error)
    position = torch.arange(hs.shape[-1], device=h.device)
    selected = active.gather(-1, sub_source) & (source_max.gather(-1, sub_source) == position)
    return dict(uhs=torch.where(selected, corrected.gather(-1, sub_source), uhs), error=error)


def _source_to_subcells(h, q, edges, grid):
    hs, he, source = grid["h_sub"], grid["h_effective"], grid["sub_source"]
    zero = torch.zeros_like(q[..., 0])
    xa, width = zero, zero
    averages, integrals = [edges[..., 0, 0, None]], [zero[..., None]]
    for count, base in _blocks(1, hs.shape[-1]-1, h):
        out = _average_block(count, dict(hs=hs, he=he, source=source, q=q, edges=edges, base=base,
            xa=xa, width=width))
        averages.append(out["averages"])
        integrals.append(out["integrals"])
        width, xa = out["width"], out["xa"]
    averages.append(edges[..., -1, 1, None])
    integrals.append((edges[..., -1, 1] * hs[..., -1])[..., None])
    joined = _joined(dict(averages=averages, integrals=integrals))
    us, uhs = joined["averages"], joined["integrals"]
    # Sum each source's other subcells in source order, without parallel reduction.
    other = _other_sum(None, dict(q=q, source_start=grid['source_start'], source_end=grid['source_end'],
        source_max=grid['source_max'], uhs=uhs))['other']
    index = torch.arange(h.shape[-1], device=h.device)
    last_thick = torch.where(h > 0.0, index, -1).amax(-1)
    out = _subcell_corrections(None, dict(source_max=grid["source_max"], sub_source=grid["sub_source"],
                                          last_thick=last_thick, hs=hs, q=q, h=h, other=other, uhs=uhs, error=zero))
    uhs, error = out["uhs"], out["error"]
    # Native OM4 corrects integrals only; it leaves the subcell averages unchanged.
    return us, uhs, error


@region(primal_only=True)
def _target_step(eps, v):
    """One subcell's contribution to its target average (the loop of _subcells_to_target)."""
    h_new, us, uhs, sub = v["h_new"], v["us"], v["uhs"], v["sub"]
    width, content, lower, upper, error = (v[n] for n in ("width", "content", "lower", "upper", "error"))
    zero = torch.zeros_like(h_new[..., 0])
    i1 = _at(v["sub_target"], sub)
    start, end = _get(v["target_start"], i1), _get(v["target_end"], i1)
    s = sub.reshape(())
    active = (_get(h_new, i1) > 0.0) & (start <= s) & (s <= end)
    first, last = start == s, end == s
    width, content = torch.where(first, zero, width), torch.where(first, zero, content)
    lower = torch.where(first, _at(us, sub), lower)
    upper = torch.where(first, _at(us, sub), upper)
    lower, upper = _minimum(lower, _at(us, sub)), _maximum(upper, _at(us, sub))
    width = width + _at(v["h_sub"], sub)
    content = content + _at(uhs, sub)
    error = torch.where(active, error + _maximum(content.abs(), _at(uhs, sub).abs()) * eps, error)
    finish = active & last
    safe = torch.where(finish, width, torch.ones_like(width))
    original = content / safe
    bounded = _maximum(lower, _minimum(upper, original))
    error = torch.where(finish, error + content.abs() * eps, error)
    error = torch.where(finish, error + width * (bounded - original).abs(), error)
    return dict(width=width, content=content, lower=lower, upper=upper, error=error,
                index=i1, bounded=bounded, finish=finish)


@region(primal_only=True)
def _target_values(static, v):
    eps, count = static
    names = ('width', 'content', 'lower', 'upper', 'error')
    state = {n: v[n] for n in names}
    fixed = {n: v[n] for n in ('h_new', 'sub_target', 'target_start', 'target_end', 'h_sub', 'us', 'uhs')}
    indices, bounded, finished = [], [], []
    for offset in range(count):
        out = _target_step.__wrapped__(eps, dict(sub=v['base']+offset, **fixed, **state))
        state = {n: out[n] for n in names}
        indices.append(out['index'])
        bounded.append(out['bounded'])
        finished.append(out['finish'])
    return dict(**state, indices=_stacked(indices), bounded=_stacked(bounded), finished=_stacked(finished))


@region(primal_only=True)
def _target_write(_, v):
    slot = v['target_end']
    selected = v['finished'].gather(-1, slot)
    index = torch.arange(v['target'].shape[-1], device=slot.device)
    selected = selected & (v['indices'].gather(-1, slot) == index)
    return dict(target=torch.where(selected, v['bounded'].gather(-1, slot), v['target']))


def _subcells_to_target(h_new, grid, us, uhs):
    zero = torch.zeros_like(h_new[..., 0])
    state = dict(width=zero, content=zero, lower=zero, upper=zero, error=zero)
    updates = {n: [] for n in ('indices', 'bounded', 'finished')}
    eps = torch.finfo(h_new.dtype).eps
    for count, base in _blocks(0, grid['h_sub'].shape[-1], h_new):
        out = _target_values((eps, count), dict(h_new=h_new, sub_target=grid["sub_target"], target_start=grid["target_start"],
                                target_end=grid["target_end"], h_sub=grid["h_sub"], us=us, uhs=uhs, base=base, **state))
        state = {n: out[n] for n in state}
        for name, pieces in updates.items():
            pieces.append(out[name])
    # Each target finishes once, at its saved end subcell. Compute its recurrence
    # per column, then place the completed values without repeating its arithmetic.
    target = _target_write(None, dict(target=us.gather(-1, grid['target_start']), target_end=grid['target_end'],
        **_joined(updates)))['target']
    return target, state["error"]


@region(primal_only=True)
def _ppm_edges(_, v):
    """PPM_H4 edges and coefficients, with PCM cells constant (one region, not about 150 eager operations)."""
    h, q, pcm = v["h"], v["q"], v["pcm"]
    edges, coefficients = ppm_h4_reconstruction(h, q, v["h_neglect"])
    edges = torch.where(pcm[..., None], q[..., None], edges)
    pcm_coefs = torch.stack((q, torch.zeros_like(q), torch.zeros_like(q)), -1)
    coefficients = torch.where(pcm[..., None], pcm_coefs, coefficients)
    return dict(edges=edges, coefficients=coefficients)


def _remap_stages(h, q, h_new, h_neglect, pcm):
    """Compute the entire selected remap from widths/properties and a boolean PCM mask.

    h/q/pcm have shape (..., n0), h_new (..., n1), n0 >= 4 and n1 >= 1.
    Inputs use nonnegative widths, finite FP64 values, and positive h_neglect.
    Domain checks belong outside live numerics; Python checks inspect metadata only.
    """
    if h_new.dtype != MODEL_DTYPE or h_new.device != h.device:
        raise TypeError("Target widths must be float64 on the source device")
    if h_new.shape[:-1] != h.shape[:-1] or h_new.shape[-1] < 1:
        raise ValueError("Target columns must match source batch axes")
    if pcm.shape != h.shape or pcm.dtype != torch.bool or pcm.device != h.device:
        raise ValueError("PCM mask must match the source shape and device")
    reconstructed = _ppm_edges(None, dict(h=h, q=q, h_neglect=h_neglect, pcm=pcm))
    edges, coefficients = reconstructed["edges"], reconstructed["coefficients"]
    grid = intersect_grids(h, h_new)
    us, uhs, source_error = _source_to_subcells(h, q, edges, grid)
    target, target_error = _subcells_to_target(h_new, grid, us, uhs)
    return {**grid, "edges": edges, "coefficients": coefficients, "u_sub": us, "uh_sub": uhs,
            "source_error": source_error, "target_error": target_error,
            "q_target": target, "net_error": target_error + source_error}


_FLOATS = ("h_sub", "h_effective", "edges", "coefficients", "u_sub", "uh_sub",
           "source_error", "target_error", "q_target", "net_error")
_INDICES = ("source_start", "source_end", "source_max", "target_start", "target_end",
            "sub_source", "sub_target")


def _variational_target(h, q, h_new, stages, reference):
    """Center tracer content before differentiating conservative transfers.

    Each completed source's subcell widths sum to its original width. Express
    its largest-subcell correction in tracer anomalies, then center each target
    sum on its saved concentration. The original extrema still select every
    branch, including symmetric ties. Only the variational expression changes.
    """
    hs, us, uhs = (stages[n] for n in ("h_sub", "u_sub", "uh_sub"))
    origin = q.gather(-1, stages["sub_source"])
    anomaly = hs * (us - origin)
    other = torch.zeros_like(q)
    for sub in range(hs.shape[-1]):
        included = ((stages["source_start"] <= sub) & (sub <= stages["source_end"])
                    & (stages["source_max"] != sub))
        other = torch.where(included, other + anomaly[..., sub, None], other)
    index = torch.arange(h.shape[-1], device=h.device)
    last_thick = torch.where(h > 0., index, -1).amax(-1)
    for k in range(h.shape[-1]):
        imax = stages["source_max"][..., k]
        active = (k <= last_thick) & (_get(hs, imax) > 0.)
        anomaly = _put(anomaly, imax, torch.where(active, -other[..., k], _get(anomaly, imax)))
    zero = torch.zeros_like(h_new[..., 0])
    width, content, native, lower, upper = zero, zero, zero, zero, zero
    target = us.gather(-1, stages["target_start"])
    for sub in range(hs.shape[-1]):
        i = stages["sub_target"][..., sub]
        start, end = _get(stages["target_start"], i), _get(stages["target_end"], i)
        active = (_get(h_new, i) > 0.) & (start <= sub) & (sub <= end)
        first, last = start == sub, end == sub
        width, content = torch.where(first, zero, width), torch.where(first, zero, content)
        native = torch.where(first, zero, native)
        lower, upper = torch.where(first, us[..., sub], lower), torch.where(first, us[..., sub], upper)
        lower, upper = _minimum(lower, us[..., sub]), _maximum(upper, us[..., sub])
        offset = _get(reference, i)
        width = width + hs[..., sub]
        content = content + (hs[..., sub] * (origin[..., sub] - offset) + anomaly[..., sub])
        native = native + uhs[..., sub]
        finish = active & last
        safe = torch.where(finish, width, torch.ones_like(width))
        original, value = native / safe, offset + content / safe
        inner = torch.where(original < upper, value,
                            torch.where(original > upper, upper, .5 * (value + upper)))
        native_inner = _minimum(upper, original)
        bounded = torch.where(lower > native_inner, lower,
                              torch.where(lower < native_inner, inner, .5 * (lower + inner)))
        target = _put(target, i, torch.where(finish, bounded, _get(target, i)))
    return target


def _variational_stages(h, q, h_new, h_neglect, pcm, reference):
    stages = _remap_stages(h, q, h_new, h_neglect, pcm)
    stages["q_target"] = _variational_target(h, q, h_new, stages, reference)
    return tuple(stages[n] for n in _FLOATS)


class _ConservativeRemap(torch.autograd.Function):
    """Source-rounded remap with centered, mutually transposed AD rules."""

    generate_vmap_rule = True

    @staticmethod
    def forward(h, q, h_new, h_neglect, pcm):
        stages = _remap_stages(h, q, h_new, h_neglect, pcm)
        return tuple(stages[n] for n in (*_FLOATS, *_INDICES))

    @staticmethod
    def setup_context(ctx, inputs, output):
        saved = (*inputs, output[_FLOATS.index("q_target")])
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        ctx.mark_non_differentiable(*output[len(_FLOATS):])

    @staticmethod
    def backward(ctx, *gradients):
        h, q, h_new, floor, pcm, reference = ctx.saved_tensors
        fn = lambda *x: _variational_stages(*x, pcm, reference)
        gradient = torch.func.vjp(fn, h, q, h_new, floor)[1](gradients[:len(_FLOATS)])
        return (*gradient, None)

    @staticmethod
    def jvp(ctx, h_dot, q_dot, new_dot, floor_dot, pcm_dot):
        h, q, h_new, floor, pcm, reference = ctx.saved_tensors
        fn = lambda *x: _variational_stages(*x, pcm, reference)
        values, pull = torch.func.vjp(fn, h, q, h_new, floor)
        directions = (h_dot, q_dot, new_dot, floor_dot)
        # Transpose the linear pullback; nested native forward AD is unsupported
        # during AOT capture of a custom JVP on the supported torch toolchain.
        def transpose(*seeds):
            return sum((a*b).sum() for a,b in zip(pull(seeds), directions))
        # Deterministic CUDA does not serialize the backward scheduler's additions.
        with torch.autograd.set_multithreading_enabled(False):
            tangent = torch.func.grad(transpose, argnums=tuple(range(len(_FLOATS))))(
                *(torch.zeros_like(x) for x in values))
        return (*tangent, *(None for _ in _INDICES))


torch.compiler.allow_in_graph(_ConservativeRemap)


def remap_ppm_h4_om4_stages(h, q, h_new, h_neglect, pcm):
    """Return every original stage, with the same source-faithful tracer AD."""
    values = apply(_ConservativeRemap,h, q, h_new, h_neglect, pcm)
    return dict(zip((*_FLOATS, *_INDICES), values))


def remap_ppm_h4_om4(h, q, h_new, h_neglect, pcm):
    """Return target layer averages and the native diagnostic integral-error estimate."""
    stages = remap_ppm_h4_om4_stages(h, q, h_new, h_neglect, pcm)
    return stages["q_target"], stages["net_error"]
