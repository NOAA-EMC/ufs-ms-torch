"""Selected horizontal H3 tracer preparation and directional volume transport.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/tracer/MOM_tracer_advect.F90:advect_tracer, advect_x and advect_y.
See SOURCE_NOTICE.md. Horizontal diffusion and parent resets remain separate.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .constrained_continuity import _replace
from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .regions import apply, checkpointed, primal_region


class _TracerConcentration(torch.autograd.Function):
    """Source-rounded transport with concentration anomalies grouped in AD."""

    generate_vmap_rule = True

    @staticmethod
    def geometry(used, volume, floor, meridional):
        new = volume-(used[...,1:]-used[...,:-1])
        if meridional:new = torch.maximum(new,torch.zeros_like(new))
        tiny = new < floor
        retained = torch.where(tiny,volume+(floor-new),volume)
        changed = (used[...,1:] != 0.) | (used[...,:-1] != 0.)
        update = changed & (new > 0.)
        inverse = 1./torch.where(update,torch.where(tiny,floor,new),torch.ones_like(new))
        return retained,inverse,update

    @staticmethod
    def forward(q, used, face, volume, floor, meridional):
        retained,inverse,update = _TracerConcentration.geometry(used,volume,floor,meridional)
        flux = used*face
        value = (q*retained-(flux[...,1:]-flux[...,:-1]))*inverse
        return torch.where(update,value,q)

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs[:-1]);ctx.save_for_forward(*inputs[:-1])
        ctx.meridional = inputs[-1]

    @staticmethod
    def coefficients(q, used, face, volume, floor, meridional):
        _,inverse,update = _TracerConcentration.geometry(used,volume,floor,meridional)
        anomaly = used[...,:-1]*(face[...,:-1]-q)-used[...,1:]*(face[...,1:]-q)
        new = volume-(used[...,1:]-used[...,:-1])
        dynamic = new >= floor
        common = anomaly*inverse.square()
        zero = torch.zeros_like(q)
        cv = torch.where(dynamic,-common,zero)
        cf = torch.where(dynamic,zero,-common)
        cq = 1.+(used[...,1:]-used[...,:-1])*inverse
        cl = (face[...,:-1]-q)*inverse+cv
        cr = -(face[...,1:]-q)*inverse-cv
        fl,fr = used[...,:-1]*inverse,-used[...,1:]*inverse
        return (torch.where(update,cq,torch.ones_like(q)),
            *(torch.where(update,c,zero) for c in (cl,cr,fl,fr,cv,cf)))

    @staticmethod
    def backward(ctx,gradient):
        from torch.nn.functional import pad
        q,used,face,volume,floor = ctx.saved_tensors
        cq,cl,cr,fl,fr,cv,cf = _TracerConcentration.coefficients(q,used,face,volume,floor,ctx.meridional)
        return (gradient*cq,pad(gradient*cl,(0,1))+pad(gradient*cr,(1,0)),
            pad(gradient*fl,(0,1))+pad(gradient*fr,(1,0)),
            (gradient*cv).sum_to_size(volume.shape),(gradient*cf).sum_to_size(floor.shape),None)

    @staticmethod
    def jvp(ctx,*directions):
        cq,cl,cr,fl,fr,cv,cf = _TracerConcentration.coefficients(*ctx.saved_tensors,ctx.meridional)
        q,used,face,volume,floor = directions[:-1]
        return ((cq*q+(cl*used[...,:-1]+cr*used[...,1:]))+
            (fl*face[...,:-1]+fr*face[...,1:]))+(cv*volume+cf*floor)


torch.compiler.allow_in_graph(_TracerConcentration)


def initialize_tracer_transport(h, temperature, salinity, uhtr, vhtr, grid, *, halo=4):
    """Reconstruct prior cell volume from live final thickness and transports.

    Supply matching FP64 (...,layer,y,x) states and padded areaT, with positive
    scalar H_subroundoff. Select two registered tracers, no offline vol_prev
    and no OBC. Initialize whole work allocations, then write physical cells
    and bounding faces. hprev is volume, not layer thickness. The source's
    1e-13 thin-layer addition can change tracer conservation; retain it.
    """
    if not isinstance(halo, int) or isinstance(halo, bool) or halo < 2 or h.ndim < 3 or h.dtype != MODEL_DTYPE:
        raise ValueError("Tracer transport needs FP64 layer state and a static halo >=2")
    for value in (temperature, salinity, uhtr, vhtr):
        if value.shape != h.shape or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Tracer transport layer allocations differ")
    area, neglect = grid["areaT"], grid["H_subroundoff"]
    if area.shape[-2:] != h.shape[-2:] or area.dtype != h.dtype or area.device != h.device or \
            torch.broadcast_shapes(area.shape[:-2], h.shape[:-3]) != h.shape[:-3] or \
            neglect.ndim != 0 or neglect.dtype != h.dtype or neglect.device != h.device:
        raise ValueError("Tracer transport area/roundoff allocations differ")
    ny, nx = h.shape[-2:];y0, y1, x0, x1 = halo, ny-halo, halo, nx-halo
    if min(y1-y0, x1-x0) < 1: raise ValueError("Empty tracer domain")
    p = (..., slice(y0, y1), slice(x0, x1))
    zonal = (y0, y1, x0-1, x1);meridional = (y0-1, y1, x0, x1)
    zero = torch.zeros_like(h)
    uhr = _replace(zero, uhtr[..., y0:y1, x0-1:x1], zonal)
    vhr = _replace(zero, vhtr[..., y0-1:y1, x0:x1], meridional)
    end_volume = area[p].unsqueeze(-3)*h[p]
    divergence = (uhr[p]-uhr[..., y0:y1, x0-1:x1-1]) + \
        (vhr[p]-vhr[..., y0-1:y1-1, x0:x1])
    previous = torch.maximum(torch.zeros_like(end_volume), end_volume+divergence)
    previous = previous+torch.maximum(torch.zeros_like(previous), 1e-13*previous-end_volume)
    hprev = _replace(zero, previous, (y0, y1, x0, x1))
    # Only neighboring-cell threshold rectangles are assigned by the source.
    un = neglect*torch.minimum(area[..., :-1], area[..., 1:])
    vn = neglect*torch.minimum(area[..., :-1, :], area[..., 1:, :])
    return {"hprev": hprev, "uhr": uhr, "vhr": vhr, "Temp": temperature, "Salt": salinity,
        "uh_neglect": un, "vh_neglect": vn}


def exchange_tracer_transport(state, *, halo=4):
    """Complete the selected first group pass, including signed transport fold."""
    uhr, vhr = tripolar_vector_halos(state["uhr"], state["vhr"], halo=halo)
    return {**state, "uhr": uhr, "vhr": vhr,
        **{n: tripolar_scalar_halos(state[n], halo=halo) for n in ("hprev", "Temp", "Salt")}}


@primal_region
def _advect_h3(state, grid, bounds, temperature_underflow, salinity_underflow, *,
               row_active=None, layer_active=None, meridional=False):
    """Shared oriented H3 arithmetic; retain original directional write rules."""
    h, u = state["hprev"], state["uhr"]
    y0, y1, x0, x1 = bounds
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in bounds) or \
            not (0 <= y0 < y1 <= h.shape[-2] and 2 <= x0 < x1 <= h.shape[-1]-2):
        raise ValueError("H3 sweep needs two surrounding x cells")
    for name in ("Angstrom_H", "H_subroundoff"):
        value = grid[name]
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("H3 sweep requires matching scalar controls")
    for name in ("areaT", "mask2dCu"):
        value = grid[name]
        if value.shape[-2:] != h.shape[-2:] or value.dtype != h.dtype or value.device != h.device or \
                torch.broadcast_shapes(value.shape[:-2], h.shape[:-3]) != h.shape[:-3]:
            raise ValueError("H3 sweep grid allocations differ")
    for name in ("uhr", "Temp", "Salt"):
        value = state[name]
        if value.shape != h.shape or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("H3 sweep layer allocations differ")
    area = grid["areaT"];mask = grid["mask2dCu"]
    def cell(value, offset=0): return value[..., y0:y1, x0-1+offset:x1+offset]
    faces = cell(u);positive = faces >= 0.
    active = (faces != 0.).any(-1, keepdim=True) if row_active is None else row_active
    if layer_active is not None: active = active & layer_active[..., None, None]
    left, right = cell(h), cell(h, 1)
    available = torch.where(positive, left, right)
    min_h = .1*grid["Angstrom_H"]
    hup = available-torch.where(positive, cell(area).unsqueeze(-3), cell(area, 1).unsqueeze(-3))*min_h
    hlos = torch.where(positive, torch.maximum(torch.zeros_like(faces), -cell(u, -1)),
        torch.maximum(torch.zeros_like(faces), cell(u, 1)))
    blocked = (faces == 0.) | (available <= torch.finfo(h.dtype).tiny)
    limited = active & ~blocked & (((hup-hlos)-faces.abs() < 0.) & (.5*hup-faces.abs() < 0.))
    cap = torch.where(positive,
        torch.maximum(torch.maximum(.5*hup, hup-hlos), torch.zeros_like(faces)),
        torch.minimum(torch.minimum(-.5*hup, -hup+hlos), torch.zeros_like(faces)))
    used = torch.where(blocked, torch.zeros_like(faces), torch.where(limited, cap, faces))
    used = torch.where(active, used, torch.zeros_like(used))
    cfl = torch.where(blocked, torch.zeros_like(faces),
        torch.where(positive, used, -used)/torch.where(blocked, torch.ones_like(available), available))
    residual = faces-used
    threshold = state["uh_neglect"][..., y0:y1, x0-1:x1].unsqueeze(-3)
    residual = torch.where(residual.abs() < threshold, torch.zeros_like(residual), residual)
    residual_active = active
    if meridional:
        residual_active = torch.ones_like(active) if layer_active is None else layer_active[..., None, None]
    residual = torch.where(residual_active, residual, faces)
    out_u = _replace(u, residual, (y0, y1, x0-1, x1))
    delta_volume = used[..., 1:]-used[..., :-1]
    changed = (used[..., 1:] != 0.) | (used[..., :-1] != 0.)
    old_volume = h[..., y0:y1, x0:x1]
    new_volume = old_volume-delta_volume
    if meridional: new_volume = torch.maximum(new_volume, torch.zeros_like(new_volume))
    floor_volume = grid["H_subroundoff"]*area[..., y0:y1, x0:x1].unsqueeze(-3)
    out = {**state, "uhr": out_u,
        "hprev": _replace(h, torch.where(changed, new_volume, old_volume), (y0, y1, x0, x1)),
        "domore_u": limited.any(-2 if meridional else -1)}
    up_positive = used >= 0.
    upwind_mask = torch.where(up_positive, (cell(mask)*cell(mask, -1)).unsqueeze(-3),
        (cell(mask, 1)*cell(mask)).unsqueeze(-3))
    for name, underflow in (("Temp", temperature_underflow), ("Salt", salinity_underflow)):
        q = state[name]
        tm = torch.where(up_positive, cell(q, -1), cell(q))
        tc = torch.where(up_positive, cell(q), cell(q, 1))
        tp = torch.where(up_positive, cell(q, 1), cell(q, 2))
        a_l = (5.*tc+(2.*tm-tp))/6.
        a_l = torch.minimum(torch.maximum(torch.minimum(tc, tm), a_l), torch.maximum(tc, tm))
        a_r = (5.*tc+(2.*tp-tm))/6.
        a_r = torch.minimum(torch.maximum(torch.minimum(tc, tp), a_r), torch.maximum(tc, tp))
        da = a_r-a_l;ma = .5*(a_r+a_l)
        flat = upwind_mask*(tp-tc)*(tc-tm) <= 0.
        test = da*(tc-ma);limit = (da*da)/6.
        left = torch.where(flat, tc, torch.where(test > limit, 3.*tc-2.*a_r, a_l))
        right = torch.where(flat, tc, torch.where((test <= limit) & (test < -limit), 3.*tc-2.*a_l, a_r))
        curvature = 6.*tc-3.*(right+left)
        from_left = right-.5*cfl*((right-left)-curvature*(1.-(2./3.)*cfl))
        from_right = left+.5*cfl*((right-left)+curvature*(1.-(2./3.)*cfl))
        value = apply(_TracerConcentration,q[...,y0:y1,x0:x1],used,
            torch.where(up_positive,from_left,from_right),old_volume,floor_volume,meridional)
        if underflow is not None:
            if underflow.ndim != 0 or underflow.dtype != h.dtype or underflow.device != h.device:
                raise ValueError("Tracer underflow requires a matching scalar")
            under = (underflow > 0.) & (value.abs() < underflow)
            if layer_active is not None: under = under & layer_active[..., None, None]
            value = torch.where(under, torch.zeros_like(value), value)
        out[name] = _replace(q, value, (y0, y1, x0, x1))
    return out


def advect_x_h3(state, grid, bounds, *, temperature_underflow=None, salinity_underflow=None,
                row_active=None, layer_active=None):
    """Original H3 x-sweep on exchanged FP64 (...,layer,y,x) work state.

    bounds=(y0,y1,x0,x1) is a static half-open tracer rectangle. Need two
    surrounding x cells. Grid contains areaT, mask2dCu, Angstrom_H and
    H_subroundoff. Preserve whole exteriors. Optional row_active has shape
    (...,layer,y1-y0,1); layer_active has shape (...,layer). These source
    flags remain live, including limited residuals discarded as negligible.
    Diagnostics, OBC and other schemes are excluded. Classical AD excludes
    sign, clipping, dry volume, strict neglect, underflow and stop transitions.
    """
    return _advect_h3(state, grid, bounds, temperature_underflow, salinity_underflow,
        row_active=row_active, layer_active=layer_active)


def advect_y_h3(state, grid, bounds, *, temperature_underflow=None, salinity_underflow=None,
                row_active=None, layer_active=None):
    """Original y-sweep using the same flux arithmetic with transposed inputs.

    Grid additionally needs mask2dCv. Optional row_active has shape
    (...,layer,y1-y0+1), one flag per bounding y-face. The source clamps
    changed y volumes to zero and discards negligible residuals on every
    written face, including inactive rows. Return domore_v on that face range.
    """
    y0, y1, x0, x1 = bounds
    orient = lambda x: x.transpose(-2, -1)
    work = {**state, **{n: orient(state[n]) for n in ("hprev", "Temp", "Salt")},
        "uhr": orient(state["vhr"]), "uh_neglect": orient(state["vh_neglect"])}
    local = {**grid, "areaT": orient(grid["areaT"]), "mask2dCu": orient(grid["mask2dCv"])}
    active = None if row_active is None else row_active.unsqueeze(-2)
    out = _advect_h3(work, local, (x0, x1, y0, y1), temperature_underflow, salinity_underflow,
        row_active=active, layer_active=layer_active, meridional=True)
    return {**state, **{n: orient(out[n]) for n in ("hprev", "Temp", "Salt")},
        "vhr": orient(out["uhr"]), "domore_v": out["domore_u"]}


def _row_replace(previous, value, lower, upper):
    return torch.cat((previous[..., :lower], value, previous[..., upper:]), dim=-1)


@checkpointed
def advect_tracers_h3(h, temperature, salinity, uhtr, vhtr, grid, *,
                       temperature_underflow=None, salinity_underflow=None, stencil=2):
    """Complete selected x-first H3 advection with halo4 and static stencil 2 or 3.

    stencil=2 is USE_HUYNH_STENCIL_BUG=True: the halo holds two stencils, so the
    exchange, flag refresh and exit test run every other iteration. stencil=3
    (the source default) exchanges, narrows to the physical domain and tests for
    exit every iteration, and refreshes the flags only on the first
    (MOM_tracer_advect.F90:157-169, 227-341).

    Select one tracer interval of whole dynamics steps, no OBC or offline arguments and two
    registered tracers. Execute the original maximum five iterations, with
    per-batch tensor stop masks and per-layer source work flags; stop early
    once no member runs (one host read per call). One batch
    member equals one separate source call; a finished member stays unchanged.
    Halo exchanges still include inactive layers while its member runs. The
    source may reach its ceiling with residual transport; do not force zero
    residual or change that policy. Parent transports/clocks are not reset.
    """
    if stencil not in (2, 3):
        raise ValueError("H3 advection uses a static stencil of 2 or 3")
    state = initialize_tracer_transport(h, temperature, salinity, uhtr, vhtr, grid)
    initialized = state;exchanged = None
    shape = h.shape[:-3];ny, nx = h.shape[-2:]
    u_more = torch.zeros(h.shape[:-1], dtype=torch.bool, device=h.device)
    v_more = torch.zeros_like(u_more)
    k_more = torch.ones(h.shape[:-2], dtype=torch.bool, device=h.device)
    running = torch.ones(shape, dtype=torch.bool, device=h.device)
    count = torch.zeros(shape, dtype=torch.int64, device=h.device)
    final_bounds = torch.zeros((*shape, 4), dtype=torch.int64, device=h.device)
    # Valid bounds (edge+1, ny-edge, edge+1, nx-edge) per edge, made on the device once per call.
    slot = torch.arange(4, dtype=torch.int64, device=h.device)
    edge_bounds = {edge: torch.where(slot % 2 == 0, edge+1, torch.where(slot == 1, ny-edge, nx-edge)) for edge in (2, 4)}
    first_x = None;first_y = None
    options = dict(temperature_underflow=temperature_underflow, salinity_underflow=salinity_underflow)
    for iteration in range(5):
        if stencil == 3 or iteration % 2 == 0:
            passed = exchange_tracer_transport(state)
            mask = running[..., None, None, None]
            state = {**state, **{n: torch.where(mask, passed[n], state[n]) for n in ("hprev", "uhr", "vhr", "Temp", "Salt")}}
            # Valid range after the exchange: isv = is - nsten_halo*stencil (halo 4: 0 or 1).
            low = 4-(4//stencil)*stencil
            if stencil == 2 or iteration == 0:
                enabled = k_more & running[..., None]
                rows = (..., slice(low, ny-low))
                u_test = (state["uhr"][..., low:ny-low, low+stencil-1:nx-low-stencil] != 0.).any(-1)
                v_test = (state["vhr"][..., low+stencil-1:ny-low-stencil, low+stencil:nx-low-stencil] != 0.).any(-1)
                u_candidate = _row_replace(u_more, u_more[rows] | u_test, low, ny-low)
                u_more = torch.where(enabled[..., None], u_candidate, u_more)
                candidate = _row_replace(v_more, v_more[..., low+stencil-1:ny-low-stencil] | v_test,
                    low+stencil-1, ny-low-stencil)
                v_more = torch.where(enabled[..., None], candidate, v_more)
                any_layer = u_more[rows].any(-1) | v_more[..., low+stencil-1:ny-low-stencil].any(-1)
                k_more = torch.where(enabled, any_layer, k_more)
            if iteration == 0:
                exchanged = {**state, "domore_u": u_more, "domore_v": v_more, "domore_k": k_more}
            y0, y1, x0, x1 = low+stencil, ny-low-stencil, low+stencil, nx-low-stencil
        else:
            y0, y1, x0, x1 = 4, ny-4, 4, nx-4
        enabled = k_more & running[..., None]
        ux0, ux1 = y0-stencil, y1+stencil
        state = advect_x_h3(state, grid, (ux0, ux1, x0, x1),
            row_active=u_more[..., ux0:ux1, None], layer_active=enabled, **options)
        u_candidate = _row_replace(u_more, state["domore_u"], ux0, ux1)
        u_more = torch.where(enabled[..., None], u_candidate, u_more)
        if iteration == 0:
            first_x = {**{n: state[n] for n in ("hprev", "uhr", "vhr", "Temp", "Salt")},
                "domore_u": u_more, "domore_v": v_more, "domore_k": k_more}
        state = advect_y_h3(state, grid, (y0, y1, x0, x1),
            row_active=v_more[..., y0-1:y1], layer_active=enabled, **options)
        v_candidate = _row_replace(v_more, state["domore_v"], y0-1, y1)
        v_more = torch.where(enabled[..., None], v_candidate, v_more)
        # Inactive layers retain flags outside the source's current valid range.
        candidate = u_more[..., ux0:ux1].any(-1) | v_more[..., y0-1:y1].any(-1)
        k_more = torch.where(enabled, candidate, k_more)
        if iteration == 0:
            first_y = {**{n: state[n] for n in ("hprev", "uhr", "vhr", "Temp", "Salt")},
                "domore_u": u_more, "domore_v": v_more, "domore_k": k_more}
        count = count+running.to(torch.int64)
        final_bounds = torch.where(running[..., None], edge_bounds[y0], final_bounds)
        if stencil == 3 or iteration % 2 == 1:
            running = running & k_more.any(-1)
            # Empty-set exit (at most one host read per stage call): once no
            # member runs, every later iteration leaves every output unchanged, so stop. Read once, at
            # the first update of running; later iterations stay masked.
            if iteration == (0 if stencil == 3 else 1) and torch.nonzero(running.reshape(-1)).numel() == 0:
                break
    return {**state, "domore_u": u_more, "domore_v": v_more, "domore_k": k_more,
        "iterations": count, "valid_bounds": final_bounds, "first_x": first_x, "first_y": first_y,
        "initialized": initialized, "exchanged": exchanged}


def advance_tracer_advection(previous, grid, *, temperature_underflow=None, salinity_underflow=None,
                             steps=2, dt=None, stencil=2):
    """Advance live dynamics state through advection, before hordiff.

    steps is the static count of dynamics calls in the tracer interval and dt
    the scalar dynamics step; the source advects after steps calls covering
    steps*dt (t_dyn_rel_adv). Without dt the selected 900 s step is assumed.
    Preserve the parent h/u/v, MEKE and original transport/clock owners.
    output Temp/Salt own the advanced tracer concentrations. Earlier stages
    remain historical. Require selected direction/schedule outside numerics;
    reject false schedule_valid at the host boundary. No synchronization reset.
    """
    live = previous["dynamics_completion"]
    if live["clocks"]["first_direction"] != 0:
        raise NotImplementedError("Selected tracer advection requires x-first")
    output = advect_tracers_h3(live["h"], live["Temp"], live["Salt"], live["uhtr"], live["vhtr"], grid,
        temperature_underflow=temperature_underflow, salinity_underflow=salinity_underflow, stencil=stencil)
    if type(steps) is not int or steps < 1:
        raise ValueError("Tracer advection needs a static positive dynamics step count")
    interval = steps*(900. if dt is None else dt)
    valid = live["schedule_valid"] & (live["clocks"]["n_dyn_steps_in_adv"] == steps) & \
        (live["clocks"]["t_dyn_rel_adv"] == interval)
    return {**previous, "tracer_advection": {"parent": live, "output": output, "schedule_valid": valid}}


def first_tracer_x(previous, grid, *, temperature_underflow=None, salinity_underflow=None):
    """Consume the live two-call dynamics state, stopping before the first y-sweep.

    Select halo=4, legacy H3 stencil=2, x-first and two registered tracers.
    Keep the 1800-second clock, step counter and accumulated transports live.
    This is not tracer synchronization: do not reset owners at this boundary.
    """
    live = previous["dynamics_completion"]
    if live["clocks"]["first_direction"] != 0:
        raise NotImplementedError("Selected tracer prefix requires x-first")
    setup = initialize_tracer_transport(live["h"], live["Temp"], live["Salt"], live["uhtr"], live["vhtr"], grid)
    exchanged = exchange_tracer_transport(setup)
    h = live["h"]
    result = advect_x_h3(exchanged, grid, (0, h.shape[-2], 2, h.shape[-1]-2),
        temperature_underflow=temperature_underflow, salinity_underflow=salinity_underflow)
    valid = live["schedule_valid"] & (live["clocks"]["n_dyn_steps_in_adv"] == 2) & \
        (live["clocks"]["t_dyn_rel_adv"] == 1800.)
    return {**previous, "tracer_x": {"parent": live, "initialized": setup,
        "exchanged": exchanged, "output": result, "schedule_valid": valid}}
