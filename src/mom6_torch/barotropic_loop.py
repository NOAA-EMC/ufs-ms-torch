"""Selected projected, rigid-ice barotropic iteration in PyTorch.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_barotropic.F90:btstep_timeloop and btloop_* (2184-3384).
See SOURCE_NOTICE.md. Source-defined rectangles differ from zero padding.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE, policy_device

from .barotropic import initialize_barotropic_static
from .barotropic_preparation import _symmetric_velocity_halos, barotropic_filter_weights, barotropic_transport, \
    first_barotropic_preparation
from .barotropic_setup import barotropic_substep_count
from .halo import tripolar_scalar_halos
from .kappa_shear import _host_count, _records_derivatives
from .qualify import qualify
from .regions import checkpointed, region


def _rectangle(y0, y1, x0, x1):
    return (..., slice(y0, y1), slice(x0, x1))


def _replace(value, p, update):
    y, x = p[-2:]
    middle = torch.cat((value[..., y, :x.start], update, value[..., y, x.stop:]), dim=-1)
    return torch.cat((value[..., :y.start, :], middle, value[..., y.stop:, :]), dim=-2)


def _flux(prepared, speed, axis, p):
    curves = {n: x[p] for n, x in prepared["BTCL_"+axis].items()}
    return barotropic_transport(speed, curves, axis)+prepared[axis+"hbt0"][p]


_PREPARED = ("eta_src", "dyn_coef_eta", "eta_PF", "gtot_E", "gtot_W", "gtot_N", "gtot_S", "dgeo_de", "f_4_u", "f_4_v",
             "Cor_ref_u", "Cor_ref_v", "bt_rem_u", "bt_rem_v", "BT_force_u", "BT_force_v", "BTCL_u", "BTCL_v",
             "uhbt0", "vhbt0")
_GRID = ("IareaT_OBCmask", "IdxCu", "IdyCv")


@region(primal_only=True)
def _substep(static, v):
    """One source loop iteration. static: ((n-1)%4, whether v updates first, find_etaav)."""
    phase, v_first, find_etaav = static
    before = v["state"]; state = dict(before); prepared = v["prepared"]; grid = v["grid"]; w = v["w"]
    timestep, weight1, weight2, vel_underflow = (v["c"][n] for n in ("timestep", "weight1", "weight2", "vel_underflow"))
    ny, nx = state["eta"].shape[-2]-8, state["eta"].shape[-1]-8
    margin = 3-phase
    if phase == 0:
        state["eta"] = tripolar_scalar_halos(state["eta"], halo=4)
        state["ubt"], state["vbt"] = _symmetric_velocity_halos(state["ubt"], state["vbt"], 4)
    x0, x1, y0, y1 = 4-margin, 4+nx+margin, 4-margin, 4+ny+margin
    previous_u, previous_v = state["ubt"], state["vbt"]
    pu = _rectangle(y0-1, y1+1, x0-1, x1+2)
    pv = _rectangle(y0-1, y1+2, x0-1, x1+1)
    state["uhbt"] = _replace(state["uhbt"], pu, _flux(prepared, state["ubt"][pu], "u", pu))
    state["vhbt"] = _replace(state["vhbt"], pv, _flux(prepared, state["vbt"][pv], "v", pv))
    pc = _rectangle(y0-1, y1+1, x0-1, x1+1)
    west, east = _rectangle(y0-1, y1+1, x0-1, x1+1), _rectangle(y0-1, y1+1, x0, x1+2)
    south, north = _rectangle(y0-1, y1+1, x0-1, x1+1), _rectangle(y0, y1+2, x0-1, x1+1)
    predicted = (state["eta"][pc]+prepared["eta_src"][pc])+(timestep*grid["IareaT_OBCmask"][pc])*\
        ((state["uhbt"][west]-state["uhbt"][east])+(state["vhbt"][south]-state["vhbt"][north]))
    state["eta_pred"] = _replace(state["eta_pred"], pc, predicted)
    dynamic = prepared["dyn_coef_eta"][pc]*(predicted-state["eta"][pc])
    state["p_surf_dyn"] = _replace(state["p_surf_dyn"], pc, dynamic)
    uy0, uy1 = (y0, y1) if v_first else (y0-1, y1+1)
    vx0, vx1 = (x0-1, x1+1) if v_first else (x0, x1)
    pu, pv = _rectangle(uy0, uy1, x0, x1+1), _rectangle(y0, y1+1, vx0, vx1)
    left, right = _rectangle(uy0, uy1, x0-1, x1), _rectangle(uy0, uy1, x0, x1+1)
    bottom, top = _rectangle(y0-1, y1, vx0, vx1), _rectangle(y0, y1+1, vx0, vx1)
    anomaly = state["eta"]-prepared["eta_PF"]
    pressure_u = ((anomaly[left]*prepared["gtot_E"][left])-(anomaly[right]*prepared["gtot_W"][right]))*\
        prepared["dgeo_de"][..., 0, None, None]*grid["IdxCu"][pu]
    pressure_v = ((anomaly[bottom]*prepared["gtot_N"][bottom])-(anomaly[top]*prepared["gtot_S"][top]))*\
        prepared["dgeo_de"][..., 0, None, None]*grid["IdyCv"][pv]
    pressure_u = pressure_u+(state["p_surf_dyn"][left]-state["p_surf_dyn"][right])*grid["IdxCu"][pu]
    pressure_v = pressure_v+(state["p_surf_dyn"][bottom]-state["p_surf_dyn"][top])*grid["IdyCv"][pv]
    state["PFu"], state["PFv"] = _replace(state["PFu"], pu, pressure_u), _replace(state["PFv"], pv, pressure_v)
    wa = w["wt_accel"]

    def update_u():
        f = prepared["f_4_u"][(..., slice(None), slice(uy0, uy1), slice(x0, x1+1))]
        velocity = state["vbt"]
        sw, se = velocity[_rectangle(uy0, uy1, x0-1, x1)], velocity[_rectangle(uy0, uy1, x0, x1+1)]
        nw, ne = velocity[_rectangle(uy0+1, uy1+1, x0-1, x1)], velocity[_rectangle(uy0+1, uy1+1, x0, x1+1)]
        cor = ((f[..., 3, :, :]*ne+f[..., 0, :, :]*sw)+(f[..., 2, :, :]*nw+f[..., 1, :, :]*se))-prepared["Cor_ref_u"][pu]
        updated = prepared["bt_rem_u"][pu]*(state["ubt"][pu]+timestep*((prepared["BT_force_u"][pu]+cor)+pressure_u))
        updated = torch.where(updated.abs() < vel_underflow, torch.zeros_like(updated), updated)
        state["ubt"], state["Cor_u"] = _replace(state["ubt"], pu, updated), _replace(state["Cor_u"], pu, cor)
        state["u_accel_bt"] = _replace(state["u_accel_bt"], pu, state["u_accel_bt"][pu]+wa*(cor+pressure_u))

    def update_v():
        f = prepared["f_4_v"][(..., slice(None), slice(y0, y1+1), slice(vx0, vx1))]
        velocity = state["ubt"]
        sw, se = velocity[_rectangle(y0-1, y1, vx0, vx1)], velocity[_rectangle(y0-1, y1, vx0+1, vx1+1)]
        nw, ne = velocity[_rectangle(y0, y1+1, vx0, vx1)], velocity[_rectangle(y0, y1+1, vx0+1, vx1+1)]
        cor = -1.*((f[..., 0, :, :]*sw+f[..., 3, :, :]*ne)+(f[..., 1, :, :]*se+f[..., 2, :, :]*nw))-prepared["Cor_ref_v"][pv]
        updated = prepared["bt_rem_v"][pv]*(state["vbt"][pv]+timestep*((prepared["BT_force_v"][pv]+cor)+pressure_v))
        updated = torch.where(updated.abs() < vel_underflow, torch.zeros_like(updated), updated)
        state["vbt"], state["Cor_v"] = _replace(state["vbt"], pv, updated), _replace(state["Cor_v"], pv, cor)
        state["v_accel_bt"] = _replace(state["v_accel_bt"], pv, state["v_accel_bt"][pv]+wa*(cor+pressure_v))

    if v_first:
        update_v()
        update_u()
    else:
        update_u()
        update_v()
    pu, pv = _rectangle(y0, y1, x0, x1+1), _rectangle(y0, y1+1, x0, x1)
    trans_u = weight1*state["ubt"][pu]+weight2*previous_u[pu]
    trans_v = weight1*state["vbt"][pv]+weight2*previous_v[pv]
    state["ubt_trans"], state["vbt_trans"] = _replace(state["ubt_trans"], pu, trans_u), _replace(state["vbt_trans"], pv, trans_v)
    state["uhbt"], state["vhbt"] = _replace(state["uhbt"], pu, _flux(prepared, trans_u, "u", pu)), _replace(state["vhbt"], pv, _flux(prepared, trans_v, "v", pv))
    physical = _rectangle(4, 4+ny, 4, 4+nx)
    if find_etaav:
        w2 = w["wt_accel2"]
        contribution = torch.where(w2.abs() > 0., w2*state["eta"][physical], torch.zeros_like(state["eta"][physical]))
        state["eta_sum"] = _replace(state["eta_sum"], physical, state["eta_sum"][physical]+contribution)
    for axis, face in (("u", _rectangle(4, 4+ny, 4, 5+nx)), ("v", _rectangle(4, 5+ny, 4, 4+nx))):
        storage = _rectangle(4, 4+ny, 3, 4+nx) if axis == "u" else _rectangle(3, 4+ny, 4, 4+nx)
        wt, wv = w["wt_trans"], w["wt_vel"]
        for name, value, weight in ((axis+"btav", state[axis+"bt_trans"][face], wt),
            (axis+"hbtav", state[axis+"hbt"][face], wt), (axis+"bt_wtd", state[axis+"bt"][face], wv)):
            state[name] = _replace(state[name], storage, state[name][storage]+weight*value)
    pc = _rectangle(y0, y1, x0, x1)
    west, east = _rectangle(y0, y1, x0, x1), _rectangle(y0, y1, x0+1, x1+1)
    south, north = _rectangle(y0, y1, x0, x1), _rectangle(y0+1, y1+1, x0, x1)
    updated_eta = (state["eta"][pc]+prepared["eta_src"][pc])+(timestep*grid["IareaT_OBCmask"][pc])*\
        ((state["uhbt"][west]-state["uhbt"][east])+(state["vhbt"][south]-state["vhbt"][north]))
    state["eta"] = _replace(state["eta"], pc, updated_eta)
    state["eta_wtd"] = _replace(state["eta_wtd"], pc, state["eta_wtd"][pc]+updated_eta*w["wt_eta"])
    return {name: torch.where(v["active"], value, before[name]) for name, value in state.items()}


# Iterations per region call.
_SUBSTEPS_PER_REGION = 4
# Fewest cells per state plane for which an inference call ends the loop after the live iterations (policy, by device
# type; a device not listed runs every iteration). The source runs nstep+nfilter iterations; the loop runs capacity
# iterations (128 with a dynamic DTBT), and an iteration past nstep+nfilter selects its input state everywhere. One host
# read of the live count (a data-dependent shape, as _host_count) ends the loop at the next whole region call, so the
# outputs keep their bytes. A smaller CUDA grid keeps every iteration without a host read, so first_two_dynamics stays
# capturable as a stage graph (as continuity.COMPACT_FACES); AD and tracing keep every iteration too.
LIVE_ITERATION_CELLS = {"cuda": 2**20}


def fixed_schedule_capacity(dt, fixed_dtbt, dt_bt_filter, *, limit=128):
    """Loop capacity for a fixed DTBT (DTBT_RESET_PERIOD < 0), derived once at setup.

    Every call then has nstep+nfilter source iterations; the capacity rounds that up to whole
    groups of _SUBSTEPS_PER_REGION iterations, so every region call shares one variant. It uses
    the same tensor expressions as the runtime setup and schedule and reads the count once,
    outside any step. Padding iterations only select their input state (bitwise no-ops).
    The runtime schedule still checks nstep+nfilter <= capacity (schedule_valid).
    """
    nstep = barotropic_substep_count(dt, fixed_dtbt)
    dtbt = dt*(torch.ones_like(nstep)/nstep)
    nfilter = barotropic_filter_weights(dt, dtbt, nstep, dt_bt_filter, capacity=1)["nfilter"]
    total = float(nstep+nfilter)
    if not (1. <= total <= limit and total == int(total)):
        raise ValueError("Fixed barotropic schedule exceeds the loop capacity limit")
    return -(-int(total)//_SUBSTEPS_PER_REGION)*_SUBSTEPS_PER_REGION


@region(primal_only=True)
def _substeps(static, v):
    """Consecutive source loop iterations; static holds each one's _substep key."""
    state = v["state"]
    for offset, key in enumerate(static):
        index = v["base"]+offset
        active = v["live"].index_select(-1, index).squeeze(-1)[..., None, None]
        weights = {name: value.index_select(-1, index).squeeze(-1)[..., None, None]
                   for name, value in v["weights"].items()}
        state = _substep.__wrapped__(key, dict(state=state, active=active, w=weights,
                                               prepared=v["prepared"], grid=v["grid"], c=v["c"]))
    return state


@checkpointed
def barotropic_timeloop(prepared, static, startup, dtbt, nstep, bebt, vel_underflow,
                       *, first_direction=0, find_etaav=True, capacity=128):
    """Advance live counts through the selected original four-cycle loop.

    Require non-integral USE_BT_CONT_TYPE, BT_PROJECT_VELOCITY, dynamic
    pressure, no OBC, clipping, evolving face areas, linear drag, old Coriolis
    brackets or pressure interpolation. Acceleration diagnostics are disabled.
    Counts are integer-valued FP64 tensors with independent leading batch axes.
    capacity bounds physical plus filter iterations; schedule_valid is mandatory
    at the model boundary. Invalid schedules return NaN numerical results.
    No derivative is claimed through a count transition. Both AD modes follow
    the same tensor operations, including inactive iteration state selection.
    CS averages retain their supplied ghosts; other average ghosts are padding.
    PF/Cor arrays have only source-written strips; other cells are not source-defined.
    """
    eta = prepared["eta"]
    ny, nx = eta.shape[-2]-8, eta.shape[-1]-8
    if type(capacity) is not int or capacity < 1 or type(first_direction) is not int or type(find_etaav) is not bool:
        raise ValueError("Loop bounds and categorical controls require static metadata")
    if eta.ndim < 2 or eta.dtype != MODEL_DTYPE or ny <= 4 or nx <= 8 or nx % 2:
        raise ValueError("Loop requires the selected four-wide global FP64 grid")
    if nstep.shape != eta.shape[:-2] or dtbt.shape != nstep.shape or \
            any(x.dtype != eta.dtype or x.device != eta.device for x in (nstep, dtbt)):
        raise ValueError("Loop count/timestep batch axes differ from the state")
    if any(x.ndim != 0 or x.dtype != eta.dtype or x.device != eta.device for x in (bebt, vel_underflow)):
        raise ValueError("Loop controls require matching FP64 scalars")
    schedule = prepared["schedule"]
    if schedule["wt_vel"].shape != (*nstep.shape, capacity) or schedule["wt_accel"].shape != (*nstep.shape, capacity+1):
        raise ValueError("Loop and filter capacities differ")
    total = nstep+schedule["nfilter"]
    valid = schedule["schedule_valid"] & (nstep == torch.floor(nstep)) & (dtbt > 0.) & torch.isfinite(dtbt)
    timestep = dtbt[..., None, None]
    weight1, weight2 = 1.+bebt, -bebt
    u, v = prepared["ubt"], prepared["vbt"]
    if u.shape != (*eta.shape[:-2], eta.shape[-2], eta.shape[-1]+1) or \
            v.shape != (*eta.shape[:-2], eta.shape[-2]+1, eta.shape[-1]):
        raise ValueError("Loop requires symmetric C-grid velocities")
    state = {"eta": eta, "ubt": u, "vbt": v,
        **{n: torch.zeros_like(eta) for n in ("eta_pred", "eta_wtd", "eta_sum", "p_surf_dyn")},
        **{n: torch.zeros_like(u) for n in ("u_accel_bt", "PFu", "Cor_u", "uhbt", "ubt_trans")},
        **{n: torch.zeros_like(v) for n in ("v_accel_bt", "PFv", "Cor_v", "vhbt", "vbt_trans")}}
    for axis in ("u", "v"):
        p = (..., slice(4, 4+ny), slice(3, 4+nx)) if axis == "u" else \
            (..., slice(3, 4+ny), slice(4, 4+nx))
        name = axis+"btav"
        state[name] = startup[name].clone()
        state[name][p].zero_()
        for name in (axis+"hbtav", axis+"bt_wtd", "PF"+axis+"_avg", "Cor"+axis+"_avg", "LD"+axis+"_avg"):
            state[name] = torch.zeros_like(eta)

    prepared_values = {n: prepared[n] for n in _PREPARED}
    # A singleton boundary avoids Dynamo's CPU scalar-value guards.
    prepared_values["dgeo_de"] = prepared["dgeo_de"][..., None]
    grid = {n: static[n] for n in _GRID}
    controls = dict(timestep=timestep, weight1=weight1.reshape(1), weight2=weight2.reshape(1),
                    vel_underflow=vel_underflow.reshape(1))
    weights = ("wt_accel", "wt_trans", "wt_vel", "wt_eta")+(("wt_accel2",) if find_etaav else ())
    live = valid[..., None] & (torch.arange(1, capacity+1, dtype=total.dtype, device=total.device) <= total[..., None])
    weights = {name: schedule[name] for name in weights}
    indices = torch.arange(capacity, device=total.device).split(1)
    end = capacity
    cells = LIVE_ITERATION_CELLS.get(policy_device(eta))
    if cells is not None and eta.shape[-2]*eta.shape[-1] >= cells and not torch.compiler.is_compiling() and \
            not _records_derivatives(torch.utils._pytree.tree_leaves((prepared, startup, dtbt, nstep, bebt))):
        # live is a prefix of the capacity in each batch member: count the iterations live in any member.
        count, _ = _host_count(live.reshape(-1, capacity).any(0))
        end = min(capacity, -(-count//_SUBSTEPS_PER_REGION)*_SUBSTEPS_PER_REGION)
    n = 1
    while n <= end:
        # _SUBSTEPS_PER_REGION consecutive iterations share one region call when they fit (same
        # bodies in the same order); the remaining iterations run one per call.
        group = _SUBSTEPS_PER_REGION if n+_SUBSTEPS_PER_REGION-1 <= capacity else 1
        key = tuple(((m-1) % 4, (m+first_direction) % 2 == 1, find_etaav) for m in range(n, n+group))
        # Own the index so storage offsets do not compile one variant per padded slot.
        state = _substeps(key, dict(state=state, live=live, weights=weights, base=indices[n-1].clone(),
                                   prepared=prepared_values, grid=grid, c=controls))
        n += group
    return {**qualify(valid, state), "schedule_valid": valid}


def first_barotropic_timeloop(*args, startup, controls, capacity=128, find_etaav=False, **reset_controls):
    """Compose the raw prefix through selected iteration, not layer projection."""
    prefix = first_barotropic_preparation(*args, startup=startup, controls=controls, capacity=capacity, **reset_controls)
    setup = prefix["barotropic_setup"]
    prepared = {**prefix["barotropic_preparation"], "dgeo_de": setup["dgeo_de"]}
    static = initialize_barotropic_static(args[1], reset_controls["coriolis_scale"])
    result = barotropic_timeloop(prepared, static, startup, setup["dtbt"], setup["nstep"], reset_controls["bebt"], controls["vel_underflow"],
        first_direction=prefix["continuity"]["first_direction"], find_etaav=find_etaav, capacity=capacity)
    return {**prefix, "barotropic_loop": result}
