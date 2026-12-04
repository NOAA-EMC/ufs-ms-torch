"""Selected second dynamics call from the completed first tensor state.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM.F90:933-1062 and step_MOM_dynamics; split RK2. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .barotropic import initialize_barotropic_static
from .barotropic_reset import runtime_timestep
from .barotropic_setup import barotropic_layer_setup
from .barotropic_preparation import barotropic_preparation
from .barotropic_loop import barotropic_timeloop
from .barotropic_projection import barotropic_projection
from .constrained_continuity import _replace, advance_constrained_continuity
from .correction_preparation import advance_correction_preparation
from .corrector_acceleration import advance_corrector_acceleration
from .corrector_barotropic import advance_corrector_barotropic
from .corrector_velocity import advance_corrector_velocity
from .dynamics_completion import first_dynamics_completion, advance_dynamics_completion
from .final_continuity import advance_final_continuity
from .first_continuity import advance_first_continuity
from .first_prediction import provisional_velocity
from .horizontal_viscosity import initialize_horizontal_viscosity
from .implicit_velocity import predictor_implicit_velocity
from .mixed_layer_restratification import inactive_restratification, mixed_layer_restratification
from .halo import tripolar_scalar_halos
from .vertical_friction import vertical_friction


HISTORY = {"CAu": "CAu", "CAv": "CAv", "u2": "u_av", "v2": "v_av",
           "h2": "h_av", "uh": "uh", "vh": "vh"}


def initialize_dynamics_cycle(h):
    """Selected cycle-start time and full source-zeroed SSH allocation."""
    if h.ndim < 3 or h.dtype != MODEL_DTYPE:
        raise ValueError("Dynamics cycle requires FP64 layer state")
    return {"time_in_cycle": torch.zeros(h.shape[:-3], dtype=h.dtype, device=h.device),
        "ssh_rint": torch.zeros_like(h[..., 0, :, :])}


def accumulate_dynamics_surface(prefix, grid, dt, cycle):
    """Accumulate source Boussinesq SSH from eta_av_bc, not summed thickness.

    Call after the intervening tracer/thermo decisions. For the selected first
    900-second call neither process runs. Preserve unwritten surface ghosts.
    This is not the end-of-cycle surface normalization or a general scheduler.
    """
    eta = prefix["corrector_barotropic"]["etaav"]
    time, integral = cycle["time_in_cycle"], cycle["ssh_rint"]
    if eta.dtype != MODEL_DTYPE or integral.shape != eta.shape or integral.dtype != eta.dtype or \
            integral.device != eta.device or time.shape != eta.shape[:-2] or time.dtype != eta.dtype or \
            time.device != eta.device or dt.ndim != 0 or dt.dtype != eta.dtype or dt.device != eta.device:
        raise ValueError("Dynamics surface/time allocations differ")
    p = (..., slice(4, -4), slice(4, -4))
    ssh = grid["H_to_Z"]*eta[p]-grid["Z_ref"]
    bounds = (4, eta.shape[-2]-4, 4, eta.shape[-1]-4)
    return {"time_in_cycle": time+dt,
        "ssh_rint": _replace(integral, integral[p]+dt*ssh, bounds)}


def continuation_inputs(previous):
    """Bind every selected persistent owner without restoring or zeroing it.

    Earlier dictionaries are historical. Predictor CA differs from corrector
    CA; pressure eta differs from the barotropic eta. Bottom/VarMix
    producers do not run at the selected second-call entry. Return a fresh
    prefix containing live tensor references, not native intermediate buffers.
    """
    live = previous["dynamics_completion"]
    final = previous["final_continuity"]
    barotropic = previous["corrector_barotropic"]
    if final["CAu_pred_stored"] is not True or \
            previous["continuity"]["first_direction"] != live["clocks"]["first_direction"]:
        raise NotImplementedError("Continuation needs stored predictor CA and unchanged direction")
    physical = {n: live[n] for n in ("h", "u", "v", "Temp", "Salt")}
    mixing = {**previous["prefix"]["mixing"], "meke": live["meke"]}
    state = {**previous["state"], "history": {n: final[source] for n, source in HISTORY.items()},
        "diffusion": {n: previous["corrector_acceleration"][n] for n in ("diffu", "diffv")}}
    friction = {**previous["friction"], "fields": {**previous["friction"]["fields"],
        **previous["corrector_velocity"]["coefficients"]}}
    continuity = {**previous["continuity"], "BT_cont": final["BT_cont"],
        "eta": barotropic["eta"], "eta_cor": barotropic["eta_cor"],
        "weights": {n: previous["correction_preparation"][n] for n in ("frhatu", "frhatv")}}
    startup = {**previous["barotropic_startup"],
        **{n: barotropic[n] for n in ("ubtav", "vbtav")}}
    return {"prefix": {"physical": physical, "mixing": mixing,
        "bottom": previous["prefix"]["bottom"], **{n: live[n] for n in ("uhtr", "vhtr")}},
        "state": state, "friction": friction, "continuity": continuity,
        "barotropic_startup": startup, "mechanical": previous["mechanical"],
        "surface_pressure": previous["surface_pressure"],
        "restratification_history": previous["restratification"]["state"],
        "clocks": live["clocks"], "incoming_schedule_valid": live["schedule_valid"]}


def advance_second_dynamics(previous, grid, dt, *, controls, be, implicit_controls,
                            viscosity_controls, bebt, dtbt_fraction, coriolis_scale, fixed_dtbt=None,
                            strong_drag=False, capacity=128):
    """Advance the selected second call through MEKE and parent clocks.

    Select DT=900, DT_THERM=DT_TRACER_ADVECT=1800, nonalternating direction,
    no tracer/thermo between calls and the actual second-call DTBT reset.
    Caller must verify those source selections outside numerics. This is not
    a general event scheduler. No first-only diffusion or BBL producer runs.
    The original tensor kernels serve both calls; integer ntrunc is carried.
    End before tracer advection, diabatic/ALE and second-step SSH accumulation.
    """
    return _advance_second_from_seed(continuation_inputs(previous), previous["corrector_velocity"]["ntrunc"],
        grid, dt, controls=controls, be=be, implicit_controls=implicit_controls,
        viscosity_controls=viscosity_controls, bebt=bebt, dtbt_fraction=dtbt_fraction,
        coriolis_scale=coriolis_scale, fixed_dtbt=fixed_dtbt, strong_drag=strong_drag, capacity=capacity)


# Stage owners whose last second-call reader has run. The composed interval
# releases them; the public second-call API keeps every history for its checks.
_RELEASE_AFTER = {
    "barotropic_projection": ("fluxes", "barotropic_setup", "barotropic_loop", "continuation_input"),
    "correction_preparation": ("barotropic_preparation",),
    "corrector_barotropic": ("barotropic_projection", "predictor", "correction_preparation", "barotropic_startup",
                             "corrector_barotropic_setup", "corrector_barotropic_preparation", "corrector_barotropic_loop"),
    "corrector_velocity": ("implicit_velocity", "friction"),
    "final_continuity": ("constrained_continuity", "state"),
}
# The released owners that continuation_inputs reads; keep_continuation keeps them.
_CONTINUATION_READS = ("correction_preparation", "barotropic_startup", "friction", "state")


def _advance_second_from_seed(seed, ntrunc, grid, dt, *, controls, be, implicit_controls,
                              viscosity_controls, bebt, dtbt_fraction, coriolis_scale, capacity, release=False,
                              fixed_dtbt=None, strong_drag=False, keep=(), cycle_steps=0, copied_ustar=None):
    # A one-element holder lets this call release the caller's seed. cycle_steps counts the dynamics steps of
    # earlier intervals in a spanning thermodynamic cycle; copied_ustar is that cycle's copied-back forces%ustar.
    seed = seed.pop() if isinstance(seed, list) else seed
    def released(prefix, stage):
        if release:
            for name in _RELEASE_AFTER[stage]:
                if name not in keep:del prefix[name]
        return prefix
    prefix = {**seed, "continuation_input": seed}
    physical = seed["prefix"]["physical"]
    predicted = provisional_velocity(physical, grid, seed["state"], seed["surface_pressure"], dt)
    friction = seed["friction"]
    viscosity = {**seed["prefix"]["bottom"]["fields"], "Kv_shear": friction["shear"]}
    fields = vertical_friction(physical["h"], predicted["up"], predicted["vp"], grid,
        viscosity, friction["controls"], dt, friction["fields"])
    friction = {**friction, "fields": {**friction["fields"], **fields}}
    advanced = advance_first_continuity(physical, grid, predicted, friction, seed["continuity"], dt)
    prefix.update(predictor=advanced["prediction"],
        **{n: advanced[n] for n in ("friction", "continuity", "fluxes")})
    reset = runtime_timestep(grid, predicted["pbce"], advanced["continuity"]["weights"],
        bebt, dtbt_fraction, coriolis_scale, fixed_dtbt)
    weights = advanced["continuity"]["weights"]
    setup = barotropic_layer_setup(grid, predicted["pbce"], weights,
        advanced["friction"]["fields"]["visc_rem_u"], advanced["friction"]["fields"]["visc_rem_v"],
        seed["state"]["history"]["u2"], seed["state"]["history"]["v2"],
        advanced["continuity"]["eta"], predicted["eta"], dt, reset["dtbt"], coriolis_scale)
    setup = {**setup, "coriolis_scale": coriolis_scale, "strong_drag": strong_drag}
    prepared = barotropic_preparation(grid, setup, advanced["continuity"], physical,
        advanced["fluxes"], advanced["prediction"], advanced["friction"], seed["mechanical"]["fields"],
        seed["barotropic_startup"], dt, bebt, controls, capacity=capacity)
    static = initialize_barotropic_static(grid, coriolis_scale)
    loop = barotropic_timeloop({**prepared, "dgeo_de": setup["dgeo_de"]}, static,
        seed["barotropic_startup"], setup["dtbt"], setup["nstep"], bebt, controls["vel_underflow"],
        first_direction=seed["continuity"]["first_direction"], capacity=capacity)
    valid = loop["schedule_valid"] & seed["incoming_schedule_valid"]
    valid = valid & (seed["clocks"]["n_dyn_steps_in_adv"] == cycle_steps+1)
    elapsed = dt if cycle_steps == 0 else dt*(cycle_steps+1)
    for n in ("t_dyn_rel_adv", "t_dyn_rel_thermo", "t_dyn_rel_diag"):
        valid = valid & (seed["clocks"][n] == elapsed)
    loop = {**loop, "schedule_valid": valid}
    projection = barotropic_projection(loop, prepared, predicted["pbce"], static, setup["eta"],
        setup["dgeo_de"], dt, controls["vel_underflow"])
    prefix.update(barotropic_reset=reset, barotropic_setup=setup,
        barotropic_preparation=prepared, barotropic_loop=loop, barotropic_projection=projection)
    mechanical, clocks = seed["mechanical"]["fields"], seed["clocks"]
    rd_dx_h = seed["prefix"]["mixing"]["varmix"]["fields"]["Rd_dx_h"]
    restratification_history = seed["restratification_history"]
    if release:
        seed = predicted = friction = fields = viscosity = advanced = setup = prepared = loop = projection = static = None
    prefix = released(prefix, "barotropic_projection")
    prefix["implicit_velocity"] = predictor_implicit_velocity(prefix, grid, mechanical, dt, be,
        implicit_controls, ntrunc)
    prefix = advance_constrained_continuity(prefix, grid, dt)
    prefix = released(advance_correction_preparation(prefix, grid), "correction_preparation")
    hv = {"controls": viscosity_controls, "static": initialize_horizontal_viscosity(grid, viscosity_controls)}
    prefix = advance_corrector_acceleration(prefix, grid, hv)
    prefix = released(advance_corrector_barotropic(prefix, grid, dt, controls,
        bebt=bebt, coriolis_scale=coriolis_scale, strong_drag=strong_drag, capacity=capacity), "corrector_barotropic")
    prefix = released(advance_corrector_velocity(prefix, grid, mechanical, dt, implicit_controls), "corrector_velocity")
    prefix = released(advance_final_continuity(prefix, grid, dt), "final_continuity")
    final = prefix["final_continuity"]
    wind = tripolar_scalar_halos(mechanical["ustar"] if copied_ustar is None else copied_ustar)
    restrat = inactive_restratification(final, restratification_history) if not restratification_history["active"] else \
        mixed_layer_restratification(final["h"], physical["Temp"], physical["Salt"],
        final["uhtr"], final["vhtr"], wind, rd_dx_h, grid, restratification_history, dt)
    valid = final["schedule_valid"]
    def qualify(x):
        return torch.where(valid[(...,)+(None,)*(x.ndim-valid.ndim)], x,
            x.new_full((), float("nan")))
    prefix["restratification"] = {**{n: qualify(restrat[n]) for n in ("h", "uhtr", "vhtr")},
        "state": {**restrat["state"], **{n: qualify(restrat["state"][n]) for n in ("MLD_filtered", "h_ML")}},
        "diagnostics": {n: qualify(x) for n, x in restrat["diagnostics"].items()}, "schedule_valid": valid}
    return advance_dynamics_completion(prefix, grid, dt, clocks)


def first_two_dynamics(*args, cycle, viscosity_controls, controls, be, implicit_controls,
                       release_history=False, keep_continuation=False, steps=2, cycle_steps=0,
                       copied_ustar=None, held_dtbt=None, cycle_end=True, held_capacity=None, **kwargs):
    """Compose frozen raw inputs through the dynamics calls of one coupling interval.

    steps is the static source n_max (MOM.F90 step_MOM): 2 for DT=900 in an
    1800-second interval, 1 when DT equals the interval (DT=DT_THERM=3600 on mx900).
    One call ends with the first completion; the interval closes its only SSH
    accumulation in finish_ocean_interval. The second call needs DT_THERM=2*DT.
    release_history=True drops first- and second-call stage owners after their
    last reader; the composed interval uses it. The default keeps every history.
    keep_continuation=True releases the same owners except those continuation_inputs reads, so a retained
    continuation does not hold the whole history.
    The first call always releases then: its seed comes from continuation_inputs right after it.
    In a thermodynamic cycle that spans coupling intervals, cycle_steps (static) counts the dynamics steps of
    the cycle's earlier intervals and copied_ustar is the averaged forces%ustar that copy_back_forcing_fields
    returns there (mom_ocean_model_nuopc.F90:627); MLE is its only dynamics reader.
    With a positive DTBT_RESET_PERIOD (= DT_THERM) set_dtbt runs when a step's end time reaches the reset time
    (MOM.F90:1320-1324, aligned at the run start, MOM.F90:3660-3673): at the run's first step and at the last step
    of each thermodynamic cycle. held_dtbt is the DTBT in effect when a continued interval starts, or at a run
    start the restart DTBT when MOM6 defers the first reset (DTBT_RESTART_BUG false; reset_controls); None
    otherwise. cycle_end says whether this interval ends the cycle. Other calls keep the DTBT in effect.
    held_capacity (static) is the loop capacity of the calls that hold held_dtbt; None keeps capacity.
    """
    release = release_history or keep_continuation
    if type(steps) is not int or steps not in (1, 2):
        raise NotImplementedError("Selected intervals take one or two dynamics calls")
    hold = "fixed_dtbt" not in kwargs
    first_holds = hold and held_dtbt is not None and not (steps == 1 and cycle_end)
    held_loop = {"capacity": held_capacity} if held_capacity is not None else {}
    first = first_dynamics_completion(*args, viscosity_controls=viscosity_controls,
        controls=controls, be=be, implicit_controls=implicit_controls, release=release,
        **({} if copied_ustar is None else {"copied_ustar": copied_ustar}),
        **({"fixed_dtbt": held_dtbt} if first_holds else {}),
        **{**kwargs, **(held_loop if first_holds else {})})
    if steps == 1:
        return {**first, "cycle": cycle}
    cycle = accumulate_dynamics_surface(first, args[1], args[9], cycle)
    # Release the first-call history before the second call allocates its own.
    seed, ntrunc = continuation_inputs(first), first["corrector_velocity"]["ntrunc"]
    second_dtbt = {"fixed_dtbt": first["barotropic_reset"]["dtbt"]} if hold and not cycle_end else {}
    first = None
    holder = [seed]; seed = None
    second = _advance_second_from_seed(holder, ntrunc, args[1], args[9], controls=controls, be=be,
        implicit_controls=implicit_controls, viscosity_controls=viscosity_controls,
        **{n: kwargs[n] for n in ("bebt", "dtbt_fraction", "coriolis_scale")},
        **{n: kwargs[n] for n in ("fixed_dtbt", "strong_drag") if n in kwargs}, **second_dtbt,
        capacity=held_loop.get("capacity", kwargs.get("capacity", 128)) if second_dtbt else kwargs.get("capacity", 128),
        release=release,
        keep=_CONTINUATION_READS if keep_continuation and not release_history else (),
        cycle_steps=cycle_steps, copied_ustar=copied_ustar)
    return {**second, "cycle": cycle}
