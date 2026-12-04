"""Selected split-RK2 second barotropic solve, including the mean surface.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:942-953 and MOM_barotropic.F90:btstep.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .barotropic import initialize_barotropic_static
from .barotropic_setup import barotropic_layer_setup
from .barotropic_preparation import barotropic_preparation
from .barotropic_loop import barotropic_timeloop
from .barotropic_projection import barotropic_projection
from .constrained_continuity import _replace
from .corrector_acceleration import first_corrector_acceleration


def advance_corrector_barotropic(prefix, grid, dt, controls, *, bebt, coriolis_scale, strong_drag=False, capacity=128):
    """Advance the second btstep from live corrected state and first-loop history.

    Select the existing Boussinesq/no-OBC/SAL/pressure-interpolation paths,
    BEGW=0 and linear surface stress. Original instantaneous velocities and
    incoming eta remain unchanged until this solve. Corrected means supply
    both Coriolis and transport-reference velocity; corrected fluxes and
    refreshed weights supply continuity. Full-dt remnants come from the first
    implicit predictor. Its regenerated coefficients are not the earlier ones.
    The first solve's exchanged mean velocities are live startup history.
    IDatu/v remain unchanged for the selected BT_NONLIN_STRESS=False branch.
    Mandatory etaav uses the same timeloop and source mean normalization.
    Preserve unwritten parent eta history; automatic output exteriors are padding.
    End after physical eta update, before momentum correction. Earlier stage
    dictionaries stay historical; new state belongs to corrector_barotropic.
    """
    corrected, refreshed = prefix["constrained_continuity"], prefix["correction_preparation"]
    physical, predictor = prefix["prefix"]["physical"], prefix["predictor"]
    incoming_eta = prefix["continuity"]["eta"]
    friction = {**prefix["friction"], "fields":prefix["implicit_velocity"]["coefficients"]}
    weights = {n:refreshed[n] for n in ("frhatu", "frhatv")}
    setup = barotropic_layer_setup(grid, predictor["pbce"], weights,
        friction["fields"]["visc_rem_u"], friction["fields"]["visc_rem_v"],
        corrected["u_av"], corrected["v_av"], incoming_eta, predictor["eta"],
        dt, prefix["barotropic_reset"]["dtbt"], coriolis_scale)
    setup = {**setup, "coriolis_scale":coriolis_scale, "strong_drag":strong_drag}
    continuity = {**prefix["continuity"], "BT_cont":corrected["BT_cont"],
        "weights":weights, "eta_cor":refreshed["eta_cor"]}
    startup = {**prefix["barotropic_startup"],
        **{n:prefix["barotropic_projection"][n] for n in ("ubtav", "vbtav")}}
    prepared = barotropic_preparation(grid, setup, continuity, physical,
        {n:corrected[n] for n in ("uh", "vh")}, prefix["corrector_acceleration"], friction,
        prefix["mechanical"]["fields"], startup, dt, bebt, controls, capacity=capacity,
        transport_velocity={"u":corrected["u_av"], "v":corrected["v_av"]})
    prepared = {**prepared, "dgeo_de":setup["dgeo_de"]}
    static = initialize_barotropic_static(grid, coriolis_scale)
    loop = barotropic_timeloop(prepared, static, startup, setup["dtbt"], setup["nstep"],
        bebt, controls["vel_underflow"], first_direction=prefix["continuity"]["first_direction"],
        find_etaav=True, capacity=capacity)
    valid = loop["schedule_valid"] & prefix["corrector_acceleration"]["schedule_valid"]
    loop = {**loop, "schedule_valid":valid}
    output = barotropic_projection(loop, prepared, predictor["pbce"], static, setup["eta"],
        setup["dgeo_de"], dt, controls["vel_underflow"], find_etaav=True)
    ny, nx = incoming_eta.shape[-2:]
    eta = _replace(incoming_eta, output["eta_out"][...,4:-4,4:-4], (4,ny-4,4,nx-4))
    output["eta"] = torch.where(valid[...,None,None], eta, eta.new_full((), float("nan")))
    output["eta_cor"] = torch.where(valid[...,None,None], prepared["eta_cor"], eta.new_full((), float("nan")))
    return {**prefix, "corrector_barotropic_setup":setup, "corrector_barotropic_preparation":prepared,
        "corrector_barotropic_loop":loop, "corrector_barotropic":output}


def first_corrector_barotropic(*args, startup, controls, be, implicit_controls, ntrunc,
                              viscosity_controls, capacity=128, begw=0., release=False, **reset_controls):
    """Compose frozen raw inputs through the second barotropic solve."""
    prefix = first_corrector_acceleration(*args, startup=startup, controls=controls, be=be,
        implicit_controls=implicit_controls, ntrunc=ntrunc, viscosity_controls=viscosity_controls,
        capacity=capacity, begw=begw, release=release, **reset_controls)
    return advance_corrector_barotropic(prefix, args[1], args[9], controls,
        bebt=reset_controls["bebt"], coriolis_scale=reset_controls["coriolis_scale"],
        strong_drag=reset_controls.get("strong_drag", False), capacity=capacity)
