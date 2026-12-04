"""Selected first btstep setup before local continuity-curve construction.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_barotropic.F90:804-1201. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .barotropic import initialize_barotropic_static
from .barotropic_reset import first_barotropic_reset
from .regions import primal_region


def _limit_viscous_remnant(rem,inverse):
    numerator=.5*inverse
    candidate=1.-numerator/(rem+1e-30)
    if rem.dtype==torch.float32:
        # Retain the source max and its ties, but do not differentiate its rejected division.
        selected=candidate>=rem
        denominator=torch.where(selected,rem+1e-30,torch.ones_like(rem))
        candidate=torch.where(selected,1.-numerator/denominator,rem)
    return torch.maximum(torch.maximum(rem,candidate),torch.zeros_like(rem))


def barotropic_substep_count(dt, reset_dtbt):
    """MOM_barotropic.F90 nstep = CEILING(dt/dtbt - 0.0001), an integer-valued FP64 tensor."""
    # Typed constants avoid torch 2.8 promoting only a scalar FP32 JVP to FP64; full_like fills on
    # the device instead of copying a host constant every call.
    return torch.ceil(dt/reset_dtbt-torch.full_like(dt, .0001))


@primal_region
def barotropic_layer_setup(grid, pbce, weights, visc_rem_u, visc_rem_v, u_cor, v_cor,
                           eta, eta_pf, dt, reset_dtbt, coriolis_scale, *, halo=4):
    """Normalize viscous weights, copy linear PV and form ordered layer sums.

    Selected Boussinesq, LINEARIZED_BT_CORIOLIS=True, WT_UV_BUG=False,
    no OBC/SAL/extra gravity, no pressure interpolation, four wide halos.
    Require finite positive dt/reset_dtbt at the input boundary. nstep is an
    integer-valued FP64 counter; its branch has zero local count derivative.
    This does not implement the subsequent variable-count stepping loop.
    wt/Iwt outside physical symmetric faces are padding, not source history.
    ubt_Cor/vbt_Cor are defined only on their extended physical rectangles.
    Gravity arrays have source-zeroed complete center storage; PV/depth arrays
    have symmetric storage. U_Cor/V_Cor are registered u2/v2, not up/vp.
    No local continuity curves, transport offsets, forcing or halo exchange
    after the layer sums belongs to this boundary.
    """
    if halo != 4 or pbce.ndim < 3 or pbce.shape[-3] < 1 or pbce.dtype != MODEL_DTYPE:
        raise ValueError("Barotropic setup requires FP64 layers and halo=4")
    ny, nx = pbce.shape[-2]-2*halo, pbce.shape[-1]-2*halo
    if ny <= halo or nx <= 2*halo or nx % 2:
        raise ValueError("Barotropic setup requires a valid global tripolar grid")
    for value in (weights["frhatu"], weights["frhatv"], visc_rem_u, visc_rem_v, u_cor, v_cor):
        if value.shape != pbce.shape or value.dtype != pbce.dtype or value.device != pbce.device:
            raise ValueError("Barotropic setup layer inputs differ")
    surface_shape = pbce.shape[:-3]+pbce.shape[-2:]
    for value in (eta, eta_pf):
        if value.shape != surface_shape or value.dtype != pbce.dtype or value.device != pbce.device:
            raise ValueError("Barotropic setup surface inputs differ")
    for name in ("mask2dCu", "mask2dCv"):
        value = grid[name]
        if value.shape[-2:] != pbce.shape[-2:] or value.dtype != pbce.dtype or value.device != pbce.device \
                or torch.broadcast_shapes(pbce.shape[:-3], value.shape[:-2]) != pbce.shape[:-3]:
            raise ValueError("Barotropic setup masks differ")
    for value in (dt, coriolis_scale):
        if value.ndim != 0 or value.dtype != pbce.dtype or value.device != pbce.device:
            raise ValueError("Barotropic setup controls must be matching scalars")
    if reset_dtbt.shape != pbce.shape[:-3] or reset_dtbt.dtype != pbce.dtype or reset_dtbt.device != pbce.device:
        raise ValueError("Barotropic reset timestep batch differs")

    nstep = barotropic_substep_count(dt, reset_dtbt)
    inverse = torch.ones_like(nstep)/nstep
    result = {"nstep": nstep, "Instep": inverse, "dtbt": dt*inverse,
              "eta": eta.clone(), "eta_PF": eta_pf.clone(), "dgeo_de": torch.ones_like(reset_dtbt)}
    static = initialize_barotropic_static(grid, coriolis_scale, halo=halo)
    for name, source in (("q", "q_D"), ("DCor_u", "D_u_Cor"), ("DCor_v", "D_v_Cor"),
                         ("OBCmask_u", "OBCmask_u"), ("OBCmask_v", "OBCmask_v")):
        value = static[source]
        result[name] = torch.broadcast_to(value, pbce.shape[:-3]+value.shape[-2:]).clone()

    def face(value, zonal, shift=0):
        y = halo if zonal else halo-1+shift
        x = halo-1+shift if zonal else halo
        height, width = (ny, nx+1) if zonal else (ny+1, nx)
        return value[..., y:y+height, x:x+width]

    for zonal, suffix, remnant, velocity, source in ((True, "u", visc_rem_u, u_cor, "frhatu"),
                                                    (False, "v", visc_rem_v, v_cor, "frhatv")):
        rem = torch.minimum(face(remnant, zonal), torch.ones_like(face(remnant, zonal)))
        rem = _limit_viscous_remnant(rem,inverse[..., None, None, None])
        weight = face(weights[source], zonal)*rem
        total = weight[..., 0, :, :]
        for k in range(1, pbce.shape[-3]):
            total = total+weight[..., k, :, :]
        active = total.abs() > 0.
        safe_total = torch.where(active, total, torch.ones_like(total))
        inv_weight = torch.where(active, face(grid["mask2dCu" if zonal else "mask2dCv"], zonal)/safe_total, total)
        weight = weight*inv_weight.unsqueeze(-3)
        padding = (halo-1, halo, halo, halo) if zonal else (halo, halo, halo-1, halo)
        result["wt_"+suffix] = pad(weight, padding)
        result["Iwt_"+suffix+"_tot"] = pad(inv_weight, padding)
        speed = face(velocity, zonal)
        coriolis = torch.zeros_like(speed[..., 0, :, :])
        near_gravity = torch.zeros_like(coriolis)
        far_gravity = torch.zeros_like(coriolis)
        near, far = face(pbce, zonal), face(pbce, zonal, 1)
        for k in range(pbce.shape[-3]):
            coriolis = coriolis+weight[..., k, :, :]*speed[..., k, :, :]
            near_gravity = near_gravity+near[..., k, :, :]*weight[..., k, :, :]
            far_gravity = far_gravity+far[..., k, :, :]*weight[..., k, :, :]
        result["ubt_Cor" if zonal else "vbt_Cor"] = pad(coriolis, padding)
        result["gtot_E" if zonal else "gtot_N"] = pad(near_gravity, padding)
        far_padding = (halo, halo-1, halo, halo) if zonal else (halo, halo, halo, halo-1)
        result["gtot_W" if zonal else "gtot_S"] = pad(far_gravity, far_padding)
    return result


def first_barotropic_setup(*args, bebt, dtbt_fraction, coriolis_scale, fixed_dtbt=None, strong_drag=False, halo=4):
    """Compose raw first continuity/reset through the actual btstep layer setup."""
    result = first_barotropic_reset(*args, bebt=bebt, dtbt_fraction=dtbt_fraction,
        coriolis_scale=coriolis_scale, fixed_dtbt=fixed_dtbt, halo=halo)
    return {**result, "barotropic_setup": barotropic_layer_setup(args[1], result["predictor"]["pbce"],
        result["continuity"]["weights"], result["friction"]["fields"]["visc_rem_u"],
        result["friction"]["fields"]["visc_rem_v"], result["state"]["history"]["u2"],
        result["state"]["history"]["v2"], result["continuity"]["eta"], result["predictor"]["eta"],
        args[9], result["barotropic_reset"]["dtbt"], coriolis_scale, halo=halo)}
