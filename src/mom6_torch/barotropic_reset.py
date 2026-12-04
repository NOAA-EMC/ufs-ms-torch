"""Selected runtime set_dtbt, distinct from the startup wave-speed estimate.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_barotropic.F90:3685-3819 and 5146-5237. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .first_continuity import first_continuity
from .regions import primal_region


@primal_region
def reset_barotropic_timestep(grid, pbce, weights, bebt, dtbt_fraction, coriolis_scale, *, halo=4):
    """Boussinesq runtime reset with pbce, no BT_cont face-area override or SAL.

    NONLINEAR_BT_CONTINUITY and SET_DTBT_USE_BT_CONT are false. The supplied
    pressure field has current width-one halos. frhatu/frhatv come from the
    actual preceding FROM_BT_CONT calculation. Length/time units are identity.
    Return only source-defined physical rectangles and scalar timesteps.
    This reset overwrites DTBT even when its warm restart value is positive.
    set_dtbt forwards add_max=0 even when SSH_add is absent; find_face_areas
    therefore selects maximum depths, not its absent-add_max harmonic branch.
    Stability extrema and discrete subsequent substep counts need separate AD
    interpretation; this function does not implement the barotropic solve.
    """
    if halo != 4 or pbce.ndim < 3 or pbce.shape[-3] < 1 or pbce.dtype != MODEL_DTYPE:
        raise ValueError("Barotropic reset requires padded FP64 layers and halo=4")
    ny, nx = pbce.shape[-2]-2*halo, pbce.shape[-1]-2*halo
    if ny < 1 or nx < 1:
        raise ValueError("Barotropic reset requires a physical grid")
    for name in ("frhatu", "frhatv"):
        value = weights[name]
        if value.shape != pbce.shape or value.dtype != pbce.dtype or value.device != pbce.device:
            raise ValueError("Barotropic reset layer weights differ from pressure")
    for name in ("bathyT", "dy_Cu", "dx_Cv", "IareaT", "IdxCu", "IdyCv", "Coriolis2Bu"):
        value = grid[name]
        if value.shape[-2:] != pbce.shape[-2:] or value.dtype != pbce.dtype or value.device != pbce.device \
                or torch.broadcast_shapes(pbce.shape[:-3], value.shape[:-2]) != pbce.shape[:-3]:
            raise ValueError("Barotropic reset metric differs from pressure")
    for value in (grid["Z_ref"], grid["Z_to_H"], bebt, dtbt_fraction, coriolis_scale):
        if value.ndim != 0 or value.dtype != pbce.dtype or value.device != pbce.device:
            raise ValueError("Barotropic reset requires matching scalar controls")

    def center(value, dy=0, dx=0):
        return value[..., halo+dy:halo+ny+dy, halo+dx:halo+nx+dx]

    def face(value, zonal, shift=0):
        ys = halo if zonal else halo-1+shift
        xs = halo-1+shift if zonal else halo
        height, width = (ny, nx+1) if zonal else (ny+1, nx)
        return value[..., ys:ys+height, xs:xs+width]

    areas = {}
    for zonal, name, spacing in ((True, "Datu", "dy_Cu"), (False, "Datv", "dx_Cv")):
        depth = torch.clamp_min(torch.maximum(face(grid["bathyT"], zonal, 1),
            face(grid["bathyT"], zonal))+(grid["Z_ref"]+torch.zeros_like(grid["Z_ref"])), 0.)
        area = (face(grid[spacing], zonal)*grid["Z_to_H"])*depth
        areas[name] = torch.broadcast_to(area, pbce.shape[:-3]+area.shape[-2:])
    pressure = center(pbce)
    gravities = {}
    for name, weight in (("gtot_E", center(weights["frhatu"])),
                         ("gtot_W", center(weights["frhatu"], dx=-1)),
                         ("gtot_N", center(weights["frhatv"])),
                         ("gtot_S", center(weights["frhatv"], dy=-1))):
        total = torch.zeros_like(pressure[..., 0, :, :])
        for k in range(pbce.shape[-3]):
            total = total+pressure[..., k, :, :]*weight[..., k, :, :]
        gravities[name] = total
    du, dv = areas["Datu"], areas["Datv"]
    wave = ((gravities["gtot_E"]*du[..., 1:]*center(grid["IdxCu"]) +
             gravities["gtot_W"]*du[..., :-1]*center(grid["IdxCu"], dx=-1)) +
            (gravities["gtot_N"]*dv[..., 1:, :]*center(grid["IdyCv"]) +
             gravities["gtot_S"]*dv[..., :-1, :]*center(grid["IdyCv"], dy=-1)))
    rotation = ((center(grid["Coriolis2Bu"])+center(grid["Coriolis2Bu"], -1, -1)) +
                (center(grid["Coriolis2Bu"], dx=-1)+center(grid["Coriolis2Bu"], dy=-1)))
    inverse_dt2 = .5*(1.+2.*bebt)*(center(grid["IareaT"])*wave+rotation*coriolis_scale**2)
    huge = torch.full_like(inverse_dt2, 1e38)
    positive = inverse_dt2 > 0.
    safe_rate = torch.where(positive, inverse_dt2, torch.ones_like(inverse_dt2))
    local_dt2 = torch.where(positive, 1./safe_rate, huge)
    dtbt_max = torch.sqrt(torch.minimum(local_dt2, huge).amin(dim=(-2, -1)))
    return {**areas, **gravities, "dtbt_max": dtbt_max, "dtbt": dtbt_fraction*dtbt_max}


def runtime_timestep(grid, pbce, weights, bebt, dtbt_fraction, coriolis_scale, fixed_dtbt=None, *, halo=4):
    """The DTBT of one dynamics call: the runtime reset, or a fixed value.

    fixed_dtbt is None when DTBT_RESET_PERIOD equals the thermodynamic step and this call resets; a call
    between resets passes the DTBT in effect (first_two_dynamics). With DTBT_RESET_PERIOD < 0 (MOM.F90:1318-1324) set_dtbt never
    runs after initialization and DTBT keeps the value barotropic_init chose (MOM_barotropic.F90:
    5961-5968): the caller supplies it as fixed_dtbt, a scalar tensor.
    """
    if fixed_dtbt is None:
        return reset_barotropic_timestep(grid, pbce, weights, bebt, dtbt_fraction, coriolis_scale, halo=halo)
    if fixed_dtbt.ndim != 0 or fixed_dtbt.dtype != pbce.dtype or fixed_dtbt.device != pbce.device:
        raise ValueError("A fixed DTBT is a matching scalar tensor")
    return {"dtbt": fixed_dtbt.expand(pbce.shape[:-3])}


def first_barotropic_reset(*args, bebt, dtbt_fraction, coriolis_scale, fixed_dtbt=None, halo=4):
    """Compose the raw first-continuity prefix through its selected DTBT reset."""
    result = first_continuity(*args, halo=halo)
    return {**result, "barotropic_reset": runtime_timestep(args[1], result["predictor"]["pbce"],
        result["continuity"]["weights"], bebt, dtbt_fraction, coriolis_scale, fixed_dtbt, halo=halo)}
