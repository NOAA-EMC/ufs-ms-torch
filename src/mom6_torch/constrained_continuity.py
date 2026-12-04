"""Selected second split-RK2 continuity, corrected means and completed halos.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:790-822 and MOM_continuity_PPM.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .continuity import SETTINGS, continuity_ppm
from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .implicit_velocity import first_implicit_velocity
from .qualify import qualify
from .regions import primal_region


@primal_region
def _replace(previous, value, bounds):
    y0, y1, x0, x1 = bounds
    middle = torch.cat((previous[...,y0:y1,:x0], value, previous[...,y0:y1,x1:]), dim=-1)
    return torch.cat((previous[...,:y0,:], middle, previous[...,y1:,:]), dim=-2)


def advance_constrained_continuity(prefix, grid, dt, *, velocity_halo=2):
    """Use live implicit velocities/remnants and projected mean transports.

    Select synchronous updates, no OBC and the two-cell viscosity stencil.
    Preserve prior hp and restored mean-velocity/thickness exterior history.
    Flux buffers expose source-defined directional rectangles before exchange;
    other automatic exterior storage is padding, not source history.
    This ends before correction-phase averaging and bt_mass_source(set_cor=False).
    Classical AD excludes limiter/sign/stopping/minimum-thickness switches.
    """
    continuity = prefix["continuity"]
    if continuity["settings"] != SETTINGS or velocity_halo != 2:
        raise NotImplementedError("Unselected constrained continuity settings/stencil")
    h = prefix["prefix"]["physical"]["h"]
    live = prefix["implicit_velocity"]
    history = prefix["state"]["history"]
    if "h2" not in history:
        raise NotImplementedError("Selected corrected mean requires restored h2 history")
    for value in (prefix["predictor"]["hp"], *(history[n] for n in ("u2","v2","h2"))):
        if value.shape != h.shape or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Constrained continuity history differs from thickness")
    projection = prefix["barotropic_projection"]
    fields = continuity_ppm(h,live["u"],live["v"],grid,dt,continuity["controls"],
        first_direction=continuity["first_direction"],uhbt=projection["uhbtav"],vhbt=projection["vhbtav"],
        visc_rem_u=live["coefficients"]["visc_rem_u"],visc_rem_v=live["coefficients"]["visc_rem_v"],
        bt_state=continuity["BT_cont"])
    ny,nx = h.shape[-2:]
    first = continuity["first_direction"]
    h_bounds = (1,ny-1,4,nx-4) if first == 0 else (4,ny-4,1,nx-1)
    u_bounds = (1,ny-1,3,nx-4) if first == 0 else (4,ny-4,3,nx-4)
    v_bounds = (3,ny-4,4,nx-4) if first == 0 else (3,ny-4,1,nx-1)
    def region(value,bounds):
        y0,y1,x0,x1 = bounds
        return value[...,y0:y1,x0:x1]
    hp = _replace(prefix["predictor"]["hp"],region(fields["h"],h_bounds),h_bounds)
    u_av = _replace(history["u2"],region(fields["u_cor"],u_bounds),u_bounds)
    v_av = _replace(history["v2"],region(fields["v_cor"],v_bounds),v_bounds)
    hp = tripolar_scalar_halos(hp,halo=4,width=2)
    u_av,v_av = tripolar_vector_halos(u_av,v_av,halo=4,width=velocity_halo)
    uh,vh = tripolar_vector_halos(fields["uh"],fields["vh"],halo=4,width=velocity_halo)
    mean_bounds = (2,ny-2,2,nx-2)
    h_av = _replace(history["h2"],.5*(region(h,mean_bounds)+region(hp,mean_bounds)),mean_bounds)
    valid = live["schedule_valid"]
    output = qualify(valid, dict((("hp",hp),("u_av",u_av),("v_av",v_av),("h_av",h_av),("uh",uh),("vh",vh))))
    output["BT_cont"] = qualify(valid, {n:fields[n] for n in continuity["BT_cont"]})
    output["unexchanged_fluxes"] = qualify(valid, {n:fields[n] for n in ("uh","vh")})
    output["schedule_valid"] = valid
    return {**prefix,"constrained_continuity":output}


def first_constrained_continuity(*args,startup,controls,be,implicit_controls,ntrunc,capacity=128,release=False,
                                 **reset_controls):
    """Compose from raw inputs."""
    prefix = first_implicit_velocity(*args,startup=startup,controls=controls,be=be,
        implicit_controls=implicit_controls,ntrunc=ntrunc,capacity=capacity,release=release,**reset_controls)
    return advance_constrained_continuity(prefix,args[1],args[9])
