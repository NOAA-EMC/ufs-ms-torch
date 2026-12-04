"""Selected final split-RK2 continuity, transports and predictor history.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:1048-1111. See SOURCE_NOTICE.md.
Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""


from .continuity import SETTINGS, continuity_ppm
from .constrained_continuity import _replace
from .qualify import qualify
from .corrector_velocity import first_corrector_velocity
from .dynamics import coriolis_advection
from .halo import tripolar_scalar_halos, tripolar_vector_halos


def advance_final_continuity(prefix, grid, dt, *, thickness_halo=3, velocity_halo=2):
    """Close selected dynamics, preserving original buffers and time levels.

    Select nonsymmetric Boussinesq, synchronous passes, no OBC/Stokes and
    STORE_CORIOLIS_ACCEL=True. Use full-dt implicit velocities/remnants and
    second barotropic transports. Preserve prior corrected mean exteriors,
    current BT_cont, diffusion transport accumulators and predictor CA history.
    Complete width-three h and width-two mean/flux exchanges. Update h_av
    and accumulated transports over the two-cell extended rectangle.
    Predictor CA changes on physical faces only, without an output exchange.
    Automatic flux padding outside source-defined rectangles is not source
    history. No effective-face AD or switch derivative is claimed.
    Tracers, diabatic stepping, scheduling and ALE are outside this caller.
    """
    continuity = prefix["continuity"]
    if continuity["settings"] != SETTINGS or thickness_halo != 3 or velocity_halo != 2:
        raise NotImplementedError("Unselected final continuity settings/stencils")
    live = prefix["corrector_velocity"]
    previous = prefix["constrained_continuity"]
    history = prefix["state"]["history"]
    h = prefix["prefix"]["physical"]["h"]
    for value in (*(previous[n] for n in ("u_av","v_av")), live["h_av"],
                  *(history[n] for n in ("CAu","CAv")),
                  *(prefix["prefix"][n] for n in ("uhtr","vhtr"))):
        if value.shape != h.shape or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Final continuity history differs from thickness")
    bt = prefix["corrector_barotropic"]
    fields = continuity_ppm(h,live["u"],live["v"],grid,dt,continuity["controls"],
        first_direction=continuity["first_direction"],uhbt=bt["uhbtav"],vhbt=bt["vhbtav"],
        visc_rem_u=live["coefficients"]["visc_rem_u"],visc_rem_v=live["coefficients"]["visc_rem_v"])
    ny,nx = h.shape[-2:]
    first = continuity["first_direction"]
    u_bounds = (1,ny-1,3,nx-4) if first == 0 else (4,ny-4,3,nx-4)
    v_bounds = (3,ny-4,4,nx-4) if first == 0 else (3,ny-4,1,nx-1)
    def region(value,bounds):
        y0,y1,x0,x1 = bounds
        return value[...,y0:y1,x0:x1]
    final_h = tripolar_scalar_halos(fields["h"],width=thickness_halo)
    u_av = _replace(previous["u_av"],region(fields["u_cor"],u_bounds),u_bounds)
    v_av = _replace(previous["v_av"],region(fields["v_cor"],v_bounds),v_bounds)
    u_av,v_av = tripolar_vector_halos(u_av,v_av,width=velocity_halo)
    fields = {n:fields[n] for n in ("uh","vh")}
    uh,vh = tripolar_vector_halos(fields["uh"],fields["vh"],width=velocity_halo)
    mean_bounds = (2,ny-2,2,nx-2)
    h_av = _replace(live["h_av"],.5*(region(live["h_av"],mean_bounds)+region(final_h,mean_bounds)),mean_bounds)
    accum = {name:_replace(prefix["prefix"][name],region(prefix["prefix"][name],mean_bounds)+
        region(flux,mean_bounds)*dt,mean_bounds) for name,flux in (("uhtr",uh),("vhtr",vh))}
    scale = grid["H_to_MKS"]
    ca = coriolis_advection(u_av,v_av,h_av*scale,uh*scale,vh*scale,grid)
    physical = (4,ny-4,4,nx-4)
    ca = {n:_replace(history[n],region(value,physical),physical) for n,value in ca.items()}
    valid = live["schedule_valid"]
    output = qualify(valid, dict((("h",final_h),("u_av",u_av),("v_av",v_av),("h_av",h_av),("uh",uh),("vh",vh),
         *accum.items(),*ca.items())))
    output["BT_cont"] = qualify(valid, dict(previous["BT_cont"]))
    output["unexchanged_fluxes"] = qualify(valid, {n:fields[n] for n in ("uh","vh")})
    output.update(schedule_valid=valid,CAu_pred_stored=True)
    return {**prefix,"final_continuity":output}


def first_final_continuity(*args, startup, controls, be, implicit_controls, ntrunc,
                           viscosity_controls, capacity=128, begw=0., release=False, **reset_controls):
    """Compose frozen raw inputs through the final first-dynamics boundary."""
    prefix = first_corrector_velocity(*args,startup=startup,controls=controls,be=be,
        implicit_controls=implicit_controls,ntrunc=ntrunc,viscosity_controls=viscosity_controls,
        capacity=capacity,begw=begw,release=release,**reset_controls)
    if release:
        # The second-call seed still reads friction.
        prefix = {n:x for n,x in prefix.items() if n!="implicit_velocity"}
    return advance_final_continuity(prefix,args[1],args[9])
