"""Selected split-RK2 corrector viscosity, Coriolis/advection and acceleration.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:893-948. See SOURCE_NOTICE.md.
Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .constrained_continuity import _replace
from .correction_preparation import first_correction_preparation
from .dynamics import coriolis_advection
from .horizontal_viscosity import initialize_horizontal_viscosity,horizontal_viscosity
from .regions import primal_region


def advance_corrector_acceleration(prefix,grid,viscosity,*,halo=4):
    """Consume corrected means/transports with source-owned acceleration buffers.

    viscosity contains controls and static from initialize_horizontal_viscosity.
    Constructor DT stays independent of the call-time dynamics interval.
    Select USE_CONT_THICKNESS=False, no MEKE momentum/viscosity arrays, no OBC,
    no Stokes vortex force and the existing selected Coriolis/KE schemes.
    The parent supplies completed width-two mean/transport halos. Neither
    selected producer exchanges its output. Preserve original diffu/diffv
    exteriors. Corrector CAu/CAv are separate zero-initialized work buffers;
    restored CAu/CAv name the registered CAu_pred/CAv_pred pair instead.
    Sum (CA+PF)+diff on physical faces.
    Acceleration exteriors are automatic padding, not source history.
    End immediately before the second btstep. Classical AD excludes switches
    and ties in the supplied producers.
    """
    if halo!=4:
        raise NotImplementedError("Corrector acceleration selects halo=4")
    corrected = prefix["constrained_continuity"]
    h,u,v = (corrected[n] for n in ("h_av","u_av","v_av"))
    resolution = prefix["prefix"]["mixing"]["varmix"]["fields"]
    diffusion = horizontal_viscosity(h,u,v,grid,viscosity["controls"],viscosity["static"],
        {n:resolution[n] for n in ("Res_fn_h","Res_fn_q")},prefix["state"]["diffusion"],halo=halo)
    # This existing producer uses physical MKS thickness and transports.
    ca = coriolis_advection(u,v,*_mks(h,corrected["uh"],corrected["vh"],grid["H_to_MKS"]),grid,halo=halo)
    valid = prefix["correction_preparation"]["schedule_valid"]
    output = _accelerations(prefix["state"]["diffusion"],{n:diffusion[n] for n in ("diffu","diffv")},ca,
        {n:prefix["predictor"][n] for n in ("PFu","PFv")},valid,halo=halo)
    return {**prefix,"corrector_acceleration":{**output,"schedule_valid":valid}}


# Compiled passes, in place of separate eager full-volume operations: the three unit products, two rectangle
# replacements, the sums, two pads and the NaN qualification of each output.
@primal_region
def _mks(h,uh,vh,scale):
    """This existing producer uses physical MKS thickness and transports."""
    return h*scale,uh*scale,vh*scale


@primal_region
def _accelerations(previous,diffusion,ca,pressure,valid,*,halo):
    ny,nx = previous["diffu"].shape[-2:]
    bounds = (halo,ny-halo,halo,nx-halo)
    p = (...,slice(halo,-halo),slice(halo,-halo))
    # The actual global nonsymmetric domain has Isq=is and Jsq=js.
    # The supplied producer also supports a wider western/southern domain.
    output = {name:_replace(previous[name],diffusion[name][p],bounds) for name in ("diffu","diffv")}
    output.update(ca)
    for axis in ("u","v"):
        acceleration = (output["CA"+axis][p]+pressure["PF"+axis][p])+output["diff"+axis][p]
        output[axis+"_bc_accel"] = pad(acceleration,(halo,halo,halo,halo))
    return {n:torch.where(valid[(...,)+(None,)*(value.ndim-valid.ndim)],value,
        value.new_full((), float("nan"))) for n,value in output.items()}


def first_corrector_acceleration(*args,startup,controls,be,implicit_controls,ntrunc,
                                viscosity_controls,capacity=128,begw=0.,release=False,**reset_controls):
    """Compose raw initialization and the complete implemented first-dynamics prefix."""
    viscosity = {"controls":viscosity_controls,
        "static":initialize_horizontal_viscosity(args[1],viscosity_controls)}
    prefix = first_correction_preparation(*args,startup=startup,controls=controls,be=be,
        implicit_controls=implicit_controls,ntrunc=ntrunc,capacity=capacity,begw=begw,release=release,**reset_controls)
    if release:
        prefix = {n:x for n,x in prefix.items() if n!="barotropic_preparation"}
    return advance_corrector_acceleration(prefix,args[1],viscosity)
