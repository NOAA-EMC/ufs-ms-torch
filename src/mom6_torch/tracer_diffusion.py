"""Selected horizontal tracer diffusion and parent synchronization.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_tracer_hor_diff.F90:tracer_hordiff and MOM.F90:step_MOM_tracer_dyn.
See SOURCE_NOTICE.md. The neutral branch is in neutral_diffusion.py; this
excludes boundary and epipycnal mixing.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import math

import torch
from .precision import MODEL_DTYPE
from .regions import primal_region

from .constrained_continuity import _replace
from .halo import tripolar_scalar_halos
from .meke import _positive_root
from .neutral_diffusion import neutral_diffuse_tracers, validate_settings


# MOM6 source defaults (tracer_hor_diff_init); the quarter-degree input sets KHTR_SLOPE_CFF=0.25.
DEFAULTS = {"KHTR": 0., "KHTR_SLOPE_CFF": 0., "KHTR_MIN": 0.}
# Static source defaults: MAX_TR_DIFFUSION_CFL=-1 (no local cap), CHECK_DIFFUSIVE_CFL=False.
SETTINGS = {"MAX_TR_DIFFUSION_CFL": -1., "CHECK_DIFFUSIVE_CFL": False, "USE_NEUTRAL_DIFFUSION": False}


def tracer_diffusivity(grid, varmix, meke, dt, controls=None, *, halo=4, max_diff_cfl=-1.,
                       check_diffusive_cfl=True):
    """Construct selected diffusivities and actual global CFL iteration count.

    Select variable mixing, allocated MEKE Kh, no resolution scaling, vertical
    structure, upper cap or passivity. A positive static max_diff_cfl
    (MAX_TR_DIFFUSION_CFL) caps khdt at 0.125*max_diff_cfl*min(adjacent areaT);
    Kh_u/Kh_v stay uncapped, as without KhTr diagnostics. check_diffusive_cfl
    (CHECK_DIFFUSIVE_CFL) selects the global CFL iteration count; otherwise the
    count is ceiling(max_diff_cfl) or one. Controls are scalar FP64
    tensors in identity length/time units. Kh must be nonnegative; validate
    physical values outside numerics. Each batch represents one global domain.
    All returned face/cell rectangles are source-defined, not padded workspace.
    """
    if type(halo) is not int or halo<1 or min(grid["IareaT"].shape[-2:])<=2*halo:
        raise ValueError("Diffusion needs a static halo and nonempty physical domain")
    if type(max_diff_cfl) is not float or type(check_diffusive_cfl) is not bool:
        raise ValueError("Diffusive CFL settings are static Python values")
    settings = varmix["settings"]
    if not settings["use_variable_mixing"] or any(settings[n] for n in
            ("Resoln_scaled_KhTr", "khtr_use_ebt_struct", "khtr_use_sqg_struct")):
        raise NotImplementedError("Unselected tracer diffusivity structure")
    controls = {} if controls is None else controls
    if set(controls)-set(DEFAULTS): raise NotImplementedError("Unselected tracer diffusivity control")
    c = {n:controls.get(n,torch.full_like(dt,v)) for n,v in DEFAULTS.items()}
    fac = meke["controls"]["KhTr_fac"]
    if any(x.ndim!=0 or x.dtype!=MODEL_DTYPE or x.device!=dt.device for x in (dt,fac,*c.values())):
        raise ValueError("Diffusivity controls need matching scalar FP64 tensors")
    f = varmix["fields"];kh = meke["fields"]["Kh"]
    ny,nx = kh.shape[-2:];y0,y1,x0,x1=halo,ny-halo,halo,nx-halo
    def u(x): return x[...,y0:y1,x0-1:x1]
    def v(x): return x[...,y0-1:y1,x0:x1]
    use_eady = c["KHTR_SLOPE_CFF"]>0.
    eady_u = c["KHTR_SLOPE_CFF"]*u(f["L2u"])*u(f["SN_u"])
    eady_v = c["KHTR_SLOPE_CFF"]*v(f["L2v"])*v(f["SN_v"])
    kl_u = c["KHTR"]+torch.where(use_eady,eady_u,torch.zeros_like(eady_u))
    kl_v = c["KHTR"]+torch.where(use_eady,eady_v,torch.zeros_like(eady_v))
    kl_u = kl_u+fac*_positive_root(kh[...,y0:y1,x0-1:x1]*kh[...,y0:y1,x0:x1+1])
    kl_v = kl_v+fac*_positive_root(kh[...,y0-1:y1,x0:x1]*kh[...,y0:y1+1,x0:x1])
    kh_u,kh_v = torch.maximum(kl_u,c["KHTR_MIN"]),torch.maximum(kl_v,c["KHTR_MIN"])
    kx = dt*(kh_u*(u(grid["dy_Cu"])*u(grid["IdxCu"])))
    ky = dt*(kh_v*(v(grid["dx_Cv"])*v(grid["IdyCv"])))
    if max_diff_cfl > 0.:
        area = grid["areaT"]
        kx = torch.minimum(kx, (0.125*max_diff_cfl)*torch.minimum(area[...,y0:y1,x0-1:x1],area[...,y0:y1,x0:x1+1]))
        ky = torch.minimum(ky, (0.125*max_diff_cfl)*torch.minimum(area[...,y0-1:y1,x0:x1],area[...,y0:y1+1,x0:x1]))
    cfl = 2.*((kx[...,:-1]+kx[...,1:])+(ky[...,:-1,:]+ky[...,1:,:]))*grid["IareaT"][...,y0:y1,x0:x1]
    maximum = torch.maximum(cfl.amax(dim=(-2,-1)),torch.zeros_like(cfl[...,0,0]))
    eps = 4.*torch.finfo(dt.dtype).eps
    if check_diffusive_cfl:
        iterations = torch.clamp_min(torch.ceil(maximum-eps),1.).to(torch.int64)
    else:
        count = max(1, math.ceil(max_diff_cfl-eps)) if max_diff_cfl > 0. else 1
        iterations = torch.full_like(maximum, count, dtype=torch.int64)
    inverse = 1./iterations.to(dt.dtype)
    return dict(Kh_u=kh_u,Kh_v=kh_v,khdt_x=kx,khdt_y=ky,CFL=cfl,max_CFL=maximum,
        num_itts=iterations,I_numitts=inverse)


@primal_region
def _diffusion_step(values, exchanged, mask, cx, cy, inv, underflows, bounds):
    """One CFL subcycle after the halo exchange: the exchanged T/S where the batch runs, and their simultaneous
    physical-cell updates and underflow, as one compiled pass (eagerly ~40 full-volume operations and four cats per
    subcycle). The operations are those of one subcycle of the loop, in their order."""
    y0,y1,x0,x1=bounds
    passed={n:torch.where(mask,exchanged[n],q) for n,q in values.items()}
    updated={}
    for n in ("Temp","Salt"):
        underflow=underflows[n]
        q=passed[n];center=q[...,y0:y1,x0:x1]
        delta=inv*((cx[...,:-1]*(q[...,y0:y1,x0-1:x1-1]-center)-
            cx[...,1:]*(center-q[...,y0:y1,x0+1:x1+1]))+
            (cy[...,:-1,:]*(q[...,y0-1:y1-1,x0:x1]-center)-
            cy[...,1:,:]*(center-q[...,y0+1:y1+1,x0:x1])))
        value=center+delta
        if underflow is not None:
            value=torch.where((underflow>0.) & (value.abs()<underflow),torch.zeros_like(value),value)
        updated[n]=_replace(q,torch.where(mask,value,center),(y0,y1,x0,x1))
    return passed,updated


def diffuse_tracers(h, temperature, salinity, grid, coefficients, *, capacity=8, halo=4,
                    temperature_underflow=None, salinity_underflow=None):
    """Execute original CFL subcycling with tensor activity per global batch.

    Supply matching FP64 (...,layer,y,x) allocations and source diffusivity
    rectangles. capacity is a static work budget, not a physical CFL cap.
    Reject capacity_valid=False outside numerics; never consume truncated state.
    Thickness remains unchanged. Each executed iteration exchanges both complete
    scalar allocations before simultaneous physical-cell updates and underflow.
    Classical AD excludes iteration, root, floor and underflow transitions.
    """
    if type(capacity) is not int or capacity<1: raise ValueError("Positive static diffusion capacity required")
    if h.dtype!=MODEL_DTYPE or h.ndim<3 or any(x.shape!=h.shape or x.dtype!=h.dtype or x.device!=h.device
            for x in (temperature,salinity)):
        raise ValueError("Diffusion requires matching FP64 layer allocations")
    ny,nx=h.shape[-2:];y0,y1,x0,x1=halo,ny-halo,halo,nx-halo
    scale=coefficients["I_numitts"][...,None,None,None]
    hx0,hx1=h[...,y0:y1,x0-1:x1],h[...,y0:y1,x0:x1+1]
    hy0,hy1=h[...,y0-1:y1,x0:x1],h[...,y0:y1+1,x0:x1]
    cx=((scale*coefficients["khdt_x"].unsqueeze(-3))*2.*(hx0*hx1))/(hx0+hx1+grid["H_subroundoff"])
    cy=((scale*coefficients["khdt_y"].unsqueeze(-3))*2.*(hy0*hy1))/(hy0+hy1+grid["H_subroundoff"])
    inv=grid["IareaT"][...,y0:y1,x0:x1].unsqueeze(-3)/(h[...,y0:y1,x0:x1]+grid["H_subroundoff"])
    underflows={"Temp":temperature_underflow,"Salt":salinity_underflow}
    for underflow in underflows.values():
        if underflow is not None and (underflow.ndim!=0 or underflow.dtype!=h.dtype or underflow.device!=h.device):
            raise ValueError("Tracer underflow needs a matching scalar")
    values={"Temp":temperature,"Salt":salinity};first_exchange=None
    for iteration in range(capacity):
        running=iteration<coefficients["num_itts"]
        mask=running[...,None,None,None]
        exchanged={n:tripolar_scalar_halos(q,halo=halo) for n,q in values.items()}
        passed,values=_diffusion_step(values,exchanged,mask,cx,cy,inv,underflows,(y0,y1,x0,x1))
        if iteration==0: first_exchange=passed
    valid=(coefficients["num_itts"]<=capacity) & torch.isfinite(coefficients["max_CFL"])
    return {**values,"first_exchange":first_exchange,"Coef_x":cx,"Coef_y":cy,"Ihdxdy":inv,"capacity_valid":valid}


def advance_tracer_diffusion(previous,grid,controls=None,*,capacity=8,
        temperature_underflow=None,salinity_underflow=None,settings=None,neutral=None,p_surf=None):
    """Consume advanced T/S, parent thickness and live mixing before resets.

    settings holds the static SETTINGS names (absent: MAX_TR_DIFFUSION_CFL=-1,
    CHECK_DIFFUSIVE_CFL=True, no neutral diffusion). USE_NEUTRAL_DIFFUSION=True
    requires the neutral_diffusion.validate_settings names in neutral.
    p_surf=None is an unassociated tv%p_surf.
    """
    settings={**SETTINGS,"CHECK_DIFFUSIVE_CFL":True,**({} if settings is None else settings)}
    if set(settings)!=set(SETTINGS):raise NotImplementedError("Unselected tracer diffusion setting")
    if settings["USE_NEUTRAL_DIFFUSION"]:validate_settings(neutral)
    elif neutral is not None or p_surf is not None:raise ValueError("Neutral settings without neutral diffusion")
    adv=previous["tracer_advection"];parent=adv["parent"]
    varmix=previous["prefix"]["mixing"]["varmix"]
    coefficients=tracer_diffusivity(grid,varmix,parent["meke"],parent["clocks"]["t_dyn_rel_adv"],controls,
        max_diff_cfl=float(settings["MAX_TR_DIFFUSION_CFL"]),check_diffusive_cfl=settings["CHECK_DIFFUSIVE_CFL"])
    diffuse=neutral_diffuse_tracers if settings["USE_NEUTRAL_DIFFUSION"] else diffuse_tracers
    extra={"p_surf":p_surf} if settings["USE_NEUTRAL_DIFFUSION"] else {}
    out=diffuse(parent["h"],adv["output"]["Temp"],adv["output"]["Salt"],grid,coefficients,
        capacity=capacity,temperature_underflow=temperature_underflow,salinity_underflow=salinity_underflow,**extra)
    valid=adv["schedule_valid"] & out["capacity_valid"]
    return {**previous,"tracer_diffusion":dict(parent=parent,coefficients=coefficients,output=out,schedule_valid=valid)}


def synchronize_tracers(previous):
    """Commit diffused T/S and reset only the original four parent owners.

    Keep h/u/v, MEKE and other clocks unchanged. Invalid diffusion capacity
    cannot commit new state or reset its transports/counters. Reject the returned
    schedule_valid outside numerics before continuing the ocean step.
    """
    stage=previous["tracer_diffusion"];parent=stage["parent"];valid=stage["schedule_valid"]
    select=lambda new,old:torch.where(valid[(...,)+(None,)*(old.ndim-valid.ndim)],new,old)
    live={**parent,**{n:select(stage["output"][n],parent[n]) for n in ("Temp","Salt")},
        **{n:select(torch.zeros_like(parent[n]),parent[n]) for n in ("uhtr","vhtr")}}
    clocks={**parent["clocks"],**{n:select(torch.zeros_like(parent["clocks"][n]),parent["clocks"][n])
        for n in ("n_dyn_steps_in_adv","t_dyn_rel_adv")}}
    return {**previous,"tracer_synchronization":{**live,"clocks":clocks,"schedule_valid":valid}}
