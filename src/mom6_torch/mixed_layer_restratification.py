"""Selected OM4 mixed-layer restratification, with live restart history.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_mixed_layer_restrat.F90:207-733 and MOM.F90:1447-1475.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .constrained_continuity import _replace
from .eos import wright_full_density
from .final_continuity import first_final_continuity
from .halo import tripolar_scalar_halos
from .mechanical_forcing import CONTROL_NAMES, import_mechanical_forcing
from .regions import primal_region


SETTINGS = {"Boussinesq": True, "nkml": 0, "use_Bodner": False,
    "use_Stanley_ML": False, "MLE_use_PBL_MLD": True, "fl_from_file": False,
    "slow_filter": False, "MLE_tail_dh": 0., "initialized": True}
DEFAULTS = {"FOX_KEMPER_ML_RESTRAT_COEF": 0., "FOX_KEMPER_ML_RESTRAT_COEF2": 0.,
    "VON_KARMAN_CONST": .41, "MLE_FRONT_LENGTH": 0., "MLE_MLD_DECAY_TIME": 0.,
    "MLE_MLD_STRETCH": 1., "OMEGA": 7.2921e-5}
NAMES = {"FOX_KEMPER_ML_RESTRAT_COEF": "ml_restrat_coef",
    "FOX_KEMPER_ML_RESTRAT_COEF2": "ml_restrat_coef2", "VON_KARMAN_CONST": "vonKar",
    "MLE_FRONT_LENGTH": "front_length", "MLE_MLD_DECAY_TIME": "MLE_MLD_decay_time",
    "MLE_MLD_STRETCH": "MLE_MLD_stretch"}


def initialize_restratification(grid, restored, floating_controls=None, *, halo=4, active=True, res_upscale=True):
    """Selected active scalar-front/fast-filter constructor and startup passes.

    Require positive front length/decay time and nkml=0, with identity L/T/R
    units. Validate values outside numerics. Restore h_ML (or its registered
    MLD fallback) and filtered MLD from restore_registered_state. The parent
    exchanges h_ML at width one; the module exchanges filtered MLD at full width.
    Missing filtered history retains its registered zero allocation.
    No Bodner, detected MLD, Stanley, slow filter or file front is selected.
    active=False is MIXEDLAYER_RESTRAT=False: the dynamics call no restratification
    (MOM_dynamics_split_RK2.F90, `if (associated(CS%mixedlayer_restrat))`), the
    filtered MLD is neither registered nor advanced, and h_ML passes unchanged.
    res_upscale is the static source flag MLE_FRONT_LENGTH > 0 (MOM_mixed_layer_restrat.F90:374-395):
    False (MLE_FRONT_LENGTH = 0, no front file) applies no resolution scaling of the time scale.
    """
    if type(active) is not bool or type(res_upscale) is not bool:
        raise TypeError("Restratification activity must be a static boolean")
    floating_controls = {} if floating_controls is None else floating_controls
    if set(floating_controls)-set(DEFAULTS)-{"RESTRAT_USTAR_MIN"}:
        raise NotImplementedError("Unselected restratification constructor control")
    anchor = grid["H_to_MKS"]
    values = {n:floating_controls.get(n,torch.full_like(anchor,x)) for n,x in DEFAULTS.items()}
    values.update(floating_controls)
    if halo!=4 or any(x.ndim!=0 or x.dtype!=MODEL_DTYPE or x.device!=anchor.device for x in values.values()):
        raise ValueError("Restratification requires scalar FP64 controls and halo=4")
    controls = {NAMES[n]:values[n] for n in NAMES}
    controls["ustar_min"] = values.get("RESTRAT_USTAR_MIN",
        2.e-4*values["OMEGA"]*(grid["Angstrom_Z"]+grid["dZ_subroundoff"]))*grid["m_to_H"]
    h_ml = restored["values"]["h_ML"]
    if not restored["initialized"]["h_ML"] and restored["initialized"]["MLD"]:
        h_ml = h_ml.clone()
        h_ml = _replace(h_ml,grid["Z_to_H"]*restored["values"]["MLD"][...,4:-4,4:-4],
            (4,h_ml.shape[-2]-4,4,h_ml.shape[-1]-4))
    return {"settings":dict(SETTINGS),"res_upscale":res_upscale,"active":active,"controls":controls,
        "h_ML":tripolar_scalar_halos(h_ml,halo=halo,width=1),
        "MLD_filtered":tripolar_scalar_halos(restored["values"]["MLD_MLE_filtered"],halo=halo)}


def _mu(sigma):
    square = (2.*sigma+1.)**2
    mu = torch.clamp_min((1.-square)*(1.+(5./21.)*square),0.)
    xp = torch.clamp((-sigma-.5)*2.,0.,1.)
    dd = torch.clamp_min(1.-xp**2*(3.-2.*xp),0.)
    return torch.maximum(mu,torch.where(sigma < -.5,dd,torch.zeros_like(dd)))


@primal_region
def mixed_layer_restratification(h, temperature, salinity, uhtr, vhtr, ustar, resolution,
                               grid, state, dt, *, halo=4):
    """Apply source-ordered OM4 restratification and the parent's width-three pass.

    Inputs are complete live padded allocations. Temperature/salinity have not
    undergone the next tracer step. ustar has the completed parent forcing pass;
    resolution is live VarMix Rd_dx_h. Carry supplied transport/filter exteriors.
    Use the selected positive front and fast-filter branch, no output flux pass.
    This excludes MEKE advancement, clocks, later dynamics and diabatic/ALE.
    """
    res_upscale = state.get("res_upscale",True)
    if state["settings"]!=SETTINGS or type(res_upscale) is not bool or halo!=4:
        raise NotImplementedError("Unselected OM4 restratification branch")
    if h.ndim<3 or min(h.shape[-2:])<=8 or any(x.shape!=h.shape for x in (temperature,salinity,uhtr,vhtr)):
        raise ValueError("Restratification layer buffers differ")
    shape = h.shape[:-3]+h.shape[-2:]
    planes = (ustar,resolution,state["h_ML"],state["MLD_filtered"])
    if any(x.shape!=shape for x in planes) or dt.ndim!=0 or any(
        x.dtype!=MODEL_DTYPE or x.device!=h.device for x in (h,temperature,salinity,uhtr,vhtr,*planes,dt,*state["controls"].values())):
        raise ValueError("Restratification requires matching FP64 buffers and scalar dt")
    ny,nx = h.shape[-2:];c = state["controls"]
    expanded = (...,slice(3,-3),slice(3,-3))
    requested = c["MLE_MLD_stretch"]*state["h_ML"][expanded]
    denominator = dt+c["MLE_MLD_decay_time"]
    mld = torch.maximum(requested,(dt/denominator)*requested+
        (c["MLE_MLD_decay_time"]/denominator)*state["MLD_filtered"][expanded])
    filtered = _replace(state["MLD_filtered"],mld,(3,ny-3,3,nx-3))
    total,integral = torch.zeros_like(mld),torch.zeros_like(mld)
    available = []
    for k in range(h.shape[-3]):
        layer = h[...,k,3:-3,3:-3]
        available.append(torch.clamp_min((.25/dt)*grid["areaT"][expanded]*(layer-grid["Angstrom_H"]),0.))
        rho = wright_full_density(temperature[...,k,3:-3,3:-3],salinity[...,k,3:-3,3:-3],torch.zeros_like(layer))
        active = total < mld
        dh = torch.minimum(layer,mld-total)
        integral = torch.where(active,integral+dh*rho,integral)
        total = torch.where(active,total+dh,total)
    avail = torch.stack(available,dim=-3)
    buoyancy = -((grid["H_to_Z"]*grid["g_Earth"]/grid["Rho0"])*integral)/(total+grid["H_subroundoff"])
    def expand(value):
        return _replace(torch.zeros_like(state["h_ML"]),value,(3,ny-3,3,nx-3))
    total,buoyancy = expand(total),expand(buoyancy)
    wind = grid["Z_to_H"]*ustar
    hneg = grid["H_subroundoff"]
    fluxes,accumulators = {},{}
    for axis,bounds,a,b,area_left,area_right in (
        ("u",(4,ny-4,3,nx-4),(...,slice(4,-4),slice(3,-4)),(...,slice(4,-4),slice(4,-3)),
            (...,slice(1,-1),slice(None,-1)),(...,slice(1,-1),slice(1,None))),
        ("v",(3,ny-4,4,nx-4),(...,slice(3,-4),slice(4,-4)),(...,slice(4,-3),slice(4,-4)),
            (...,slice(None,-1),slice(1,-1)),(...,slice(1,None),slice(1,-1)))):
        left,right = total[a],total[b]
        hvel = .5*((left+right)+hneg)
        speed = torch.maximum(c["ustar_min"],.5*(wind[a]+wind[b]))
        if axis=="u":
            face = (...,slice(4,-4),slice(3,-4));before = (...,slice(3,-5),slice(3,-4))
            dx,dy,idx,mask = (grid[n][face] for n in ("dxCu","dyCu","IdxCu","OBCmaskCu"))
        else:
            face = (...,slice(3,-4),slice(4,-4));before = (...,slice(3,-4),slice(3,-5))
            dx,dy,idx,mask = (grid[n][face] for n in ("dxCv","dyCv","IdyCv","OBCmaskCv"))
        absf = .5*(torch.abs(grid["CoriolisBu"][before])+torch.abs(grid["CoriolisBu"][face]))
        scale = (torch.sqrt(.5*(dx**2+dy**2))*(1./c["front_length"]))*torch.minimum(
            torch.ones_like(hvel),.5*(resolution[a]+resolution[b])) if res_upscale else None
        rate_depth=hvel.to(torch.float64) if h.dtype==torch.float32 else hvel
        mixrate = (c["vonKar"]*9.8696)*speed**2/(absf*rate_depth**2+4.*(rate_depth+hneg)*speed)
        growth = .0625*(absf+2.*mixrate)/(absf**2+mixrate**2)
        width = dy if axis=="u" else dx
        def transport(coef):
            time = (growth*coef)*scale if res_upscale else growth*coef
            return (time*mask*width*idx*(buoyancy[b]-buoyancy[a])*(rate_depth**2)).to(h.dtype)
        fast,slow = transport(c["ml_restrat_coef"]),transport(c["ml_restrat_coef2"])
        active = fast+slow != 0.
        inverse_denominator=torch.where(active,(left+right)+hneg,torch.ones_like(left))
        inverse = torch.where(active,2./inverse_denominator,torch.ones_like(left))
        z = torch.zeros_like(left);profiles = []
        for k in range(h.shape[-3]):
            hk = h[...,k,:,:]
            nxt = z-(.5*(hk[a]+hk[b]))*inverse
            profile = _mu(z)-_mu(nxt);profiles.append(profile);z = nxt
            product = profile*fast
            den = torch.where(profile!=0.,profile,torch.ones_like(profile))
            fast = torch.where((product>0.)&(product>avail[...,k,:,:][area_left]),
                avail[...,k,:,:][area_left]/den,torch.where((product<0.)&(-product>avail[...,k,:,:][area_right]),
                -avail[...,k,:,:][area_right]/den,fast))
        for k,profile in enumerate(profiles):
            product = profile*slow
            den = torch.where(profile!=0.,profile,torch.ones_like(profile))
            remaining_left = avail[...,k,:,:][area_left]-profile*fast
            remaining_right = avail[...,k,:,:][area_right]+profile*fast
            slow = torch.where((product>0.)&(product>remaining_left),torch.clamp_min(remaining_left,0.)/den,
                torch.where((product<0.)&(-product>remaining_right),-torch.clamp_min(remaining_right,0.)/den,slow))
        profile = torch.stack(profiles,dim=-3)
        flux = torch.where(active.unsqueeze(-3),profile*fast.unsqueeze(-3)+profile*slow.unsqueeze(-3),torch.zeros_like(profile))
        fluxes[axis+"hml"] = _replace(torch.zeros_like(h),flux,bounds)
        old = uhtr if axis=="u" else vhtr
        y0,y1,x0,x1 = bounds
        added = torch.where(active.unsqueeze(-3),old[...,y0:y1,x0:x1]+flux*dt,old[...,y0:y1,x0:x1])
        accumulators[axis+"htr"] = _replace(old,added,bounds)
    p = (...,slice(4,-4),slice(4,-4))
    divergence = ((fluxes["uhml"][p]-fluxes["uhml"][...,4:-4,3:-5])+
        (fluxes["vhml"][p]-fluxes["vhml"][...,3:-5,4:-4]))
    updated = h[p]-(dt*grid["IareaT"][p]).unsqueeze(-3)*divergence
    updated = torch.maximum(updated,.5*grid["Angstrom_H"])
    final = tripolar_scalar_halos(_replace(h,updated,(4,ny-4,4,nx-4)),width=3)
    return {"h":final,**accumulators,"state":{**state,"MLD_filtered":filtered},
        "diagnostics":{"htot_fast":total,"Rml_av_fast":buoyancy,"MLD_fast":filtered,
            "U_star_2d":wind,**fluxes}}


def inactive_restratification(live, state):
    """MIXEDLAYER_RESTRAT=False: transports, thickness and state pass unchanged."""
    return {"h":live["h"],"uhtr":live["uhtr"],"vhtr":live["vhtr"],"state":state,"diagnostics":{}}


def first_restratification(*args, restratification, startup, controls, be, implicit_controls,
                          ntrunc, viscosity_controls, capacity=128, release=False, copied_ustar=None,
                          **reset_controls):
    """Compose the actual first raw prefix through selected OM4 restratification.

    copied_ustar, inside a spanning thermodynamic cycle, replaces the imported forces%ustar that MLE reads."""
    prefix = first_final_continuity(*args,startup=startup,controls=controls,be=be,
        implicit_controls=implicit_controls,ntrunc=ntrunc,viscosity_controls=viscosity_controls,
        capacity=capacity,release=release,**reset_controls)
    if release:
        # The second-call seed still reads state.
        prefix = {n:x for n,x in prefix.items() if n!="constrained_continuity"}
    grid,dt = args[1],args[9]
    mechanical = import_mechanical_forcing(args[5],grid,
        {n:args[6]["controls"][n] for n in CONTROL_NAMES},rigid_sea_ice=args[6]["settings"]["rigid_sea_ice"])
    wind = tripolar_scalar_halos(mechanical["fields"]["ustar"] if copied_ustar is None else copied_ustar)
    live = prefix["final_continuity"];physical = prefix["prefix"]["physical"]
    out = mixed_layer_restratification(live["h"],physical["Temp"],physical["Salt"],live["uhtr"],live["vhtr"],
        wind,prefix["prefix"]["mixing"]["varmix"]["fields"]["Rd_dx_h"],grid,restratification,dt) \
        if restratification["active"] else inactive_restratification(live,restratification)
    valid = live["schedule_valid"]
    def qualify(x):
        return torch.where(valid[(...,)+(None,)*(x.ndim-valid.ndim)],x,x.new_full((), float("nan")))
    out = {**{n:qualify(out[n]) for n in ("h","uhtr","vhtr")},
        "state":{**out["state"],"MLD_filtered":qualify(out["state"]["MLD_filtered"]),
            "h_ML":qualify(out["state"]["h_ML"])},
        "diagnostics":{n:qualify(x) for n,x in out["diagnostics"].items()},"schedule_valid":valid}
    return {**prefix,"restratification":out}
