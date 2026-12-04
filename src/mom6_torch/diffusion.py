"""Selected resolution-scaled diffusivity and composed thickness diffusion.

Sources: MOM6 MOM_thickness_diffuse.F90 (thickness_diffuse).
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .gm_flux import thickness_diffusive_fluxes
from .slope_functions import stored_slope_functions
from .thickness_diffusion import apply_diffusive_transports


def selected_thickness_diffusivity(h, meke_kh, res_fn_u, res_fn_v, grid, dt,
                                  background, meke_factor, minimum, maximum,
                                  max_cfl, *, halo=4):
    """Construct selected thickness_diffuse KH_u/KH_v from initialized inputs.

    Select variable mixing, resolution scaling, no Visbeck/GEOMETRIC/depth
    scaling/vertical structure/QG-Leith/detangling/interface additions. Supply
    FP64 (...,layer,y,x) h, nonnegative MEKE Kh and finite resolution planes,
    positive dt/max_cfl and matching scalar controls. Grid IdxCu/IdyCu and
    IdxCv/IdyCv are inverse face lengths. Maximum<=0 disables its cap.
    Return layer+1 fields with zero undefined outer regions. This operation
    does not construct MEKE or resolution state. No classical derivative is
    claimed at clipping ties or zero geometric-mean factors.
    """
    if not isinstance(halo,int) or isinstance(halo,bool) or halo<1 or h.ndim<3 or h.dtype!=MODEL_DTYPE:
        raise ValueError("Diffusivity requires FP64 layer/y/x state and a static positive halo")
    ny,nx=h.shape[-2]-2*halo,h.shape[-1]-2*halo
    if min(ny,nx)<1 or h.shape[-3]<2: raise ValueError("Diffusivity grid is empty")
    for value in (meke_kh,res_fn_u,res_fn_v,*(grid[name] for name in ("IdxCu","IdyCu","IdxCv","IdyCv"))):
        if value.dtype!=h.dtype or value.device!=h.device or value.shape[-2:]!=h.shape[-2:] or \
                torch.broadcast_shapes(value.shape[:-2],h.shape[:-3])!=h.shape[:-3]:
            raise ValueError("Diffusivity plane allocations differ")
    for value in (dt,background,meke_factor,minimum,maximum,max_cfl):
        if value.ndim!=0 or value.dtype!=h.dtype or value.device!=h.device:
            raise ValueError("Diffusivity controls require matching scalar tensors")
    shape=(*h.shape[:-3],h.shape[-3]+1,*h.shape[-2:]);result={}
    for u in (True,False):
        near=(...,slice(halo,halo+ny),slice(halo-1,halo+nx)) if u else (...,slice(halo-1,halo+ny),slice(halo,halo+nx))
        far=(...,slice(halo,halo+ny),slice(halo,halo+nx+1)) if u else (...,slice(halo,halo+ny+1),slice(halo,halo+nx))
        product=meke_kh[near]*meke_kh[far];positive=product>0.
        geometric=torch.where(positive,torch.sqrt(torch.where(positive,product,torch.ones_like(product))),torch.zeros_like(product))
        local=(background+meke_factor*geometric)*(res_fn_u if u else res_fn_v)[near]
        capped=torch.where(maximum>0.,torch.minimum(local,maximum),local)
        local=torch.maximum(minimum,capped)
        idx,idy=(grid[name][near] for name in (("IdxCu","IdyCu") if u else ("IdxCv","IdyCv")))
        stable=(.25*max_cfl)/(dt*(idx*idx+idy*idy))
        face=torch.minimum(stable,local)
        field=torch.zeros(shape,dtype=h.dtype,device=h.device)
        field[near]=face.unsqueeze(-3).expand(*face.shape[:-2],h.shape[-3]+1,*face.shape[-2:])
        result["Kh_u" if u else "Kh_v"]=field
    return result


def diffuse_with_stored_slopes(h, temperature, salinity, uhtr, vhtr, grid,
                              slope_dt, diffusion_dt, slope_kappa, gm_kappa,
                              visbeck_slope_max, gm_slope_max, meke_kh,
                              res_fn_u, res_fn_v, background, meke_factor,
                              minimum, maximum, max_cfl, meke_gm_source, *,
                              surface_pressure=None, slope_x=None, slope_y=None,
                              uh_gm=None, vh_gm=None, meke_rd=None, varmix_rd=None, halo=4):
    """Compose selected slope producer, KH producer, GM calculation and writes.

    Inputs remain live tensors; source intermediates do not enter this path.
    Grid combines the three component contracts plus IdxCv/IdyCu. Require
    the selected settings documented in selected_thickness_diffusivity and
    thickness_diffusive_fluxes, with Use_KH_in_MEKE=False and no GME/SKEB.
    Preserve outer source histories. Reset physical MEKE GM source before
    calculating fluxes; optionally copy physical VarMix Rd into MEKE Rd.
    This is supplied initialized-state composition, not a cumulative ocean
    prefix. Diagnostic averaging/remap-grid updates and halo exchanges belong
    to the host. Branch-transition, CUDA and compiled AD claims are separate.
    """
    slopes=stored_slope_functions(h,temperature,salinity,grid,slope_dt,slope_kappa,visbeck_slope_max,
        surface_pressure=surface_pressure,slope_x=slope_x,slope_y=slope_y,halo=halo)
    diffusivity=selected_thickness_diffusivity(h,meke_kh,res_fn_u,res_fn_v,grid,diffusion_dt,
        background,meke_factor,minimum,maximum,max_cfl,halo=halo)
    center=(...,slice(halo,h.shape[-2]-halo),slice(halo,h.shape[-1]-halo))
    if meke_gm_source.shape!=h.shape[:-3]+h.shape[-2:] or meke_gm_source.dtype!=h.dtype or meke_gm_source.device!=h.device:
        raise ValueError("MEKE GM source requires a matching tracer-plane allocation")
    reset=meke_gm_source.clone();reset[center]=torch.zeros_like(reset[center])
    fluxes=thickness_diffusive_fluxes(h,temperature,salinity,diffusivity["Kh_u"],diffusivity["Kh_v"],
        slopes["slope_x"],slopes["slope_y"],grid,diffusion_dt,gm_kappa,gm_slope_max,reset,
        surface_pressure=surface_pressure,halo=halo)
    result=apply_diffusive_transports(h,uhtr,vhtr,fluxes["uhD"],fluxes["vhD"],grid,diffusion_dt,
        uh_gm=uh_gm,vh_gm=vh_gm,halo=halo)
    result.update(slopes);result.update(diffusivity);result.update(fluxes)
    for value in (meke_rd,varmix_rd):
        if value is not None and (value.shape!=meke_gm_source.shape or value.dtype!=h.dtype or value.device!=h.device):
            raise ValueError("MEKE deformation-radius plane allocations differ")
    if meke_rd is not None:
        result["MEKE_Rd"]=meke_rd.clone()
        if varmix_rd is not None: result["MEKE_Rd"][center]=varmix_rd[center]
    return result
