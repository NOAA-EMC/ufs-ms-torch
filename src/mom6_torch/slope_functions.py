"""Selected Boussinesq stored neutral slopes and original Visbeck Eady rates.

Sources: MOM6 MOM_lateral_mixing_coeffs.F90 (calc_slope_functions), MOM_isopycnal_slopes.F90 (calc_isoneutral_slopes), MOM_interface_heights.F90 (find_eta).
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .eos_partials import wright_full_density_partials
from .gm_flux import fill_thin_layer_tracers
from .regions import primal_region


def _positive_root(value):
    positive=value>0.
    return torch.where(positive,torch.sqrt(torch.where(positive,value,torch.ones_like(value))),torch.zeros_like(value))


@primal_region
def stored_slope_functions(h, temperature, salinity, grid, dt, kappa_smooth,
                           visbeck_slope_max, *, surface_pressure=None,
                           slope_x=None, slope_y=None, halo=4):
    """Construct the selected calc_slope_functions persistent outputs from raw state.

    Use FP64 (...,layer,y,x) state with exchanged two-cell halos and at least
    two layers. Supply plane bathyT, IdxCu, IdyCv, mask2dCu, mask2dCv,
    OBCmaskCu/OBCmaskCv and scalar H_to_Z, H_to_RZ, m_to_H, g_Earth,
    Rho0 and H_subroundoff tensors. Thickness is nonnegative; unit conversions,
    density and the tiny thickness are positive. Dimensional unit scales are
    identity. dt is the dynamics interval, not the tracer diffusion interval.

    Optional slope histories have layer+1 entries. Fresh outputs preserve
    their endpoints and untouched regions; omitted histories initialize zero.
    N2 uses zero undefined outer regions. SN resets the complete allocation.
    WRIGHT_FULL, stored slopes, original Eady method and no Stanley, SpV or
    open boundary segments are selected. This does not initialize VarMix or
    construct resolution/Kh fields. No classical derivative is claimed at
    zero density gradient, zero thickness/N2, or the cap-disable transition.
    """
    if not isinstance(halo,int) or isinstance(halo,bool) or halo<2:
        raise ValueError("Stored slopes require at least two allocated halo cells")
    if h.ndim<3 or h.shape[-3]<2 or h.dtype!=MODEL_DTYPE:
        raise ValueError("Stored slopes require FP64 layer/y/x state with at least two layers")
    ny,nx=h.shape[-2]-2*halo,h.shape[-1]-2*halo
    if min(ny,nx)<1:
        raise ValueError("Stored slopes require a nonempty physical grid")
    for value in (temperature,salinity):
        if value.shape!=h.shape or value.dtype!=h.dtype or value.device!=h.device:
            raise ValueError("Stored-slope thermodynamic allocations differ")
    metrics=("bathyT","IdxCu","IdyCv","mask2dCu","mask2dCv","OBCmaskCu","OBCmaskCv")
    for value in (*(grid[name] for name in metrics),surface_pressure):
        if value is not None and (value.shape[-2:]!=h.shape[-2:] or value.dtype!=h.dtype or value.device!=h.device
                or torch.broadcast_shapes(value.shape[:-2],h.shape[:-3])!=h.shape[:-3]):
            raise ValueError("Stored-slope plane allocations differ")
    scalars=("H_to_Z","H_to_RZ","m_to_H","g_Earth","Rho0","H_subroundoff")
    for value in (*(grid[name] for name in scalars),dt,kappa_smooth,visbeck_slope_max):
        if value.ndim!=0 or value.dtype!=h.dtype or value.device!=h.device:
            raise ValueError("Stored-slope controls must be matching scalar tensors")
    shape=(*h.shape[:-3],h.shape[-3]+1,*h.shape[-2:])
    for value in (slope_x,slope_y):
        if value is not None and (value.shape!=shape or value.dtype!=h.dtype or value.device!=h.device):
            raise ValueError("Stored-slope histories require matching interface allocations")
    frame=(...,slice(halo-2,halo+ny+2),slice(halo-2,halo+nx+2))
    local_h=h[frame];n=h.shape[-3]
    t,s,vertical_t,vertical_s=fill_thin_layer_tracers(local_h,temperature[frame],salinity[frame],
        dt*kappa_smooth,grid["m_to_H"],grid["H_subroundoff"],larger_h_denom=False,return_differences=True)
    zero=torch.zeros_like(local_h[...,0,:,:])
    heights=[-grid["bathyT"][frame]+zero]
    for k in range(n-1,-1,-1):
        heights.append(heights[-1]+grid["H_to_Z"]*local_h[...,k,:,:])
    e=torch.stack(heights[::-1],dim=-3)
    pressure=[zero if surface_pressure is None else surface_pressure[frame]+zero]
    for k in range(n):
        pressure.append(pressure[-1]+(grid["g_Earth"]*grid["H_to_RZ"])*local_h[...,k,:,:])
    pressure=torch.stack(pressure,dim=-3)
    # The source guard is about 1e-30; its squared weights need binary64 range.
    weight_dtype=torch.float64 if h.dtype==torch.float32 else h.dtype
    tiny=grid["H_subroundoff"].to(weight_dtype).reshape(1);tiny_squared=tiny**2

    def neutral(u,history):
        near=(...,slice(1,ny+3),slice(0,nx+3)) if u else (...,slice(0,ny+3),slice(1,nx+3))
        far=(...,slice(1,ny+3),slice(1,nx+4)) if u else (...,slice(1,ny+4),slice(1,nx+3))
        region=(...,slice(halo-1,halo+ny+1),slice(halo-2,halo+nx+1)) if u else (...,slice(halo-2,halo+ny+1),slice(halo-1,halo+nx+1))
        hn,hf,tn,tf,sn,sf,en,ef,pn,pf=(value[side] for value in (local_h,t,s,e,pressure) for side in (near,far))
        ta,tb=(tn[...,:-1,:,:],tf[...,:-1,:,:]),(tn[...,1:,:,:],tf[...,1:,:,:])
        sa,sb=(sn[...,:-1,:,:],sf[...,:-1,:,:]),(sn[...,1:,:,:],sf[...,1:,:,:])
        face_t=.25*((tb[0]+tb[1])+(ta[0]+ta[1]))
        face_s=.25*((sb[0]+sb[1])+(sa[0]+sa[1]))
        face_p=.5*(pn[...,1:-1,:,:]+pf[...,1:-1,:,:])
        drdt,drds=wright_full_density_partials(face_t,face_s,face_p)
        horizontal_a=drdt*(ta[1]-ta[0])+drds*(sa[1]-sa[0])
        horizontal_b=drdt*(tb[1]-tb[0])+drds*(sb[1]-sb[0])
        vertical_n=drdt*vertical_t[near]+drds*vertical_s[near]
        vertical_f=drdt*vertical_t[far]+drds*vertical_s[far]
        hna,hnb=hn[...,:-1,:,:],hn[...,1:,:,:]
        hfa,hfb=hf[...,:-1,:,:],hf[...,1:,:,:]
        hg_a=hna*hfa+tiny_squared;hg_b=hnb*hfb+tiny_squared
        hg_n=hna*hnb+tiny_squared;hg_f=hfa*hfb+tiny_squared
        ha_a=.5*(hna+hfa)+tiny;ha_b=.5*(hnb+hfb)+tiny
        ha_n=.5*(hna+hnb)+tiny;ha_f=.5*(hfa+hfb)+tiny
        dz_n=ha_n*grid["H_to_Z"];dz_f=ha_f*grid["H_to_Z"]
        weight_a=hg_a*ha_b;weight_b=hg_b*ha_a
        weight_n=hg_n*(ha_f*dz_f);weight_f=hg_f*(ha_n*dz_n)
        vertical=((weight_n*vertical_n)+(weight_f*vertical_f))/((dz_n*weight_n)+(dz_f*weight_f))
        idx=grid["IdxCu" if u else "IdyCv"][region].unsqueeze(-3)
        horizontal=((weight_a*horizontal_a+weight_b*horizontal_b)/(weight_a+weight_b)
            -vertical*(en[...,1:-1,:,:]-ef[...,1:-1,:,:]))*idx
        magnitude_squared=horizontal**2+vertical**2
        positive=magnitude_squared>0.
        slope=torch.where(positive,horizontal/torch.sqrt(torch.where(positive,magnitude_squared,torch.ones_like(magnitude_squared))),torch.zeros_like(horizontal))
        mask=grid["mask2dCu" if u else "mask2dCv"][region].unsqueeze(-3)
        n2=(grid["g_Earth"]/grid["Rho0"])*vertical*mask
        slopes=torch.zeros(shape,dtype=h.dtype,device=h.device) if history is None else history.clone()
        slopes[(...,slice(1,n),*region[-2:])]=slope
        stratification=torch.zeros_like(slopes)
        stratification[(...,slice(1,n),*region[-2:])]=n2
        h4=torch.zeros_like(slopes)
        h4[(...,slice(1,n),*region[-2:])]=mask*((hnb*hfb)*(hna*hfa))
        return slopes,stratification,h4

    sx,n2u,h4u=neutral(True,slope_x)
    sy,n2v,h4v=neutral(False,slope_y)
    cap_squared=visbeck_slope_max**2

    def eady(u):
        region=(...,slice(halo,halo+ny),slice(halo-1,halo+nx)) if u else (...,slice(halo-1,halo+ny),slice(halo,halo+nx))
        near=(...,slice(halo,halo+ny),slice(halo-1,halo+nx)) if u else (...,slice(halo-1,halo+ny),slice(halo,halo+nx))
        far=(...,slice(halo,halo+ny),slice(halo,halo+nx+1)) if u else (...,slice(halo,halo+ny+1),slice(halo,halo+nx))
        hn,hf=h[near],h[far]
        direct=(sx if u else sy)[region];perpendicular=sy if u else sx
        weights=h4v if u else h4u
        # The four transverse faces retain the source's rotationally paired sum.
        se=(...,slice(halo-1,halo+ny-1),slice(halo,halo+nx+1)) if u else (...,slice(halo-1,halo+ny),slice(halo,halo+nx))
        nw=(...,slice(halo,halo+ny),slice(halo-1,halo+nx)) if u else (...,slice(halo,halo+ny+1),slice(halo-1,halo+nx-1))
        ne=(...,slice(halo,halo+ny),slice(halo,halo+nx+1)) if u else (...,slice(halo,halo+ny+1),slice(halo,halo+nx))
        sw=(...,slice(halo-1,halo+ny-1),slice(halo-1,halo+nx)) if u else (...,slice(halo-1,halo+ny),slice(halo-1,halo+nx-1))
        total=torch.zeros_like(hn[...,0,:,:]);depth=torch.zeros_like(total)
        for k in range(1,n):
            down=_positive_root(hn[...,k,:,:]*hf[...,k,:,:])
            up=_positive_root(hn[...,k-1,:,:]*hf[...,k-1,:,:])
            geometric=_positive_root(down*up)
            wse,wnw,wne,wsw=(weights[side][...,k,:,:] for side in (se,nw,ne,sw))
            sse,snw,sne,ssw=(perpendicular[side][...,k,:,:]**2 for side in (se,nw,ne,sw))
            squared=direct[...,k,:,:]**2+(((wnw*snw)+(wse*sse))+((wne*sne)+(wsw*ssw)))/(((wse+wnw)+(wne+wsw))+tiny**4) if u else \
                direct[...,k,:,:]**2+(((wse*sse)+(wnw*snw))+((wne*sne)+(wsw*ssw)))/(((wse+wnw)+(wne+wsw))+tiny**4)
            squared=squared.to(h.dtype)
            denominator=torch.where(cap_squared>0.,squared+cap_squared,torch.ones_like(squared))
            squared=torch.where(cap_squared>0.,(squared*cap_squared)/denominator,squared)
            stratification=torch.maximum((n2u if u else n2v)[region][...,k,:,:],torch.zeros_like(squared))
            total=total+_positive_root(squared*stratification)*geometric
            depth=depth+geometric
        denominator=torch.where(depth>0.,depth,torch.ones_like(depth))
        rate=torch.where(depth>0.,(grid["OBCmaskCu" if u else "OBCmaskCv"][region]*total)/denominator,torch.zeros_like(total))
        result=torch.zeros_like(h[...,0,:,:]);result[region]=rate
        return result

    return {"slope_x":sx,"slope_y":sy,"N2_u":n2u,"N2_v":n2v,"SN_u":eady(True),"SN_v":eady(False)}
