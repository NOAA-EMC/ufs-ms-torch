"""Selected stored-slope, Boussinesq MOM6 thickness_diffuse_full path.

Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .eos_partials import wright_full_density_partials
from .legacy_mixing import tridiag_ts_eulerian, _EulerianDifference
from .regions import apply,primal_region


class _ThinLayerEntrainment(torch.autograd.Function):
    """Source-rounded quotient with factored FP32 variational products."""

    generate_vmap_rule=True

    @staticmethod
    def forward(numerator,denominator):
        return numerator/denominator

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs,output)
        ctx.save_for_forward(*inputs,output)

    @staticmethod
    def backward(ctx,gradient):
        numerator,denominator,quotient=ctx.saved_tensors
        scaled=gradient/denominator
        return scaled.sum_to_size(numerator.shape),-scaled*quotient

    @staticmethod
    def jvp(ctx,numerator_dot,denominator_dot):
        numerator,denominator,quotient=ctx.saved_tensors
        return numerator_dot/denominator-(denominator_dot/denominator)*quotient


torch.compiler.allow_in_graph(_ThinLayerEntrainment)


class _MassFraction(torch.autograd.Function):
    """h_frac = h_avail/h_avail_rsum with the source's rounding (MOM_thickness_diffuse.F90:900-903).

    Both terms carry the common area/(4*dt) factor, so the ratio does not depend on it: the
    derivatives are those of the unscaled ratio, which has no area/dt gauge residual.
    Where mass is zero the fraction is zero.
    """

    generate_vmap_rule=True

    @staticmethod
    def forward(mass,cumulative,unscaled_mass,unscaled_cumulative):
        positive=mass>0.0
        return torch.where(positive,mass/torch.where(positive,cumulative,torch.ones_like(cumulative)),torch.zeros_like(mass))

    @staticmethod
    def setup_context(ctx,inputs,output):
        mass,_,unscaled_mass,unscaled_cumulative=inputs
        ctx.save_for_backward(mass,unscaled_mass,unscaled_cumulative)
        ctx.save_for_forward(mass,unscaled_mass,unscaled_cumulative)

    @staticmethod
    def _parts(mass,unscaled_mass,unscaled_cumulative):
        positive=mass>0.0
        inverse=torch.where(positive,1.0/torch.where(positive,unscaled_cumulative,torch.ones_like(unscaled_cumulative)),
                            torch.zeros_like(mass))
        return inverse,-(unscaled_mass*inverse)*inverse

    @staticmethod
    def backward(ctx,gradient):
        mass,unscaled_mass,unscaled_cumulative=ctx.saved_tensors
        d_mass,d_cumulative=_MassFraction._parts(mass,unscaled_mass,unscaled_cumulative)
        return None,None,gradient*d_mass,gradient*d_cumulative

    @staticmethod
    def jvp(ctx,mass_dot,cumulative_dot,unscaled_mass_dot,unscaled_cumulative_dot):
        mass,unscaled_mass,unscaled_cumulative=ctx.saved_tensors
        d_mass,d_cumulative=_MassFraction._parts(mass,unscaled_mass,unscaled_cumulative)
        return d_mass*unscaled_mass_dot+d_cumulative*unscaled_cumulative_dot


torch.compiler.allow_in_graph(_MassFraction)


@primal_region
def fill_thin_layer_tracers(h, temperature, salinity, kappa_dt, m_to_h, h_neglect,
                            *, larger_h_denom=True, return_differences=False):
    """Native vert_fill_TS over supplied columns, with a static denominator selection.

    Inputs use (..., layer, y, x) axes. Require nonnegative model-H thickness,
    at least two layers, and positive H_subroundoff. Scalars use model units.
    The inactive nonpositive-kappa branch returns unchanged tracer values.
    No derivative across the zero-kappa selection is claimed.
    """
    if not isinstance(larger_h_denom,bool):
        raise ValueError("Thin-layer denominator selection must be a static Boolean")
    if h.ndim < 3 or h.shape[-3] < 2:
        raise ValueError("Thin-layer filling requires at least two layers")
    for value in (h, temperature, salinity):
        if value.shape != h.shape or value.dtype != MODEL_DTYPE or value.device != h.device:
            raise ValueError("Thin-layer filling requires matching FP64 allocations")
    for value in (kappa_dt, m_to_h, h_neglect):
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Thin-layer filling requires matching scalar tensor controls")
    kap = (2.0*kappa_dt)*m_to_h
    active = kap > 0.0
    safe_kap = torch.where(active, kap, torch.ones_like(kap))
    h0 = 1.0e-16*torch.sqrt(0.5*safe_kap) if larger_h_denom else h_neglect
    layers = h.shape[-3]
    divide=(lambda a,b:apply(_ThinLayerEntrainment,a,b)) if h.dtype==torch.float32 else torch.div
    ent = [divide(safe_kap,(h[...,k-1,:,:]+h[...,k,:,:])+h0) for k in range(1,layers)]
    # vert_fill_TS has the same factors and zero exterior entrainment.
    zero=torch.zeros_like(h[...,:1,:,:])
    interfaces=torch.cat((zero,torch.stack(ent,dim=-3),zero),dim=-3)
    t,s=tridiag_ts_eulerian(h,interfaces,temperature,salinity,h_neglect)
    if return_differences:
        differences=tuple(torch.where(active,apply(_EulerianDifference,h,interfaces,q,h_neglect),
            q[...,1:,:,:]-q[...,:-1,:,:]) for q in (temperature,salinity))
        return torch.where(active,t,temperature),torch.where(active,s,salinity),*differences
    return torch.where(active,t,temperature),torch.where(active,s,salinity)


def _wide(x):
    """x in binary64 (a no-op for binary64 state)."""
    return x.to(torch.float64)


@primal_region
def thickness_diffusive_fluxes(h, temperature, salinity, kh_u, kh_v, slope_u, slope_v,
                               grid, dt, kappa_smooth, slope_max, meke_gm_source,
                               *, surface_pressure=None, halo=4):
    """Compute selected GM fluxes and MEKE work from live stored slopes/Kh.

    Layer arrays use (..., layer, y, x), interface arrays have layer+1 entries.
    Grid fields: bathyT, areaT, IareaT, dy_Cu, dx_Cv, IdxCu, IdyCv; scalar
    tensors: H_to_Z, Z_to_H, H_to_RZ, m_to_H, g_Earth, H_subroundoff,
    dZ_subroundoff and Angstrom_H. dt, kappa_smooth and slope_max use model
    units. Require positive dt/slope_max, finite inputs and nonnegative h/Kh/areaT.
    Surface pressure and MEKE source use matching tracer-plane allocations.

    This specializes WRIGHT_FULL, nkml=0, supplied stored slopes, no FGNV,
    Stanley, detangling, SpV, GM-work bug, alternate GM source or stochastic
    work. It does not construct coefficients/slopes or reset MEKE source.
    Return uhD/vhD with zero undefined outer regions, GM_work and updated
    MEKE_GM_src. Only physical faces/center work have native defined values.
    No derivative across limiter ties or bottom-contact changes is claimed.
    """
    if not isinstance(halo,int) or isinstance(halo,bool) or halo < 1:
        raise ValueError("GM fluxes require a static positive halo width")
    if h.ndim < 3 or h.shape[-3] < 2 or h.dtype != MODEL_DTYPE:
        raise ValueError("GM fluxes require FP64 layer/y/x allocations with at least two layers")
    ny,nx = h.shape[-2]-2*halo,h.shape[-1]-2*halo
    if ny < 1 or nx < 1:
        raise ValueError("GM fluxes require a nonempty physical grid")
    for value in (temperature,salinity):
        if value.shape != h.shape or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("GM thermodynamic allocations differ")
    interface_shape = (*h.shape[:-3],h.shape[-3]+1,*h.shape[-2:])
    for value in (kh_u,kh_v,slope_u,slope_v):
        if value.shape != interface_shape or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("GM interface allocations differ")
    metrics = ("bathyT","areaT","IareaT","dy_Cu","dx_Cv","IdxCu","IdyCv")
    if meke_gm_source.shape != (*h.shape[:-3],*h.shape[-2:]):
        raise ValueError("MEKE source must have the state's complete tracer-plane shape")
    for value in (*(grid[name] for name in metrics),meke_gm_source,surface_pressure):
        if value is not None and (value.shape[-2:] != h.shape[-2:] or value.dtype != h.dtype or value.device != h.device
                or torch.broadcast_shapes(value.shape[:-2],h.shape[:-3]) != h.shape[:-3]):
            raise ValueError("GM plane allocation differs from the state")
    scalars = ("H_to_Z","Z_to_H","H_to_RZ","m_to_H","g_Earth","H_subroundoff","dZ_subroundoff","Angstrom_H")
    for value in (*(grid[name] for name in scalars),dt,kappa_smooth,slope_max):
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("GM controls must be matching scalar tensors")
    frame = (...,slice(halo-1,halo+ny+1),slice(halo-1,halo+nx+1))
    local_h = h[frame]
    t,s = fill_thin_layer_tracers(local_h,temperature[frame],salinity[frame],
                                 kappa_smooth*dt,grid["m_to_H"],grid["H_subroundoff"])
    layers = h.shape[-3]
    zero_plane = torch.zeros_like(local_h[...,0,:,:])
    interfaces = [-grid["bathyT"][frame]+zero_plane]
    for k in range(layers-1,-1,-1):
        interfaces.append(interfaces[-1]+local_h[...,k,:,:]*grid["H_to_Z"])
    e = torch.stack(interfaces[::-1],dim=-3)
    pressure = [zero_plane if surface_pressure is None else surface_pressure[frame]+zero_plane]
    available=[]; cumulative=[zero_plane]; fraction=[]; unscaled_cumulative=zero_plane
    i4dt = 0.25/dt
    for k in range(layers):
        pressure.append(pressure[-1]+(grid["g_Earth"]*grid["H_to_RZ"])*local_h[...,k,:,:])
        mass = torch.maximum(i4dt*grid["areaT"][frame]*(local_h[...,k,:,:]-grid["Angstrom_H"]),zero_plane)
        available.append(mass)
        cumulative.append(cumulative[-1]+mass)
        # The fraction keeps the source arithmetic; its derivatives cancel the common area/(4*dt)
        # scale (_MassFraction). Available transport and its limiter bounds retain native arithmetic.
        unscaled_mass = torch.maximum(local_h[...,k,:,:]-grid["Angstrom_H"],zero_plane)
        unscaled_cumulative = unscaled_cumulative+unscaled_mass
        fraction.append(torch.ones_like(mass) if k == 0 else
                        apply(_MassFraction,mass,cumulative[-1],unscaled_mass,unscaled_cumulative))
    available,cumulative,fraction,pressure = (torch.stack(values,dim=-3) for values in (available,cumulative,fraction,pressure))
    scale = grid["g_Earth"]*grid["H_to_Z"]
    inverse_slope_squared = 1.0/(slope_max**2)

    def faces(u):
        near = (...,slice(1,ny+1),slice(0,nx+1)) if u else (...,slice(0,ny+1),slice(1,nx+1))
        far = (...,slice(1,ny+1),slice(1,nx+2)) if u else (...,slice(1,ny+2),slice(1,nx+1))
        region = (...,slice(halo,halo+ny),slice(halo-1,halo+nx)) if u else (...,slice(halo-1,halo+ny),slice(halo,halo+nx))
        en,ef = e[near],e[far]
        tn,tf,sn,sf,pn,pf = t[near],t[far],s[near],s[far],pressure[near],pressure[far]
        an,af,cn,cf,fn,ff = available[near],available[far],cumulative[near],cumulative[far],fraction[near],fraction[far]
        kh = (kh_u if u else kh_v)[region]
        stored = (slope_u if u else slope_v)[region]
        length = grid["dy_Cu" if u else "dx_Cv"][region]
        idx = grid["IdxCu" if u else "IdyCv"][region]
        total = torch.zeros_like(tn[...,0,:,:]); work = torch.zeros_like(total)
        fluxes=[]
        for k in range(layers-1,0,-1):
            face_t = 0.25*((tn[...,k,:,:]+tf[...,k,:,:])+(tn[...,k-1,:,:]+tf[...,k-1,:,:]))
            face_s = 0.25*((sn[...,k,:,:]+sf[...,k,:,:])+(sn[...,k-1,:,:]+sf[...,k-1,:,:]))
            face_p = 0.5*(pn[...,k,:,:]+pf[...,k,:,:])
            drdt,drds = wright_full_density_partials(face_t,face_s,face_p)
            horizontal = drdt*(tf[...,k,:,:]-tn[...,k,:,:])+drds*(sf[...,k,:,:]-sn[...,k,:,:])
            vertical_n = drdt*(tn[...,k,:,:]-tn[...,k-1,:,:])+drds*(sn[...,k,:,:]-sn[...,k-1,:,:])
            vertical_f = drdt*(tf[...,k,:,:]-tf[...,k-1,:,:])+drds*(sf[...,k,:,:]-sf[...,k-1,:,:])
            vertical_height = (vertical_f*ef[...,k,:,:])-(vertical_n*en[...,k,:,:])
            # FP32 guard (the FP32 reference declares Slope and dz_neglect real(8), MOM_thickness_diffuse.F90:
            # 1025-1026, 1068-1076): the slope ratio and the bottom-contact fraction and product in binary64 from
            # the binary32 operands, one rounding. In binary64 these are the source expressions unchanged.
            ratio = (_wide(stored[...,k,:,:])**2*_wide(inverse_slope_squared)).to(h.dtype)
            slope = 1.0*stored[...,k,:,:]+0.0*((ef[...,k,:,:]-en[...,k,:,:])*idx)
            preliminary = -(kh[...,k,:,:]*length)*slope
            positive = preliminary > 0.0
            donor_top = torch.where(positive,en[...,k,:,:],ef[...,k,:,:])
            donor_bottom = torch.where(positive,en[...,k+1,:,:],ef[...,k+1,:,:])
            receiving_bottom = torch.where(positive,ef[...,-1,:,:],en[...,-1,:,:])
            overlap_denominator=_wide(donor_top-donor_bottom)+_wide(grid["dZ_subroundoff"])
            if h.dtype==torch.float32:
                used=(donor_top>=receiving_bottom)&(receiving_bottom>donor_bottom)
                overlap_denominator=torch.where(used,overlap_denominator,torch.ones_like(overlap_denominator))
            fraction_above_bottom = _wide(donor_top-receiving_bottom)/overlap_denominator
            preliminary = torch.where(donor_top < receiving_bottom,torch.zeros_like(preliminary),
                                      torch.where(receiving_bottom > donor_bottom,(_wide(preliminary)*fraction_above_bottom).to(h.dtype),preliminary))
            safe = torch.where(total <= 0.0,total*(1.0-fn[...,k,:,:]),total*(1.0-ff[...,k,:,:]))
            estimate = (grid["Z_to_H"]*preliminary+ratio*safe)/(1.0+ratio)
            stream = torch.minimum(torch.maximum(estimate,-cn[...,k,:,:]),cf[...,k,:,:])
            flux = torch.maximum(torch.minimum(stream-total,an[...,k,:,:]),-af[...,k,:,:])
            total = total+flux
            heights = (en[...,k,:,:]+en[...,k+1,:,:])+(ef[...,k,:,:]+ef[...,k+1,:,:])
            work = work+scale*(total*vertical_height-(flux*horizontal)*0.25*heights)
            fluxes.append(flux)
        top_flux = -total
        drdt,drds = wright_full_density_partials(0.5*(tn[...,0,:,:]+tf[...,0,:,:]),
            0.5*(sn[...,0,:,:]+sf[...,0,:,:]),0.5*(pn[...,0,:,:]+pf[...,0,:,:]))
        horizontal = drdt*(tf[...,0,:,:]-tn[...,0,:,:])+drds*(sf[...,0,:,:]-sn[...,0,:,:])
        heights = (en[...,0,:,:]+en[...,1,:,:])+(ef[...,0,:,:]+ef[...,1,:,:])
        work = work-scale*((top_flux*horizontal)*0.25*heights)
        flux = torch.stack([top_flux,*fluxes[::-1]],dim=-3)
        padding = (halo-1,halo,halo,halo) if u else (halo,halo,halo-1,halo)
        return pad(flux,padding),work

    uh,work_u = faces(True)
    vh,work_v = faces(False)
    work = 0.5*grid["IareaT"][...,halo:halo+ny,halo:halo+nx]*(
        (work_u[...,:-1]+work_u[...,1:])+(work_v[...,:-1,:]+work_v[...,1:,:]))
    gm = meke_gm_source.clone()
    gm[...,halo:halo+ny,halo:halo+nx] = gm[...,halo:halo+ny,halo:halo+nx]+work
    return {"uhD":uh,"vhD":vh,"GM_work":pad(work,(halo,halo,halo,halo)),"MEKE_GM_src":gm}
