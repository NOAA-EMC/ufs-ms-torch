"""Selected Boussinesq set_diffusivity column operations, MOM6 db16644c.

Henyey background, Polzin internal-tide dissipation, and either the law-of-the-wall
BBL (USE_LOTW_BBL_DIFFUSIVITY) or the drag-driven BBL of add_drag_diffusivity with
the non-simple find_TKE_to_Kd. See SOURCE_NOTICE.md. Inputs have physical
(..., layer, y, x) allocations.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .bottom_boundary import _sqrt
from .eos_partials import wright_full_density_partials
from .gm_flux import fill_thin_layer_tracers
from .regions import primal_region


# Static set_diffusivity selections: USE_LOTW_BBL_DIFFUSIVITY, BBL_MIXING_AS_MAX, SIMPLE_TKE_TO_KD.
OPTIONS=dict(lotw_bbl=True,bbl_mixing_as_max=False,simple_tke_to_kd=True)
# Implemented combinations: the law-of-the-wall BBL (any internal-tide setting) and the
# original drag BBL with the non-simple TKE_to_Kd, as maximum, without internal tides.
IMPLEMENTED=(dict(lotw_bbl=True,bbl_mixing_as_max=False,simple_tke_to_kd=True),
    dict(lotw_bbl=False,bbl_mixing_as_max=True,simple_tke_to_kd=False))


def _divide(numerator, denominator, active):
    return numerator/torch.where(active, denominator, torch.ones_like(denominator))


def stratification(h, temperature, salinity, filled_t, filled_s, pressure, mask, h_amp, controls):
    """find_N2, including roughness-averaged bottom stratification."""
    nz=h.shape[-3];zero=torch.zeros_like(mask)
    pres=pressure;filtered=[zero];unfiltered=[zero]
    for k in range(1,nz):
        pres=pres+(controls["g_Earth"]*controls["H_to_RZ"])*h[...,k-1,:,:]
        dt,ds=wright_full_density_partials(.5*(filled_t[...,k,:,:]+filled_t[...,k-1,:,:]),
            .5*(filled_s[...,k,:,:]+filled_s[...,k-1,:,:]),pres)
        filtered.append(torch.clamp_min(dt*(filled_t[...,k,:,:]-filled_t[...,k-1,:,:])+
            ds*(filled_s[...,k,:,:]-filled_s[...,k-1,:,:]),0.))
        unfiltered.append(torch.clamp_min(dt*(temperature[...,k,:,:]-temperature[...,k-1,:,:])+
            ds*(salinity[...,k,:,:]-salinity[...,k-1,:,:]),0.))
    filtered.append(zero);unfiltered.append(zero)
    grav=controls["g_Earth_Z_T2"]/controls["H_to_RZ"];tiny=controls["H_subroundoff"]
    layer=[grav*.5*(filtered[k]+filtered[k+1])/(h[...,k,:,:]+tiny) for k in range(nz)]
    interface=[zero]+[grav*filtered[k]/(.5*(h[...,k-1,:,:]+h[...,k,:,:]+tiny))
        for k in range(1,nz)]+[zero]
    dz=h*controls["H_to_Z"];height=.5*dz[...,-1,:,:];hb=zero;drho=zero;active=mask>0.
    for k in range(nz-1,0,-1):
        new_height=height+.5*(dz[...,k,:,:]+dz[...,k-1,:,:])
        height=torch.where(active,new_height,height)
        hb=torch.where(active,hb+.5*(h[...,k,:,:]+h[...,k-1,:,:]),hb)
        drho=torch.where(active,drho+filtered[k],drho)
        stop=active&(height>h_amp)
        if k>1:
            hb=torch.where(stop,hb+.5*(h[...,k-1,:,:]+h[...,k-2,:,:]),hb)
            drho=torch.where(stop,drho+filtered[k-1],drho)
        active=active&~stop
    bottom=torch.where(hb>0.,_divide(grav*drho,hb,hb>0.),zero)
    active=mask>0.;height=.5*dz[...,-1,:,:]
    for k in range(nz-1,0,-1):
        height=torch.where(active,height+.5*(dz[...,k,:,:]+dz[...,k-1,:,:]),height)
        interface[k]=torch.where(active,bottom,interface[k])
        if k>1:layer[k-1]=torch.where(active,bottom,layer[k-1])
        stop=active&(height>h_amp)
        if k>1:interface[k-1]=torch.where(stop,bottom,interface[k-1])
        active=active&~stop
    return dict(dRho_int=torch.stack(unfiltered,-3),N2_lay=torch.stack(layer,-3),
        N2_int=torch.stack(interface,-3),N2_bot=bottom)


def henyey_background(latitude, nz, controls):
    """Original non-Intel invcosh expression and selected uniform profiles."""
    def invcosh(x):return torch.log(x+_sqrt(x*x-1.))
    factor=2./invcosh(controls["HENYEY_N0_2OMEGA"]*2.)
    sinlat=torch.abs(torch.sin(latitude*(0.7853981633974483/45.)))
    sinlat=torch.where(latitude.abs()>controls["HENYEY_MAX_LAT"],torch.full_like(sinlat,1e-10),sinlat)
    surface=torch.maximum(controls["KD_MIN"],controls["KD"]*((sinlat*
        invcosh(controls["HENYEY_N0_2OMEGA"]/torch.clamp_min(sinlat,1e-10)))*factor))
    layers=surface.unsqueeze(-3).expand(*surface.shape[:-2],nz,*surface.shape[-2:])
    zero=torch.zeros_like(surface)
    interfaces=torch.stack([zero]+[.5*(surface+surface) for _ in range(nz-1)]+[zero],-3)
    return dict(Kd_lay=layers,Kd_int=interfaces,Kv_bkgnd=interfaces*controls["PRANDTL_BKGND"])


def tidal_constructor(roughness, amplitude, bathymetry, mask, controls):
    """Selected post-file tidal_mixing_init coefficients in model units."""
    depth=bathymetry+controls["Z_ref"]
    permitted=torch.where(depth<controls["MIN_ZBOT_ITIDES"],torch.zeros_like(mask),torch.ones_like(mask))
    tideamp=amplitude*permitted*mask
    bound=controls["FRACTIONAL_ROUGHNESS_MAX"]
    h2=torch.where(bound>=0.,torch.minimum((bound*depth).square(),roughness),roughness)
    fixed=((((.5*controls["KAPPA_H2_FACTOR"])*controls["H_to_RZ"])*controls["KAPPA_ITIDES"])*h2)*tideamp*tideamp
    return dict(h2=h2,tideamp=tideamp,TKE_itidal=fixed,h_amp=_sqrt(h2))


def polzin_tidal(dz, n2_layer, n2_bottom, kd_layer, kd_interface, tidal, controls):
    """Selected add_int_tide_diffusivity, answer_date 20250818, no lee waves."""
    nz=dz.shape[-3];zero=torch.zeros_like(n2_bottom);depth=zero;mean=zero
    for k in range(nz):
        depth=depth+dz[...,k,:,:]
        mean=mean+n2_layer[...,k,:,:]*dz[...,k,:,:]
    mean=mean/(depth+controls["dZ_subroundoff"])
    nb=_sqrt(n2_bottom)
    numerator=((controls["POLZIN_DECAY_SCALE_FACTOR"]*controls["NU_POLZIN"])*
        controls["NBOTREF_POLZIN"].square())*tidal["tideamp"]
    denominator=((controls["KAPPA_ITIDES"].square()*tidal["h2"])*nb)*mean
    limited=(tidal["tideamp"]>0.)&(numerator<denominator*controls["POLZIN_SCALE_MAX_FACTOR"]*depth)
    scale=torch.where(limited,_divide(numerator,denominator,limited),controls["POLZIN_SCALE_MAX_FACTOR"]*depth)
    valid=scale<1e14*depth
    inverse=torch.where(valid,_divide(scale,depth,valid)+1.,zero)
    valid=dz[...,-1,:,:]*n2_layer[...,-1,:,:]<mean*(1e14*depth)
    height=torch.where(valid,_divide(dz[...,-1,:,:]*n2_layer[...,-1,:,:],mean,valid),zero)
    source=torch.minimum(controls["Z_to_H"]*tidal["TKE_itidal"]*nb,controls["TKE_ITIDE_MAX"])
    source=((controls["RZ_to_H"]*controls["MU_ITIDES"])*controls["GAMMA_ITIDES"])*source
    remaining=inverse*source
    layer=list(kd_layer.unbind(-3));interface=list(kd_interface.unbind(-3))
    added=[zero for _ in range(nz)]
    omega2=controls["OMEGA"].square()
    for k in range(nz-2,0,-1):
        h_n2=dz[...,k,:,:]*(n2_layer[...,k,:,:]+omega2)
        maximum=h_n2*controls["KD_MAX"];active=maximum>0.
        valid=dz[...,k,:,:]*n2_layer[...,k,:,:]<(1e14*depth)*mean
        height=torch.where(active&valid,height+_divide(dz[...,k,:,:]*n2_layer[...,k,:,:],mean,valid),height)
        fraction=_divide(inverse*scale,scale+height,active)
        energy=remaining-source*fraction
        limited=energy>maximum
        energy=torch.where(limited,_divide(maximum,energy,limited)*energy,energy)
        remaining=torch.where(active,remaining-energy,remaining)
        conversion=torch.where(h_n2>0.,_divide(torch.ones_like(h_n2),h_n2,h_n2>0.),zero)
        increment=conversion*((energy+zero)+zero)
        increment=torch.where(controls["KD_MAX"]>=0.,torch.minimum(increment,controls["KD_MAX"]),increment)
        increment=torch.where(active,increment,zero);added[k]=increment
        layer[k]=layer[k]+increment
        interface[k]=interface[k]+.5*increment
        interface[k+1]=interface[k+1]+.5*increment
    return dict(Kd_lay=torch.stack(layer,-3),Kd_int=torch.stack(interface,-3),
        Kd_itidal_lay=torch.stack(added,-3),N2_meanz=mean,Polzin_decay_scale_scaled=scale)


def density_ratios(g_prime, nz):
    """set_density_ratios without a bulk mixed layer, Boussinesq: ds_dsp1 of layers 2..nz-1.

    Returns {port layer index: ratio}; the ratios do not depend on the column.
    """
    one=torch.ones_like(g_prime[0])
    return {k:torch.where(g_prime[k+1]!=0.,_divide(g_prime[k],g_prime[k+1],g_prime[k+1]!=0.),one)
        for k in range(1,nz-1)}


def find_tke_to_kd(h, drho_int, mask, controls):
    """Non-simple find_TKE_to_Kd without a bulk mixed layer (kb=1) or SpV_avg, answer_date >= 20190101."""
    nz=h.shape[-3];zero=torch.zeros_like(mask);dz=h*controls["H_to_Z"];angstrom=controls["Angstrom_H"]
    ratio=density_ratios(controls["g_prime"],nz)
    inverse={k:1./ratio[k] for k in range(1,nz-1)};inverse[nz-1]=torch.zeros_like(controls["g_prime"][0])
    entrain=[zero for _ in range(nz)];total=h[...,0,:,:]-angstrom
    for k in range(1,nz-1):
        entrain[k]=ratio[k]*(entrain[k-1]+total)
        total=total+(h[...,k,:,:]-angstrom)
    total=h[...,nz-1,:,:]-angstrom;wet=mask>0.
    for k in range(nz-2,0,-1):
        entrain[k]=torch.where(wet,torch.minimum(entrain[k],inverse[k+1]*entrain[k+1]+total),entrain[k])
        total=total+(h[...,k,:,:]-angstrom)
    inverse_dt=1./controls["dt"];g_rho0=controls["g_Earth_Z_T2"]/controls["Rho0"]
    g_irho0=controls["H_to_Z"]*g_rho0;omega2=controls["OMEGA"].square()
    maximum=[zero for _ in range(nz)];conversion=[zero for _ in range(nz)]
    for k in range(1,nz-1):
        dh_max=entrain[k]*(1.+inverse[k])
        drho_layer=.5*torch.clamp_min(drho_int[...,k,:,:]+drho_int[...,k+1,:,:],0.)
        maximum[k]=inverse_dt*(g_irho0*(.5*torch.clamp_min(drho_int[...,k+1,:,:]+inverse[k]*drho_int[...,k,:,:],0.)))*\
            ((h[...,k,:,:]+dh_max)*entrain[k])
        conversion[k]=1./(g_rho0*drho_layer+omega2*(dz[...,k,:,:]+controls["dZ_subroundoff"]))
    return dict(maxTKE=torch.stack(maximum,-3),TKE_to_Kd=torch.stack(conversion,-3))


def drag_bottom(h, kd_layer, kd_interface, max_tke, tke_to_kd, ustar_bbl, mean_ke_loss, coriolis, mask,
                controls, *, rayleigh_energy=None, ustar_tidal=None, tidal_dissipation=None, halo=4):
    """add_drag_diffusivity with BBL_MIXING_AS_MAX, no bulk mixed layer (kb=1), no SpV_avg and
    DRAG_DIFFUSIVITY_ANSWER_DATE > 20250301. KD_MAX < 0 disables the increment cap."""
    nz=h.shape[-3];zero=torch.zeros_like(ustar_bbl)
    ny,nx=zero.shape[-2:];j,i=halo,halo;c=coriolis;rlay=controls["Rlay"]
    absf=.25*((c[...,j-1:j+ny-1,i-1:i+nx-1].abs()+c[...,j:j+ny,i:i+nx].abs())+
        (c[...,j:j+ny,i-1:i+nx-1].abs()+c[...,j-1:j+ny-1,i:i+nx].abs()))
    ustar=ustar_bbl
    if ustar_tidal is not None:ustar=ustar+controls["Z_to_H"]*ustar_tidal
    half_default=.5*(1./controls["BBL_MIXING_MAX_DECAY"])
    active=(ustar>0.)&(absf>half_default*ustar)
    decay=torch.where(active,_divide(absf,ustar,active),half_default)
    bottom_fraction=controls["BBL_EFFIC"]*torch.exp(-decay*h[...,-1,:,:])
    tke=bottom_fraction*mean_ke_loss
    if tidal_dissipation is not None:tke=tke+tidal_dissipation*controls["RZ_to_H"]*bottom_fraction
    supported=(controls["H_to_RZ"]/controls["g_Earth_Z_T2"])*400.*(ustar*ustar)
    total=h[...,-1,:,:];weighted=rlay[-1]*h[...,-1,:,:];top=zero+rlay[0];searching=mask>0.
    for k in range(nz-2,0,-1):
        total=total+h[...,k,:,:];weighted=weighted+rlay[k]*h[...,k,:,:]
        found=searching&(total*rlay[k-1]<=weighted-supported)
        top=torch.where(found,_divide(weighted-supported,total,found),top)
        searching=searching&~found
    rint=[None]+[.5*(rlay[k-1]+rlay[k]) for k in range(1,nz)]
    layer=list(kd_layer.unbind(-3));interface=list(kd_interface.unbind(-3));added=[zero]*(nz+1)
    alive=mask>0.;cap=controls["KD_MAX"]
    for k in range(nz-2,0,-1):
        tke=torch.where(alive,tke*torch.exp(-decay*(h[...,k,:,:]+h[...,k+1,:,:])),tke)
        working=alive&(max_tke[...,k,:,:]>0.)
        upper=rint[k]<=top;drl=rint[k+1]-rint[k];drbot=rint[k+1]-top
        shaped=_divide((tke*drl)*((3.*drbot)*(rint[k]-top)+drl*drl),(drbot*drbot)*drbot,~upper)
        to_layer=torch.where(tke>0.,torch.where(upper,tke,shaped),zero)
        ray=zero if rayleigh_energy is None else rayleigh_energy[...,k,:,:]
        forcing=working&(to_layer+ray>0.)
        to_layer=torch.where(forcing&(to_layer+ray>max_tke[...,k,:,:]),max_tke[...,k,:,:]-ray,to_layer)
        tke=torch.where(forcing,tke-to_layer,tke)
        target=(to_layer+ray)*tke_to_kd[...,k,:,:]
        raised=forcing&(layer[k]<target)
        delta=target-layer[k];limited=(cap>=0.)&(delta>cap)
        delta=torch.where(limited,cap,delta)
        layer[k]=torch.where(raised,torch.where(limited,layer[k]+delta,target),layer[k])
        interface[k]=torch.where(raised,interface[k]+.5*delta,interface[k])
        interface[k+1]=torch.where(raised,interface[k+1]+.5*delta,interface[k+1])
        added[k]=torch.where(raised,added[k]+.5*delta,added[k])
        added[k+1]=torch.where(raised,added[k+1]+.5*delta,added[k+1])
        alive=alive&~(working&(tke<=0.)&(ray==0.))
    return dict(Kd_lay=torch.stack(layer,-3),Kd_int=torch.stack(interface,-3),Kd_BBL=torch.stack(added,-3))


def lotw_bottom(h, n2_interface, kd_layer, kd_interface, ustar_bbl, mean_ke_loss, coriolis,
                controls, *, rayleigh_energy=None, ustar_tidal=None, tidal_dissipation=None, halo=4):
    """Selected add_LOTW_BBL_diffusivity with optional associated forcing owners."""
    nz=h.shape[-3];zero=torch.zeros_like(ustar_bbl);dz=h*controls["H_to_Z"]
    ny,nx=zero.shape[-2:];j,i=halo,halo
    c=coriolis
    absf=.25*((c[...,j-1:j+ny-1,i-1:i+nx-1].abs()+c[...,j:j+ny,i:i+nx].abs())+
        (c[...,j:j+ny,i-1:i+nx-1].abs()+c[...,j-1:j+ny-1,i:i+nx].abs()))
    ustar2=ustar_bbl.square();ustar=ustar_bbl
    if ustar_tidal is not None:ustar=ustar+controls["Z_to_H"]*ustar_tidal
    default=1./controls["BBL_MIXING_MAX_DECAY"]
    active=(ustar>0.)&(absf>default*ustar)
    decay=torch.where(active,_divide(absf,ustar,active),default)
    loss=mean_ke_loss
    if tidal_dissipation is not None:loss=loss+tidal_dissipation*controls["RZ_to_H"]
    # The source tests remaining > 0 even below the FP32 exponent range.
    remaining=(controls["BBL_EFFIC"]*loss).to(torch.float64) if h.dtype==torch.float32 else controls["BBL_EFFIC"]*loss
    above=[zero+controls["dZ_subroundoff"]]
    for k in range(nz):above.append(above[-1]+dz[...,k,:,:])
    ustar_depth=ustar*above[-1];height=zero;thickness=zero;lower=zero
    layer=list(kd_layer.unbind(-3));interface=list(kd_interface.unbind(-3));added=[zero]*(nz+1)
    for k in range(nz-1,0,-1):
        spacing=.5*(dz[...,k-1,:,:]+dz[...,k,:,:])
        if rayleigh_energy is not None:remaining=remaining+rayleigh_energy[...,k,:,:]
        argument=-decay*h[...,k,:,:]
        remaining=torch.exp(argument.to(remaining.dtype))*remaining
        height=height+dz[...,k,:,:];thickness=thickness+h[...,k,:,:];distance=above[k]
        denominator=ustar_depth+absf*(thickness*distance);active=denominator!=0.
        wall=torch.where(active,_divide((controls["VON_KARMAN_BBL"]*ustar2)*(height*distance),denominator,active),zero)
        power=wall*spacing*torch.maximum(n2_interface[...,k,:,:],controls["OMEGA"].square())
        positive=power>0.;consumed=torch.where(positive,torch.minimum(power,remaining),zero)
        wall=torch.where(positive,_divide(consumed,power,positive)*wall,
            torch.where(remaining>0.,controls["KD_MAX"],zero))
        remaining=remaining-consumed
        wall=wall.to(h.dtype)
        interface[k]=interface[k]+wall;layer[k]=layer[k]+.5*(wall+lower)
        lower=wall;added[k]=wall
    return dict(Kd_lay=torch.stack(layer,-3),Kd_int=torch.stack(interface,-3),Kd_BBL=torch.stack(added,-3))


def rayleigh_mixing_energy(u, v, ray_u, ray_v, grid, efficiency, *, halo=4):
    """Source-ordered slope-drag energy added in the LOTW upward loop."""
    ny,nx=u.shape[-2]-2*halo,u.shape[-1]-2*halo;j,i=halo,halo
    def center(x):return x[...,j:j+ny,i:i+nx]
    def west(x):return x[...,j:j+ny,i-1:i+nx-1]
    def south(x):return x[...,j-1:j+ny-1,i:i+nx]
    zonal=west(grid["areaCu"])*west(ray_u)*west(u).square()+center(grid["areaCu"])*center(ray_u)*center(u).square()
    meridional=south(grid["areaCv"])*south(ray_v)*south(v).square()+center(grid["areaCv"])*center(ray_v)*center(v).square()
    return (.5*efficiency)*center(grid["IareaT"])*(zonal+meridional)


def check_options(options, internal_tides):
    """Reject unported set_diffusivity BBL selections before numerics."""
    options={**OPTIONS,**(options or {})}
    if set(options)!=set(OPTIONS) or options not in IMPLEMENTED or (internal_tides and not options["simple_tke_to_kd"]):
        raise NotImplementedError("Unselected set_diffusivity BBL options: "+str(options))
    return options


@primal_region
def after_shear(h, temperature, salinity, pressure, mask, latitude, shear, tidal, bottom, controls, options=None):
    """Remaining selected set_diffusivity calls after calculate_kappa_shear.

    options are the static BBL selections of OPTIONS; IMPLEMENTED lists the supported ones.
    """
    options=check_options(options,tidal is not None)
    filled=fill_thin_layer_tracers(h,temperature,salinity,controls["KD_SMOOTH"]*controls["dt"],
        controls["m_to_H"],controls["H_subroundoff"],larger_h_denom=True)
    # INT_TIDE_DISSIPATION=False (tidal None): tidal_mixing_h_amp is zero and no tidal diffusivity is added.
    h_amp=torch.zeros_like(mask) if tidal is None else tidal["h_amp"]
    n2=stratification(h,temperature,salinity,*filled,pressure,mask,h_amp,controls)
    background=henyey_background(latitude,h.shape[-3],controls)
    kappa=shear["Kd_shear"];layer=background["Kd_lay"]+.5*(kappa[...,:-1,:,:]+kappa[...,1:,:,:])
    zero=torch.zeros_like(mask)
    interface=torch.cat((kappa[...,:1,:,:],kappa[...,1:-1,:,:]+.5*(background["Kd_lay"][...,:-1,:,:]+
        background["Kd_lay"][...,1:,:,:]),zero.unsqueeze(-3)),-3)
    tidal_out=dict(Kd_lay=layer,Kd_int=interface,Kd_itidal_lay=torch.zeros_like(layer)) if tidal is None else \
        polzin_tidal(h*controls["H_to_Z"],n2["N2_lay"],n2["N2_bot"],layer,interface,tidal,controls)
    forcing=dict(rayleigh_energy=bottom.get("rayleigh_energy"),ustar_tidal=bottom.get("ustar_tidal"),
        tidal_dissipation=bottom.get("BBL_tidal_dis"))
    if options["lotw_bbl"]:
        out=lotw_bottom(h,n2["N2_int"],tidal_out["Kd_lay"],tidal_out["Kd_int"],
            bottom["ustar_BBL"],bottom["BBL_meanKE_loss"],bottom["CoriolisBu"],controls,**forcing)
    else:
        energy=find_tke_to_kd(h,n2["dRho_int"],mask,controls)
        out=drag_bottom(h,tidal_out["Kd_lay"],tidal_out["Kd_int"],energy["maxTKE"],energy["TKE_to_Kd"],
            bottom["ustar_BBL"],bottom["BBL_meanKE_loss"],bottom["CoriolisBu"],mask,controls,**forcing)
    return {**n2,**out,"T_f":filled[0],"S_f":filled[1],"Kv_slow":background["Kv_bkgnd"]+controls["KV"],
        "Kv_bkgnd":background["Kv_bkgnd"],"Kd_itidal_lay":tidal_out["Kd_itidal_lay"]}
