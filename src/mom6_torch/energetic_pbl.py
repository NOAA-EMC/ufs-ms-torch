"""Selected original-PE, OM4, additive-Langmuir energetic surface boundary layer.

MOM_energetic_PBL.F90 and MOM_intrinsic_functions.F90, db16644c.
All iteration exits are column-local tensor masks. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import contextlib
import torch
from . import _torch_compat

from .bottom_boundary import _sqrt
from .kappa_shear import _bucket
from .precision import policy_device
from .regions import apply,checkpointed,one_element as _one_element,region


# MOM6 source defaults (energetic_PBL_init); the quarter-degree MOM_input sets its own values.
DEFAULTS=dict(OMEGA=7.2921e-5,ML_OMEGA_FRAC=0.,EKMAN_SCALE_COEF=1.,VON_KARMAN_CONST=.41,
    MSTAR_CAP=-1.,MSTAR2_COEF1=.3,MSTAR2_COEF2=.085,NSTAR=.2,MSTAR_CONV_ADJ=0.,
    TKE_DECAY=2.5,EPBL_TRANSITION_SCALE=.1,EPBL_MLD_TOLERANCE=1.,EPBL_MIN_MIX_LEN=0.,
    MIX_LEN_EXPONENT=2.,WSTAR_USTAR_COEF=1.,EPBL_VEL_SCALE_FACTOR=1.,MKE_TO_TKE_EFFIC=0.,
    LT_ENHANCE_COEF=.447,LT_ENHANCE_EXP=-1.33,LT_MOD_LAC1=-.87,LT_MOD_LAC2=0.,LT_MOD_LAC3=0.,
    LT_MOD_LAC4=.95,LT_MOD_LAC5=.95,MSTAR=1.2)
# Static ePBL selections (MOM_energetic_PBL.F90:energetic_PBL_init). The quarter-degree case
# uses OM4 mstar, additive Langmuir turbulence and bisection; MOM_input_900 uses the
# source defaults: fixed MSTAR, no Langmuir term and the false-position MLD update. MOM_input_100
# uses OM4 mstar without Langmuir turbulence and no MLD iteration (one pass, unit mixing-length
# shape and the source's separate Kd expression, MOM_energetic_PBL.F90:1300-1303, 1547-1549, 3999).
OPTIONS=dict(mstar_scheme="OM4",use_lt=True,bisection=True,mld_iteration=True)
GRID_CONTROLS=("H_to_Z","Z_to_H","H_to_RZ","Rho0","g_Earth_Z_T2","H_subroundoff","dZ_subroundoff","Angstrom_Z")


def _divide(a,b,active):return a/torch.where(active,b,torch.ones_like(b))


def cuberoot(x):
    """Original normal-FP64 scaling, three Halley steps and Newton polish.

    frexp/ldexp preserve tensor AD while changing the same binary exponent as
    the source bit operations. Zero and NaN return their original value.
    Subnormal nonzero inputs are outside the selected physical range.
    """
    active=(x>0.)|(x<0.)
    mantissa,exponent=torch.frexp(torch.where(active,x.abs(),torch.ones_like(x)))
    root_exponent=torch.div(exponent-1,3,rounding_mode="floor")+1
    asx=torch.ldexp(mantissa,exponent-3*root_exponent)
    r0=.707106;r03=r0*r0*r0
    num=r0*(r03+2.*asx);den=2.*r03+asx
    for _ in range(2):
        np3=num*num*num;dp3=den*den*den
        num,den=num*(np3+2.*asx*dp3),den*(2.*np3+asx*dp3)
    root=num/den;cube=root*root*root
    root=root-(cube-asx)/(3.*(root*root))
    return torch.where(active,torch.copysign(torch.ldexp(root,root_exponent),x),x)


def langmuir_number(depth,ustar,bands_x,bands_y,wavenumbers,controls):
    """Original SURFBANDS Get_SL_Average_Band; supplied H-point band averages.

    No misalignment, LF17 or wave profile branch is selected. Band controls
    contain LA_FracHBL, LA_HBL_min, La_min, La_Stk_backgnd and Z_to_L.
    """
    d=-torch.maximum(controls["LA_FracHBL"]*depth,controls["LA_HBL_min"])
    ax=torch.zeros_like(depth);ay=ax
    for b in range(bands_x.shape[-3]):
        argument=(d*2.*wavenumbers[b]).abs()
        ax=ax+bands_x[...,b,:,:]*(1.-torch.exp(-argument))/argument
        ay=ay+bands_y[...,b,:,:]*(1.-torch.exp(-argument))/argument
    magnitude=_sqrt(ax.square()+ay.square())
    return torch.maximum(controls["La_min"],_sqrt(controls["Z_to_L"]*ustar/(magnitude+controls["La_Stk_backgnd"])))


def _convective_reduction(value,buoyancy,ustar,depth,c):
    """find_mstar mstar_Conv_Red for answer dates after 2019."""
    term1=-depth*torch.clamp_max(buoyancy,0.);term2=2.*value*ustar**3
    reduce=torch.where(term2.abs()>0.,_divide((1.-c["MSTAR_CONV_ADJ"])*term1+term2,term1+term2,term2.abs()>0.),
        torch.ones_like(value)*(1.-c["MSTAR_CONV_ADJ"]))
    return value*reduce


def fixed_mstar(buoyancy,ustar,depth,c):
    """find_mstar with Use_Fixed_mstar and no Langmuir number (MOM_energetic_PBL.F90:3543-3603)."""
    return _convective_reduction(torch.zeros_like(depth)+c["MSTAR"],buoyancy,ustar,depth,c)


def om4_mstar(buoyancy,ustar,depth,rotation,c):
    """find_mstar with mstar_from_Ekman (OM4), after the convective reduction, before Langmuir terms."""
    stable=c["MSTAR2_COEF1"]*_sqrt(torch.clamp_min(buoyancy,0.)/
        (ustar.square()*torch.clamp_min(rotation,1e-20)))
    active=ustar>rotation*depth
    neutral=torch.where(active,c["MSTAR2_COEF2"]*torch.log(_divide(ustar,rotation*depth,active)),torch.zeros_like(depth))
    value=torch.maximum(stable,torch.minimum(torch.full_like(neutral,1.25),neutral))
    value=torch.where(c["MSTAR_CAP"]>0.,torch.minimum(c["MSTAR_CAP"],value),value)
    return _convective_reduction(value,buoyancy,ustar,depth,c)


def mstar(buoyancy,ustar,depth,rotation,la,c):
    value=om4_mstar(buoyancy,ustar,depth,rotation,c)
    invf=_divide(torch.ones_like(rotation),rotation,rotation.abs()>0.)
    invu=_divide(torch.ones_like(ustar),ustar,ustar.abs()>0.)
    invf=torch.where(rotation.abs()>0.,invf,torch.zeros_like(invf))
    invu=torch.where(ustar.abs()>0.,invu,torch.zeros_like(invu))
    ek=torch.where((buoyancy*c["VON_KARMAN_CONST"]).abs()<1e16*(rotation*ustar.square()),
        (buoyancy*c["VON_KARMAN_CONST"]).abs()*(invf*invu.square()),torch.full_like(depth,1e16))
    ml=torch.where((depth*buoyancy*c["VON_KARMAN_CONST"]).abs()<1e16*ustar**3,
        (depth*buoyancy*c["VON_KARMAN_CONST"]).abs()*invu**3,torch.full_like(depth,1e16))
    me=torch.where(depth*rotation<1e16*ustar,depth*rotation*invu,torch.full_like(depth,1e16))
    zero=torch.zeros_like(depth);stable_b=buoyancy>0.
    modified=la*((1.+torch.maximum(torch.full_like(depth,-.5),c["LT_MOD_LAC1"]*me))+
        ((c["LT_MOD_LAC4"]*torch.where(stable_b,ek,zero)+c["LT_MOD_LAC5"]*torch.where(stable_b,zero,ek))+
         (c["LT_MOD_LAC2"]*torch.where(stable_b,ml,zero)+c["LT_MOD_LAC3"]*torch.where(stable_b,zero,ml))))
    addition=c["LT_ENHANCE_COEF"]*modified**c["LT_ENHANCE_EXP"]
    return value*1.+addition,modified,addition


def _derivative_factors(h,pivot,kr,inverse):
    """dKr_dKd = (h_k*b_den_1)*I_Kr_denom**2 and b1**2*b_den_1 of find_PE_chg_orig (MOM_energetic_PBL.F90:3484-3488).

    In binary32 the squares overflow in near-massless columns (I_Kr_denom ~ 2e19) although the products fit; the
    FP32 guard evaluates each product in binary64 from the binary32 operands and rounds once. Binary64 state runs
    the source expressions unchanged."""
    if kr.dtype!=torch.float32:
        return (h*pivot)*kr.square(),inverse.square()*pivot
    w=lambda x:x.to(torch.float64)
    return (w(h*pivot)*w(kr).square()).to(kr.dtype),(w(inverse).square()*w(pivot)).to(kr.dtype)


def _potential_energy_change(kd,h,pivot,dt_term,ds_term,dt_upper,ds_upper,pt,ps,pta,psa,
        pressure,ht,hs,hta,hsa,*,energy_only=False,variational=False):
    """Complete find_PE_chg_orig outputs with original floating association.

    energy_only returns just the change and its derivative, with the same arithmetic.
    """
    inverse=1./(pivot+kd);fraction=kd*inverse
    kr=1./(h*pivot+(pivot+h)*kd)
    dt=(kd*kr)*dt_term;ds=(kd*kr)*ds_term
    dta=fraction*(dt+dt_upper);dsa=fraction*(ds+ds_upper)
    def centered(a,b,aa,bb,negative):
        ct=torch.where(negative,pt-pressure*ht,pt)
        cs=torch.where(negative,ps-pressure*hs,ps)
        cta=torch.where(negative,pta-pressure*hta,pta)
        csa=torch.where(negative,psa-pressure*hsa,psa)
        return (ct*a+cta*aa)+(cs*b+csa*bb)
    energy=(pt*dt+pta*dta)+(ps*ds+psa*dsa)
    height=(ht*dt+hta*dta)+(hs*ds+hsa*dsa)
    energy=centered(dt,ds,dta,dsa,height<0.) if variational else torch.where(height<0.,energy-pressure*height,energy)
    derivative,upper=_derivative_factors(h,pivot,kr,inverse)
    ddt=derivative*dt_term;dds=derivative*ds_term
    ddta=upper*(dt+dt_upper)+fraction*ddt
    ddsa=upper*(ds+ds_upper)+fraction*dds
    de=(pt*ddt+pta*ddta)+(ps*dds+psa*ddsa)
    dh=(ht*ddt+hta*ddta)+(hs*dds+hsa*ddsa)
    de=centered(ddt,dds,ddta,ddsa,dh<0.) if variational else torch.where(dh<0.,de-pressure*dh,de)
    if energy_only:return energy,de
    maximum=(pta*dt_upper+psa*ds_upper)+((pt+pta)*dt_term+(ps+psa)*ds_term)/(pivot+h)
    dhmax=(hta*dt_upper+hsa*ds_upper)+((ht+hta)*dt_term+(hs+hsa)*ds_term)/(pivot+h)
    maximum=centered(dt_term/(pivot+h),ds_term/(pivot+h),dt_upper+dt_term/(pivot+h),
        ds_upper+ds_term/(pivot+h),dhmax<0.) if variational else torch.where(dhmax<0.,maximum-pressure*dhmax,maximum)
    de0=(pta*dt_upper+psa*ds_upper)/pivot+(pt*dt_term+ps*ds_term)/(h*pivot)
    dh0=(hta*dt_upper+hsa*ds_upper)/pivot+(ht*dt_term+hs*ds_term)/(h*pivot)
    de0=centered(dt_term/(h*pivot),ds_term/(h*pivot),dt_upper/pivot,ds_upper/pivot,dh0<0.) \
        if variational else torch.where(dh0<0.,de0-pressure*dh0,de0)
    return energy,de,maximum,de0


def _potential_energy_tangent(inputs,directions,energy_only):
    kd,h,pivot,tt,st,tu,su,pt,ps,pta,psa,pressure,ht,hs,hta,hsa=inputs
    kd_d,h_d,p_d,tt_d,st_d,tu_d,su_d,pt_d,ps_d,pta_d,psa_d,pressure_d,ht_d,hs_d,hta_d,hsa_d=directions
    inverse=1./(pivot+kd);inverse_d=-(p_d+kd_d)*inverse.square()
    fraction=kd*inverse;fraction_d=kd_d*inverse+kd*inverse_d
    kr=1./(h*pivot+(pivot+h)*kd)
    kr_d=-((h_d*pivot+h*p_d)+(p_d+h_d)*kd+(pivot+h)*kd_d)*kr.square()
    f=kd*kr;f_d=kd_d*kr+kd*kr_d
    t=f*tt;s=f*st;t_d=f_d*tt+f*tt_d;s_d=f_d*st+f*st_d
    ta=fraction*(t+tu);sa=fraction*(s+su)
    ta_d=fraction_d*(t+tu)+fraction*(t_d+tu_d)
    sa_d=fraction_d*(s+su)+fraction*(s_d+su_d)

    def contract(values,tangents,negative):
        coefficients=(pt,ps,pta,psa);height=(ht,hs,hta,hsa)
        coefficient_d=(pt_d,ps_d,pta_d,psa_d);height_d=(ht_d,hs_d,hta_d,hsa_d)
        terms=[]
        for a,ad,c,cd,b,bd in zip(values,tangents,coefficients,coefficient_d,height,height_d):
            centered=torch.where(negative,c-pressure*b,c)
            centered_d=torch.where(negative,cd-pressure_d*b-pressure*bd,cd)
            terms.append(centered_d*a+centered*ad)
        return (terms[0]+terms[2])+(terms[1]+terms[3])

    height=(ht*t+hta*ta)+(hs*s+hsa*sa)
    energy_d=contract((t,s,ta,sa),(t_d,s_d,ta_d,sa_d),height<0.)
    f=(h*pivot)*kr.square()
    f_d=(h_d*pivot+h*p_d)*kr.square()+(h*pivot)*(2.*kr*kr_d)
    dt=f*tt;ds=f*st;dt_d=f_d*tt+f*tt_d;ds_d=f_d*st+f*st_d
    f=inverse.square()*pivot;f_d=2.*inverse*inverse_d*pivot+inverse.square()*p_d
    dta=f*(t+tu)+fraction*dt;dsa=f*(s+su)+fraction*ds
    dta_d=f_d*(t+tu)+f*(t_d+tu_d)+fraction_d*dt+fraction*dt_d
    dsa_d=f_d*(s+su)+f*(s_d+su_d)+fraction_d*ds+fraction*ds_d
    height=(ht*dt+hta*dta)+(hs*ds+hsa*dsa)
    derivative_d=contract((dt,ds,dta,dsa),(dt_d,ds_d,dta_d,dsa_d),height<0.)
    if energy_only:return energy_d,derivative_d
    f=1./(pivot+h);f_d=-(p_d+h_d)*f.square()
    t=tt*f;s=st*f;t_d=tt_d*f+tt*f_d;s_d=st_d*f+st*f_d
    height=(hta*tu+hsa*su)+((ht+hta)*tt+(hs+hsa)*st)/(pivot+h)
    maximum_d=contract((t,s,tu+t,su+s),(t_d,s_d,tu_d+t_d,su_d+s_d),height<0.)
    f=1./(h*pivot);f_d=-(h_d*pivot+h*p_d)*f.square()
    t=tt*f;s=st*f;t_d=tt_d*f+tt*f_d;s_d=st_d*f+st*f_d
    ta=tu/pivot;sa=su/pivot
    ta_d=tu_d/pivot-(tu/pivot)*(p_d/pivot)
    sa_d=su_d/pivot-(su/pivot)*(p_d/pivot)
    height=(hta*tu+hsa*su)/pivot+(ht*tt+hs*st)/(h*pivot)
    zero_d=contract((t,s,ta,sa),(t_d,s_d,ta_d,sa_d),height<0.)
    return energy_d,derivative_d,maximum_d,zero_d


class _PotentialEnergy(torch.autograd.Function):
    """Original primal with pressure work grouped before variational contraction."""

    generate_vmap_rule=True

    @staticmethod
    def forward(*args):return _potential_energy_change(*args[:-1],energy_only=args[-1])

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.energy_only=inputs[-1]
        ctx.save_for_forward(*inputs[:-1]);ctx.save_for_backward(*inputs[:-1])

    @staticmethod
    def jvp(ctx,*directions):
        return _potential_energy_tangent(ctx.saved_tensors,directions[:-1],ctx.energy_only)

    @staticmethod
    def backward(ctx,*seeds):
        fn=lambda *x:_potential_energy_change(*x,energy_only=ctx.energy_only,variational=True)
        return (*torch.func.vjp(fn,*ctx.saved_tensors)[1](seeds),None)


torch.compiler.allow_in_graph(_PotentialEnergy)


def potential_energy_change(kd,h,pivot,dt_term,ds_term,dt_upper,ds_upper,pt,ps,pta,psa,
        pressure,ht,hs,hta,hsa,*,energy_only=False):
    """Source-rounded PE changes and their pressure-centered derivatives."""
    return apply(_PotentialEnergy,kd,h,pivot,dt_term,ds_term,dt_upper,ds_upper,pt,ps,pta,psa,
        pressure,ht,hs,hta,hsa,energy_only)


@region
def _column_setup(_,v):
    """Pass-invariant column work: pressures, PE coefficients, depths and the first guess."""
    c=v["c"];h,dz,bt,bs=(list(v[n].unbind(-3)) for n in ("h","dz","bt","bs"))
    nz=len(h);zero=torch.zeros_like(v["buoyancy"]);one=torch.ones_like(zero)
    p=[zero];pt=[];ps=[];ht=[];hs=[]
    for k in range(nz):
        mass=c["H_to_RZ"]*h[k];dp=c["g_Earth_Z_T2"]*mass
        pt.append((mass*(p[k]+.5*dp))*bt[k]);ps.append((mass*(p[k]+.5*dp))*bs[k])
        ht.append(mass*bt[k]);hs.append(mass*bs[k]);p.append(p[k]+dp)
    dzsum=zero+c["dZ_subroundoff"];maximum=zero
    for x in dz:dzsum=dzsum+x;maximum=maximum+x
    invsum=torch.where(dzsum>0.,_divide(one,dzsum,dzsum>0.),zero)
    hb=[zero]*(nz+1);bottom=zero
    for k in range(nz-1,-1,-1):bottom=bottom+dz[k];hb[k]=bottom*invsum
    minimum=zero;guess=.5*(minimum+maximum)
    decay=(c["TKE_DECAY"]*v["rotation"]/v["ustar"])*c["H_to_Z"]
    return dict(**{n:torch.stack(x,-3) for n,x in (("p",p),("pt",pt),("ps",ps),("ht",ht),("hs",hs),("hb",hb))},
        dzsum=dzsum,minimum=minimum,maximum=maximum,guess=guess,decay=decay)


@region
def _pass_start(static,v):
    """Langmuir number, mstar, initial energies and mixing-length shape of one MLD pass."""
    c=v["c"];guess=v["guess"];dz=list(v["dz"].unbind(-3));nz=len(dz)
    zero=torch.zeros_like(guess);one=torch.ones_like(zero)
    use_lt,scheme,iteration=static
    if use_lt:
        if scheme!="OM4":raise NotImplementedError("Selected Langmuir path uses OM4 mstar")
        la=langmuir_number(guess.abs(),v["ustar_mean"],v["bands_x"],v["bands_y"],v["wavenumbers"],v["wave_controls"])
        mst,lamod,add=mstar(v["buoyancy"],v["ustar"],guess,v["rotation"],la,c)
    elif scheme=="CONSTANT":
        # eCD%LAmod and eCD%mstar_LT are zero without Langmuir turbulence.
        mst,lamod,add=fixed_mstar(v["buoyancy"],v["ustar"],guess,c),zero,zero
    elif scheme=="OM4":
        mst,lamod,add=om4_mstar(v["buoyancy"],v["ustar"],guess,v["rotation"],c),zero,zero
    else:raise NotImplementedError("Unselected ePBL mstar scheme")
    mech=mst*v["mechanical"];forcing=v["forcing"]
    conv=torch.where(forcing>0.,forcing,zero)
    mech=torch.where(forcing<=0.,torch.clamp_min(mech+forcing,0.),mech)
    shape=[one];depth=zero
    if not iteration:
        # MOM_energetic_PBL.F90:1300-1303: MixLen_shape = 1 without USE_MLD_ITERATION.
        return dict(mst=mst,lamod=lamod,add=add,mech=mech,conv=conv,shape=[one]*(nz+1))
    for k in range(1,nz+1):
        depth=depth+dz[k-1]
        base=torch.clamp_min((guess-depth)*_divide(one,guess,guess>0.),0.)
        positive=torch.where(base>0.,base,one)
        # MOM_energetic_PBL.F90:1321-1327 squares the factor when the exponent is 2; pow may differ by an ulp.
        power=torch.where(base>0.,torch.where(c["MIX_LEN_EXPONENT"]==2.,positive*positive,
            positive**c["MIX_LEN_EXPONENT"]),zero)
        value=c["EPBL_TRANSITION_SCALE"]+(1.-c["EPBL_TRANSITION_SCALE"])*power
        shape.append(torch.where(guess>0.,value,one*c["EPBL_TRANSITION_SCALE"]))
    return dict(mst=mst,lamod=lamod,add=add,mech=mech,conv=conv,shape=shape)


def _carried(first,v):
    """Pivot, accumulations and connection carried from layer k-1; k==1 starts at layer 0."""
    h_above=v["h_above"]
    if first:return dict(pivot_above=h_above,hta_above=v["ht_above"],hsa_above=v["hs_above"],output=v["dz_above"],
        connected=torch.ones_like(h_above,dtype=torch.bool),total_h=h_above,total_z=v["dz_above"],
        total_u=v["u_above"]*h_above,total_v=v["v_above"]*h_above)
    return {n:v[n] for n in ("pivot_above","hta_above","hsa_above","output","connected","total_h","total_z","total_u","total_v")}


@region
def _layer_head(static,v):
    """Layer step k of one MLD pass up to the energy-limited search; static is (k==1, MLD iteration)."""
    first,iteration=static
    c=v["c"];dt=v["dt"];spv=v["spv"];rotation=v["rotation"]
    h_above,h,dz_above,dz,dzsum=(v[n] for n in ("h_above","h","dz_above","dz","dzsum"))
    t_above,t,s_above,s,u,vel=(v[n] for n in ("t_above","t","s_above","s","u","v"))
    ht,hs,ht_above,hs_above,pt,ps,p=(v[n] for n in ("ht","hs","ht_above","hs_above","pt","ps","p"))
    pta_above,psa_above,forcing=v["pta_above"],v["psa_above"],v["forcing"]
    zero=torch.zeros_like(h);one=torch.ones_like(zero)
    pivot_above,hta_above,hsa_above,output,connected,total_h,total_z,total_u,total_v=_carried(first,v).values()
    mech=v["mech"]*torch.where(v["decay"]>0.,torch.exp(-h_above*v["decay"]),one)
    conv=torch.where(forcing>0.,v["conv"]+forcing,v["conv"])
    active_n=c["NSTAR"]*conv>0.
    nstar=torch.where(active_n,_divide(c["NSTAR"]*conv,
        conv+.2*_sqrt(.5*dt*c["Rho0"]*(rotation*total_z)**3*conv),active_n),one*c["NSTAR"])
    total=mech+nstar*conv
    negative=forcing<0.;exhaust=negative&(forcing+total<0.)
    reduce=_divide(total+forcing,total,negative&~exhaust)
    total=torch.where(exhaust,zero,torch.where(negative,reduce*total,total))
    mech=torch.where(exhaust,zero,torch.where(negative,reduce*mech,mech))
    conv=torch.where(exhaust,zero,torch.where(negative,reduce*conv,conv))
    if first:
        dt2=zero;ds2=zero;dtu=t-t_above;dsu=s-s_above
    else:
        coupling_above,t_above2,s_above2=v["coupling_above"],v["t_above2"],v["s_above2"]
        dt2=coupling_above*((t_above2-t_above)+v["dte_above"])
        ds2=coupling_above*((s_above2-s_above)+v["dse_above"])
        dtu=(t-t_above)-(coupling_above/pivot_above)*((t_above2-t_above)+v["dte_above"])
        dsu=(s-s_above)-(coupling_above/pivot_above)*((s_above2-s_above)+v["dse_above"])
    dtterm=dt2+pivot_above*(t_above-t);dsterm=ds2+pivot_above*(s_above-s)
    dt_h=dt/torch.maximum(.5*(dz_above+dz),1e-15*dzsum)
    stable=0.<=((ht+ht_above)*(t_above-t)+(hs+hs_above)*(s_above-s))
    inactive=(mech+conv<=0.)&stable
    active_m=(c["MKE_TO_TKE_EFFIC"]>0.)&(total_h*h>0.)
    mke=torch.where(active_m,(c["H_to_RZ"]*c["MKE_TO_TKE_EFFIC"])*.5*
        _divide(h,(total_h+h)*total_h,active_m)*((total_u-u*total_h).square()+(total_v-vel*total_h).square()),zero)
    harmonic=torch.where(active_m,(total_h+h+2.*c["H_subroundoff"])/
        ((total_h+c["H_subroundoff"])*(h+c["H_subroundoff"])),zero)
    hbs=torch.minimum(v["hb"],v["shape"]);length=total_z*hbs
    def diffusion(energy):
        positive=energy>0.
        velocity=torch.where(positive,c["EPBL_VEL_SCALE_FACTOR"]*cuberoot(torch.where(positive,spv*energy,one)),zero)
        ml=torch.where(positive,torch.maximum(c["EPBL_MIN_MIX_LEN"],
            _divide(length*velocity,(c["EKMAN_SCALE_COEF"]*rotation)*length+velocity,positive)),zero)
        if not iteration:
            # MOM_energetic_PBL.F90:1554-1556 and 1620-1624 recompute the length without the
            # EPBL_MIN_MIX_LEN floor: ((h_dz_int*vstar)*vonKar*((dz_tt*hbs)*vstar))/(Ekman*absf*dz_tt*hbs + vstar).
            kd=torch.where(positive,_divide(((c["Z_to_H"]*velocity)*c["VON_KARMAN_CONST"])*(length*velocity),
                (c["EKMAN_SCALE_COEF"]*rotation)*length+velocity,positive),zero)
            return kd,velocity,ml
        return (c["Z_to_H"]*velocity)*c["VON_KARMAN_CONST"]*ml,velocity,ml
    proposed,velocity,ml=diffusion(mech+c["WSTAR_USTAR_COEF"]*conv)
    q0=proposed*dt_h
    def pe(q,**options):return potential_energy_change(q,h,pivot_above,dtterm,dsterm,dtu,dsu,
        pt,ps,pta_above,psa_above,p,ht,hs,hta_above,hsa_above,**options)
    pe0,_,pemax,deriv0=pe(q0);src0=mke*(1.-torch.exp(-q0*harmonic))
    unstable=(pe0<0.)|((velocity==0.)&(deriv0<0.))
    trial,tv,tl=diffusion(mech+c["WSTAR_USTAR_COEF"]*(conv-pemax))
    pec=pe(trial*dt_h)[0]
    use_trial=(pemax<=0.)&(pec<=0.)
    conv_kd=torch.where(use_trial,trial,proposed);conv_pe=torch.where(use_trial,pec,pe0)
    conv_src=torch.where(use_trial,mke*(1.-torch.exp(-(trial*dt_h)*harmonic)),src0)
    conv_vel=torch.where(pemax<=0.,tv,velocity);conv_len=torch.where(pemax<=0.,tl,ml)
    enough=total+(src0-pe0)>=0.;null=total==0.
    limited=~inactive&~unstable&~enough&~null
    qmax=q0;emax=total+(src0-pe0)
    qguess=_divide(total*qmax,torch.maximum(pe0-src0,qmax*(deriv0-mke*harmonic)),limited)
    return dict(mech=mech,conv=conv,total=total,dtu=dtu,dsu=dsu,dtterm=dtterm,dsterm=dsterm,dt_h=dt_h,
        inactive=inactive,mke=mke,harmonic=harmonic,proposed=proposed,velocity=velocity,ml=ml,pe0=pe0,src0=src0,
        unstable=unstable,conv_kd=conv_kd,conv_pe=conv_pe,conv_src=conv_src,conv_vel=conv_vel,conv_len=conv_len,
        enough=enough,null=null,limited=limited,qguess=qguess,emax=emax,q0=q0,**({} if first else dict(dt2=dt2,ds2=ds2)))


@region
def _energy_search(_,v):
    """Source energy-limited search, masked to the limited columns.

    It runs masked for all 20 steps; a converged or unlimited column keeps its
    values, so unlimited columns return the head's qguess and pe0 unchanged.
    No host-sized compaction precedes it."""
    g,hi,ehi,tot,mk,hm,qe=(v[n] for n in ("qguess","qmax","emax","total","mke","harmonic","pe0"))
    lo=torch.zeros_like(g);elo=tot
    arguments=[v[n] for n in ("h","pivot_above","dtterm","dsterm","dtu","dsu","pt","ps","pta_above","psa_above",
        "p","ht","hs","hta_above","hsa_above")]
    iterations=v["limited"]
    for inner in range(20):
        energy,derivative=potential_energy_change(g,*arguments,energy_only=True)
        source=mk*(1.-torch.exp(-hm*g))
        dsource=mk*hm*torch.exp(-hm*g)
        left=tot+(source-energy);positive=left>=0.
        lo=torch.where(iterations&positive,g,lo);elo=torch.where(iterations&positive,left,elo)
        hi=torch.where(iterations&~positive,g,hi);ehi=torch.where(iterations&~positive,left,ehi)
        derivative_positive=derivative-dsource>0.
        delta=_divide(left,derivative-dsource,derivative_positive)
        newton=g+delta
        use_newton=derivative_positive&(newton<=hi)&(newton>=lo)
        false=_divide(ehi*lo-hi*elo,ehi-elo,iterations&~use_newton)
        qnext=torch.where(use_newton,newton,false)
        dq=torch.where(use_newton,delta,qnext-g)
        qe=torch.where(iterations,energy,qe)
        converged=(dq.abs()<1e-9*g)|(inner==19)
        g=torch.where(iterations&~converged,qnext,g)
        iterations=iterations&~converged
    return dict(qguess=g,qenergy=qe)


# Energy-search policy (device type -> divisor d): inference runs the search on the first ceil(n/d)
# limited columns of each layer, gathered with a fixed-size index (no host read in the pass), and
# flags a layer with more limited columns. The flag is read once per column() call, which then
# repeats the call with a capacity above the column count. After an overflow, later calls of the same
# shape and options halve d (capacity doubles), and below d=2 use that full capacity. The capacity is
# the length of the "slots" input, a dynamic size, so changing it reuses the compiled _layer_steps
# variant. MLD-iteration configurations use it too: usually few columns are limited, and where many are, the
# overflow lowers d. AD, tracing and other devices use the masked search. CUDA gathers too: without it every
# search runs on the whole plane. A larger CUDA d tends to overflow in warm-up and halve back to the d=16 capacity.
SEARCH_COMPACTION={"cpu":4,"cuda":16}
_SEARCH_LEVEL={}


def _capacity(n,wanted,dims):
    """A capacity of at least wanted that equals no input size (and is not 0 or 1), so the compiler's
    size symbols never merge it with a plane size, which would specialize the variant."""
    capacity=max(wanted,2)
    while capacity in dims:capacity+=1
    return capacity


def _compacted_search(v,capacity):
    """_energy_search on a fixed-capacity gather of the limited columns; same per-column arithmetic.

    Unlimited columns keep the head's qguess and pe0, as in the masked search. Returns the
    result and whether the limited columns exceed the capacity (then the result is incomplete)."""
    limited=v["limited"];shape=limited.shape;flat=limited.reshape(-1)
    # Padding slots hold -1: they read column 0 as an inactive column and write to a dropped slot.
    index=torch.nonzero_static(flat,size=capacity,fill_value=-1).reshape(-1)
    valid=index>=0;source=index.clamp_min(0)
    picked={n_:torch.broadcast_to(x,shape).reshape(-1)[source] for n_,x in v.items()}
    picked["limited"]=picked["limited"]&valid
    out=_energy_search.__wrapped__(None,picked)
    # Write back by gather: index is ascending, so a limited column of rank r (among the limited columns) sits in slot
    # r when r < capacity; other columns keep full's value. A scatter would send every padding slot to one dropped
    # index, and deterministic CUDA index_put serializes duplicate indices.
    rank=torch.cumsum(flat.to(torch.int64),0)-1
    taken=flat&(rank<capacity);slot=rank.clamp(0,capacity-1)
    def put(full,part):return torch.where(taken,part[slot],full.reshape(-1)).reshape(shape)
    return dict(qguess=put(v["qguess"],out["qguess"]),qenergy=put(v["pe0"],out["qenergy"])),(flat.sum()>capacity).reshape(1)


@region
def _layer_tail(static,v):
    """Rest of layer step k; static is k==1."""
    first=static;layer,head=v["layer"],v["head"]
    dz,t,t_above,s,s_above,h,u,vel=(layer[n] for n in ("dz","t","t_above","s","s_above","h","u","v"))
    pt,ps,ht,hs,pta_above,psa_above=(layer[n] for n in ("pt","ps","ht","hs","pta_above","psa_above"))
    pivot_above,hta_above,hsa_above,output,connected,total_h,total_z,total_u,total_v=_carried(first,layer).values()
    zero=torch.zeros_like(h)
    dt2,ds2=(zero,zero) if first else (head["dt2"],head["ds2"])
    mech,conv,total,dt_h,inactive,unstable,enough,null,limited=(head[n] for n in
        ("mech","conv","total","dt_h","inactive","unstable","enough","null","limited"))
    conv_kd,proposed,conv_vel,velocity,conv_len,ml,src0,pe0,conv_src,conv_pe=(head[n] for n in
        ("conv_kd","proposed","conv_vel","velocity","conv_len","ml","src0","pe0","conv_src","conv_pe"))
    qguess,qenergy=v["qguess"],v["qenergy"]
    limited_kd=qguess/dt_h
    value=torch.where(inactive|(~unstable&~enough&null),zero,
        torch.where(unstable,conv_kd,torch.where(enough,proposed,limited_kd)))
    mixvel=torch.where(inactive,zero,torch.where(unstable,conv_vel,velocity))
    mixlen=torch.where(inactive,zero,torch.where(unstable,conv_len,ml))
    energy_total=total+src0
    reduct=torch.where(energy_total>0.,_divide(energy_total-pe0,energy_total,energy_total>0.),zero)
    next_mech=torch.where(unstable,mech+conv_src,torch.where(enough,reduct*(mech+src0),zero))
    next_conv=torch.where(unstable,conv-conv_pe,torch.where(enough,reduct*conv,zero))
    mech=torch.where(inactive,zero,next_mech);conv=torch.where(inactive,zero,next_conv)
    partial=_divide(qenergy,pe0,limited)
    addition=torch.where(unstable|enough,dz,torch.where(limited,partial*dz,zero))
    output=torch.where(connected&~inactive,output+addition,output)
    disconnect=inactive|(~unstable&~enough)
    coupling=value*dt_h
    inv=1./(pivot_above+coupling);fraction=coupling*inv
    return dict(mech=mech,conv=conv,kd=value,coupling=coupling,mixvel=mixvel,mixlen=mixlen,
        dte=inv*(coupling*(t-t_above)+dt2),dse=inv*(coupling*(s-s_above)+ds2),
        pivot=h+(pivot_above*inv)*coupling,pta=pt+fraction*pta_above,psa=ps+fraction*psa_above,
        hta=ht+fraction*hta_above,hsa=hs+fraction*hsa_above,
        total_u=torch.where(disconnect,u*h,total_u+u*h),total_v=torch.where(disconnect,vel*h,total_v+vel*h),
        total_h=torch.where(disconnect,h,total_h+h),total_z=torch.where(disconnect,dz,total_z+dz),
        output=output,connected=connected&~disconnect)


@region
def _pass_finish(static,v):
    """Keep the running columns' pass results and update their MLD guess.

    static is (bisection, position, last): bisection, or the source false-position/output
    update (MOM_energetic_PBL.F90:1917-1944); position is the iteration test of the
    false-position step (OBL_it>2 and mod(OBL_it-1,4)>0); no update after the last pass."""
    bisection,iteration_allows,last=static
    running,guess,minimum,maximum,output=(v[n] for n in ("running","guess","minimum","maximum","output"))
    saved={n:torch.where(running.unsqueeze(-3),torch.stack(v[n],-3),v["saved_"+n]) for n in ("kd","mixlen","mixvel")}
    saved.update({n:torch.where(running,x,v["saved_"+n]) for n,x in (("mld",output),*((n,v[n]) for n in ("lamod","mst","add")))})
    converged=(output-guess).abs()<v["tolerance"]
    continuing=running&~converged
    shallow=continuing&(output>guess);deep=continuing&~(output>guess)
    minimum=torch.where(shallow,guess,minimum)
    maximum=torch.where(deep,guess,maximum)
    low=torch.where(shallow,output-guess,v["dmld_min"]);high=torch.where(deep,output-guess,v["dmld_max"])
    if bisection:
        guess=torch.where(continuing,.5*(minimum+maximum),guess)
    elif not last:
        position=(low>0.)&(high<0.)&torch.full_like(continuing,iteration_allows)
        secant=_divide(low*maximum-high*minimum,low-high,position)
        inside=(output>minimum)&(output<maximum)
        guess=torch.where(continuing,torch.where(position,secant,torch.where(inside,output,.5*(minimum+maximum))),guess)
    return dict(**{"saved_"+n:x for n,x in saved.items()},minimum=minimum,maximum=maximum,guess=guess,running=continuing,
        dmld_min=low,dmld_max=high)


_LAYERS_PER_REGION=8
# Fusion policy for small passes, by device type: (columns, max_fusion_size), as kappa_shear.SMALL_PASS_FUSION. Most
# of the ePBL stage's kernels are short: the gathered tail passes run over few columns.
SMALL_PASS_FUSION={"cuda":(4096,256)}


@region
def _layer_steps(static,v):
    """Consecutive layer steps k of one MLD pass; static holds each step's k==1 flag, the MLD
    iteration flag, whether the search is compacted (SEARCH_COMPACTION; capacity len(v["slots"])) and the
    small-pass fusion limit (SMALL_PASS_FUSION; it only selects a compiled variant).

    Each step is the head, the energy-limited search masked to its limited columns,
    and the tail, in source order. layers[n][j] is the layer of step j's index offset."""
    state,layers,shared=v["state"],v["layers"],v["shared"]
    firsts,iteration,compacted,_=static
    overflow=state.get("overflow")
    j=2 if not firsts[0] else 1
    kd,mixlen,mixvel=[],[],[]
    for first in firsts:
        L={n:x[j] for n,x in layers.items()}
        above={n:layers[n][j-1] for n in ("h","dz","t","s","ht","hs","u","v","pt","ps")}
        values=dict(mech=state["mech"],conv=state["conv"],forcing=L["forcing"],decay=shared["decay"],
            rotation=shared["rotation"],h_above=above["h"],h=L["h"],dz_above=above["dz"],dz=L["dz"],
            dzsum=shared["dzsum"],t_above=above["t"],t=L["t"],s_above=above["s"],s=L["s"],u=L["u"],v=L["v"],
            ht=L["ht"],hs=L["hs"],ht_above=above["ht"],hs_above=above["hs"],pt=L["pt"],ps=L["ps"],p=L["p"],
            hb=L["hb"],shape=L["shape"],c=shared["c"],dt=shared["dt"],spv=shared["spv"])
        if first:values.update(pta_above=above["pt"],psa_above=above["ps"],u_above=above["u"],v_above=above["v"])
        else:values.update(pta_above=state["pta"],psa_above=state["psa"],pivot_above=state["pivot"],
            hta_above=state["hta"],hsa_above=state["hsa"],coupling_above=state["coupling"],t_above2=layers["t"][j-2],
            s_above2=layers["s"][j-2],dte_above=state["dte"],dse_above=state["dse"],
            **{n:state[n] for n in ("output","connected","total_h","total_z","total_u","total_v")})
        head=_layer_head.__wrapped__((first,iteration),values)
        lifted=values if not first else dict(pivot_above=above["h"],hta_above=above["ht"],hsa_above=above["hs"])
        search=dict(limited=head["limited"],qmax=head["q0"],
            **{n:head[n] for n in ("qguess","emax","total","mke","harmonic","pe0","dtterm","dsterm","dtu","dsu")},
            **{n:values[n] for n in ("h","pt","ps","pta_above","psa_above","p","ht","hs")},
            **{n:lifted[n] for n in ("pivot_above","hta_above","hsa_above")})
        if not compacted:found=_energy_search.__wrapped__(None,search)
        else:
            found,over=_compacted_search(search,v["slots"].shape[0]);overflow=overflow|over
        state=_layer_tail.__wrapped__(first,dict(layer=values,head=head,**found))
        if overflow is not None:state["overflow"]=overflow
        kd.append(state["kd"]);mixlen.append(state["mixlen"]);mixvel.append(state["mixvel"])
        j+=1
    return dict(state=state,kd=kd,mixlen=mixlen,mixvel=mixvel)


def column(h,dz,u,v,temperature,salinity,dsv_dt,dsv_ds,forced,buoyancy,rotation,
        ustar,ustar_mean,mechanical,dt,bands_x,bands_y,wavenumbers,wave_controls,c,*,max_iterations=20,options=None,
        running=None,columns=None):
    """Complete selected ePBL_column; physical (...,layer,y,x) allocations.

    The caller adds original subroundoff thicknesses and supplies positive
    wet-column mass, positive timestep, and constructor controls. This uses
    original PE arithmetic, bisection, OM4 mstar, CUBE_ROOT_TKE and additive
    Langmuir turbulence, or the options' alternatives (OPTIONS). No stochastic,
    BBL or equation-discovery branch.
    Active-set ties and original finite-iteration exit transitions are not
    classically differentiable. Return diffusivity, MLD and mixing scales.
    The work runs as regions (regions.py): setup, then per MLD pass its start,
    groups of layer steps and its finish.
    running marks the columns that run (default all; land padding of a wet gather does not run). columns is
    the column count of the plane before such a gather (default this plane's): the pass gather and search
    capacity keep their sizes relative to it.
    """
    nz=h.shape[-3];zero=torch.zeros_like(buoyancy)
    options={**OPTIONS,**(options or {})}
    if set(options)!=set(OPTIONS) or options["mstar_scheme"] not in ("OM4","CONSTANT"):
        raise NotImplementedError("Unselected ePBL options")
    c={n:_one_element(c[n],h) for n in (*DEFAULTS,*GRID_CONTROLS)}
    dt=_one_element(dt,h);spv=1./(c["Rho0"]*dt)
    wave_controls={n:_one_element(x,h) for n,x in wave_controls.items()}
    setup=_column_setup(None,dict(h=h,dz=dz,bt=dsv_dt,bs=dsv_ds,buoyancy=buoyancy,rotation=rotation,ustar=ustar,c=c))
    start_inputs=dict(dz=dz,ustar_mean=ustar_mean,bands_x=bands_x,bands_y=bands_y,wavenumbers=wavenumbers,
        wave_controls=wave_controls,buoyancy=buoyancy,ustar=ustar,rotation=rotation,mechanical=mechanical,c=c,
        forcing=forced[...,0,:,:])
    # Without Langmuir turbulence the wave inputs are absent; regions take tensors only.
    start_inputs={n:x for n,x in start_inputs.items() if x is not None and not (isinstance(x,dict) and not x)}
    # Halo-sliced planes as contiguous copies (same values): a gathered pass (PASS_COMPACTION) then calls the
    # pass regions with the same layouts, so they reuse the full plane's compiled variants.
    start_inputs={n:x.contiguous() if isinstance(x,torch.Tensor) else x for n,x in start_inputs.items()}
    fields=dict(h=h,dz=dz,u=u,v=v,t=temperature,s=salinity,forcing=forced,
        **{n:setup[n] for n in ("ht","hs","pt","ps","p","hb")})
    shared=dict(decay=setup["decay"],rotation=rotation,dzsum=setup["dzsum"],c=c,dt=dt,spv=spv)
    saved=torch.stack([zero]*(nz+1),-3)
    initial=dict(saved_kd=saved,saved_mixlen=saved,saved_mixvel=saved,saved_mld=dz[...,0,:,:],
        saved_lamod=zero,saved_mst=zero,saved_add=zero,minimum=setup["minimum"],maximum=setup["maximum"],
        guess=setup["guess"],running=torch.ones_like(zero,dtype=torch.bool) if running is None else running,
        # Values of the wrong signs mark change estimates that are not yet valid (MOM_energetic_PBL.F90:1227).
        dmld_min=zero-c["H_to_Z"]/c["H_to_Z"],dmld_max=zero+c["H_to_Z"]/c["H_to_Z"])
    # USE_MLD_ITERATION=False sets Max_MLD_Its = 1 (MOM_energetic_PBL.F90:4002).
    if not options["mld_iteration"]:max_iterations=1
    if columns is None:columns=zero.numel()
    gather=_inference_policy(PASS_COMPACTION,h,dz,u,v,temperature,salinity,dsv_dt,dsv_ds,forced,buoyancy,rotation,
        ustar,mechanical)
    def passes_with(capacity):
        slots=None if capacity is None else torch.zeros(capacity,dtype=torch.bool,device=h.device)
        passes=initial if slots is None else dict(initial,overflow=torch.zeros(1,dtype=torch.bool,device=h.device))
        for outer in range(max_iterations):
            # ePBL empty-set exit: a pass with no running column leaves every
            # saved value unchanged, so stop once none runs. One nonzero per later pass; its size is host data.
            count=torch.nonzero(passes["running"].reshape(-1)).numel() if outer else None
            if count==0:break
            iteration=outer+1
            update=(True,False,False) if options["bisection"] else \
                (False,iteration>2 and (iteration-1)%4>0,iteration==max_iterations)
            mstar=(options["use_lt"],options["mstar_scheme"],options["mld_iteration"])
            size=_gathered_size(count,columns,gather)
            if size is not None and size>=zero.numel():size=None
            if size is None:
                passes=_pass(passes,start_inputs,fields,shared,zero,update,mstar,slots)
                continue
            # The same pass on a gather of the running columns (see PASS_COMPACTION), written back.
            index=torch.sort(torch.argsort((~passes["running"].reshape(-1)).to(torch.uint8),stable=True)[:size]).values
            plane=tuple(zero.shape);picked=lambda tree:_columns(tree,plane,index)
            part_slots=None if slots is None else \
                torch.zeros(_capacity(size,size+1,{0,1,2,size//2,nz,nz+1,nz+2}),dtype=torch.bool,device=h.device)
            part=_pass(picked(passes),picked(start_inputs),picked(fields),picked(shared),picked(zero),update,mstar,
                part_slots)
            passes={n:_written(x,part[n],plane,index) for n,x in passes.items()}
        return passes
    divisor=_search_divisor(h,dz,u,v,temperature,salinity,dsv_dt,dsv_ds,forced,buoyancy,rotation,ustar,mechanical)
    level=(h.device.type,tuple(h.shape),tuple(sorted(options.items())),max_iterations)
    capacity=None
    if divisor is not None:
        divisor=_SEARCH_LEVEL.get(level,divisor);n=buoyancy.numel();dims={0,1,*buoyancy.shape}
        capacity=_capacity(n,min(-(-columns//divisor),n+1) if divisor else n+1,dims)
    passes=passes_with(capacity)
    # One host read per call (inference with SEARCH_COMPACTION only): repeat with a capacity above the
    # column count, which cannot overflow, when a layer had more limited columns than the capacity.
    if capacity is not None and bool(passes["overflow"]):
        _SEARCH_LEVEL[level]=divisor//2 if divisor>=4 else 0
        passes=passes_with(_capacity(n,n+1,dims))
    return dict(Kd_ePBL=passes["saved_kd"],MLD=passes["saved_mld"],mixlen=passes["saved_mixlen"],
        mixvel=passes["saved_mixvel"],LAmod=passes["saved_lamod"],mstar=passes["saved_mst"],mstar_LT=passes["saved_add"])


_FULL_PLANE=0


@contextlib.contextmanager
def full_plane():
    """Calls inside take the full-plane path, as AD calls do.

    A reentrant checkpoint runs its forward without grad mode, yet that forward belongs to an AD
    trajectory and its recompute records. Both must take the same path, and the inference gathers
    read the host."""
    global _FULL_PLANE
    _FULL_PLANE+=1
    try:
        yield
    finally:
        _FULL_PLANE-=1


def _inference_policy(table,*tensors):
    """table's value for an inference call on this device, else None (AD, tracing, full_plane, other devices)."""
    from .regions import _recording,_traced
    if (_FULL_PLANE or torch.compiler.is_compiling() or _traced(tensors) or _recording(tensors) or
            _torch_compat.forward_ad_active()):return None
    return table.get(policy_device(tensors[0]))


def _search_divisor(*tensors):
    """SEARCH_COMPACTION divisor for an inference call on this device, else None (masked search)."""
    return _inference_policy(SEARCH_COMPACTION,*tensors)


# MLD-pass policy (device type -> divisor d): an inference pass after the first runs on a gather of the running
# columns when they are at most 1/d of the plane. A column that does not run keeps every value through the
# pass (each update is masked by running), so the gathered pass writes back the same bytes. Often one or a few
# columns keep iterating to the 20-pass limit while the others stop after two or three passes. The host read is the
# existing running count of each pass. CUDA gathers too: otherwise every pass runs on the whole plane until its
# slowest column stops.
PASS_COMPACTION={"cpu":4,"cuda":4}


def _gathered_size(count,columns,divisor):
    """Gathered column count for a pass with count running columns (None: run the full plane). The gather
    is padded with columns that do not run to a size of the kappa_shear bucket set (multiples of 8, about four
    per octave): it is laid out as (2, size/2), so every plane size stays at least 4, the compiled regions keep
    their dynamic-size graphs, and a CUDA-graph stage sees a bounded set of shapes."""
    if divisor is None or count is None or count*divisor>columns:return None
    size=_bucket(count,columns)
    return size if size<columns else None


def _columns(tree,plane,index):
    """tree with each tensor whose last two sizes are the plane's taken at the flat column index, as (...,2,m/2)."""
    if isinstance(tree,dict):return {n:_columns(x,plane,index) for n,x in tree.items()}
    if isinstance(tree,(list,tuple)):return type(tree)(_columns(x,plane,index) for x in tree)
    if not isinstance(tree,torch.Tensor) or tuple(tree.shape[-2:])!=plane:return tree
    # One advanced index gives a fresh (...,2,m/2) tensor, not a view: compiled guards on view bases stay as
    # for the full plane.
    return tree.reshape(*tree.shape[:-2],-1)[...,index.reshape(2,-1)]


def _written(full,part,plane,index):
    """full with part's gathered columns written back (part as _columns made it); other values are part's."""
    if not isinstance(full,torch.Tensor) or tuple(full.shape[-2:])!=plane:return part
    flat=full.reshape(*full.shape[:-2],-1)
    return flat.index_copy(-1,index,part.reshape(*part.shape[:-2],-1)).reshape(full.shape)


def _pass(passes,start_inputs,fields,shared,zero,update=(True,False,False),mstar_options=(True,"OM4",True),slots=None):
    """One MLD pass: its start, groups of layer steps and its finish, in source order.

    Fields are stacked on the layer axis. The pass reads no host data, so CUDA
    inference can replay it as one graph (cuda_graph.py). With search slots
    (SEARCH_COMPACTION; their length is the capacity) passes carries the capacity overflow flag."""
    names=("h","dz","u","v","t","s","forcing","ht","hs","pt","ps","p","hb")
    # Level-major views: a group of layer steps takes contiguous level slices of the stacked fields. With lists of
    # planes the region boundary would stack each group's 14 lists again (many eager full-plane copies per MLD pass).
    levels={n:fields[n].movedim(-3,0) for n in names}
    nz=levels["h"].shape[0];dz=levels["dz"]
    small=SMALL_PASS_FUSION.get(policy_device(passes["running"]))
    fusion=small[1] if small is not None and passes["running"].numel()<=small[0] else None
    start=_pass_start(mstar_options,dict(guess=passes["guess"],**start_inputs))
    shape=getattr(start["shape"],"stacked",None)
    if shape is None:shape=torch.stack(start["shape"])
    kd=[zero]*(nz+1);mixlen=[zero]*(nz+1);mixvel=[zero]*(nz+1)
    state=dict(mech=start["mech"],conv=start["conv"],output=dz[0])
    if slots is not None:state["overflow"]=passes["overflow"]
    k=1
    while k<nz:
        # _LAYERS_PER_REGION consecutive layer steps share one region call (same bodies, same order).
        group=min(_LAYERS_PER_REGION,nz-k);base=max(k-2,0)
        layers={**{n:levels[n][base:k+group] for n in ("forcing","h","dz","t","s","u","v","ht","hs","pt","ps","p","hb")},
            "shape":shape[base:k+group]}
        out=_layer_steps((tuple(m==1 for m in range(k,k+group)),mstar_options[2],slots is not None,fusion),
            dict(state=state,layers=layers,shared=shared,**({} if slots is None else dict(slots=slots))))
        state=out["state"]
        for offset in range(group):
            kd[k+offset],mixlen[k+offset],mixvel[k+offset]=(out[n][offset] for n in ("kd","mixlen","mixvel"))
        k+=group
    finished=_pass_finish(update,dict(running=passes["running"],guess=passes["guess"],minimum=passes["minimum"],
        maximum=passes["maximum"],dmld_min=passes["dmld_min"],dmld_max=passes["dmld_max"],
        output=state["output"],kd=kd,mixlen=mixlen,mixvel=mixvel,lamod=start["lamod"],
        mst=start["mst"],add=start["add"],tolerance=shared["c"]["EPBL_MLD_TOLERANCE"],
        **{n:x for n,x in passes.items() if n.startswith("saved_")}))
    return finished if slots is None else dict(finished,overflow=state["overflow"])


@checkpointed
def energetic_pbl(h,temperature,salinity,u_h,v_h,dsv_dt,dsv_ds,forced,buoyancy,
        mask,coriolis,thermal,waves,c,dt,*,halo=4,max_iterations=20,options=None):
    """Selected public energetic_PBL, returning defined physical outputs.

    Input states and thermal planes are halo-padded. Interpolated velocities
    and EOS derivatives have physical extents. waves supplies padded STKx0/
    STKy0 and the SURFBANDS controls. The source leaves output work
    halos undefined; persistent MLD halos retain the constructor's zero.
    """
    p=(...,slice(halo,-halo),slice(halo,-halo));west=(...,slice(halo,-halo),slice(halo-1,-halo-1))
    south=(...,slice(halo-1,-halo-1),slice(halo,-halo))
    southwest=(...,slice(halo-1,-halo-1),slice(halo-1,-halo-1))
    wet=mask[p]>0.;physical=h[p]
    hp=physical+c["H_subroundoff"];dz=c["H_to_Z"]*physical+c["dZ_subroundoff"]
    # Land is not evaluated by the source. Finite dummy columns protect AD.
    hp=torch.where(wet.unsqueeze(-3),hp,torch.ones_like(hp))
    dz=torch.where(wet.unsqueeze(-3),dz,torch.ones_like(dz))
    fields=thermal["fields"];raw_ustar=fields["ustar"][p]
    minimum=2e-4*c["OMEGA"]*(c["Angstrom_Z"]+c["dZ_subroundoff"])
    ustar=torch.where(wet,torch.maximum(raw_ustar,minimum),torch.ones_like(raw_ustar))
    rotation=.25*((coriolis[p].abs()+coriolis[southwest].abs())+(coriolis[south].abs()+coriolis[west].abs()))
    mixed=_sqrt(c["ML_OMEGA_FRAC"]*4.*c["OMEGA"].square()+(1.-c["ML_OMEGA_FRAC"])*rotation.square())
    rotation=torch.where(c["ML_OMEGA_FRAC"]>=1.,torch.ones_like(rotation)*(2.*c["OMEGA"]),
        torch.where(c["ML_OMEGA_FRAC"]>0.,mixed,rotation))
    if {**OPTIONS,**(options or {})}["use_lt"]:
        bx=.5*(waves["fields"]["STKx0"][p]+waves["fields"]["STKx0"][west])
        by=.5*(waves["fields"]["STKy0"][p]+waves["fields"]["STKy0"][south])
        bands,wave_controls=waves["controls"]["WaveNum_Cen"],{**waves["controls"],"Z_to_L":waves["units"]["Z_to_L"]}
    else:bx=by=bands=None;wave_controls={}
    args=(hp,dz,u_h,v_h,temperature[p],salinity[p],dsv_dt,dsv_ds,forced[p],buoyancy[p],rotation,
        ustar,fields["ustar_gustless"][p],dt*c["Rho0"]*raw_ustar**3,dt,bx,by,bands,wave_controls,c)
    # Inference with PASS_COMPACTION runs the columns on a gather of the wet columns (one host read), padded
    # with land columns that do not run to a _bucket size, and writes them back. Columns are independent, so
    # each wet column keeps its bytes; land outputs are zero below in both cases. Without the gather, land
    # columns run in the first MLD passes and in every full-plane pass.
    plane=tuple(wet.shape);columns=wet.numel();running=index=None
    if _inference_policy(PASS_COMPACTION,h,temperature,salinity,u_h,v_h,dsv_dt,dsv_ds,forced,buoyancy) is not None:
        size=_bucket(int(wet.sum()),columns)
        if size<columns:
            index=torch.sort(torch.argsort((~wet).reshape(-1).to(torch.uint8),stable=True)[:size]).values
            args=_columns(args,plane,index);running=_columns(wet,plane,index)
    out=column(*args,max_iterations=max_iterations,options=options,running=running,columns=columns)
    if index is not None:
        out={n:_written(x.new_zeros(*x.shape[:-2],*plane),x,plane,index) for n,x in out.items()}
    return {n:torch.where(wet.unsqueeze(-3) if x.ndim==h.ndim else wet,x,torch.zeros_like(x)) for n,x in out.items()}


from .kappa_shear import _small_pass_settings
_layer_steps.__wrapped__._fusion_for=lambda static:_small_pass_settings(static[3])
