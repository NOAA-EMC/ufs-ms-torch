"""Selected Boussinesq WRIGHT_FULL first baroclinic wave speed.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_wave_speed.F90:wave_speed and tridiag_det. This selects no EBT/modal
structure; INTERNAL_WAVE_SPEED_BETTER_EST is a static option. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .eos_partials import wright_full_density_partials
from .regions import primal_region


# The column work below is level-major, as the model state: values (layer, *columns), so a per-column gather or store
# and a per-layer plane touch neighbouring columns at neighbouring addresses. In column order (layer last) each of them
# would touch one memory sector per column (uncoalesced on the GPU).
def _get(values, index):
    return values.gather(0, index.unsqueeze(0)).squeeze(0)


def _put(values, index, value, active):
    # One destination per column; a column that is not active writes its slot's own value back. Each column row
    # is written at exactly one slot, so the index_put has no write order and keeps the values' bytes. Compiled,
    # Inductor turns it into an in-place store of one element per column (regions.INDEXED_MODULES): O(layers) per
    # column in the merge loop. A masked where over every layer would be O(layers^2) per column.
    slot = torch.where(active, index, torch.zeros_like(index)).clamp(0, values.shape[0]-1)
    keep = _get(values, slot)
    flat = values.reshape(values.shape[0], -1)
    columns = torch.arange(flat.shape[1], device=values.device)
    return flat.index_put((slot.reshape(-1), columns), torch.where(active, value, keep).reshape(-1)).reshape(values.shape)


def _thin_layers(h, temperature, salinity, fraction=None):
    n=h.shape[0];zero=torch.zeros_like(h[0])
    total=zero
    for k in range(n): total=total+h[k]
    # min_h_frac = tol_Hfrac/nz: 0.0001 without, 0.1*tol_solve with the better estimate.
    minimum=total*(0.0001/float(n) if fraction is None else fraction/float(n))
    slot=torch.zeros_like(zero,dtype=torch.int64)
    here=zero;ht=zero;hs=zero
    splits,heights,temperatures,salinities=[],[],[],[]
    for k in range(n):
        split=(here>minimum)&(h[k]>minimum)
        denominator=torch.where(split,here,torch.ones_like(here))
        splits.append(split);heights.append(here);temperatures.append(ht/denominator);salinities.append(hs/denominator)
        slot=slot+split.to(torch.int64)
        ht=torch.where(split,h[k]*temperature[k],ht+h[k]*temperature[k])
        hs=torch.where(split,h[k]*salinity[k],hs+h[k]*salinity[k])
        here=torch.where(split,h[k],here+h[k])
    # Each split wrote its slot once, in increasing slot order: slot j holds the (j+1)-th split's values. One gather
    # takes them for every slot, in place of a full-axis masked write per layer (O(n^2)).
    # searchsorted works along the last axis: the integer counts take it once, in column order.
    count=torch.cumsum(torch.stack(splits,-1).to(torch.int64),-1)
    layers=torch.arange(n,device=h.device)
    position=torch.searchsorted(count,torch.broadcast_to(layers+1,count.shape).contiguous()).clamp(max=n-1).movedim(-1,0)
    written=layers.reshape(n,*(1,)*slot.ndim)<slot
    def slots(values):return torch.where(written,torch.stack(values,0).gather(0,position),torch.zeros_like(h))
    hf,tf,sf=slots(heights),slots(temperatures),slots(salinities)
    last=here>0.;denominator=torch.where(last,here,torch.ones_like(here))
    return (_put(hf,slot,here,last),_put(tf,slot,ht/denominator,last),
            _put(sf,slot,hs/denominator,last),slot+1)


# Merge iterations per region call. A block's first write copies its stack inputs once (region inputs are not
# mutated); its other writes are in-place stores of one element per column. One compiled variant serves every block.
_MERGE_BLOCK = 15


def _convective_layers(hf, tf, sf, drt, drs, count, density_sum, eligible, better=None):
    n=hf.shape[0];index=torch.zeros_like(count)
    hc=_put(torch.zeros_like(hf),index,hf[0],eligible)
    tc=_put(torch.zeros_like(tf),index,tf[0],eligible)
    sc=_put(torch.zeros_like(sf),index,sf[0],eligible)
    dt=torch.zeros_like(drt);ds=torch.zeros_like(drs)
    size=torch.ones_like(count)
    state=dict(hc=hc,tc=tc,sc=sc,dt=dt,ds=ds,size=size,next_layer=size,back=torch.zeros_like(eligible))
    fixed=dict(hf=hf,tf=tf,sf=sf,drt=drt,drs=drs,count=count,density_sum=density_sum,eligible=eligible)
    if better is not None:fixed.update(inverse=better[0],tolerance=better[1])
    # Each iteration consumes one input or pops one stack layer. There are at
    # most n-1 consumes and n-2 pops; a failed backtrack also consumes the next input.
    for first in range(0,2*n,_MERGE_BLOCK):
        state=_merge_block(min(_MERGE_BLOCK,2*n-first),dict(fixed=fixed,state=state))
    return tuple(state[k] for k in ("hc","tc","sc","dt","ds","size"))


@primal_region
def _merge_block(steps, v):
    """steps consecutive merge iterations of _convective_layers (MOM_wave_speed.F90:396-438), in source order."""
    f=v["fixed"];hf,tf,sf,drt,drs,count,density_sum,eligible=(f[k] for k in
        ("hf","tf","sf","drt","drs","count","density_sum","eligible"))
    hc,tc,sc,dt,ds,size,next_layer,back=(v["state"][k] for k in ("hc","tc","sc","dt","ds","size","next_layer","back"))
    n=hf.shape[0]
    # better=(I_Htot, tol_merge): MOM_wave_speed.F90:396-438 weights by (Hc*Hf)*I_Htot, not Hc+Hf.
    def weight(a,b):return (a+b) if "inverse" not in f else (a*b)*f["inverse"]
    tolerance=0.001 if "tolerance" not in f else f["tolerance"]
    for _ in range(steps):
        top=size-1;previous=(top-1).clamp(min=0);incoming=next_layer.clamp(max=n-1)
        top_h=_get(hc,top);top_t=_get(tc,top);top_s=_get(sc,top)
        previous_h=_get(hc,previous);previous_t=_get(tc,previous);previous_s=_get(sc,previous)
        pop=back&(size>=2)&((_get(dt,top)*(top_t-previous_t)+_get(ds,top)*(top_s-previous_s))*
                            weight(top_h,previous_h)<tolerance*density_sum)
        consume=eligible&(next_layer<count)&~pop
        input_h=_get(hf,incoming);input_t=_get(tf,incoming);input_s=_get(sf,incoming)
        merge=consume&((_get(drt,incoming)*(input_t-top_t)+_get(drs,incoming)*(input_s-top_s))*
                       weight(top_h,input_h)<2.0*tolerance*density_sum)
        add=consume&~merge;write=pop|consume
        destination=torch.where(pop,previous,torch.where(add,(top+1).clamp(max=n-1),top))
        other_h=torch.where(pop,previous_h,input_h)
        other_t=torch.where(pop,previous_t,input_t);other_s=torch.where(pop,previous_s,input_s)
        merged_h=top_h+other_h
        inverse=1.0/torch.where(pop|merge,merged_h,torch.ones_like(merged_h))
        new_t=(top_h*top_t+other_h*other_t)*inverse
        new_s=(top_h*top_s+other_h*other_s)*inverse
        hc=_put(hc,destination,torch.where(add,input_h,merged_h),write)
        tc=_put(tc,destination,torch.where(add,input_t,new_t),write)
        sc=_put(sc,destination,torch.where(add,input_s,new_s),write)
        dt=_put(dt,destination,_get(drt,incoming),add);ds=_put(ds,destination,_get(drs,incoming),add)
        size=size+add.to(torch.int64)-pop.to(torch.int64)
        next_layer=next_layer+consume.to(torch.int64)
        back=(pop|merge)&(size>=2)
    return dict(hc=hc,tc=tc,sc=sc,dt=dt,ds=ds,size=size,next_layer=next_layer,back=back)


def _tridiag_det(lower, upper, size, lam, row_scale):
    det=(lower[1]+upper[1])-lam;derivative=-torch.ones_like(lam)
    previous=torch.ones_like(lam);previous_derivative=torch.zeros_like(lam)
    rescale=1024.0**4;inverse_rescale=1.0/rescale
    for k in range(2,lower.shape[0]):
        active=k<size
        older=row_scale*previous;older_derivative=row_scale*previous_derivative
        prior=row_scale*det;prior_derivative=row_scale*derivative
        diagonal=(lower[k]+upper[k])-lam;product=lower[k]*upper[k-1]
        current=diagonal*prior-product*older
        current_derivative=diagonal*prior_derivative-product*older_derivative-prior
        factor=torch.where(current.abs()>rescale,inverse_rescale,
                           torch.where(current.abs()<inverse_rescale,rescale,1.0))
        previous=torch.where(active,factor*prior,previous)
        previous_derivative=torch.where(active,factor*prior_derivative,previous_derivative)
        det=torch.where(active,factor*current,det)
        derivative=torch.where(active,factor*current_derivative,derivative)
    return det,derivative


def first_baroclinic_wave_speed(h, temperature, salinity, mask, h_to_z, h_to_rz,
                              gravity, rho0, m_s_to_l_t, min_speed, *, min_speed_is_squared=False,
                              better_estimate=False, tolerance=None):
    """Return cg1 for columns (..., layer); selected source branch only.

    Inputs use FP64 on one device. Wet columns require nonnegative thickness
    and positive total thickness. No classical derivative at merges, stopping
    boundaries or the speed floor is claimed. Dry columns return zero.
    min_speed_is_squared=True consumes initialized native min_speed2 directly.
    This static storage convention does not select a second numerical engine.
    better_estimate=True is INTERNAL_WAVE_SPEED_BETTER_EST (the source default) with the
    scalar INTERNAL_WAVE_SPEED_TOL tolerance: thickness-product weights in the stratification
    sum, merges and initial speed, and tolerances tol_Hfrac=0.1*tol, tol_merge=tol/nz.
    """
    if type(better_estimate) is not bool or (better_estimate and (tolerance is None or tolerance.ndim!=0)):
        raise ValueError("The better wave-speed estimate needs a static flag and a scalar tolerance")
    if h.ndim<1 or h.shape[-1]<2 or temperature.shape!=h.shape or salinity.shape!=h.shape or mask.shape!=h.shape[:-1]:
        raise ValueError("Wave-speed columns, layers and mask must match")
    scalars=(h_to_z,h_to_rz,gravity,rho0,m_s_to_l_t,min_speed)
    if any(x.ndim!=0 for x in scalars): raise ValueError("Wave-speed controls must be scalar tensors")
    if any(x.dtype!=MODEL_DTYPE for x in (h,temperature,salinity,mask,*scalars)):
        raise TypeError("The parity path requires float64 tensors")
    if any(x.device!=h.device for x in (temperature,salinity,mask,*scalars)):
        raise ValueError("Wave-speed inputs must use one device")
    if type(min_speed_is_squared) is not bool:
        raise TypeError("Wave-speed floor storage must be static metadata")
    # Three compiled stages (setup, merge blocks, solve): as one region the graph is slow to compile, and with the
    # indexed slot writes Inductor exceeds its recursion limit. Under AD each stage is its plain code.
    h,temperature,salinity=(x.movedim(-1,0) for x in (h,temperature,salinity))
    setup=_wave_setup(h,temperature,salinity,mask,h_to_z,h_to_rz,gravity,rho0,min_speed,
                      min_speed_is_squared=min_speed_is_squared,better_estimate=better_estimate,tolerance=tolerance)
    hf,tf,sf,count,drt,drs,density_sum,eligible=(setup[k] for k in
        ("hf","tf","sf","count","drt","drs","density_sum","eligible"))
    n=h.shape[0]
    hc,tc,sc,dt,ds,size=_convective_layers(hf,tf,sf,drt,drs,count,density_sum,eligible,
        (setup["inverse"],tolerance/float(n)) if better_estimate else None)
    return _wave_solve(hc,tc,sc,dt,ds,size,eligible,h_to_z,gravity,rho0,m_s_to_l_t,
                       better_estimate=better_estimate,tolerance=tolerance)


@primal_region
def _wave_setup(h, temperature, salinity, mask, h_to_z, h_to_rz, gravity, rho0, min_speed, *,
                min_speed_is_squared, better_estimate, tolerance):
    """Thin-layer merge, density partials, the stratification sum and the eligible columns of the wave speed."""
    n=h.shape[0];hf,tf,sf,count=_thin_layers(h,temperature,salinity,0.1*tolerance if better_estimate else None)
    pressure=torch.zeros_like(h[0]);pressures=[]
    for k in range(1,n):
        pressure=pressure+(h_to_rz*gravity)*hf[k-1];pressures.append(pressure)
    dt,ds=wright_full_density_partials(0.5*(tf[1:]+tf[:-1]),
                                    0.5*(sf[1:]+sf[:-1]),torch.stack(pressures,0))
    zero=torch.zeros_like(h[0]);drt=torch.cat((zero.unsqueeze(0),dt),0);drs=torch.cat((zero.unsqueeze(0),ds),0)
    density_sum=zero
    if better_estimate:
        # H_top(K) ascending; the sum runs K=kf..2 with H_bot(K) accumulated from the bottom.
        top=[zero]
        for k in range(1,n):top.append(top[-1]+hf[k-1])
        top=torch.stack(top,0);last=(count-1).clamp(min=0)
        column=_get(top,last)
        positive=column>0.
        inverse=1.0/torch.where(positive,column+_get(hf,last),torch.ones_like(column))
        bottom=zero
        for k in range(n-1,0,-1):
            active=positive&(k<count)
            bottom=torch.where(active,bottom+hf[k],bottom)
            contribution=((top[k]*bottom)*inverse)*torch.clamp_min(
                drt[k]*(tf[k]-tf[k-1])+drs[k]*(sf[k]-sf[k-1]),0.)
            density_sum=density_sum+torch.where(active,contribution,zero)
    else:
        for k in range(1,n):
            contribution=0.5*(hf[k-1]+hf[k])*torch.clamp_min(
                drt[k]*(tf[k]-tf[k-1])+drs[k]*(sf[k]-sf[k-1]),0.)
            density_sum=density_sum+torch.where(k<count,contribution,zero)
    g_rho0=(gravity*h_to_z)/rho0
    min_speed2=min_speed if min_speed_is_squared else min_speed.square()
    eligible=(mask>0.)&(g_rho0*density_sum>min_speed2)
    out=dict(hf=hf,tf=tf,sf=sf,count=count,drt=drt,drs=drs,density_sum=density_sum,eligible=eligible)
    if better_estimate:out["inverse"]=inverse
    return out


@primal_region
def _wave_solve(hc, tc, sc, dt, ds, size, eligible, h_to_z, gravity, rho0, m_s_to_l_t, *, better_estimate, tolerance):
    """The source tridiagonal determinant Newton solve for cg1 on the merged columns."""
    n=hc.shape[0];zero=torch.zeros_like(hc[0]);g_rho0=(gravity*h_to_z)/rho0
    solve=eligible&(size>=2);lower=[zero];upper=[zero];speed2=zero
    if better_estimate:
        # MOM_wave_speed.F90:529-534: H_top/H_bot over the merged layers and 1/H_top(kc+1).
        ctop=[zero]
        for k in range(1,n+1):ctop.append(ctop[-1]+torch.where(k-1<size,hc[k-1],zero))
        cbottom=[zero]*(n+1);running_bottom=zero
        for k in range(n-1,0,-1):
            running_bottom=torch.where(k<size,running_bottom+hc[k],running_bottom);cbottom[k]=running_bottom
        total=_get(torch.stack(ctop,0),size.clamp(max=n))
        speed_inverse=torch.where(total>0.,1.0/torch.where(total>0.,total,torch.ones_like(total)),zero)
    for k in range(1,n):
        active=solve&(k<size)
        gp=g_rho0*(dt[k]*(tc[k]-tc[k-1])+ds[k]*(sc[k]-sc[k-1]))
        lower.append(torch.where(active,1.0/torch.where(active,gp*hc[k-1],torch.ones_like(gp)),zero))
        upper.append(torch.where(active,1.0/torch.where(active,gp*hc[k],torch.ones_like(gp)),zero))
        weight=((ctop[k]*cbottom[k])*speed_inverse) if better_estimate else (hc[k-1]+hc[k])
        speed2=speed2+torch.where(active,gp*weight,zero)
    lower=torch.stack(lower,0);upper=torch.stack(upper,0)
    lam=1.0/torch.where(solve,speed2,torch.ones_like(speed2));running=solve
    row_scale=m_s_to_l_t.square()/4096.0**2
    for _ in range(10):
        det,derivative=_tridiag_det(lower,upper,size,lam,row_scale)
        halve=(derivative>=0.)|(-det>-0.5*lam*derivative)
        delta=-det/torch.where(running&~halve,derivative,torch.ones_like(derivative))
        new_lam=torch.where(halve,0.5*lam,lam+delta)
        delta=torch.where(halve,-new_lam,delta)
        lam=torch.where(running,new_lam,lam)
        running=running&~(delta.abs()<(0.001 if not better_estimate else tolerance)*new_lam)
    positive=solve&(lam>0.)
    return torch.where(positive,1.0/torch.sqrt(torch.where(positive,lam,torch.ones_like(lam))),zero)
