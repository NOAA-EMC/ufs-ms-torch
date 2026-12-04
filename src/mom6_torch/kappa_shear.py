"""Selected Jackson-Hallberg-Legg shear mixing, MOM6 db16644c.

MOM_kappa_shear.F90. See SOURCE_NOTICE.md. Tensor masks retain column-local
iteration exits; Python loops use only constructor limits and allocated shapes.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import math

import torch
from . import _torch_compat
from .precision import MODEL_DTYPE,policy_device

from .bottom_boundary import _sqrt
from .eos_partials import wright_full_density_partials
from .regions import primal_region, region


def _at(values, index):
    """values[index] per column of a level-major (level, *columns) field: neighbouring columns read neighbouring
    addresses (with the level axis innermost, each read would touch a separate memory sector on the GPU)."""
    return torch.gather(values, 0, index.unsqueeze(0)).squeeze(0)


def _ratio(numerator, denominator, active):
    return numerator/torch.where(active, denominator, torch.ones_like(denominator))


# Elementwise per-layer loops run as one operation on the stacked layer axis (axis 0). Each
# element sees the same operations in the same order, so values are bitwise to the loops.
def _levels(first, stop, like):
    """Layer numbers first..stop-1, shaped to broadcast against a stacked plane list."""
    return torch.arange(first, stop, device=like.device).reshape(-1, *([1]*like.ndim))


def _layers(x):
    """A stacked level field as its level list, unbound inside the region trace as the region
    boundary unbinds it; unbind fixes the level count, which a symbolic len() would not."""
    return list(x.unbind(0)) if isinstance(x,torch.Tensor) else list(x)


def _stacked(values):
    """Region outputs with each level list stacked on axis 0, as the region boundary stacks it.

    The column solver keeps level fields stacked (levels, columns) between regions, so compaction,
    merges and region calls are single operations instead of one eager view per level."""
    return {n:torch.stack(x) if isinstance(x,list) else x for n,x in values.items()}


def _owners(index, size):
    """For positions 0..size-1 of a full axis: the slot of a nonempty ascending index without repeats
    that may own each position, and whether it does."""
    position = torch.arange(size, device=index.device)
    slot = torch.searchsorted(index, position).clamp_max(index.numel()-1)
    return slot, index.index_select(0, slot) == position


def _write(full, dim, slot, owned, values):
    """full with the owned positions of axis dim taken from values (see _owners)."""
    return torch.where(owned.reshape(-1, *([1]*(full.ndim-dim-1))), values.index_select(dim, slot), full)


def _copy(full, dim, index, values):
    """full.index_copy(dim, index, values) for a nonempty ascending index without repeats.

    Each position takes its owner's row by selection; deterministic CUDA index_copy would sort."""
    return _write(full, dim, *_owners(index, full.shape[dim]), values)


def _host_count(mask, flag=None):
    """The host read of a compaction point: how many entries of mask are True, and whether any entry
    of flag is (False without flag).

    One data-dependent shape carries both numbers (a bincount has its largest value plus one entries),
    so each compaction point synchronizes once and no tensor is converted to a Python scalar."""
    code = 2*mask.sum() if flag is None else 2*mask.sum()+flag.any()
    size = torch.bincount(code.reshape(1)).shape[0]-1
    return size//2, size%2 == 1


def _bucket(count, size):
    """The smallest batch size of one fixed geometric set (multiples of 8, about four per octave) that
    holds count columns, or size when that is not smaller. Compacted shapes then come from a bounded
    set that does not depend on the data."""
    bucket = 8
    while bucket < count:bucket = 8*math.ceil(bucket*2**.25/8)
    return min(bucket, size)


# Replayed host reads (policy, by device type). A forward-only calculate_kappa_shear call of a shape seen before replays
# the counts its last live call read at every compaction point, with REPLAY_HEADROOM, instead of reading them: the
# passes then queue without a host synchronization at each compaction point.
# Each replayed point compares on the device: more active columns than the replayed
# bucket holds, active columns where the record had none, or Newton-mode columns where it ran the pass without the
# coupled section. One host read at the end of the call checks that flag; on a mismatch the call runs again with live
# reads and records them. A larger bucket only carries more inactive columns, whose updates are all masked, and an
# extra pass on no active column changes nothing, so a replayed call returns the bytes of the live one. Calls that
# record a derivative keep the live reads.
REPLAY_DEVICES=frozenset({"cuda"})
REPLAY_HEADROOM=1.05
# A replayed call reads its mismatch flag once more at this point and, on a mismatch, stops and reruns live. Between
# intervals of a forecast the counts change, and a replay often mismatches at one of its first points; without this
# read each such call would run twice in full.
REPLAY_EARLY_CHECK=16


class _ReplayMiss(Exception):
    """A replayed call whose early mismatch check failed (see REPLAY_EARLY_CHECK)."""
_SCHEDULES={}
_replay=None


class _Replay:
    """The host reads of one calculate_kappa_shear call: recorded (reads None) or replayed from reads."""
    def __init__(self,reads=None):
        self.reads=reads;self.position=0;self.mismatch=None;self.recorded=[];self.diverged=False


def _count(mask, flag=None):
    """_host_count of a kappa compaction point, or its replayed value (see REPLAY_DEVICES)."""
    if _replay is None:return _host_count(mask,flag)
    if _replay.reads is None:
        out=_host_count(mask,flag);_replay.recorded.append(out);return out
    if _replay.position>=len(_replay.reads):
        _replay.diverged=True;return _host_count(mask,flag)   # more points than the record: the call reruns live
    number,coupled=_replay.reads[_replay.position];_replay.position+=1
    number=math.ceil(number*REPLAY_HEADROOM)
    bad=mask.sum()>(_bucket(number,mask.shape[0]) if number else 0)
    if flag is not None and not coupled:bad=bad|flag.any()
    _replay.mismatch=bad if _replay.mismatch is None else _replay.mismatch|bad
    if _replay.position==REPLAY_EARLY_CHECK and _host_count(_replay.mismatch.reshape(1))[0]:raise _ReplayMiss
    return number,coupled


def _records_derivatives(tensors):
    return (_torch_compat.functorch_active() or _torch_compat.forward_ad_active() or
            (torch.is_grad_enabled() and any(x.requires_grad for x in tensors)))


def _selection(active, size):
    """Ascending indices of size columns: every active column, then the first inactive ones.

    A column that does not run is masked out of every later update, so carrying it is exact."""
    idle = ~active
    keep = active | (idle & (torch.cumsum(idle, 0) <= size-active.sum()))
    return torch.searchsorted(torch.cumsum(keep, 0), torch.arange(1, size+1, device=active.device))


@region(primal_only=True,static_shapes=False)
def _gathered(_,v):
    """The selected columns (last axis) of each value, as one region (compaction)."""
    return {n:x.index_select(x.ndim-1,v["selection"]) for n,x in v["values"].items()}


@region(primal_only=True,static_shapes=False)
def _written_back(_,v):
    """Each parent value with the selected columns (last axis) taken from the compacted one (_owners and _write for
    every field of a compaction level as one region; eagerly, many operations per level)."""
    parent=v["parent"];size=next(iter(parent.values())).shape[-1]
    slot,owned=_owners(v["selection"],size)
    return {n:_write(x,x.ndim-1,slot,owned,v["kept"][n]) for n,x in parent.items()}


def _compact(values,selection):
    """The selected columns (last axis) of each value."""
    return _gathered(None,dict(values=values,selection=selection))


_PROJECT_INPUTS=("kappa","state","dt","h","inverse_spacing","buoy_t","buoy_s","underflow","count","ks","ke",
    "n2_old","s2_old","l_to_z")


def _project(kappa, state, dt, h, inverse_spacing, buoy_t, buoy_s, underflow, count, ks, ke,
             n2_old, s2_old, l_to_z):
    """Source projected-state tridiagonal solve, with one-based plane lists."""
    # Column planes enter as 1-D views, so (y,x) and compacted columns share one graph.
    # Compacted columns are already 1-D; reshaping them would only add view calls.
    shape=count.shape
    def flat(x):
        if x.shape==shape:return x.reshape(-1)
        return x.reshape(x.shape[0],-1) if x.shape[1:]==shape else x
    values=dict(zip(_PROJECT_INPUTS,(kappa,state,dt,h,inverse_spacing,buoy_t,buoy_s,
        underflow.reshape(1),count,ks,ke,n2_old,s2_old,l_to_z.reshape(1))))
    if len(shape)!=1:values=torch.utils._pytree.tree_map(flat,values)
    out=_projected(None,values)
    if len(shape)!=1:out=torch.utils._pytree.tree_map(lambda x:x.reshape(*x.shape[:-1],*shape),out)
    return out["result"],out["n2"],out["s2"]


@region(stack_outputs=True)
def _projected(_,v):
    kappa,state,dt,h,inverse_spacing,buoy_t,buoy_s,underflow,count,ks,ke,n2_old,s2_old,l_to_z=\
        (v[n] for n in _PROJECT_INPUTS)
    kappa,h,inverse_spacing,buoy_t,buoy_s,n2_old,s2_old=(_layers(x) for x in (kappa,h,inverse_spacing,buoy_t,buoy_s,n2_old,s2_old))
    state=[_layers(x) for x in state]
    length=len(h)-1;zero=torch.zeros_like(h[1]);one=torch.ones_like(zero)
    result=[list(x) for x in state];coeff=[zero]*(length+2)
    valid=ks<=ke;running=valid&(dt>0.)
    down=zero;complement=one
    for k in range(1,length+1):
        first=running&(ks==k);middle=running&(ks<k)&(k<ke);last=running&(ke==k)
        below=dt*(kappa[k+1]*inverse_spacing[k+1])
        upper=down
        first_pivot=_ratio(one,h[k]+below,first)
        first_complement=h[k]*first_pivot
        diagonal=h[k]+complement*upper
        middle_pivot=_ratio(one,diagonal+below,middle)
        last_pivot=_ratio(one,diagonal,last)
        no_slip=_ratio(one,diagonal+torch.where(ke==count,below,zero),last)
        coeff[k+1]=torch.where(first,below*first_pivot,
                              torch.where(middle,below*middle_pivot,coeff[k+1]))
        for index,x in enumerate(state):
            start=(first_pivot*h[k])*x[k]
            interior=middle_pivot*(h[k]*x[k]+upper*result[index][k-1])
            end=(no_slip if index<2 else last_pivot)*(h[k]*x[k]+upper*result[index][k-1])
            if index<2:end=torch.where(end.abs()<underflow,zero,end)
            value=torch.where(first,start,torch.where(middle,interior,result[index][k]))
            result[index][k]=torch.where(last,end,value)
        complement=torch.where(first,first_complement,torch.where(middle,diagonal*middle_pivot,complement))
        down=torch.where(first|middle,below,down)
    for k in range(length-1,0,-1):
        active=running&(ks<=k)&(k<ke)
        for index in range(4):
            value=result[index][k]+coeff[k+1]*result[index][k+1]
            if index<2:value=torch.where(value.abs()<underflow,zero,value)
            result[index][k]=torch.where(active,value,result[index][k])
    for k in range(1,length+1):
        for index in range(4):
            value=state[index][k]
            if index<2:value=torch.where(value.abs()<underflow,zero,value)
            result[index][k]=torch.where(valid&(dt<=0.),value,result[index][k])
    n2=list(n2_old);s2=list(s2_old)
    for k in range(1,length+2):
        boundary=valid&((k==1)|(count+1==k))
        active=valid&(ks<=k)&(k<=ke+1)&(k>=2)&(k<=count)
        if k>=2 and k<=length:
            upper=[torch.where(ks==k,x[k-1],y[k-1]) for x,y in zip(state,result)]
            lower=[torch.where(ke+1==k,x[k],y[k]) for x,y in zip(state,result)]
            shear=((lower[0]-upper[0]).square()+(lower[1]-upper[1]).square())*(l_to_z*inverse_spacing[k]).square()
            buoy=torch.clamp_min(inverse_spacing[k]*(buoy_t[k]*(upper[2]-lower[2])+buoy_s[k]*(upper[3]-lower[3])),0.)
            s2[k]=torch.where(active,shear,s2[k]);n2[k]=torch.where(active,buoy,n2[k])
        s2[k]=torch.where(boundary,zero,s2[k]);n2[k]=torch.where(boundary,zero,n2[k])
    return dict(result=result,n2=n2,s2=s2)


@region(stack_outputs=True)
def _rino_alternating(_,v):
    """Source Richardson pass, alternating section; returns the state it assigns."""
    n2,s2,inverse_layers,h_int,dz_int,dz_h_int,boundary_inverse,decay,e,ksrc,kappa,tke,kq,dq,dk,cq,ck,aq,inverse_length,dqd_k,dkd_q,dqdz=(_layers(v[n]) for n in _PASS_LISTS)
    f2,count,first,last,ks,ke,ks_prev,ke_prev,newton,abort,newton_error,running,zero,one,minimum=(v[n] for n in _PASS_PLANES)
    q0,background,trunc,inverse_lambda,tolerance=(v[n] for n in _PASS_CONTROLS)
    length=len(inverse_layers)-1
    first_pass=v["first_pass"]
    alternating=running&~newton
    tke_end=torch.minimum(torch.maximum(ke,ke_prev)+1,count+1)
    for k in range(1,length+1):
        active=alternating&(k<=torch.minimum(tke_end,count))
        aq[k]=torch.where(active,(.5*(kappa[k]+kappa[k+1])+background)*inverse_layers[k],aq[k])
    dq[1]=torch.where(alternating,-tke[1],dq[1]);tke[1]=torch.where(alternating,q0,tke[1])
    cq[2]=torch.where(alternating,zero,cq[2]);q_complement=one
    for k in range(2,length+1):
        active=alternating&(k<tke_end)
        source=dz_h_int[k]*(kappa[k]+background)*s2[k]+q0*decay[k]
        diagonal=h_int[k]*(decay[k]+dz_h_int[k]*n2[k]*kq[k])+q_complement*aq[k-1]
        pivot=_ratio(one,diagonal+aq[k],active)
        dq[k]=torch.where(active,-tke[k],dq[k])
        tke[k]=torch.where(active,pivot*(h_int[k]*source+aq[k-1]*tke[k-1]),tke[k])
        cq[k+1]=torch.where(active,aq[k]*pivot,cq[k+1]);q_complement=torch.where(active,diagonal*pivot,q_complement)
    deep_update=torch.zeros_like(running)
    for k in range(2,length+2):
        active=alternating&(tke_end==k);bottom=active&(k==count+1)
        tke[k]=torch.where(bottom,minimum,tke[k]);dq[k]=torch.where(bottom,zero,dq[k])
        if k<=length:
            middle=active&~bottom
            source=dz_h_int[k]*background*s2[k]+q0*decay[k]
            pivot=_ratio(one,(h_int[k]*decay[k]+q_complement*aq[k-1])+aq[k],middle)
            coefficient=aq[k]*pivot
            value=torch.maximum(_ratio(pivot*(h_int[k]*source+aq[k-1]*tke[k-1])+
                coefficient*(tke[k+1]-e[k+1]*tke[k]),1.-coefficient*e[k+1],middle),minimum)
            dq[k]=torch.where(middle,value-tke[k],dq[k]);tke[k]=torch.where(middle,value,tke[k])
            cq[k+1]=torch.where(middle,coefficient,cq[k+1]);deep_update=deep_update|middle
    deep_end=count+2
    for k in range(3,length+2):
        active=deep_update&(k>tke_end)
        change=e[k]*dq[k-1];value=torch.maximum(tke[k]+change,minimum)
        dq[k]=torch.where(active,change,dq[k]);tke[k]=torch.where(active,value,tke[k])
        stop=active&(change.abs()<1e-16*value)
        deep_end=torch.where(stop,k,deep_end);deep_update=deep_update&~stop
    # Source zeroes stale deeper dQ until the first already-zero entry.
    clear=alternating&(tke_end<count+1)
    for k in range(3,length+1):
        active=clear&(k>deep_end)
        clear=clear&~(active&(dq[k]==0.))
        dq[k]=torch.where(active&clear,zero,dq[k])
    for k in range(length,0,-1):
        active=alternating&(k<tke_end)
        value=torch.maximum(tke[k]+cq[k+1]*tke[k+1],minimum)
        dq[k]=torch.where(active,value+dq[k],dq[k]);tke[k]=torch.where(active,value,tke[k])
    ks_prev=torch.where(alternating,ks,ks_prev);ke_prev=torch.where(alternating,ke,ke_prev)
    dk[1]=torch.where(alternating,zero,dk[1]);ck[2]=torch.where(alternating,zero,ck[2]);k_complement=one
    forward=alternating
    for k in range(2,length+1):
        active=forward&(k<=count)
        # Source itt==1 sets I_Ld2 at every level before the sweep; later passes stop at its exit.
        refresh=torch.where(first_pass,alternating,forward)&(k<=count)
        inverse_length[k]=torch.where(refresh,dz_h_int[k]*(n2[k]*inverse_lambda+f2)/tke[k]+boundary_inverse[k],inverse_length[k])
        diagonal=h_int[k]*inverse_length[k]+k_complement*inverse_layers[k-1]
        pivot=_ratio(one,diagonal+inverse_layers[k],active)
        value=pivot*(inverse_layers[k-1]*kappa[k-1]+h_int[k]*ksrc[k])
        complement=diagonal*pivot
        small=value<complement*trunc
        value=torch.where(small,zero,torch.where(value<2.*complement*trunc,2.*(value-complement*trunc),value))
        dk[k]=torch.where(active,-kappa[k],dk[k]);kappa[k]=torch.where(active,value,kappa[k])
        ck[k+1]=torch.where(active,inverse_layers[k]*pivot,ck[k+1]);k_complement=torch.where(active,complement,k_complement)
        stop=active&small&(k>last)
        ke=torch.where(stop,k-1,ke);kq[k]=torch.where(stop,zero,kq[k]);forward=forward&~stop
    for k in range(2,length+1):
        endpoint=alternating&(ke==k)
        kq[k]=torch.where(endpoint,kappa[k]/tke[k],kq[k]);dk[k]=torch.where(endpoint,dk[k]+kappa[k],dk[k])
        clear=alternating&(k>=ke+2)&(k<=ke_prev)
        dk[k]=torch.where(clear,-kappa[k],dk[k]);kappa[k]=torch.where(clear,zero,kappa[k]);kq[k]=torch.where(clear,zero,kq[k])
    backward=alternating
    for k in range(length-1,1,-1):
        active=backward&(k<ke)
        value=kappa[k]+ck[k+1]*kappa[k+1];small=value<=trunc
        value=torch.where(small,zero,torch.where(value<2.*trunc,2.*(value-trunc),value))
        kappa[k]=torch.where(active,value,kappa[k]);stop=active&small&(k<first)
        ks=torch.where(stop,k+1,ks);kq[k]=torch.where(stop,zero,kq[k]);backward=backward&~stop
        dk[k]=torch.where(active&~stop,dk[k]+value,dk[k]);kq[k]=torch.where(active&~stop,value/tke[k],kq[k])
    for k in range(2,length+1):
        clear=alternating&(k>=ks_prev)&(k<=ks-2)
        kappa[k]=torch.where(clear,zero,kappa[k]);kq[k]=torch.where(clear,zero,kq[k])

    return dict(dq=dq,tke=tke,cq=cq,ks_prev=ks_prev,ke_prev=ke_prev,dk=dk,ck=ck,aq=aq,inverse_length=inverse_length,kappa=kappa,ke=ke,kq=kq,ks=ks)


@region(stack_outputs=True)
def _rino_coupled(_,v):
    """Source Richardson pass, coupled section; returns the state it assigns."""
    n2,s2,inverse_layers,h_int,dz_int,dz_h_int,boundary_inverse,decay,e,ksrc,kappa,tke,kq,dq,dk,cq,ck,aq,inverse_length,dqd_k,dkd_q,dqdz=(_layers(v[n]) for n in _PASS_LISTS)
    f2,count,first,last,ks,ke,ks_prev,ke_prev,newton,abort,newton_error,running,zero,one,minimum=(v[n] for n in _PASS_PLANES)
    q0,background,trunc,inverse_lambda,tolerance=(v[n] for n in _PASS_CONTROLS)
    length=len(inverse_layers)-1
    first_pass=v["first_pass"]
    coupled=running&newton
    # Coupled Newton elimination. Preserve partial work when a pivot aborts.
    ks_prev=torch.where(coupled,ks,ks_prev);ke_prev=torch.where(coupled,ke,ke_prev)
    ks=torch.where(coupled,2,ks);ke=torch.where(coupled,count,ke)
    dk[1]=torch.where(coupled,zero,dk[1]);dkd_q[1]=torch.where(coupled,zero,dkd_q[1])
    dq[1]=torch.where(coupled,zero,dq[1]);ck[2]=torch.where(coupled,zero,ck[2]);cq[2]=torch.where(coupled,zero,cq[2])
    dqd_k[2]=torch.where(coupled,zero,dqd_k[2]);k_complement=one;q_complement=one
    aq[1]=torch.where(coupled,(.5*(kappa[1]+kappa[2])+background)*inverse_layers[1],aq[1])
    dqdz[1]=torch.where(coupled,.5*(tke[1]-tke[2])*inverse_layers[1],dqdz[1])
    forward=coupled
    for k in range(2,length+1):
        active=forward&(k<=count)
        # The source skips these columns; their 1e-20 floor overflows inverse_q**2 in FP32.
        inverse_q=_ratio(one,tke[k],active) if tke[k].dtype==torch.float32 else 1./tke[k]
        il=(n2[k]*inverse_lambda+f2)*dz_h_int[k]*inverse_q+boundary_inverse[k]
        inverse_length[k]=torch.where(active,il,inverse_length[k])
        source=h_int[k]*(ksrc[k]-il*kappa[k])+inverse_layers[k-1]*(kappa[k-1]-kappa[k])-inverse_layers[k]*(kappa[k]-kappa[k+1])
        decay_k=-inverse_layers[k-1]*dqd_k[k]*dkd_q[k-1]+h_int[k]*il
        bad=active&(decay_k<0.);abort=abort|bad;forward=forward&~bad;active=active&~bad
        pivot=_ratio(one,inverse_layers[k]+inverse_layers[k-1]*k_complement+decay_k,active)
        coefficient=pivot*inverse_layers[k];complement=pivot*(inverse_layers[k-1]*k_complement+decay_k)
        coupling=pivot*(inverse_layers[k-1]*dkd_q[k-1]*cq[k]+dz_int[k]*(n2[k]*inverse_lambda+f2)*inverse_q.square()*kappa[k])
        change=pivot*(source+inverse_layers[k-1]*dk[k-1]+inverse_layers[k-1]*dkd_q[k-1]*dq[k-1])
        change=torch.where(change<=complement*(trunc-kappa[k]),-complement*kappa[k],
            torch.where(change<complement*(2.*trunc-kappa[k]),2.*change-complement*(2.*trunc-kappa[k]),change))
        ck[k+1]=torch.where(active,coefficient,ck[k+1]);dkd_q[k]=torch.where(active,coupling,dkd_q[k])
        dk[k]=torch.where(active,change,dk[k]);k_complement=torch.where(active,complement,k_complement)
        aq[k]=torch.where(active,(.5*(kappa[k]+kappa[k+1])+background)*inverse_layers[k],aq[k])
        dqdz[k]=torch.where(active,.5*(tke[k]-tke[k+1])*inverse_layers[k],dqdz[k])
        qsource=h_int[k]*((dz_h_int[k]*((kappa[k]+background)*s2[k]-kappa[k]*n2[k]))-
            (tke[k]-q0)*decay[k])-(aq[k]*(tke[k]-tke[k+1])-aq[k-1]*(tke[k-1]-tke[k]))
        v1=aq[k-1]+dqdz[k-1]*dkd_q[k-1]
        v2=(v1*dqd_k[k]+dqdz[k-1]*ck[k])+((dqdz[k-1]-dqdz[k])+dz_int[k]*(s2[k]-n2[k]))
        decay_q=h_int[k]*decay[k]-dqdz[k-1]*dkd_q[k-1]*cq[k]-v2*dkd_q[k]
        bad=active&(decay_q<0.);abort=abort|bad;forward=forward&~bad;active=active&~bad
        qpivot=_ratio(one,aq[k]+(q_complement*aq[k-1]+decay_q),active)
        qcomp=(q_complement*aq[k-1]+decay_q)*qpivot
        cq[k+1]=torch.where(active,aq[k]*qpivot,cq[k+1]);q_complement=torch.where(active,qcomp,q_complement)
        dqd_k[k+1]=torch.where(active,(v2*ck[k+1]-dqdz[k])*qpivot,dqd_k[k+1])
        dq[k]=torch.where(active,torch.maximum(qpivot*((v1*dq[k-1]+dqdz[k-1]*dk[k-1])+(v2*dk[k]+qsource)),
            qcomp*(-.5*tke[k])),dq[k])
        stop=active&~first_pass&(k>last)&(dk[k]==0.)&((kappa[k]+kappa[k+1])==0.)
        ke=torch.where(stop,k-1,ke);forward=forward&~stop
    success=coupled&~abort
    for k in range(2,length+2):
        boundary=success&(ke==count)&(k==count+1)
        dk[k]=torch.where(boundary,zero,dk[k]);dkd_q[k]=torch.where(boundary,zero,dkd_q[k]);dq[k]=torch.where(boundary,zero,dq[k])
        if k<=length:
            endpoint=success&(ke<count)&(k==ke+1)
            change=_ratio(dq[k],1.-cq[k+1]*e[k+1],endpoint)
            dq[k]=torch.where(endpoint,change,dq[k]);tke[k]=torch.where(endpoint,torch.maximum(tke[k]+change,minimum),tke[k])
    deep=success&(ke<count)
    for k in range(3,length+2):
        active=deep&(k>=ke+2)
        change=torch.maximum(e[k]*dq[k-1],-.5*tke[k]);value=torch.maximum(tke[k]+change,minimum)
        dk[k]=torch.where(active,zero,dk[k]);dq[k]=torch.where(active,change,dq[k]);tke[k]=torch.where(active,value,tke[k])
        deep=deep&~(active&(change.abs()<1e-16*value))
    for k in range(length,1,-1):
        active=success&(k<=ke)
        change_q=torch.maximum(dq[k]+(cq[k+1]*dq[k+1]+dqd_k[k+1]*dk[k+1]),-.5*tke[k])
        dq[k]=torch.where(active,change_q,dq[k]);tke[k]=torch.where(active,torch.maximum(tke[k]+change_q,minimum),tke[k])
        change=dk[k]+(ck[k+1]*dk[k+1]+dkd_q[k]*change_q)
        small=change<=trunc-kappa[k];partial=change<2.*trunc-kappa[k]
        adjusted=torch.where(small,-kappa[k],torch.where(partial,2.*change-(2.*trunc-kappa[k]),change))
        value=torch.where(small,zero,torch.where(partial,torch.clamp_min(kappa[k]+adjusted,0.),kappa[k]+adjusted))
        ks=torch.where(active&small&(k<first)&(k+1>ks),k+1,ks)
        ks=torch.where(active&~small&(k<=ks),2,ks)
        dk[k]=torch.where(active,adjusted,dk[k]);kappa[k]=torch.where(active,value,kappa[k])
    change=torch.maximum(dq[1]+cq[2]*dq[2]+dqd_k[2]*dk[2],minimum-tke[1])
    dq[1]=torch.where(success,change,dq[1]);tke[1]=torch.where(success,torch.maximum(tke[1]+change,minimum),tke[1])
    dk[1]=torch.where(success,zero,dk[1])

    return dict(ks_prev=ks_prev,ke_prev=ke_prev,ks=ks,ke=ke,dk=dk,dkd_q=dkd_q,dq=dq,ck=ck,cq=cq,dqd_k=dqd_k,aq=aq,dqdz=dqdz,tke=tke,inverse_length=inverse_length,abort=abort,kappa=kappa)


@region(stack_outputs=True)
def _rino_inspect(_,v):
    """Source Richardson pass, inspect section; returns the state it assigns."""
    n2,s2,inverse_layers,h_int,dz_int,dz_h_int,boundary_inverse,decay,e,ksrc,kappa,tke,kq,dq,dk,cq,ck,aq,inverse_length,dqd_k,dkd_q,dqdz=(_layers(v[n]) for n in _PASS_LISTS)
    f2,count,first,last,ks,ke,ks_prev,ke_prev,newton,abort,newton_error,running,zero,one,minimum=(v[n] for n in _PASS_PLANES)
    q0,background,trunc,inverse_lambda,tolerance=(v[n] for n in _PASS_CONTROLS)
    length=len(inverse_layers)-1
    inspect=running&(tolerance<newton_error)&~abort
    newton_test=torch.where(newton,2.*newton_error,newton_error)
    within=torch.ones_like(running);newton=torch.where(inspect,torch.ones_like(newton),newton)
    testing=running
    for k in range(2,length+1):
        active=testing&(k>=torch.minimum(ks,ks_prev))&(k<=torch.maximum(ke,ke_prev))
        mean=background+(kappa[k]-.5*dk[k])
        large=active&inspect&(dk[k].abs()>newton_test*mean)
        moderate=active&inspect&~large&(dk[k].abs()>tolerance*mean)
        abort=abort|(large&newton);within=within&~large&~moderate;newton=newton&~large
        testing=testing&~large&~(moderate&~newton)
        qlarge=testing&active&inspect&(dq[k].abs()>newton_test*(tke[k]-.5*dq[k]))
        abort=abort|(qlarge&newton);newton=newton&~qlarge;testing=testing&~(qlarge&~within)
        simple=active&~inspect&(dk[k].abs()>tolerance*mean)
        within=within&~simple;testing=testing&~simple
    reset=running&abort
    newton=torch.where(reset,torch.zeros_like(newton),newton);newton_error=torch.where(reset,.5*newton_error,newton_error)
    ke_prev=torch.where(reset,count,ke_prev)
    for k in range(2,length+1):kq[k]=torch.where(reset&(k<=count),kappa[k]/torch.maximum(tke[k],minimum),kq[k])
    abort=torch.zeros_like(abort);running=running&~within
    return dict(newton=newton,newton_error=newton_error,ke_prev=ke_prev,abort=abort,running=running,kq=kq)


_PASS_LISTS=('n2', 's2', 'inverse_layers', 'h_int', 'dz_int', 'dz_h_int', 'boundary_inverse', 'decay', 'e', 'ksrc', 'kappa', 'tke', 'kq', 'dq', 'dk', 'cq', 'ck', 'aq', 'inverse_length', 'dqd_k', 'dkd_q', 'dqdz')
_PASS_PLANES=('f2', 'count', 'first', 'last', 'ks', 'ke', 'ks_prev', 'ke_prev', 'newton', 'abort', 'newton_error', 'running', 'zero', 'one', 'minimum')
_PASS_CONTROLS=('q0', 'background', 'trunc', 'inverse_lambda', 'tolerance')
_PASS_CHANGED_LISTS=('kappa', 'tke', 'kq', 'dq', 'dk', 'cq', 'ck', 'aq', 'inverse_length', 'dqd_k', 'dkd_q', 'dqdz')
_PASS_CHANGED=('ks', 'ke', 'ks_prev', 'ke_prev', 'newton', 'abort', 'newton_error', 'running')
# The solve's kept results, and the planes that hold one value in every column.
_KEPT=('kappa', 'tke', 'kq', 'inverse_length', 'newton', 'ks', 'ke')
_CONSTANT_PLANES=('zero', 'one', 'minimum')
# Policy, by device type: Richardson passes per host read in _find_kappa_tke (1: a read before every
# pass). More passes per read cost more masked column-passes and save synchronizations. CPU compute
# grows with the carried columns; on CUDA the synchronizations and launches dominate, so it reads less often there.
RINO_PASSES_PER_READ={"cpu":2,"cuda":8}


def _paced(sections,changed,coupled,limit,v):
    """One source Richardson pass over the columns that run it: running, fewer than limit passes done
    and, without the coupled section, outside Newton mode. Columns that do not run it keep every value
    (abort is zero between passes); their running flag and pass count return unchanged."""
    v=dict(v);running=v["running"];active=running&(v["done"]<limit)
    if not coupled:active=active&~v["newton"]
    v["running"]=active
    for section in sections:v.update(section(None,v))
    out={n:v[n] for n in changed}
    out["running"]=torch.where(active,v["running"],running);out["done"]=v["done"]+active
    return out


@region(stack_outputs=True)
def _rino_pass(static,v):
    """One source Richardson pass: the alternating, coupled and inspect sections in one region.

    The sections run in source order on the same values; their level lists pass from one section
    to the next without the region-boundary stack/unbind copies, so every element sees the same
    arithmetic as three separate regions. Compiled, one pass is one graph and one region call
    (fewer kernels and less call overhead). Eager cost is per-op
    dispatch and does not change. static is (limit, fusion): limit is the source pass limit (see _paced);
    fusion (SMALL_PASS_FUSION) only selects a compiled variant and its Inductor fusion limit."""
    return _paced(_SECTIONS,_PASS_CHANGED_LISTS+_PASS_CHANGED,True,static[0],v)


_FAST_CHANGED_LISTS=('kappa', 'tke', 'kq', 'dq', 'dk', 'cq', 'ck', 'aq', 'inverse_length')


@region(stack_outputs=True)
def _rino_fast(static,v):
    """One source Richardson pass for columns outside Newton mode: the alternating and inspect sections.

    The coupled section assigns nothing to such a column (every assignment is masked by running&newton),
    so their values are those of _rino_pass; Newton-mode columns wait (see _paced). static as _rino_pass."""
    return _paced((_SECTIONS[0],_SECTIONS[2]),_FAST_CHANGED_LISTS+_PASS_CHANGED,False,static[0],v)


# Fusion policy for small passes, by device type: (columns, max_fusion_size). A pass over at most that many columns
# compiles as its own variant with that Inductor fusion limit (default 64). Most host reads start blocks of passes
# over few columns, and most of the stage's kernels are short: such a pass costs the fixed time of its kernel
# launches, not its data, so fewer and larger kernels pay off there, while the full-width passes keep the default
# limit (larger fusion limits spill there). Fusion moves no
# operation within an element, so the bits do not change with FP contraction off.
SMALL_PASS_FUSION={"cuda":(4096,256)}


def _small_pass_settings(fusion):
    """Inductor settings of a small-pass variant: its fusion limit, and no coordinate-descent launch tuning (a launch
    shape over a few thousand columns changes little, and tuning recompiles each candidate shape of a large fused
    kernel, which makes a cold compile with a large fusion limit very long). Launch shapes change no bits."""
    return {"max_fusion_size":fusion,"coordinate_descent_tuning":False} if fusion else None
for _function in (_rino_pass,_rino_fast):
    _function.__wrapped__._fusion_for=lambda static:_small_pass_settings(static[1])


def _rino_block(limit,length,coupled,starts,flags,v):
    """length consecutive source Richardson passes between two host reads of _find_kappa_tke: _rino_pass
    (coupled) or _rino_fast each time, with the first-pass flag True only for the first pass of the solve
    (starts). The same region calls in the same order as one call per pass; as one CUDA graph stage
    (cuda_graph.STAGES) the passes replay together, so their carried values stay in the graph between
    passes instead of being copied out and back per pass. flags = (False, True) one-element tensors."""
    changed={}
    small=SMALL_PASS_FUSION.get(policy_device(v["running"]))
    static=(limit,small[1] if small is not None and v["running"].numel()<=small[0] else None)
    for index in range(length):
        out=(_rino_pass if coupled else _rino_fast)(static,{**v,**changed,"first_pass":flags[starts and index==0]})
        changed.update(out)
    return changed


# The section bodies, bound at import; the section regions remain for direct callers.
_SECTIONS=(_rino_alternating.__wrapped__,_rino_coupled.__wrapped__,_rino_inspect.__wrapped__)


# Primal only: a region recompute would reorder its cotangent sums and so change the rounding of
# reverse-mode results. Compacted column counts vary, so shapes stay dynamic.
@region(primal_only=True,static_shapes=False)
def _tke_start(_,v):
    """Shear sources, TKE decay, initial kappa/TKE and the top-down TKE elimination factors."""
    inverse_layers,h_int=(_layers(v[n]) for n in ("inverse_layers","h_int"))
    count,zero,one,minimum,background,crit=(v[n] for n in ("count","zero","one","minimum","background","crit"))
    length=len(inverse_layers)-1
    # Stacked inputs are used as they come: restacking their level views costs one copy kernel per level and use.
    # Outputs computed stacked are returned stacked; only e is built level by level.
    # One view per stacked input collects this function's uses before they reach the input, as level
    # views and a restack would, so reverse mode adds the same terms in the same order.
    n2,s2=v["n2"].view_as(v["n2"]),v["s2"].view_as(v["s2"])
    level=_levels(2,length+1,count);n2_k=n2[2:length+1];s2_k=s2[2:length+1]
    unstable=(level<=count)&(n2_k<crit*s2_k)
    factor=2.*v["shearmix_rate"]*_sqrt(torch.where(unstable,s2_k,zero))
    source=torch.where(unstable,factor*_ratio(crit*s2_k-n2_k,crit*s2_k+v["fri_curvature"]*n2_k,unstable),zero)
    first=torch.where(unstable,level,count+1).amin(0);last=torch.where(unstable,level,torch.zeros_like(count)).amax(0)
    has_source=first<=last
    decay_s=_sqrt(v["n_decay"].square()*n2+v["shear_decay"].square()*s2);decay=list(decay_s.unbind(0))
    kappa_s=torch.where(has_source,v["kappa_in"],zero);kq_s=torch.where(has_source,v["kq_in"],zero)
    positive=(kappa_s>0.)&(kq_s>0.)
    tke=torch.where(has_source&positive,_ratio(kappa_s,kq_s,positive),minimum)
    level=_levels(1,length+2,count)
    kappa=torch.cat((kappa_s[:1],torch.where((level==1)|(count+1==level),zero,kappa_s[1:])))
    e=[zero]*(length+2);omega=one;eden=zero
    for k in range(length,1,-1):
        active=k<=count
        initial=background*inverse_layers[k]
        eden=torch.where(count==k,initial,eden)
        first_term=h_int[k]*decay[k]+omega*eden
        next_eden=background*inverse_layers[k-1]
        inverse=_ratio(one,next_eden+first_term,active)
        e[k]=torch.where(active,next_eden*inverse,zero)
        omega=torch.where(active,first_term*inverse,omega);eden=torch.where(active,next_eden,eden)
    # Built here, in place of a level-list stack, with the zero levels made last to first: reverse mode then adds
    # their cotangents to zero's in a stack's order (levels 0, 1, length+1).
    last_zero=zero[None];second_zero=zero[None];first_zero=zero[None]
    ksrc=torch.cat((first_zero,second_zero,source,last_zero))
    return _stacked(dict(ksrc=ksrc,first=first,last=last,has_source=has_source,decay=decay_s,tke=tke,kq=kq_s,kappa=kappa,e=e))


def _find_kappa_tke(n2,s2,kappa_in,inverse_layers,h_int,dz_int,dz_h_int,boundary_inverse,f2,
                    count,controls,kq_in,*,max_rino_iterations,columns=None):
    """Complete source alternating/Newton solve with fixed no-flux flags false.

    Level fields are stacked (levels, columns) tensors; the returned ones are too. Only columns
    (all when None) run the iterations; the others keep their initial values."""
    length=inverse_layers.shape[0]-1;zero=torch.zeros_like(f2);one=torch.ones_like(f2)
    q0=controls["TKE_BACKGROUND"];background=controls["KD_KAPPA_SHEAR_0"]
    minimum=torch.maximum(q0,one*1e-20);trunc=controls["KD_TRUNC_KAPPA_SHEAR"]
    inverse_lambda=1./controls["KAPPA_BUOY_SCALE_COEF"].square()
    tolerance=controls["KAPPA_SHEAR_TOL_ERR"]
    # The source/decay setup and the top-down e recurrence run as one region, not as per-layer eager operations.
    start=_tke_start(None,dict(n2=n2,s2=s2,kappa_in=kappa_in,kq_in=kq_in,inverse_layers=inverse_layers,h_int=h_int,
        count=count,zero=zero,one=one,minimum=minimum,background=background,crit=controls["RINO_CRIT"],
        shearmix_rate=controls["SHEARMIX_RATE"],fri_curvature=controls["FRI_CURVATURE"],
        n_decay=controls["TKE_N_DECAY_CONST"],shear_decay=controls["TKE_SHEAR_DECAY_CONST"]))
    ksrc,first,last,has_source,decay,tke,kq,kappa,e=(start[n] for n in
        ("ksrc","first","last","has_source","decay","tke","kq","kappa","e"))
    ks=torch.ones_like(count)*2;ke=count.clone();ks_prev=ks;ke_prev=ke
    newton=torch.zeros_like(has_source);abort=torch.zeros_like(has_source)
    newton_error=one*.2;running=has_source if columns is None else has_source&columns
    def zeros(levels):return zero.new_zeros((levels,*zero.shape))
    dq,dk,cq,ck,inverse_length,dqd_k,dkd_q=(zeros(length+2) for _ in range(7))
    aq,dqdz=zeros(length+1),zeros(length+1)
    # A column that stops running is masked out of every later update, so its state is final.
    # At each host read (see RINO_PASSES_PER_READ) exit when none runs, and compact to a bucket size
    # that holds the running columns; the compacted levels write back once, at the end.
    full=dict(count=count,inverse_layers=inverse_layers,h_int=h_int,ksrc=ksrc)
    v=dict(zip(_PASS_LISTS+_PASS_PLANES,(n2,s2,inverse_layers,h_int,dz_int,dz_h_int,boundary_inverse,decay,e,ksrc,
        kappa,tke,kq,dq,dk,cq,ck,aq,inverse_length,dqd_k,dkd_q,dqdz,
        f2,count,first,last,ks,ke,ks_prev,ke_prev,newton,abort,newton_error,running,zero,one,minimum)))
    # v holds every level field the passes need; without these names a compaction frees the full-size ones.
    del start,decay,e,tke,kq,kappa,dq,dk,cq,ck,inverse_length,dqd_k,dkd_q,aq,dqdz
    fixed={n:x.reshape(1) for n,x in zip(_PASS_CONTROLS,(q0,background,trunc,inverse_lambda,tolerance))}
    # Passes per column. A Newton-mode column waits (running False) during a pass without the coupled
    # section; it resumes at the next host read, and from max_rino_iterations on every pass is complete.
    v["done"]=torch.zeros_like(count);levels=[];coupled=True;every=RINO_PASSES_PER_READ.get(policy_device(count),1)
    # One-element flags keep the first source pass in the same compiled graph.
    first_pass=[torch.full((1,),flag,dtype=torch.bool,device=count.device) for flag in (False,True)]
    # Each host read starts a block of passes that runs to the next read: the next multiple of every before
    # max_rino_iterations, and one pass per read from there on (the same reads and passes as one loop
    # iteration per pass with a read when final or iteration%every==0).
    iteration=0
    while iteration<2*max_rino_iterations:
        final=iteration>=max_rino_iterations
        active=v["running"]&(v["done"]<max_rino_iterations)
        number,coupled=_count(active,active&v["newton"])
        if number==0:break
        coupled=coupled or final
        size=_bucket(number,active.shape[0])
        if size<active.shape[0]:
            selection=_selection(active,size);levels.append((selection,{n:v[n] for n in _KEPT}))
            picked=_compact({n:x for n,x in v.items() if n not in _CONSTANT_PLANES},selection)
            # Copies, not slice views: compiled pass guards differ for view inputs.
            v={n:x[:size].clone() if n in _CONSTANT_PLANES else picked[n] for n,x in v.items()}
        block=1 if final else min(every-iteration%every,max_rino_iterations-iteration)
        v.update(_rino_block(max_rino_iterations,block,coupled,iteration==0,tuple(first_pass),{**v,**fixed}))
        iteration+=block
    kept={n:v[n] for n in _KEPT}
    for selection,parent in reversed(levels):
        kept=_written_back(None,dict(parent={n:parent[n] for n in _KEPT},selection=selection,kept=kept))
    out=_solve_tail(None,dict(kept,**{n:full[n] for n in ("count","inverse_layers","h_int","ksrc")},
        has_source=has_source,background=background))
    return out["kappa"],out["tke"],out["kq"],out["ksrc"],out["local"]


# Primal only and dynamic, as _tke_start: the eager glue between regions as one compiled pass each (full-bucket cats
# and selections). The bodies are plain statements in source order, so AD (the body inline) is that of the
# plain code.
@region(primal_only=True,static_shapes=False)
def _solve_tail(_,v):
    """The solve's Newton-mode kq and the local kappa source change (end of _find_kappa_tke)."""
    kappa,tke,kq,inverse_length,newton,ks,ke=(v[n] for n in _KEPT)
    count,inverse_layers,h_int,ksrc,has_source,background=(v[n] for n in
        ("count","inverse_layers","h_int","ksrc","has_source","background"))
    length=inverse_layers.shape[0]-1
    zero=torch.zeros_like(count,dtype=kappa.dtype)
    def zeros(levels):return kappa.new_zeros((levels,*count.shape))
    level=_levels(1,length+2,count);selected=newton&(level>=ks)&(level<=ke)
    kq=torch.cat((kq[:1],torch.where(newton,torch.where(selected,kappa[1:]/tke[1:],zero),kq[1:])))
    level=_levels(2,length+1,count);active=has_source&(level<=count)
    inverse=inverse_layers;h_k=h_int[2:length+1]
    diffusive=inverse[1:length]*(kappa[1:length]-kappa[2:length+1])+inverse[2:length+1]*(kappa[3:length+2]-kappa[2:length+1])
    from_background=background*(_ratio(inverse[1:length]+inverse[2:length+1],h_k,active)+inverse_length[2:length+1])
    ksrc_k=ksrc[2:length+1]
    local=torch.cat((zeros(2),torch.where(active,torch.where(diffusive<=0.,ksrc_k+from_background,
        (ksrc_k+from_background)+_ratio(diffusive,h_k,active)),zero),zeros(1)))
    return dict(kappa=kappa,tke=tke,kq=kq,ksrc=ksrc,local=local)


@primal_region
def _column_setup(h,dz,weighted_state,count,surface_pressure,controls,dt):
    """Column grid factors, smoothed state, interface thicknesses and buoyancy partials."""
    length=len(h)-1;zero=torch.zeros_like(h[1]);one=torch.ones_like(zero)
    inverse=[zero]+[1./x for x in dz[1:]]
    spacing=[zero]*(length+2);top_z=[zero]*(length+2);top_h=[zero]*(length+2)
    spacing[1]=2./dz[1]
    for k in range(2,length+1):
        spacing[k]=torch.where(k<=count,2./(dz[k-1]+dz[k]),zero)
        top_z[k]=torch.where(k<=count,top_z[k-1]+dz[k-1],zero)
        top_h[k]=torch.where(k<=count,top_h[k-1]+h[k-1],zero)
    for k in range(2,length+2):spacing[k]=torch.where(k==count+1,2./dz[k-1],spacing[k])
    scale=controls["LZ_RESCALE"]
    inverse_scale=torch.where(scale>0.,_ratio(one,scale*scale,scale>0.),one)
    boundary=[zero]*(length+2);bottom_z=zero;bottom_h=zero
    for k in range(length,1,-1):
        active=k<=count
        bottom_z=torch.where(active,bottom_z+dz[k],bottom_z);bottom_h=torch.where(active,bottom_h+h[k],bottom_h)
        value=_ratio((top_z[k]+bottom_z)*(top_h[k]+bottom_h),
                     (top_z[k]*bottom_z)*(top_h[k]*bottom_h),active)
        boundary[k]=torch.where(active,inverse_scale*value,zero)
    # Smooth all four fields before estimating shear/stratification. The bottom
    # velocity equation alone has the source no-slip term.
    background_dt=dt*controls["KD_KAPPA_SHEAR_0"]
    a=[zero]*(length+2);coeff=[zero]*(length+2);state=[[zero]*(length+1) for _ in range(4)]
    a[2]=background_dt*spacing[2]
    first_pivot=1./(h[1]+a[2]);complement=h[1]*first_pivot;coeff[2]=a[2]*first_pivot
    for i,x in enumerate(weighted_state):state[i][1]=first_pivot*x[1]
    for k in range(2,length+1):
        active=k<count;diagonal=h[k]+complement*a[k]
        a[k+1]=background_dt*spacing[k+1];pivot=_ratio(one,diagonal+a[k+1],active)
        for i,x in enumerate(weighted_state):
            state[i][k]=torch.where(active,pivot*(x[k]+a[k]*state[i][k-1]),state[i][k])
        coeff[k+1]=torch.where(active,a[k+1]*pivot,coeff[k+1]);complement=torch.where(active,diagonal*pivot,complement)
    for k in range(1,length+1):
        active=count==k;single=active&(count==1)
        diagonal=h[k]+complement*a[k]
        velocity_pivot=_ratio(one,torch.where(single,h[k],diagonal)+background_dt*spacing[k+1],active)
        tracer_pivot=_ratio(one,torch.where(single,h[k],diagonal),active)
        for i,x in enumerate(weighted_state):
            numerator=torch.where(single,x[k],x[k]+a[k]*state[i][k-1])
            state[i][k]=torch.where(active,(velocity_pivot if i<2 else tracer_pivot)*numerator,state[i][k])
    for k in range(length-1,0,-1):
        for i in range(4):state[i][k]=torch.where(k<count,state[i][k]+coeff[k+1]*state[i][k+1],state[i][k])
    h_int=[zero]*(length+2);dz_int=[zero]*(length+2)
    h_int[2]=h[1];dz_int[2]=dz[1]
    for k in range(2,length):
        active=k<count
        normal=_ratio(one,h[k]*(h[k-1]+h[k+1])+2.*h[k-1]*h[k+1],active)
        wa=((h[k]+h[k+1])*h[k-1])*normal;wb=((h[k-1]+h[k])*h[k+1])*normal
        h_int[k]=torch.where(active,h_int[k]+h[k]*wa,h_int[k]);h_int[k+1]=torch.where(active,h[k]*wb,h_int[k+1])
        dz_int[k]=torch.where(active,dz_int[k]+dz[k]*wa,dz_int[k]);dz_int[k+1]=torch.where(active,dz[k]*wb,dz_int[k+1])
    for k in range(1,length+2):
        if k<=length:
            h_int[k]=torch.where(count==k,h_int[k]+h[k],h_int[k])
            dz_int[k]=torch.where(count==k,dz_int[k]+dz[k],dz_int[k])
        h_int[k]=torch.where((k==1)|(count+1==k),zero,h_int[k])
        dz_int[k]=torch.where((k==1)|(count+1==k),zero,dz_int[k])
    dz_h=[zero]+[one*controls["H_to_Z"] for _ in range(length+1)]
    buoy_t=[zero]*(length+2);buoy_s=[zero]*(length+2);pressure=surface_pressure
    g_rho=controls["H_to_RZ"]*controls["g_Earth"]
    negative_g=-controls["g_Earth_Z_T2"]/controls["Rho0"]
    for k in range(2,length+1):
        active=k<=count;pressure=pressure+g_rho*h[k-1]
        t=.5*(state[2][k-1]+state[2][k]);s=.5*(state[3][k-1]+state[3][k])
        bt,bs=wright_full_density_partials(t,s,pressure)
        buoy_t[k]=torch.where(active,bt*negative_g,zero);buoy_s[k]=torch.where(active,bs*negative_g,zero)
    return (torch.stack(inverse),torch.stack(spacing),torch.stack(boundary),[torch.stack(x) for x in state],
        *(torch.stack(x) for x in (h_int,dz_int,dz_h,buoy_t,buoy_s)))


_ACCEPT_CONTROLS=("RINO_CRIT","SHEARMIX_RATE","FRI_CURVATURE","KAPPA_SHEAR_TOL_ERR","KAPPA_SHEAR_MAX_KAP_SRC_CHG")


@region(primal_only=True,static_shapes=False)
def _acceptable(_,v):
    """Whether a trial step keeps every kappa source within the mixing range inside its change
    tolerance (F90 ~1236-1258). N2 and S2 are the trial projection's; it writes that whole range."""
    test_n2,test_s2,test_dt,first,last,src,local,count,source_average,lower_change=(v[n] for n in
        ("n2","s2","dt","first","last","source","local","count","source_average","lower_change"))
    crit,rate,curvature,tolerance,max_change=(v[n] for n in _ACCEPT_CONTROLS)
    length=test_n2.shape[0]-2;zero=torch.zeros_like(test_dt);one=torch.ones_like(test_dt)
    level=_levels(2,length+1,count)
    active=(level>=torch.maximum(first-1,torch.ones_like(first)*2))&(level<=torch.minimum(last+1,count))
    n2_k=test_n2[2:length+1];s2_k=test_s2[2:length+1]
    unstable=n2_k<crit*s2_k
    rino=crit*s2_k
    candidate=((2.*rate*_sqrt(torch.where(unstable,s2_k,zero)))*_ratio(rino-n2_k,rino+curvature*n2_k,unstable))
    src_k=src[2:length+1];local_k=local[2:length+1]
    maximum=src_k+max_change*local_k;minimum=src_k-lower_change*local_k
    tolerated=2.*tolerance*source_average[2:length+1]
    change=_ratio(one,test_dt,test_dt>0.)*tolerated
    high=torch.maximum(maximum,src_k+change);low=torch.minimum(minimum,src_k-change)
    bad=torch.where(unstable,(candidate>high)|(candidate<low),zero<low)
    return ~(active&bad).any(0)




def _column(h,dz,weighted_state,count,f2,surface_pressure,controls,dt,wet,*,max_rino_iterations,max_shear_iterations):
    # Level fields stay stacked (levels, columns) through the loop; the level lists come and go once.
    length=len(h)-1;zero=torch.zeros_like(h[1]);one=torch.ones_like(zero)
    h,dz=torch.stack(h),torch.stack(dz);weighted_state=[torch.stack(x) for x in weighted_state]
    inverse,spacing,boundary,state,h_int,dz_int,dz_h,buoy_t,buoy_s=_column_setup(
        h,dz,weighted_state,count,surface_pressure,controls,dt)
    background_dt=dt*controls["KD_KAPPA_SHEAR_0"]
    seed=controls["KD_SEED_KAPPA_SHEAR"]
    def zeros(levels):return zero.new_zeros((levels,*zero.shape))
    kappa=torch.cat((zero[None],(one*seed).expand(length+1,*one.shape)));kq=zeros(length+2)
    n2,s2=zeros(length+2),zeros(length+2)
    state,n2,s2=_project(kappa,state,zero,h,spacing,buoy_t,buoy_s,controls["VEL_UNDERFLOW"],
                          count,torch.ones_like(count),count,n2,s2,controls["L_to_Z"])
    average,tke_average=zeros(length+2),zeros(length+2)
    h_k=h_int[1:];active=(h_k>0.)&(_levels(1,length+2,count)<=count)
    source_average=torch.cat((zero[None],torch.where(active,_ratio(.1*background_dt*spacing[1:],h_k,active),zero)))
    remaining=one*dt
    # The source works on wet columns only (F90 ~247); the caller multiplies dry outputs by the zero mask.
    running=(remaining>0.)&wet
    tolerance=controls["KAPPA_SHEAR_TOL_ERR"];max_change=controls["KAPPA_SHEAR_MAX_KAP_SRC_CHG"]
    # One value in every column, so compaction keeps them as scalars.
    zero=zero.new_zeros(());one=zero.new_ones(())
    lower_change=torch.where(max_change==10.,one*.95,(max_change-.5)/max_change)
    accept={**{n:controls[n] for n in _ACCEPT_CONTROLS},"lower_change":lower_change}
    def project(kappa,state,dt,first,last,n2,s2):
        return _project(kappa,state,dt,c["h"],c["spacing"],c["buoy_t"],c["buoy_s"],controls["VEL_UNDERFLOW"],c["count"],
            torch.maximum(first-1,torch.ones_like(first)),torch.minimum(last,c["count"]),n2,s2,controls["L_to_Z"])
    def trial(values,dt):
        """Whether the half step of a trial dt is acceptable (F90 ~1236-1258)."""
        _,new_n2,new_s2=_project(values["output"],[values[n] for n in _STATE],.5*dt,values["h"],values["spacing"],
            values["buoy_t"],values["buoy_s"],controls["VEL_UNDERFLOW"],values["count"],
            torch.maximum(values["first"]-1,torch.ones_like(values["first"])),torch.minimum(values["last"],values["count"]),
            values["n2"],values["s2"],controls["L_to_Z"])
        return _acceptable(None,dict(n2=new_n2,s2=new_s2,dt=dt,**{n:values[n] for n in
            ("first","last","source","local","count","source_average")},**accept))
    column_shape=count.shape
    # Columns run flat. Each compaction keeps the averages of the batch it leaves (their dropped columns
    # are final) and the selection; the completed averages write back once, at the end.
    c=dict(h=h,dz=dz,inverse=inverse,spacing=spacing,buoy_t=buoy_t,buoy_s=buoy_s,h_int=h_int,dz_int=dz_int,dz_h=dz_h,
        boundary=boundary,kappa=kappa,kq=kq,n2=n2,s2=s2,source_average=source_average,average=average,
        tke_average=tke_average,**dict(zip(_STATE,state)),count=count,f2=f2,remaining=remaining,running=running)
    c={n:x.reshape(-1) if x.ndim==count.ndim else x.reshape(x.shape[0],-1) for n,x in c.items()}
    # c holds every field the loop needs; without these names the first compaction frees the full-size ones.
    del h,dz,weighted_state,inverse,spacing,boundary,state,h_int,dz_int,dz_h,buoy_t,buoy_s,kappa,kq,n2,s2,\
        average,tke_average,source_average,h_k,active,remaining,running
    levels=[]
    def compact(mask,extra=None):
        """Compact c (and extra) to a bucket holding the mask columns; the host read of this point.

        The first compaction always gathers: the flat fields are reshape views until then, and region
        inputs that are views on some calls and not on others fail compiled guards (recompiles)."""
        nonlocal c
        number,_=_count(mask)
        size=_bucket(number,mask.shape[0])
        if number and (size<mask.shape[0] or not levels):
            selection=_selection(mask,size);levels.append((selection,c["average"],c["tke_average"]))
            c=_compact(c,selection)
            if extra is not None:extra=_compact(extra,selection)
        return number,extra
    for iteration in range(max_shear_iterations):
        # Source exits are column-local. Run subsequent source iterations only on columns with remaining time.
        number,_=compact(c["running"])
        if number==0:break
        count,remaining,running=c["count"],c["remaining"],c["running"]
        output,tke,new_kq,source,local=_find_kappa_tke(c["n2"],c["s2"],c["kappa"],c["inverse"],c["h_int"],c["dz_int"],
            c["dz_h"],c["boundary"],c["f2"],count,controls,c["kq"],max_rino_iterations=max_rino_iterations,columns=running)
        start=_shear_start(None,dict(running=running,new_kq=new_kq,kq=c["kq"],output=output,count=count,tke=tke,
            tke_average=c["tke_average"],remaining=remaining,dt=dt,zero=zero))
        first,last,mixing,output=(start[n] for n in ("first","last","mixing","output"))
        c.update(kq=start["kq"],tke_average=start["tke_average"],remaining=start["remaining"],running=mixing)
        number,step=compact(mixing,dict(output=output,tke=tke,source=source,local=local,first=first,last=last))
        if number==0:break
        output,tke,source,local,first,last=(step[n] for n in ("output","tke","source","local","first","last"))
        count,remaining,mixing=c["count"],c["remaining"],c["running"]
        # The source halves the trial step until it is acceptable, then refines it (F90 ~1226-1291). After
        # the first trial, only the columns that have not accepted run the rest, in one compacted batch.
        timed=mixing&(iteration!=max_shear_iterations-1)
        test=remaining;increment=torch.zeros_like(remaining);trials=(max_shear_iterations-iteration)//2
        if trials:
            values={**{n:c[n] for n in _TRIAL},**step}
            accepted=trial(values,test)
            testing=timed&~accepted;test=torch.where(testing,.5*test,test)
            number,_=_count(testing)
            if number:
                size=_bucket(number,testing.shape[0]);selection=_selection(testing,size)
                values=_compact({**values,"remaining":remaining,"test":test,"testing":testing,"timed":timed},selection)
                sub_test,sub_testing,sub_remaining=values["test"],values["testing"],values["remaining"]
                valid=torch.zeros_like(sub_testing)
                for _ in range(trials-1):
                    accepted=trial(values,sub_test)
                    valid=torch.where(sub_testing,accepted,valid);sub_test=torch.where(sub_testing&~accepted,.5*sub_test,sub_test)
                    sub_testing=sub_testing&~accepted
                refine=values["timed"]&(sub_test<sub_remaining)&valid
                sub_increment=torch.where(refine,.5*sub_test,zero)
                for _ in range(5):
                    proposed=sub_test+sub_increment
                    accepted=trial(values,proposed)
                    sub_test=torch.where(refine&accepted,proposed,sub_test);sub_increment=.5*sub_increment
                slot,owned=_owners(selection,test.shape[0])
                test=_write(test,0,slot,owned,sub_test);increment=_write(increment,0,slot,owned,sub_increment)
        timing=_shear_duration(None,dict(timed=timed,test=test,increment=increment,remaining=remaining,
            tolerance=tolerance,source_average=c["source_average"],count=count,local=local))
        duration=timing["duration"];c["source_average"]=timing["source_average"]
        state=[c[n] for n in _STATE]
        _,new_n2,new_s2=project(output,state,duration,first,last,c["n2"],c["s2"])
        n2=torch.where(mixing,new_n2,c["n2"]);s2=torch.where(mixing,new_s2,c["s2"])
        predicted,tke_pred,_,_,_=_find_kappa_tke(n2,s2,output,c["inverse"],c["h_int"],c["dz_int"],c["dz_h"],c["boundary"],
            c["f2"],count,controls,c["kq"],max_rino_iterations=max_rino_iterations,columns=mixing)
        midpoint=.5*(output+predicted)
        first,last=_range_of(midpoint,count)
        _,new_n2,new_s2=project(midpoint,state,duration,first,last,n2,s2)
        n2=torch.where(mixing,new_n2,n2);s2=torch.where(mixing,new_s2,s2)
        predicted,tke_pred,new_kq,_,_=_find_kappa_tke(n2,s2,output,c["inverse"],c["h_int"],c["dz_int"],c["dz_h"],c["boundary"],
            c["f2"],count,controls,c["kq"],max_rino_iterations=max_rino_iterations,columns=mixing)
        end=_shear_average(None,dict(mixing=mixing,new_kq=new_kq,kq=c["kq"],duration=duration,dt=dt,average=c["average"],
            tke_average=c["tke_average"],kappa=c["kappa"],predicted=predicted,tke_pred=tke_pred,tke=tke,output=output,
            midpoint=midpoint,remaining=remaining,zero=zero))
        midpoint,remaining,continuing=end["midpoint"],end["remaining"],end["continuing"]
        c.update({n:end[n] for n in ("kq","average","tke_average","kappa","remaining")})
        new_state,new_n2,new_s2=_project(midpoint,state,duration,c["h"],c["spacing"],c["buoy_t"],c["buoy_s"],
            controls["VEL_UNDERFLOW"],count,torch.ones_like(count),count,n2,s2,controls["L_to_Z"])
        c.update(_shear_continue(None,dict(continuing=continuing,new_state=new_state,state=state,new_n2=new_n2,n2=n2,
            new_s2=new_s2,s2=s2)))
        c["running"]=continuing
    average,tke_average=c["average"],c["tke_average"]
    for selection,parent_average,parent_tke in reversed(levels):
        written=_written_back(None,dict(parent=dict(average=parent_average,tke_average=parent_tke),selection=selection,
                                         kept=dict(average=average,tke_average=tke_average)))
        average,tke_average=written["average"],written["tke_average"]
    return (list(average.reshape(length+2,*column_shape).unbind(0)),
            list(tke_average.reshape(length+2,*column_shape).unbind(0)))


_STATE=("u","v","t","s")


def _range_of(values,count):
    """The first and last interfaces with positive values, as levels (count+1 and 0 when none)."""
    length=values.shape[0]-2
    level=_levels(1,length+2,count);positive=(level<=count+1)&(values[1:length+2]>0.)
    return torch.where(positive,level,count+1).amin(0),torch.where(positive,level,torch.zeros_like(count)).amax(0)


# The glue of a shear iteration between its region calls, as one compiled pass each (see _solve_tail).
@region(primal_only=True,static_shapes=False)
def _shear_start(_,v):
    """After the first solve: kq, the mixing range and cut output, and the TKE of the columns that end (F90 ~1303)."""
    running,new_kq,kq,output,count,tke,tke_average,remaining,dt,zero=(v[n] for n in
        ("running","new_kq","kq","output","count","tke","tke_average","remaining","dt","zero"))
    kq=torch.where(running,new_kq,kq)
    first,last=_range_of(output,count);mixing=running&(first<=last)
    output=torch.where((last==count)&(_levels(0,output.shape[0],count)==count+1),zero,output)
    # A column without mixing ends here (F90 ~1303): its TKE counts for the remaining time.
    ending=running&~mixing
    tke_average=torch.cat((tke_average[:1],torch.where(ending,tke_average[1:]+(remaining/dt)*tke[1:],tke_average[1:])))
    remaining=torch.where(ending,zero,remaining)
    return dict(kq=kq,first=first,last=last,mixing=mixing,output=output,tke_average=tke_average,remaining=remaining)


@region(primal_only=True,static_shapes=False)
def _shear_duration(_,v):
    """The accepted step and the source averages over it."""
    timed,test,increment,remaining,tolerance,source_average,count,local=(v[n] for n in
        ("timed","test","increment","remaining","tolerance","source_average","count","local"))
    length=source_average.shape[0]-2
    duration=torch.where(timed,torch.minimum(test*(1.+tolerance)+increment,remaining),remaining)
    average_k=source_average[2:length+1]
    source_average=torch.cat((source_average[:2],torch.where(timed&(_levels(2,length+1,count)<=count),
        average_k+duration*local[2:length+1],average_k),source_average[length+1:]))
    return dict(duration=duration,source_average=source_average)


@region(primal_only=True,static_shapes=False)
def _shear_average(_,v):
    """The end of a shear iteration: kq, the midpoint kappa, the time-weighted averages and the time left."""
    mixing,new_kq,kq,duration,dt,average,tke_average,kappa,predicted,tke_pred,tke,output,midpoint,remaining,zero=(v[n]
        for n in ("mixing","new_kq","kq","duration","dt","average","tke_average","kappa","predicted","tke_pred","tke",
                  "output","midpoint","remaining","zero"))
    kq=torch.where(mixing,new_kq,kq)
    weight=duration/dt
    predicted_k=predicted[1:];average_k=average[1:];tke_k=tke_average[1:]
    tke_now=tke[1:]
    midpoint_k=torch.where(mixing,.5*(output[1:]+predicted_k),zero)
    midpoint=torch.cat((midpoint[:1],midpoint_k))
    average=torch.cat((average[:1],torch.where(mixing,average_k+midpoint_k*weight,average_k)))
    tke_average=torch.cat((tke_average[:1],torch.where(mixing,tke_k+weight*.5*(tke_pred[1:]+tke_now),tke_k)))
    kappa=torch.cat((kappa[:1],torch.where(mixing,predicted_k,kappa[1:])))
    remaining=torch.where(mixing,remaining-duration,remaining)
    continuing=mixing&(remaining>0.)
    return dict(kq=kq,midpoint=midpoint,average=average,tke_average=tke_average,kappa=kappa,remaining=remaining,
                continuing=continuing)


@region(primal_only=True,static_shapes=False)
def _shear_continue(_,v):
    """The projected state, N2 and S2 of the columns that continue."""
    continuing=v["continuing"]
    out={n:torch.where(continuing,x,y) for n,x,y in zip(_STATE,v["new_state"],v["state"])}
    out["n2"]=torch.where(continuing,v["new_n2"],v["n2"]);out["s2"]=torch.where(continuing,v["new_s2"],v["s2"])
    return out
_TRIAL=("h","spacing","buoy_t","buoy_s","n2","s2","source_average","count",*_STATE)


CONTROL_FIELDS=("RINO_CRIT","SHEARMIX_RATE","KD_KAPPA_SHEAR_0","KD_SEED_KAPPA_SHEAR",
    "KD_TRUNC_KAPPA_SHEAR","FRI_CURVATURE","TKE_N_DECAY_CONST","TKE_SHEAR_DECAY_CONST",
    "KAPPA_BUOY_SCALE_COEF","LZ_RESCALE","KAPPA_SHEAR_TOL_ERR","TKE_BACKGROUND","PRANDTL_TURB",
    "VEL_UNDERFLOW","KAPPA_SHEAR_MAX_KAP_SRC_CHG","H_to_Z","H_to_RZ","g_Earth","g_Earth_Z_T2","Rho0","L_to_Z","dt")


@primal_region
def _merge(layers,properties,threshold):
    """Massless merging sweep: merged column sums (level-major, (layer, *columns)), each layer's merged index+1,
    the last index.

    The merged index never decreases, so each property keeps one running sum: a layer adds to the
    current merged layer, or starts the next one from its 0.+value, as the zeroed source sum does.
    A merged layer is the running sum after its last member (the same adds as a per-layer scatter_add)."""
    length=layers.shape[-1];zero=torch.zeros_like(layers[...,0])
    index=torch.zeros(layers.shape[:-1],dtype=torch.int64,device=layers.device);indices=[];sums=[[] for _ in range(6)]
    current=[zero]*6
    for k in range(length):
        if k>0:
            start=(current[0]>0.)&(layers[...,k]>threshold)
            index=index+start.to(torch.int64)
            current=[torch.where(start,zero,x) for x in current]
        indices.append(index+1)
        current=[x+value[...,k,:,:] for x,value in zip(current,properties)]
        for total,x in zip(sums,current):total.append(x)
    # Each merged layer's last member: the last k whose index is at most that layer's (one gather per property).
    # searchsorted works along the last axis: the integer positions take it once, then turn level-major.
    position=torch.arange(length,device=layers.device).expand(*index.shape,length).contiguous()
    last=(torch.searchsorted(torch.stack(indices,-1)-1,position,right=True)-1).movedim(-1,0)
    used=_levels(0,length,index)<=index
    merged=[torch.where(used,torch.gather(torch.stack(total,0),0,last),zero) for total in sums]
    return merged,indices,index


@primal_region
def _fractions(layers,packed_h,indices,zero):
    """Each original layer's share of its merged layer's thickness; zero where it starts a merged layer."""
    fractions=[zero];running_depth=layers[...,0]
    for k in range(1,layers.shape[-1]):
        separate=indices[k]>indices[k-1]
        depth=_at(packed_h,indices[k])
        fractions.append(torch.where(separate,zero,running_depth*(1./depth)))
        running_depth=torch.where(separate,layers[...,k],running_depth+layers[...,k])
    return fractions


@primal_region
def _interpolate(packed_value,indices,fractions,count):
    """Merged-column interface values interpolated back to the original interfaces."""
    interpolated=[]
    for index,fraction in zip(indices,fractions):
        first=_at(packed_value,index);second=_at(packed_value,torch.minimum(index+1,count+1))
        interpolated.append(torch.where(fraction==0.,first,(1.-fraction)*first+fraction*second))
    return interpolated


def calculate_kappa_shear(h,u_h,v_h,temperature,salinity,surface_pressure,mask,coriolis_squared,controls,
                          *,max_rino_iterations=25,max_shear_iterations=13,site=None):
    """Return physical Kd_shear, TKE_turb and Kv_shear, with massless merging.

    site (hashable, optional) names the caller's tile: replayed host reads (REPLAY_DEVICES) are kept per site and shape.

    Inputs are physical FP64 (...,layer,y,x), pressure/mask planes and padded
    Coriolis2Bu. Require positive total wet depth, positive conversions and
    background diffusion. This selected constructor uses nkml=1, eliminates
    massless layers, and disables vertex/iteration/TKE/tolerance bugs. Returned
    work has layer+1 levels; callers preserve each original persistent halo.
    Branch ties and iteration-exit changes do not qualify classical derivatives.
    """
    if h.ndim<3 or h.shape[-3]<1 or any(x.shape!=h.shape for x in (u_h,v_h,temperature,salinity)):
        raise ValueError("Shear state allocations differ")
    plane=h.shape[:-3]+h.shape[-2:]
    if surface_pressure.shape!=plane or mask.shape!=plane or coriolis_squared.shape!=plane[:-2]+(plane[-2]+8,plane[-1]+8):
        raise ValueError("Shear pressure/mask/Coriolis allocations differ")
    if set(controls)!=set(CONTROL_FIELDS) or any(x.ndim!=0 for x in controls.values()):
        raise ValueError("Incomplete scalar shear controls")
    if type(max_rino_iterations) is not int or type(max_shear_iterations) is not int or min(max_rino_iterations,max_shear_iterations)<1:
        raise ValueError("Shear iteration limits require positive constructor integers")
    if any(x.dtype!=MODEL_DTYPE or x.device!=h.device for x in
        (h,u_h,v_h,temperature,salinity,surface_pressure,mask,coriolis_squared,*controls.values())):
        raise ValueError("Shear inputs require matching FP64 devices")
    args=(h,u_h,v_h,temperature,salinity,surface_pressure,mask,coriolis_squared,controls)
    limits=dict(max_rino_iterations=max_rino_iterations,max_shear_iterations=max_shear_iterations)
    if policy_device(h) not in REPLAY_DEVICES or _records_derivatives((h,u_h,v_h,temperature,salinity,*controls.values())):
        return _shear(*args,**limits)
    global _replay
    # Per tile: equal-shape tiles of one interval have unrelated counts.
    key=(tuple(h.shape),h.device,h.dtype,max_rino_iterations,max_shear_iterations,site)
    if key in _SCHEDULES:
        _replay=_Replay(_SCHEDULES[key])
        try:out=_shear(*args,**limits);replayed=_replay
        except _ReplayMiss:out=replayed=None
        finally:_replay=None
        # A replayed early exit or a read sequence of another length is a mismatch as well.
        if replayed is not None and not replayed.diverged and replayed.position==len(replayed.reads) and (
                replayed.mismatch is None or not _host_count(replayed.mismatch.reshape(1))[0]):return out
        del out
    _replay=_Replay()
    try:out=_shear(*args,**limits);_SCHEDULES[key]=_replay.recorded
    finally:_replay=None
    return out


def _shear(h,u_h,v_h,temperature,salinity,surface_pressure,mask,coriolis_squared,controls,*,max_rino_iterations,
           max_shear_iterations):
    length=h.shape[-3];layers=h.movedim(-3,-1);wet=mask>0.;zero=torch.zeros_like(mask)
    threshold=.1*_sqrt(controls["dt"]*controls["KD_KAPPA_SHEAR_0"])
    properties=(h,h*controls["H_to_Z"],u_h*h,v_h*h,temperature*h,salinity*h)
    merged,indices,index=_merge(layers,properties,threshold);del properties
    count=index+1
    # Inactive padded layers are never consumed by the Fortran variable-size
    # column solve. Give them finite denominators without changing active layers.
    level=torch.arange(length,device=h.device,dtype=torch.int64)
    valid=level.reshape(-1,*([1]*count.ndim))<count
    packed=[torch.where(valid&wet,value,
        torch.ones_like(value) if i<2 else torch.zeros_like(value)) for i,value in enumerate(merged)]
    del merged
    count=torch.where(wet,count,torch.ones_like(count))
    lists=[[zero,*x.unbind(0)] for x in packed]
    h_lay,dz,*weighted=lists
    fractions=_fractions(layers,torch.stack(h_lay,0),indices,zero)
    indices.append(count+1);fractions.append(zero)
    ny,nx=mask.shape[-2:]
    def face(dy=0,dx=0):return coriolis_squared[...,4+dy:4+ny+dy,4+dx:4+nx+dx]
    f2=.25*((face()+face(-1,-1))+(face(-1,0)+face(0,-1)))
    average,tke=_column(h_lay,dz,weighted,count,f2,surface_pressure,controls,controls["dt"],wet,
        max_rino_iterations=max_rino_iterations,max_shear_iterations=max_shear_iterations)
    outputs=[torch.stack(_interpolate(torch.stack(value,0),indices,fractions,count),-3)*mask.unsqueeze(-3)
        for value in (average,tke)]
    return {"Kd_shear":outputs[0],"TKE_turb":outputs[1],"Kv_shear":outputs[0]*controls["PRANDTL_TURB"]}
