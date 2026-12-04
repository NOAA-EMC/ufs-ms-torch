"""Selected legacy Eulerian entrainment and salt-conserving tracer mixing.

MOM_diabatic_driver and MOM_diabatic_aux, db16644c. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .regions import apply,one_element,region


def entrainment(h, diffusivity, h_to_z, dz_neglect, dt):
    """Original interface mixing, with zero exterior interfaces."""
    dz=h_to_z*h
    inverse=1./(dz_neglect+.5*(dz[..., :-1,:,:]+dz[...,1:,:,:]))
    inner=dt*inverse*diffusivity[...,1:-1,:,:]
    zero=torch.zeros_like(h[..., :1,:,:])
    return torch.cat((zero,inner,zero),-3)


def augment_epbl(h, ent, diffusivity, kd_shear, kv_shear, epbl, h_to_z, dz_neglect, dt, prandtl):
    """Original selected non-additive ePBL augmentation of interior interfaces."""
    dz=h_to_z*h
    addition=torch.clamp_min(epbl[...,1:-1,:,:]-kd_shear[...,1:-1,:,:],0.)
    mixing=addition*dt/(.5*(dz[..., :-1,:,:]+dz[...,1:,:,:])+dz_neglect)
    def replace(x,inner):return torch.cat((x[..., :1,:,:],inner,x[..., -1:,:,:]),-3)
    return dict(ent=replace(ent,ent[...,1:-1,:,:]+mixing),
        Kd_int=replace(diffusivity,diffusivity[...,1:-1,:,:]+addition),
        Kv_shear=replace(kv_shear,torch.maximum(kv_shear[...,1:-1,:,:],prandtl*epbl[...,1:-1,:,:])))


def adjust_salt(h,salinity,mask,salt_deficit,minimum,h_to_rz,angstrom_h):
    """Original bottom-up adjust_salt, including thin layers and carried deficit.

    Inputs have physical extents. Return salinity and persistent salt deficit.
    The original accumulates unfilled requirements in salt_deficit, not in h.
    """
    if h.shape!=salinity.shape or mask.shape!=h.shape[:-3]+h.shape[-2:] or salt_deficit.shape!=mask.shape:
        raise ValueError("Salt adjustment extents differ")
    out=_adjust_salt(None,dict(h=h,salinity=salinity,mask=mask,salt_deficit=salt_deficit,
        **{n:one_element(x,h) for n,x in (("minimum",minimum),("h_to_rz",h_to_rz),("angstrom_h",angstrom_h))}))
    return out["salinity"],out["salt_deficit"]


@region
def _adjust_salt(_,v):
    h,mask,minimum,h_to_rz,angstrom_h=(v[n] for n in ("h","mask","minimum","h_to_rz","angstrom_h"))
    carry=torch.zeros_like(mask);layers=list(v["salinity"].unbind(-3))
    for k in range(h.shape[-3]-1,-1,-1):
        old=layers[k];depth=h[...,k,:,:];mass=h_to_rz*depth
        active=(mask>0.)&((old<minimum)|(carry>0.))
        thin=depth<=10.*angstrom_h
        requirement=carry+mass*(minimum-old)
        satisfied=~thin&(requirement<=0.)
        add=active&((thin&(old<minimum))|(~thin&~satisfied))
        divide=torch.where(active&satisfied,mass,torch.ones_like(mass))
        layers[k]=torch.where(add,torch.ones_like(old)*minimum,
            torch.where(active&satisfied,old-carry/divide,old))
        carry=torch.where(add,requirement,torch.where(active&satisfied,torch.zeros_like(carry),carry))
    return dict(salinity=torch.stack(layers,-3),salt_deficit=v["salt_deficit"]+carry)


def _mix_tracer(h,ent,q,h_subroundoff):
    t=list(q.unbind(-3));coefficients=[]
    depth=h[...,0,:,:]+h_subroundoff
    inverse=1./(depth+ent[...,1,:,:]);pivot=depth*inverse
    t[0]=(inverse*depth)*t[0]
    for k in range(1,h.shape[-3]):
        coefficients.append(ent[...,k,:,:]*inverse)
        depth=h[...,k,:,:]+h_subroundoff
        denominator=depth+pivot*ent[...,k,:,:]
        inverse=1./(denominator+ent[...,k+1,:,:]);pivot=denominator*inverse
        t[k]=inverse*(depth*t[k]+ent[...,k,:,:]*t[k-1])
    for k in range(h.shape[-3]-2,-1,-1):
        t[k]=t[k]+coefficients[k]*t[k+1]
    return torch.stack(t,-3)


def _mix_solve(h,ent,rhs,h_subroundoff):
    """Apply the same tridiagonal factors to a variational right-hand side."""
    layers=list(rhs.unbind(-3));coefficients=[]
    depth=h[...,0,:,:]+h_subroundoff
    inverse=1./(depth+ent[...,1,:,:]);pivot=depth*inverse
    layers[0]=inverse*layers[0]
    for k in range(1,h.shape[-3]):
        coefficients.append(ent[...,k,:,:]*inverse)
        depth=h[...,k,:,:]+h_subroundoff
        denominator=depth+pivot*ent[...,k,:,:]
        inverse=1./(denominator+ent[...,k+1,:,:]);pivot=denominator*inverse
        layers[k]=inverse*(layers[k]+ent[...,k,:,:]*layers[k-1])
    for k in range(h.shape[-3]-2,-1,-1):
        layers[k]=layers[k]+coefficients[k]*layers[k+1]
    return torch.stack(layers,-3)


class _EulerianTracer(torch.autograd.Function):
    """Source-rounded primal and anomaly-centered variational mixing equations."""

    generate_vmap_rule=True

    @staticmethod
    def forward(h,ent,q,floor):
        return _mix_tracer(h,ent,q,floor)

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs);ctx.save_for_forward(*inputs)

    @staticmethod
    def differences(h,ent,q,floor):
        # A constant offset cancels from interior entrainment and storage terms.
        offset=q[...,:1,:,:];anomaly=q-offset
        rhs=(h+floor)*anomaly
        rhs=torch.cat((rhs[...,:-1,:,:],rhs[...,-1:,:,:]-ent[...,-1:,:,:]*offset),-3)
        mixed=_mix_solve(h,ent,rhs,floor)
        difference=mixed[...,1:,:,:]-mixed[...,:-1,:,:]
        bottom=offset+mixed[...,-1:,:,:]
        internal=ent[...,1:-1,:,:]*difference
        zero=torch.zeros_like(h[...,:1,:,:])
        # Recover storage imbalance from fluxes; anomaly-mixed loses weak mixing.
        incoming=torch.cat((zero,internal),-3)
        outgoing=torch.cat((internal,-ent[...,-1:,:,:]*bottom),-3)
        return (incoming-outgoing)/(h+floor),difference,bottom

    @staticmethod
    def backward(ctx,gradient):
        h,ent,q,floor=ctx.saved_tensors
        residual,difference,bottom=_EulerianTracer.differences(h,ent,q,floor)
        dual=_mix_solve(h,ent,gradient,floor)
        geometry=dual*residual
        internal=(dual[...,:-1,:,:]-dual[...,1:,:,:])*difference
        exterior=torch.zeros_like(ent[...,:1,:,:])
        return (geometry,torch.cat((exterior,internal,-dual[...,-1:,:,:]*bottom),-3),
            (h+floor)*dual,geometry.sum_to_size(floor.shape))

    @staticmethod
    def jvp(ctx,h_dot,ent_dot,q_dot,floor_dot):
        h,ent,q,floor=ctx.saved_tensors
        residual,difference,bottom=_EulerianTracer.differences(h,ent,q,floor)
        internal=ent_dot[...,1:-1,:,:]*difference
        zero=torch.zeros_like(h[...,:1,:,:])
        rhs=(h+floor)*q_dot+(h_dot+floor_dot)*residual
        rhs=rhs+torch.cat((internal,zero),-3)-torch.cat((zero,internal),-3)
        rhs=torch.cat((rhs[...,:-1,:,:],rhs[...,-1:,:,:]-ent_dot[...,-1:,:,:]*bottom),-3)
        return _mix_solve(h,ent,rhs,floor)


torch.compiler.allow_in_graph(_EulerianTracer)


def _interface_solve(h, ent, rhs, floor):
    """The same positive-pivot elimination on the closed-column flux system."""
    inverse_depth = 1. / (h + floor)
    diagonal = 1. / ent[..., 1:-1, :, :]
    diagonal = torch.cat((diagonal[..., :1, :, :] + inverse_depth[..., :1, :, :],
                          diagonal[..., 1:, :, :]), -3)
    return _mix_solve(diagonal, inverse_depth, rhs, torch.zeros_like(floor))


def _interface_to_layer(value):
    """Adjacent interior-interface differences with closed exterior values."""
    zero = torch.zeros_like(value[..., :1, :, :])
    return torch.cat((value, zero), -3) - torch.cat((zero, value), -3)


class _EulerianDifference(torch.autograd.Function):
    """Closed-column tracer differences without subtracting mixed tangents.

    Interior entrainment is positive; both exterior interfaces are fixed zero.
    The flux variational system is algebraically identical to the tracer system.
    Its source-rounded primal still subtracts the original mixed concentrations.
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(h, ent, q, floor):
        mixed = _mix_tracer(h, ent, q, floor)
        return mixed[..., 1:, :, :] - mixed[..., :-1, :, :]

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def flux(h, ent, q, floor):
        return _interface_solve(h, ent, q[..., 1:, :, :] - q[..., :-1, :, :], floor)

    @staticmethod
    def backward(ctx, gradient):
        h, ent, q, floor = ctx.saved_tensors
        internal = ent[..., 1:-1, :, :]
        flux = _EulerianDifference.flux(h, ent, q, floor)
        dual = _interface_solve(h, ent, gradient / internal, floor)
        spread = _interface_to_layer(dual)
        if h.dtype==torch.float32:
            # A 1e-30 dry-layer guard cannot be squared in FP32.
            geometry = (spread/(h+floor))*(_interface_to_layer(flux)/(h+floor))
        else:
            geometry = (spread * _interface_to_layer(flux)) / (h + floor).square()
        # B*dual = gradient/internal removes cancellation in dual-gradient.
        column = spread / (h + floor)
        entrainment = (flux / internal) * (column[..., 1:, :, :] - column[..., :-1, :, :])
        zero = torch.zeros_like(h[..., :1, :, :])
        return (geometry, torch.cat((zero, entrainment, zero), -3),
                -spread, geometry.sum_to_size(floor.shape))

    @staticmethod
    def jvp(ctx, h_dot, ent_dot, q_dot, floor_dot):
        h, ent, q, floor = ctx.saved_tensors
        internal = ent[..., 1:-1, :, :]
        flux = _EulerianDifference.flux(h, ent, q, floor)
        de = ent_dot[..., 1:-1, :, :]
        # Move the entrainment variation inside the solve. Subtracting two
        # O(de/ent) terms loses the finite weak-mixing derivative.
        column = _interface_to_layer((flux / internal) * de) / (h + floor)
        if h.dtype==torch.float32:
            geometry = ((h_dot+floor_dot)/(h+floor))*(_interface_to_layer(flux)/(h+floor))
        else:
            geometry = ((h_dot+floor_dot)/(h+floor).square())*_interface_to_layer(flux)
        column = column - geometry
        rhs = ((q_dot[..., 1:, :, :] - q_dot[..., :-1, :, :]) +
               (column[..., 1:, :, :] - column[..., :-1, :, :]))
        return _interface_solve(h, ent, rhs, floor) / internal


torch.compiler.allow_in_graph(_EulerianDifference)


def tridiag_ts_eulerian(h,ent,temperature,salinity,h_subroundoff):
    """Original triDiagTS_Eulerian forward elimination and back substitution."""
    if h.shape!=temperature.shape or h.shape!=salinity.shape or \
            ent.shape!=h.shape[:-3]+(h.shape[-3]+1,)+h.shape[-2:]:
        raise ValueError("Eulerian tracer mixing extents differ")
    return _eulerian(None,dict(h=h,ent=ent,temperature=temperature,salinity=salinity,
        floor=one_element(h_subroundoff,h)))


@region
def _eulerian(_,v):
    """Both tracers in one region, so the compiled graph shares their factorization."""
    return (apply(_EulerianTracer,v["h"],v["ent"],v["temperature"],v["floor"]),
        apply(_EulerianTracer,v["h"],v["ent"],v["salinity"],v["floor"]))
