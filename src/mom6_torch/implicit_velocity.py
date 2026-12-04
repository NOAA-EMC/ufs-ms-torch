"""Selected MOM6 subtraction-free implicit velocity and first predictor.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_vert_friction.F90:vertvisc/vertvisc_limit_vel and split-RK2 predictor.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .barotropic_projection import first_barotropic_projection
from .halo import tripolar_vector_halos
from .qualify import qualify
from .regions import primal_region, region
from .vertical_friction import _FaceBlend, _remnant, vertical_friction


# Keep the custom JVP while AOT traces its tensor arithmetic.
torch.compiler.allow_in_graph(_FaceBlend)


@primal_region
def _rayleigh_stress(stress, ray, solved, h_to_rz):
    for k in range(ray.shape[-3]):
        stress = stress+h_to_rz*(ray[...,k,:,:]*solved[...,k,:,:])
    return stress


def _replace(previous, physical):
    middle = torch.cat((previous[...,4:-4,:4], physical, previous[...,4:-4,-4:]), dim=-1)
    return torch.cat((previous[...,:4,:], middle, previous[...,-4:,:]), dim=-2)


def _solve(velocity, thickness, coupling, ray, surface_stress, wet, dt):
    values = dict(velocity=velocity, thickness=thickness, coupling=coupling, surface_stress=surface_stress, wet=wet,
                  dt=dt.reshape(1), **({} if ray is None else dict(ray=ray)))
    return _solve_region(ray is not None, values)["velocity"]


@region(primal_only=True)
def _solve_region(has_ray, v):
    """Subtraction-free tridiagonal velocity solve of one component."""
    velocity, thickness, coupling, surface_stress, wet, dt = (v[n] for n in
        ("velocity", "thickness", "coupling", "surface_stress", "wet", "dt"))
    ray = v["ray"] if has_ray else None
    active = wet.unsqueeze(-3)
    h = torch.where(active, thickness, torch.ones_like(thickness))
    a = torch.where(active, coupling, torch.zeros_like(coupling))
    speed = torch.where(active, velocity, torch.zeros_like(velocity))
    r = torch.zeros_like(h) if ray is None else torch.where(active, ray, torch.zeros_like(ray))
    stress = torch.where(wet, surface_stress, torch.zeros_like(surface_stress))
    values, factors = [], [None]
    inverse = diagonal = None  # set in iteration k, read in iteration k+1
    for k in range(h.shape[-3]):
        hk, ak = h[...,k,:,:], a[...,k,:,:]
        if k == 0:
            denominator = hk+dt*(r[...,k,:,:]+ak)
        else:
            factors.append(dt*ak*inverse)
            denominator = hk+dt*(r[...,k,:,:]+ak*diagonal)
        inverse = 1./(denominator+dt*a[...,k+1,:,:])
        diagonal = denominator*inverse
        values.append(inverse*(hk*speed[...,k,:,:]+stress) if k == 0 else
                      (hk*speed[...,k,:,:]+dt*ak*values[-1])*inverse)
    for k in range(len(values)-2,-1,-1):
        values[k] = values[k]+factors[k+1]*values[k+1]
    return dict(velocity=torch.where(active, torch.stack(values,dim=-3), velocity))


@primal_region
def _limit(velocity, h0, h1, length, area0, area1, inverse0, inverse1, dt, controls, *, reporting=False):
    under = velocity.abs() < controls["vel_underflow"]
    transport = velocity*(dt*length).unsqueeze(-3)
    negative = ~under & (transport*inverse1.unsqueeze(-3) < -controls["CFL_trunc"])
    positive = ~under & ~negative & (transport*inverse0.unsqueeze(-3) > controls["CFL_trunc"])
    if reporting:
        screened = torch.where(under,torch.zeros_like(velocity),velocity)
        cfl = torch.where(screened < 0.,(-screened*dt)*(length*inverse1).unsqueeze(-3),
                          (screened*dt)*(length*inverse0).unsqueeze(-3))
        row_active = (cfl > controls["CFL_trunc"]).any(dim=(-3,-1),keepdim=True)
        negative,positive = negative & row_active,positive & row_active
    # Native inactive faces never divide by a possibly zero face length.
    divisor = torch.where((negative | positive).any(dim=-3), dt*length, torch.ones_like(length))
    limited = torch.where(under, torch.zeros_like(velocity),
        torch.where(negative, ((-.9*controls["CFL_trunc"])*(area1/divisor)).unsqueeze(-3),
            torch.where(positive, ((.9*controls["CFL_trunc"])*(area0/divisor)).unsqueeze(-3), velocity)))
    count = ((negative | positive) & (h0+h1 > 6.*controls["Angstrom_H"])).sum(dim=(-3,-2,-1))
    return limited, count


def implicit_velocity(u, v, h, grid, forcing, coefficients, viscosity, dt, controls, ntrunc, *, reporting=(False,False)):
    """Solve and limit physical nonsymmetric C-grid velocities, without halos.

    Select no OBC/shelves/direct stress/Stokes/FPMIX/GL90 or acceleration diagnostics.
    reporting selects source row screening for each component, as static metadata.
    Diagnostic file writers remain outside numerics. Require FP64 (...,layer,y,x), four halos and
    positive dt/H_to_RZ, nonnegative drag/coupling, and positive wet thickness.
    Surface stress supplies taux/tauy. Ray_u/v are optional static allocations.
    Bottom stress precedes limiting and includes original dry-face values.
    ntrunc is an int64 tensor with the leading batch shape. Switching surfaces
    have no claimed classical derivative. Untouched velocity ghosts are history;
    bottom-stress exteriors are padding, not native-defined values.
    """
    if h.ndim < 3 or h.dtype != MODEL_DTYPE or h.shape[-3] < 1 or min(h.shape[-2:]) <= 8:
        raise ValueError("Implicit velocity requires FP64 layers and four halos")
    plane = h.shape[:-3]+h.shape[-2:]
    interfaces = h.shape[:-3]+(h.shape[-3]+1,)+h.shape[-2:]
    fields = [(u,h.shape),(v,h.shape)]
    fields += [(grid[n],plane) for n in ("mask2dCu","mask2dCv","dy_Cu","dx_Cv","areaT","IareaT")]
    fields += [(forcing[n],plane) for n in ("taux","tauy")]
    fields += [(coefficients[n],interfaces if n.startswith("a_") else h.shape) for n in ("a_u","a_v","h_u","h_v")]
    fields += [(viscosity[n],h.shape) for n in ("Ray_u","Ray_v") if n in viscosity]
    fields += [(x,()) for x in (dt,*(controls[n] for n in ("H_to_RZ","Angstrom_H","CFL_trunc","vel_underflow")))]
    if any(x.shape != shape or x.dtype != h.dtype or x.device != h.device for x,shape in fields):
        raise ValueError("Implicit velocity tensor shape/dtype/device differs")
    if ntrunc.shape != h.shape[:-3] or ntrunc.dtype != torch.int64 or ntrunc.device != h.device:
        raise ValueError("Implicit velocity counter requires batch-shaped int64")
    if len(reporting)!=2 or any(type(x) is not bool for x in reporting):
        raise ValueError("Implicit reporting needs two static boolean selections")
    def region(x,dy=0,dx=0):
        return x[...,4+dy:x.shape[-2]-4+dy,4+dx:x.shape[-1]-4+dx]
    result, count = {}, ntrunc
    dt_rho0 = dt/controls["H_to_RZ"]
    for axis,speed,dy,dx,length,wind,report in (("u",u,0,1,"dy_Cu","taux",reporting[0]),("v",v,1,0,"dx_Cv","tauy",reporting[1])):
        mask = region(grid["mask2dC"+axis])
        a, face_h = region(coefficients["a_"+axis]),region(coefficients["h_"+axis])
        ray = viscosity.get("Ray_"+axis)
        ray = None if ray is None else region(ray)
        solved = _solve(region(speed),face_h,a,ray,dt_rho0*(mask*region(forcing[wind])),mask>0.,dt)
        stress = controls["H_to_RZ"]*(solved[...,-1,:,:]*a[...,-1,:,:])
        if ray is not None:
            stress = _rayleigh_stress(stress, ray, solved, controls["H_to_RZ"])
        limited, increment = _limit(solved,region(h),region(h,dy,dx),region(grid[length]),
            region(grid["areaT"]),region(grid["areaT"],dy,dx),region(grid["IareaT"]),
            region(grid["IareaT"],dy,dx),dt,controls,reporting=report)
        result[axis] = _replace(speed,limited)
        result[wind+"_bot"] = pad(stress,(4,4,4,4))
        count = count+increment
    return {**result,"ntrunc":count}


def predictor_implicit_velocity(prefix, grid, forcing, dt, be, controls, ntrunc, *, halo_width=3):
    """Update momentum, regenerate coefficients, solve, regenerate full-dt remnants.

    prefix is the live first_barotropic_projection result. Select BE=0.6
    by its live scalar value at the caller, FPMIX=False, VISC_REM_TIMESTEP_BUG=False.
    Complete scalar-pair remnant and directional velocity exchanges at the
    selected continuity stencil width. Both source reporting screens are active.
    Diagnostic file writers remain excluded.
    """
    if be.ndim != 0 or be.dtype != dt.dtype or be.device != dt.device or halo_width != 3:
        raise ValueError("Selected predictor requires scalar BE and continuity stencil 3")
    physical, predicted = prefix["prefix"]["physical"], prefix["predictor"]
    projection, friction = prefix["barotropic_projection"], prefix["friction"]
    dt_pred = dt*be
    updated = _updated_velocities(predicted,{n:grid[n] for n in ("mask2dCu","mask2dCv")},
        {n:physical[n] for n in ("u","v")},{n:projection[n] for n in ("accel_layer_u","accel_layer_v")},dt_pred)
    viscosity = {**prefix["prefix"]["bottom"]["fields"],"Kv_shear":friction["shear"]}
    fields = vertical_friction(physical["h"],updated["u"],updated["v"],grid,viscosity,
        friction["controls"],dt_pred,friction["fields"])
    result = implicit_velocity(updated["u"],updated["v"],physical["h"],grid,forcing,fields,
        viscosity,dt_pred,controls,ntrunc,reporting=(True,True))
    for axis in ("u","v"):
        fields["visc_rem_"+axis] = _remnant_field(grid["mask2dC"+axis],fields["h_"+axis],fields["a_"+axis],
            viscosity.get("Ray_"+axis),friction["fields"]["visc_rem_"+axis],dt)
    fields["visc_rem_u"],fields["visc_rem_v"] = tripolar_vector_halos(
        fields["visc_rem_u"],fields["visc_rem_v"],width=halo_width,scalar_pair=True)
    result["u"],result["v"] = tripolar_vector_halos(result["u"],result["v"],width=halo_width)
    valid = projection["schedule_valid"]
    result = qualify(valid,result)
    fields = qualify(valid,fields)
    return {**result,"coefficients":fields,"schedule_valid":valid}


# Compiled passes, in place of a separate eager full-volume operation for each velocity update, remnant guard and
# NaN qualification.
@primal_region
def _updated_velocities(predicted,masks,physical,projection,dt_pred):
    p = (...,slice(4,-4),slice(4,-4))
    return {axis:_replace(predicted[axis+"p"],masks["mask2dC"+axis][p].unsqueeze(-3)*
        (physical[axis][p]+dt_pred*(predicted[axis+"_bc_accel"][p]+projection["accel_layer_"+axis][p])))
        for axis in ("u","v")}


@primal_region
def _remnant_field(mask,h,a,ray,previous,dt):
    p = (...,slice(4,-4),slice(4,-4))
    wet = mask[p].unsqueeze(-3)>0.
    thickness = torch.where(wet,h[p],torch.ones_like(h[p]))
    coupling = torch.where(wet,a[p],torch.zeros_like(a[p]))
    ray = None if ray is None else torch.where(wet,ray[p],torch.zeros_like(ray[p]))
    return _replace(previous,torch.where(wet,_remnant(thickness,coupling,ray,dt),previous[p]))


def first_implicit_velocity(*args, startup, controls, be, implicit_controls, ntrunc, capacity=128, release=False,
                            **reset_controls):
    """Compose the raw selected first predictor through completed implicit halos.

    release=True drops owners after their last first-call reader.
    """
    prefix = first_barotropic_projection(*args,startup=startup,controls=controls,capacity=capacity,**reset_controls)
    if release:
        prefix = {n:x for n,x in prefix.items() if n not in ("fluxes","barotropic_setup","barotropic_loop")}
    result = predictor_implicit_velocity(prefix,args[1],prefix["mechanical"]["fields"],args[9],be,implicit_controls,ntrunc)
    return {**prefix,"implicit_velocity":result}
