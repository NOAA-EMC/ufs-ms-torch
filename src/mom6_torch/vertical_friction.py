"""Selected Boussinesq vertical-friction coefficients and barotropic remnants.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .regions import apply, checkpointed, primal_region, region


SETTINGS = {"BOTTOMDRAGLAW": True, "HARMONIC_VISC": False,
            "DYNAMIC_VISCOUS_ML": False, "FIXED_DEPTH_LOTW_ML": False,
            "LOTW_VISCOUS_ML_FLOOR": False, "USE_GL90_IN_SSW": False, "NKML": 0,
            "DIRECT_STRESS": False, "STOKES_MIXING_COMBINED": False,
            "VERT_FRICTION_ANSWER_DATE": 20250818}
STATE_FIELDS = ("a_u", "a_v", "h_u", "h_v", "visc_rem_u", "visc_rem_v")
CONTROL_FIELDS = ("H_to_Z", "m_to_H", "H_subroundoff", "dZ_subroundoff",
                  "Kv", "Hmix", "Kvml_invZ2", "harm_BL_val")
GRID_FIELDS = ("bathyT", "mask2dCu", "mask2dCv")
VISCOSITY_FIELDS = ("Kv_bbl_u", "Kv_bbl_v", "bbl_thick_u", "bbl_thick_v",
                    "Kv_shear", "Kv_shear_Bu", "Ray_u", "Ray_v")


class _FaceBlend(torch.autograd.Function):
    """Source-ordered blend with its grouped analytic weight coefficient."""

    generate_vmap_rule = True

    @staticmethod
    def forward(first, second, weight):
        return (1.-weight)*first+weight*second

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        first, second, weight = ctx.saved_tensors
        return gradient*(1.-weight), gradient*weight, (gradient*(second-first)).sum_to_size(weight.shape)

    @staticmethod
    def jvp(ctx, first_dot, second_dot, weight_dot):
        first, second, weight = ctx.saved_tensors
        return (1.-weight)*first_dot+weight*second_dot+(second-first)*weight_dot


torch.compiler.allow_in_graph(_FaceBlend)


def _bottom_function(z):
    return 1. / (1. + .09*z*z*z*z*z*z)


def _face_coefficients(h0, h1, velocity, depth0, depth1, wet,
                       bottom_viscosity, bottom_thickness, controls, shear, corner):
    values = dict(h0=h0, h1=h1, velocity=velocity, depth0=depth0, depth1=depth1, wet=wet,
                  bottom_viscosity=bottom_viscosity, bottom_thickness=bottom_thickness,
                  c={n: controls[n].reshape(1) for n in CONTROL_FIELDS},
                  **{n: x for n, x in (("shear", shear), ("corner", corner)) if x is not None})
    out = _face_region((shear is not None, corner is not None), values)
    return out["coupling"], out["thickness"]


@region(primal_only=True)
def _face_region(static, v):
    """Face coupling coefficients and thicknesses of one direction. static: (shear given, corner given)."""
    h0, h1, velocity, depth0, depth1, wet, bottom_viscosity, bottom_thickness, controls = (v[n] for n in
        ("h0", "h1", "velocity", "depth0", "depth1", "wet", "bottom_viscosity", "bottom_thickness", "c"))
    shear, corner = (v[n] if given else None for n, given in zip(("shear", "corner"), static))
    # Select operands before divisions: native land columns do not execute them.
    layer_wet = wet.unsqueeze(-3)
    h0 = torch.where(layer_wet, h0, torch.ones_like(h0))
    h1 = torch.where(layer_wet, h1, torch.ones_like(h1))
    dz0 = controls["H_to_Z"]*h0
    dz1 = controls["H_to_Z"]*h1
    velocity = torch.where(layer_wet, velocity, torch.zeros_like(velocity))
    depth0 = torch.where(wet, depth0, torch.zeros_like(depth0))
    depth1 = torch.where(wet, depth1, torch.zeros_like(depth1))
    kv_bbl = torch.where(wet, bottom_viscosity, torch.zeros_like(bottom_viscosity))
    neglect = controls["dZ_subroundoff"]
    bbl = torch.where(wet, bottom_thickness, torch.ones_like(bottom_thickness))+neglect
    inverse_bbl = 1./bbl
    harmonic_h = 2.*h0*h1/(h0+h1+controls["H_subroundoff"])
    arithmetic_h = .5*(h1+h0)
    harmonic_dz = 2.*dz0*dz1/(dz0+dz1+neglect)
    arithmetic_dz = .5*(dz1+dz0)
    nz = h0.shape[-3]
    depth_min = torch.minimum(depth0, depth1)
    z0, z1 = -depth0, -depth1
    zh = torch.zeros_like(depth_min)
    # Appended bottom-up and reversed after the sweep (Dynamo cannot trace stores into [None]*nz).
    z_interfaces, face_h, face_dz = [], [], []
    scale = controls["harm_BL_val"]
    inverse_scale = torch.where(scale > 0., 1./torch.where(scale > 0., scale, torch.ones_like(scale)),
                                torch.zeros_like(scale))
    for k in range(nz-1, -1, -1):
        z0 = z0+dz0[..., k, :, :]
        z1 = z1+dz1[..., k, :, :]
        zh = zh+harmonic_dz[..., k, :, :]
        clearance = torch.maximum(z0, z1)+depth_min
        z = torch.maximum(zh, clearance)*inverse_bbl
        z_interfaces.append(z)
        z_harmonic = zh*inverse_bbl
        weight = torch.where(z_harmonic < 2.*scale,
                             torch.clamp(z_harmonic*inverse_scale-1., 0., 1.), torch.ones_like(z))
        bottom = _bottom_function(weight*z)
        h_arith, h_harm = arithmetic_h[..., k, :, :], harmonic_h[..., k, :, :]
        dz_arith, dz_harm = arithmetic_dz[..., k, :, :], harmonic_dz[..., k, :, :]
        mixed_h = torch.where(z_harmonic < scale, h_harm, apply(_FaceBlend,h_arith, h_harm, bottom))
        mixed_dz = torch.where(z_harmonic < scale, dz_harm, apply(_FaceBlend,dz_arith, dz_harm, bottom))
        upwind = velocity[..., k, :, :]*(h1[..., k, :, :]-h0[..., k, :, :]) > 0.
        face_h.append(torch.where(upwind, mixed_h, h_arith))
        face_dz.append(torch.where(upwind, mixed_dz, dz_arith))
    z_interfaces, face_h, face_dz = z_interfaces[::-1], face_h[::-1], face_dz[::-1]

    inverse_mix = 1./(controls["Hmix"]+neglect)
    z_top = torch.zeros_like(depth_min)+neglect*inverse_mix
    coupling = [torch.zeros_like(depth_min)]
    for k in range(1, nz):
        z_top = z_top+harmonic_dz[..., k-1, :, :]*inverse_mix
        mixing_active = controls["Kvml_invZ2"] > 0.
        safe_z = torch.where(mixing_active, z_top, torch.ones_like(z_top))
        ml = controls["Kvml_invZ2"] / ((safe_z*safe_z)*(1.+.09*safe_z*safe_z*safe_z*safe_z*safe_z*safe_z))
        kv = controls["Kv"]+torch.where(mixing_active, ml, torch.zeros_like(ml))
        if shear is not None:
            kv = kv+torch.where(wet, shear[..., k, :, :], torch.zeros_like(depth_min))
        if corner is not None:
            kv = kv+torch.where(wet, corner[..., k, :, :], torch.zeros_like(depth_min))
        bottom = _bottom_function(z_interfaces[k])
        kv = kv+(kv_bbl-controls["Kv"])*bottom
        distance = .5*(face_dz[k]+face_dz[k-1])
        shear_length = torch.where(distance > bbl, ((1.-bottom)*distance+bottom*bbl)+neglect,
                                   distance+neglect)
        coupling.append(kv/(shear_length+0.*kv))
    coupling.append(kv_bbl/((torch.minimum(.5*face_dz[-1], bbl)+neglect)+0.*kv_bbl))
    cap = 1.e37*controls["m_to_H"]
    coupling = torch.stack(coupling, dim=-3)
    # minimum's arithmetic JVP cancels small active tangents against the huge cap.
    return dict(coupling=torch.where(coupling > cap, cap, coupling),
                thickness=torch.stack(face_h, dim=-3)+controls["H_subroundoff"])


def _remnant(thickness, coupling, ray, dt):
    values = dict(thickness=thickness, coupling=coupling, dt=dt.reshape(1), **({} if ray is None else dict(ray=ray)))
    return _remnant_region(ray is not None, values)["remnant"]


@region(primal_only=True)
def _remnant_region(has_ray, v):
    """Tridiagonal barotropic remnants of one direction."""
    thickness, coupling, dt = v["thickness"], v["coupling"], v["dt"]
    ray = v["ray"] if has_ray else None
    previous = []
    coefficients = [None]
    inverse = diagonal = None  # set in iteration k, read in iteration k+1
    for k in range(thickness.shape[-3]):
        h, a = thickness[..., k, :, :], coupling[..., k, :, :]
        drag = torch.zeros_like(h) if ray is None else ray[..., k, :, :]
        if k == 0:
            denominator = h+dt*(drag+a)
        else:
            coefficients.append(dt*a*inverse)
            denominator = h+dt*(drag+a*diagonal)
        inverse = 1./(denominator+dt*coupling[..., k+1, :, :])
        diagonal = denominator*inverse
        previous.append(inverse*h if k == 0 else (h+dt*a*previous[-1])*inverse)
    for k in range(len(previous)-2, -1, -1):
        previous[k] = previous[k]+coefficients[k+1]*previous[k+1]
    return dict(remnant=torch.stack(previous, dim=-3))


@checkpointed
def vertical_friction(h, u, v, grid, viscosity, controls, dt, state, *, halo=4):
    """Produce face coefficients, thicknesses and remnants from live tensor fields.

    Arrays have (..., layer, y, x) order; coupling/shear fields have layer+1 entries.
    Grid supplies bathyT, mask2dCu and mask2dCv. Controls supply H_to_Z, m_to_H,
    H_subroundoff, dZ_subroundoff, Kv, Hmix, Kvml_invZ2 and harm_BL_val.
    Viscosity supplies Kv_bbl_u/v and bbl_thick_u/v, with optional Kv_shear,
    Kv_shear_Bu and Ray_u/v. State holds all six persistent full allocations.
    Selected fixed nonsymmetric Boussinesq grid, identity time units, no OBC/shelves.
    Bottom drag and shear viscosity producers remain upstream responsibilities.
    Supply nonnegative thickness/viscosity/drag, positive depth conversion and
    roundoff floors, and positive Hmix/bottom thickness. Classical AD excludes
    upwind, topographic, boundary-layer and coefficient-cap switching surfaces.
    """
    if h.ndim < 3 or h.dtype != MODEL_DTYPE or halo != 4:
        raise ValueError("Selected vertical friction needs FP64 state and halo=4")
    if h.shape[-2] <= 2*halo or h.shape[-1] <= 2*halo:
        raise ValueError("Vertical friction needs interior cells and adjacent halos")
    if u.shape != h.shape or v.shape != h.shape or h.shape[-3] < 1:
        raise ValueError("Vertical friction velocity/thickness shapes differ")
    selected_grid = {name: grid[name] for name in GRID_FIELDS}
    selected_viscosity = {name: viscosity[name] for name in VISCOSITY_FIELDS if name in viscosity}
    for name in VISCOSITY_FIELDS[:4]:
        if name not in selected_viscosity:
            raise ValueError("Vertical friction requires bottom state: "+name)
    selected_controls = {name: controls[name] for name in CONTROL_FIELDS}
    selected_state = {name: state[name] for name in STATE_FIELDS}
    for value in (u, v, dt, *selected_grid.values(), *selected_viscosity.values(), *selected_controls.values(), *selected_state.values()):
        if value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Vertical friction tensor dtype/device differs from thickness")
    if dt.ndim != 0 or any(value.ndim != 0 for value in selected_controls.values()):
        raise ValueError("Vertical friction controls need matching scalar tensors")
    surface_shape = h.shape[:-3]+h.shape[-2:]
    interface_shape = h.shape[:-3]+(h.shape[-3]+1,)+h.shape[-2:]
    for name, value in selected_grid.items():
        if value.shape != surface_shape:
            raise ValueError("Vertical friction grid shape differs: "+name)
    for name, value in selected_viscosity.items():
        expected = interface_shape if name in ("Kv_shear", "Kv_shear_Bu") else h.shape if name.startswith("Ray_") else surface_shape
        if value.shape != expected:
            raise ValueError("Vertical friction viscosity shape differs: "+name)
    for name in STATE_FIELDS:
        expected = interface_shape if name.startswith("a_") else h.shape
        if state[name].shape != expected:
            raise ValueError("Vertical friction state shape differs: "+name)
    ny, nx = h.shape[-2:]
    y0, y1, x0, x1 = halo, ny-halo, halo, nx-halo
    def region(value, dy=0, dx=0):
        return value[..., y0+dy:y1+dy, x0+dx:x1+dx]
    result = {}
    for suffix, dy, dx, speed, mask_name in (("u", 0, 1, u, "mask2dCu"), ("v", 1, 0, v, "mask2dCv")):
        wet, shear, corner, ray = _face_viscosity(grid[mask_name], viscosity.get("Kv_shear"),
            viscosity.get("Kv_shear_Bu"), viscosity.get("Ray_"+suffix), dy=dy, dx=dx, bounds=(y0, y1, x0, x1))
        coupling, thickness = _face_coefficients(region(h), region(h, dy, dx),
            region(speed), region(grid["bathyT"]), region(grid["bathyT"], dy, dx), wet,
            region(viscosity["Kv_bbl_"+suffix]), region(viscosity["bbl_thick_"+suffix]), controls, shear, corner)
        remnant = _remnant(thickness, coupling, ray, dt)
        for prefix, value in (("a_", coupling), ("h_", thickness), ("visc_rem_", remnant)):
            name = prefix+suffix
            result[name] = _store(state[name], value, wet, (y0, y1, x0, x1))
    return result


# One compiled pass, in place of separate eager full interface-volume operations per direction for the face means
# of the shear viscosities and the Rayleigh guard.
@primal_region
def _face_viscosity(mask, shear, corner, ray, *, dy, dx, bounds):
    """Face wet mask, face-mean shear and corner viscosities and the guarded Rayleigh drag (None when absent)."""
    y0, y1, x0, x1 = bounds
    def region(value, dy=0, dx=0):
        return value[..., y0+dy:y1+dy, x0+dx:x1+dx]
    wet = region(mask) > 0.
    if shear is not None:
        shear = .5*(region(shear)+region(shear, dy, dx))
    if corner is not None:
        corner = .5*(region(corner, -dx, -dy)+region(corner))
    if ray is not None:
        ray = torch.where(wet.unsqueeze(-3), region(ray), torch.zeros_like(region(ray)))
    return wet, shear, corner, ray


@primal_region
def _store(previous, value, wet, bounds):
    """previous with value on its wet faces of the bounds rectangle (one compiled copy)."""
    y0, y1, x0, x1 = bounds
    output = previous.clone()
    output[..., y0:y1, x0:x1] = torch.where(wet.unsqueeze(-3), value, previous[..., y0:y1, x0:x1])
    return output
