"""Selected NUOPC A-grid mechanical imports, including rigid sea ice.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
mom_surface_forcing_nuopc.F90:convert_IOB_to_forces. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .regions import apply


CONTROL_NAMES = ("Rho0", "wind_stress_multiplier", "max_p_surf", "gust_const",
                 "g_Earth", "Kv_sea_ice", "density_sea_ice", "rigid_sea_ice_mass")
PLANE_NAMES = ("taux", "tauy", "ustar", "tau_mag", "omega_w2x", "p_surf", "p_surf_full",
               "net_mass_src", "rigidity_ice_u", "rigidity_ice_v")
SETTINGS = {"initialized": True, "net_mass_src_set": False,
            "accumulate_p_surf": True, "accumulate_rigidity": True}


def _root_nonnegative(value):
    positive = value > 0.
    return torch.where(positive, torch.sqrt(torch.where(positive, value, torch.ones_like(value))),
                       torch.zeros_like(value))


class _WindAngle(torch.autograd.Function):
    """Source-rounded angle with the common stress multiplier canceled in AD."""

    generate_vmap_rule = True

    @staticmethod
    def forward(u, v, multiplier):
        x, y = u*multiplier, v*multiplier
        nonzero = (x != 0.) | (y != 0.)
        return torch.atan2(torch.where(nonzero, y, torch.copysign(torch.zeros_like(y), y)),
                           torch.where(nonzero, x, torch.copysign(torch.ones_like(x), x)))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        u, v, multiplier = ctx.saved_tensors
        square = u.square()+v.square()
        active = (square > 0.) & (multiplier != 0.)
        denominator = torch.where(active, square, torch.ones_like(square))
        gu = torch.where(active, -v/denominator, torch.zeros_like(u))
        gv = torch.where(active, u/denominator, torch.zeros_like(v))
        return gradient*gu, gradient*gv, torch.zeros_like(multiplier)

    @staticmethod
    def jvp(ctx, u_dot, v_dot, multiplier_dot):
        u, v, multiplier = ctx.saved_tensors
        square = u.square()+v.square()
        active = (square > 0.) & (multiplier != 0.)
        denominator = torch.where(active, square, torch.ones_like(square))
        return torch.where(active, (-v/denominator)*u_dot+(u/denominator)*v_dot, torch.zeros_like(u))


def import_mechanical_forcing(boundary, grid, controls, previous=None, *, halo=4, rigid_sea_ice=True):
    """Convert the selected three-band boundary into padded mechanical fields.

    Supply physical (...,y,x) u_flux/v_flux/p and (...,3,y,x) ustkb/vstkb,
    plus (3,) stk_wavenumbers. Grid masks have padded (...,y,x) extents.
    Supply eight model-unit scalar FP64 controls; dimensional units are identity.
    Select WIND_STAGGER=A, USE_LIMITED_PATM_SSH=True. With static rigid_sea_ice=False
    (USE_RIGID_SEA_ICE=False) the source leaves the rigidity unallocated; its only
    consumer, the dynamic surface pressure, then keeps a zero coefficient, which the
    zero rigidity planes reproduce. Select
    READ_GUST_2D=False, and no icebergs, supplied rigidity or flux adjustments.
    MAX_P_SURF may change sign as a live control. Preserve source write footprints
    and histories across repeated calls; net_mass_src remains unwritten here.
    The returned p_surf_SSH aliases p_surf as the source pointer does.
    Validate finite inputs, positive stress multiplier, nonnegative gustiness and positive denominators outside
    numerics. No classical derivative is claimed at zero stress or limiter ties.
    """
    required = {"u_flux", "v_flux", "p", "ustkb", "vstkb", "stk_wavenumbers"}
    if set(boundary) != required or set(controls) != set(CONTROL_NAMES):
        raise ValueError("Selected mechanical imports require exact boundary/control keys")
    mask = grid["mask2dT"]
    if type(halo) is not int or halo < 2 or mask.ndim < 2:
        raise ValueError("Invalid mechanical forcing halo metadata")
    physical_shape = (*mask.shape[:-2], mask.shape[-2]-2*halo, mask.shape[-1]-2*halo)
    band_shape = (*physical_shape[:-2], 3, *physical_shape[-2:])
    if any(boundary[name].shape != physical_shape for name in ("u_flux", "v_flux", "p")) or \
            any(boundary[name].shape != band_shape for name in ("ustkb", "vstkb")) or \
            boundary["stk_wavenumbers"].shape != (3,):
        raise ValueError("Mechanical boundary extents differ from the physical grid")
    if any(grid[name].shape != mask.shape for name in ("mask2dCu", "mask2dCv")) or \
            any(value.ndim != 0 for value in controls.values()):
        raise ValueError("Mechanical masks and scalar controls have invalid extents")
    tensors = (*boundary.values(), *controls.values(), mask, grid["mask2dCu"], grid["mask2dCv"])
    if any(value.dtype != MODEL_DTYPE or value.device != mask.device for value in tensors):
        raise TypeError("Mechanical imports require matching FP64 tensors")
    if previous is None:
        fields = {name: torch.zeros_like(mask) for name in PLANE_NAMES}
        fields.update({name: mask.new_zeros((*mask.shape[:-2], 3, *mask.shape[-2:]))
                       for name in ("UStkb", "VStkb")})
        fields["stk_wavenumbers"] = boundary["stk_wavenumbers"].new_zeros((3,))
    else:
        if any(type(previous["settings"].get(name)) is not type(value) or previous["settings"][name] != value
               for name, value in SETTINGS.items()) or set(previous["settings"]) != set(SETTINGS):
            raise NotImplementedError("Unselected mechanical forcing history")
        fields = {name: value.clone() for name, value in previous["fields"].items() if name != "p_surf_SSH"}
        if set(fields) != {*PLANE_NAMES, "UStkb", "VStkb", "stk_wavenumbers"}:
            raise ValueError("Incomplete mechanical forcing history")
        if any(fields[name].shape != mask.shape for name in PLANE_NAMES) or \
                any(fields[name].shape != (*mask.shape[:-2], 3, *mask.shape[-2:]) for name in ("UStkb", "VStkb")) or \
                fields["stk_wavenumbers"].shape != (3,):
            raise ValueError("Mechanical history extents differ from the grid")
        if any(value.dtype != mask.dtype or value.device != mask.device for value in fields.values()):
            raise TypeError("Mechanical histories require matching FP64 tensors")
    p = (..., slice(halo, -halo), slice(halo, -halo))
    east = (..., slice(halo, -halo), slice(halo+1, -halo+1))
    north = (..., slice(halo+1, -halo+1), slice(halo, -halo))
    pressure = mask[p]*boundary["p"]
    fields["p_surf_full"][p] = pressure
    fields["p_surf"][p] = torch.where(controls["max_p_surf"] >= 0.,
        torch.where(pressure <= controls["max_p_surf"], pressure, controls["max_p_surf"]), pressure)
    hx, hy = torch.zeros_like(mask), torch.zeros_like(mask)
    hx[p] = boundary["u_flux"]*controls["wind_stress_multiplier"]
    hy[p] = boundary["v_flux"]*controls["wind_stress_multiplier"]
    hx, hy = tripolar_vector_halos(hx, hy, halo=halo, width=1, stagger="A")
    mx, my = mask[p]+mask[east], mask[p]+mask[north]
    fields["taux"][p] = torch.where(mx > 0., (mask[p]*hx[p]+mask[east]*hx[east]) /
                                     torch.where(mx > 0., mx, torch.ones_like(mx)), torch.zeros_like(mx))
    fields["tauy"][p] = torch.where(my > 0., (mask[p]*hy[p]+mask[north]*hy[north]) /
                                     torch.where(my > 0., my, torch.ones_like(my)), torch.zeros_like(my))
    irho = 1./controls["Rho0"]
    magnitude = _root_nonnegative(hx[p].square()+hy[p].square())
    fields["tau_mag"][p] = controls["gust_const"]+mask[p]*magnitude
    fields["ustar"][p] = _root_nonnegative(controls["gust_const"]*irho+irho*mask[p]*magnitude)
    fields["omega_w2x"][p] = apply(_WindAngle, boundary["u_flux"], boundary["v_flux"], controls["wind_stress_multiplier"])
    fields["taux"], fields["tauy"] = tripolar_vector_halos(fields["taux"], fields["tauy"], halo=halo, width=1)
    for name, source in (("UStkb", "ustkb"), ("VStkb", "vstkb")):
        fields[name][p] = boundary[source]
        fields[name] = tripolar_scalar_halos(fields[name], halo=halo)
    fields["stk_wavenumbers"] = boundary["stk_wavenumbers"].clone()
    fields["p_surf_full"] = tripolar_scalar_halos(fields["p_surf_full"], halo=halo, width=1)
    faces = (("rigidity_ice_u", (..., slice(halo, -halo), slice(halo-1, -halo)),
              (..., slice(halo, -halo), slice(halo, -halo+1))),
             ("rigidity_ice_v", (..., slice(halo-1, -halo), slice(halo, -halo)),
              (..., slice(halo, -halo+1), slice(halo, -halo))))
    inverse_g = 1./controls["g_Earth"]
    coefficient = controls["Kv_sea_ice"]/controls["density_sea_ice"]
    threshold = controls["rigid_sea_ice_mass"]
    for name, a, b in faces:
        if not rigid_sea_ice:
            fields[name] = torch.zeros_like(mask)
            continue
        mass = torch.minimum(fields["p_surf_full"][a], fields["p_surf_full"][b])*inverse_g
        active = mass > threshold
        effective = torch.where(active, (mass-threshold).square()/
                                torch.where(active, mass+threshold, torch.ones_like(mass)), torch.zeros_like(mass))
        fields[name] = torch.zeros_like(mask)
        fields[name][a] = fields[name][a]+coefficient*effective
    fields["p_surf_SSH"] = fields["p_surf"]
    return {"fields": fields, "settings": dict(SETTINGS)}
