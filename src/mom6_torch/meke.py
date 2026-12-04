"""Selected prognostic MEKE time update with mean-flow bottom drag.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_MEKE.F90:step_forward_MEKE and MEKE_lengthScales[_0d]. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .halo import tripolar_scalar_halos
from .regions import primal_region


def _positive_root(value):
    active = value > 0.
    return torch.where(active, torch.sqrt(torch.where(active, value, torch.ones_like(value))), torch.zeros_like(value))


def _positive_inverse(value):
    active = value > 0.
    return torch.where(active, 1./torch.where(active, value, torch.ones_like(value)), torch.zeros_like(value))


def _length_scales(area, beta, friction, rd_dx, sn, energy, controls):
    c = controls
    grid = torch.sqrt(area)
    deform = grid*rd_dx
    bottom_active = friction*c["MEKE_Cb"] > 0.
    barotropic_active = friction*c["MEKE_Ct"] > 0.
    bottom_ratio = deform/torch.where(bottom_active, friction, torch.ones_like(friction))
    barotropic_ratio = deform/torch.where(barotropic_active, friction, torch.ones_like(friction))
    bottom = c["MEKE_Cd_scale"].square()+torch.where(bottom_active,
        1./torch.where(bottom_active, 1.+c["MEKE_Cb"]*bottom_ratio, torch.ones_like(bottom_ratio)).pow(.8),
        torch.zeros_like(bottom_ratio))
    bottom = torch.maximum(bottom, c["MEKE_min_gamma"])
    barotropic = torch.where(barotropic_active,
        1./torch.where(barotropic_active, 1.+c["MEKE_Ct"]*barotropic_ratio, torch.ones_like(barotropic_ratio)).pow(.25),
        torch.ones_like(barotropic_ratio))
    barotropic = torch.maximum(barotropic, c["MEKE_min_gamma"])
    velocity = _positive_root(2.*torch.clamp_min(barotropic*energy, 0.))
    rhines = _positive_root(velocity/torch.clamp_min(beta, 1e-30))
    eady = torch.where(c["aEady"] > 0., velocity/torch.clamp_min(sn, 1e-15), torch.zeros_like(velocity))
    inverse = torch.zeros_like(velocity)
    for weighted in (c["aDeform"]*deform, c["aFrict"]*friction, c["aRhines"]*rhines,
                     c["aEady"]*eady, c["aGrid"]*grid, c["Lfixed"].expand_as(grid)):
        inverse = inverse+_positive_inverse(weighted)
    return bottom, barotropic, _positive_inverse(inverse)


def step_meke(h, sn_u, sn_v, visc, grid, state, dt, *, halo=4):
    """Advance selected prognostic MEKE and its model diffusivity.

    Supply exchanged FP64 (...,layer,y,x) h, matching nonsymmetric planes,
    initialized MEKE state and scalar model dt. Visc contains allocated
    kv_bbl_u/v and bbl_thick_u/v planes in native model units. Use identity
    length/time units and Boussinesq. The selected domain requires positive
    cdrag/KhCoeff, negative K4, zero advection and no momentum/backscatter fields.
    Validate those floating selections outside numerics. Background KH can
    select the original one/two-stage damping; lateral flux activation is a tensor.
    This selects fixed total depth, harmonic length scales, no pending equilibrium,
    GEOMETRIC, restoring, old/minimum length scales, or alternate GM source.
    No classical derivative is claimed at roots, floors, coefficient activation,
    maximum ties or CFL/damping/positivity switches. Host diagnostics are excluded.
    This supplied-state operation does not establish a cumulative ocean prefix.
    """
    settings = state["settings"]
    if not settings["initialized"] or settings["eke_src"] != 1:
        raise ValueError("MEKE time update requires initialized prognostic controls")
    if any(settings[name] for name in ("initialize", "MEKE_GEOMETRIC", "MEKE_equilibrium_alt",
            "MEKE_equilibrium_restoring", "use_old_lscale", "use_min_lscale", "GM_src_alt", "sqg_use_MEKE")):
        raise NotImplementedError("Unselected MEKE time-update branch")
    if not settings["fixed_total_depth"] or not settings["visc_drag"]:
        raise NotImplementedError("MEKE update selects fixed total depth and allocated mean-flow drag")
    fields, c = state["fields"], state["controls"]
    plane = fields["MEKE"]
    if type(halo) is not int or halo < 2 or plane.ndim < 2 or min(plane.shape[-2:]) <= 2*halo:
        raise ValueError("MEKE time update needs nonsymmetric planes and a static halo")
    if h.ndim < 3 or h.shape[:-3]+h.shape[-2:] != plane.shape:
        raise ValueError("MEKE layer state and plane allocations differ")
    grid_names = ("bathyT", "areaT", "IareaT", "areaCu", "areaCv", "dy_Cu", "dx_Cv", "IdxCu", "IdyCv",
                  "mask2dT", "mask2dCu", "mask2dCv", "CoriolisBu", "dF_dx", "dF_dy")
    planes = (*fields.values(), sn_u, sn_v, *(grid[name] for name in grid_names),
              *(visc[name] for name in ("kv_bbl_u", "kv_bbl_v", "bbl_thick_u", "bbl_thick_v")))
    if any(value.shape != plane.shape or value.dtype != MODEL_DTYPE or value.device != plane.device for value in planes):
        raise ValueError("MEKE update requires matching FP64 grid, history and drag planes")
    updated, kh = _meke_update(h, sn_u, sn_v, visc, grid, fields, c, settings, dt, halo=halo)
    return {**state, "fields": {**fields, "MEKE": updated, "Kh": kh}}


@primal_region
def _meke_update(h, sn_u, sn_v, visc, grid, fields, c, settings, dt, *, halo):
    """The MEKE and Kh planes of step_meke: one compiled region."""
    plane = fields["MEKE"]
    scalars = (dt, grid["H_to_RZ"], grid["H_subroundoff"], grid["Z_ref"], grid["Z_to_H"], *c.values())
    if h.dtype != MODEL_DTYPE or h.device != plane.device or any(value.ndim != 0 or
            value.dtype != MODEL_DTYPE or value.device != plane.device for value in scalars):
        raise ValueError("MEKE state and controls require matching FP64 tensors")
    ny, nx = plane.shape[-2:]
    y0, y1, x0, x1 = halo, ny-halo, halo, nx-halo
    center = (..., slice(y0, y1), slice(x0, x1))

    def at(value, dy=0, dx=0):
        return value[..., y0+dy:y1+dy, x0+dx:x1+dx]

    mask = grid["mask2dT"]
    mass = torch.zeros_like(plane)
    extended = (..., slice(y0-1, y1+1), slice(x0-1, x1+1))
    local_mass = torch.zeros_like(plane[extended])
    for k in range(h.shape[-3]):
        local_mass = local_mass+mask[extended]*(grid["H_to_RZ"]*h[..., k, y0-1:y1+1, x0-1:x1+1])
    mass[extended] = local_mass
    inverse_mass = _positive_inverse(mass)
    mass_neglect = grid["H_to_RZ"]*grid["H_subroundoff"]
    depth = (grid["bathyT"]+grid["Z_ref"])*grid["Z_to_H"]
    friction = depth/c["cdrag"]
    h_neglect = grid["H_subroundoff"]
    coriolis = .25*((at(grid["CoriolisBu"])+at(grid["CoriolisBu"], -1, -1))+
                    (at(grid["CoriolisBu"], 0, -1)+at(grid["CoriolisBu"], -1, 0)))
    topo = []
    for dy, dx, metric in ((0, 1, "IdxCu"), (1, 0, "IdyCv")):
        near, here, far = at(depth, -dy, -dx), at(depth), at(depth, dy, dx)
        large_near = torch.maximum(torch.maximum(here, near), h_neglect)
        large_far = torch.maximum(torch.maximum(far, here), h_neglect)
        gradient = (far-here)*at(grid[metric])/large_far+(here-near)*at(grid[metric], -dy, -dx)/large_near
        value = -c["MEKE_topographic_beta"]*coriolis*.5*gradient
        topo.append(torch.where(here != 0., value, torch.zeros_like(value)))
    beta = _positive_root((at(grid["dF_dx"])+topo[0]).square()+(at(grid["dF_dy"])+topo[1]).square())
    sn = torch.where(c["aEady"] > 0., .25*((at(sn_u)+at(sn_u, 0, -1))+(at(sn_v)+at(sn_v, -1, 0))),
                     torch.zeros_like(beta))
    bottom, barotropic, length = _length_scales(at(grid["areaT"]), beta, at(friction), at(fields["Rd_dx_h"]), sn, at(plane), c)
    drag_velocity = {}
    for point in ("u", "v"):
        thickness = visc["bbl_thick_"+point]
        active = (grid["mask2dC"+point] > 0.) & (thickness > 0.)
        drag_velocity[point] = torch.where(active, visc["kv_bbl_"+point]/torch.where(active, thickness,
                                               torch.ones_like(thickness)), torch.zeros_like(thickness))
    drag_visc = .25*at(grid["IareaT"])*((at(grid["areaCu"], 0, -1)*at(drag_velocity["u"], 0, -1)+
                 at(grid["areaCu"])*at(drag_velocity["u"]))+(at(grid["areaCv"], -1, 0)*at(drag_velocity["v"], -1, 0)+
                 at(grid["areaCv"])*at(drag_velocity["v"])))
    sdt = dt*c["MEKE_dtScale"]
    split = c["MEKE_KH"] >= 0.
    damping_dt = sdt*torch.where(split, .5, 1.)
    source = c["MEKE_BGsrc"]-c["MEKE_GMcoeff"]*at(inverse_mass)*at(fields["GM_src"]) \
        if settings.get("gm_src_allocated", True) else c["MEKE_BGsrc"].expand_as(at(plane))
    energy = (at(plane)+sdt*source)*at(mask)

    def damp(value):
        rate = (grid["H_to_RZ"]*at(inverse_mass))*_positive_root(drag_visc.square()+c["cdrag"].square()*
               (torch.clamp_min(2.*bottom*value, 0.)+c["MEKE_Uscale"].square()))
        total = c["MEKE_damping"]+rate*bottom
        total = torch.where(value < 0., torch.zeros_like(total), total)
        return value/(1.+damping_dt*total)

    energy = damp(energy)
    updated = plane.clone()
    updated[center] = energy
    updated = tripolar_scalar_halos(updated, halo=halo)
    fluxes = []
    for point in ("u", "v"):
        region = (..., slice(y0 if point == "u" else y0-1, y1), slice(x0-1 if point == "u" else x0, x1))
        far = (..., slice(y0, y1 if point == "u" else y1+1), slice(x0, x1+1 if point == "u" else x1))
        spacing = (grid["dy_Cu"]*grid["IdxCu"] if point == "u" else grid["dx_Cv"]*grid["IdyCv"])[region]
        kh = torch.clamp_min(c["MEKE_KH"], 0.)+c["KhMEKE_Fac"]*.5*(fields["Kh"][region]+fields["Kh"][far])
        inverse_limit = 2.*sdt*(spacing*torch.maximum(grid["IareaT"][region], grid["IareaT"][far]))
        limited = kh*inverse_limit > .25
        kh = torch.where(limited, .25/torch.where(limited, inverse_limit, torch.ones_like(inverse_limit)), kh)
        weight = (2.*mass[region]*mass[far])/((mass[region]+mass[far])+mass_neglect)
        fluxes.append((kh*spacing)*weight*(updated[region]-updated[far]))
    uflux, vflux = fluxes
    tendency = (sdt*(at(grid["IareaT"])*at(inverse_mass)))*((uflux[..., :-1]-uflux[..., 1:])+
                                                          (vflux[..., :-1, :]-vflux[..., 1:, :]))
    energy = torch.where(settings["kh_flux_enabled"], energy+tendency, energy)
    energy = torch.where(split, damp(energy), energy)
    if settings["MEKE_positive"]:
        energy = torch.clamp_min(energy, 0.)
    updated = updated.clone()
    updated[center] = energy
    updated = tripolar_scalar_halos(updated, halo=halo)
    kh = fields["Kh"].clone()
    kh[center] = c["MEKE_KhCoeff"]*_positive_root(2.*torch.clamp_min(barotropic*at(updated), 0.))*length
    kh = tripolar_scalar_halos(kh, halo=halo)
    return updated, kh
