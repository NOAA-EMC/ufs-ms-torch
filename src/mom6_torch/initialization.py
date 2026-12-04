"""Selected ocean-grid copy and Boussinesq vertical units from raw inputs.

Sources: MOM6 MOM_transcribe_grid.F90 (copy_dyngrid_to_MOM_grid), MOM_grid.F90 (set_derived_metrics), MOM_verticalGrid.F90 (verticalGridInit), MOM_domain_infra.F90 (pass_var_2d).
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .fixed import fixed_grid
from .grid import _reciprocal
from .halo import tripolar_scalar_halos, tripolar_vector_halos


def _ocean_grid(dynamic, reference_height, halo):
    grid = dict(dynamic)
    for name in ("bathyT", "porous_DminU", "porous_DmaxU", "porous_DavgU",
                 "porous_DminV", "porous_DmaxV", "porous_DavgV"):
        grid[name] = grid[name]-reference_height
    grid["Z_ref"] = reference_height.expand(grid["max_depth"].shape)
    grid["gridLonB"], grid["gridLatB"] = grid["gridLonB"][..., 1:], grid["gridLatB"][..., 1:]
    for name in ("areaT", "bathyT", "geoLonT", "geoLatT", "mask2dT"):
        grid[name] = tripolar_scalar_halos(grid[name], halo=halo)
    for a, b, stagger, scalar_pair in (
        ("dxT", "dyT", "A", True), ("dF_dx", "dF_dy", "A", False),
        ("cos_rot", "sin_rot", "A", False), ("areaCu", "areaCv", "C", True),
        ("dyCu", "dxCv", "C", True), ("dxCu", "dyCv", "C", True),
        ("dy_Cu", "dx_Cv", "C", True), ("mask2dCu", "mask2dCv", "C", True),
        ("OBCmaskCu", "OBCmaskCv", "C", True), ("IareaCu", "IareaCv", "C", True),
        ("IareaCu", "IareaCv", "C", True), ("geoLatCu", "geoLatCv", "C", True),
        ("dxBu", "dyBu", "B", True),
    ):
        grid[a], grid[b] = tripolar_vector_halos(grid[a], grid[b], halo=halo,
                                                stagger=stagger, scalar_pair=scalar_pair)
    for name in ("areaBu", "geoLatBu", "CoriolisBu", "Coriolis2Bu", "mask2dBu"):
        grid[name] = tripolar_scalar_halos(grid[name], halo=halo, position="corner")
    # Original CORNER inner_halo copyback preserves this equal-halo border frame.
    longitude = grid["geoLonBu"]
    ny, nx = longitude.shape[-2]-2*halo, longitude.shape[-1]-2*halo
    x = torch.arange(-halo, nx+halo, device=longitude.device)
    y = torch.arange(-halo, ny+halo, device=longitude.device)[:, None]
    saved = (x <= 0) | (x >= nx-1) | (y <= 0) | (y >= ny-1)
    grid["geoLonBu"] = torch.where(saved, longitude, tripolar_scalar_halos(longitude, halo=halo, position="corner"))
    for name in ("dxT", "dyT", "dxCu", "dyCu", "dxCv", "dyCv", "dxBu", "dyBu"):
        grid[name] = torch.where(grid[name] < 0.0, torch.zeros_like(grid[name]), grid[name])
        grid["I"+name] = _reciprocal(grid[name])
    grid["areaBu"] = torch.where(grid["areaBu"] <= 0.0, grid["dxBu"]*grid["dyBu"], grid["areaBu"])
    grid["IareaT"], grid["IareaBu"] = _reciprocal(grid["areaT"]), _reciprocal(grid["areaBu"])
    return grid


def _vertical_units(gravity, density, angstrom, thickness_to_m, nk, h_rescale_power):
    h_to_m = thickness_to_m*(2.0**h_rescale_power)
    h_to_mass = density*h_to_m
    inverse_mass, m_to_h = 1.0/h_to_mass, 1.0/h_to_m
    angstrom_h = m_to_h*angstrom
    return {
        "g_Earth": gravity, "g_Earth_Z_T2": gravity, "Rho0": density,
        "Angstrom_Z": angstrom, "Angstrom_H": angstrom_h, "Angstrom_m": angstrom,
        "H_subroundoff": 1e-20*torch.maximum(angstrom_h, m_to_h*1e-17),
        "dZ_subroundoff": 1e-20*torch.maximum(angstrom, torch.full_like(angstrom, 1e-17)),
        "H_to_kg_m2": h_to_mass, "kg_m2_to_H": inverse_mass,
        "m_to_H": m_to_h, "H_to_m": h_to_m, "H_to_MKS": h_to_m,
        "m2_s_to_HZ_T": m_to_h, "HZ_T_to_m2_s": 1.0/m_to_h,
        "H_to_Z": h_to_m, "Z_to_H": m_to_h, "H_to_Pa": gravity*h_to_mass,
        "H_to_RZ": h_to_mass, "RZ_to_H": inverse_mass, "HZ_T_to_MKS": h_to_m,
        "g_prime": torch.zeros_like(gravity).expand(nk+1),
        "Rlay": torch.zeros_like(density).expand(nk),
    }


def initialize_grids(x, y, dx, dy, area, depth, edit_indices, edit_depths, u_channels, v_channels,
                     minimum_depth, maximum_depth, omega, reference_height, gravity, density,
                     angstrom, thickness_to_m, nk=75, h_rescale_power=0, halo=4):
    """Selected raw fixed grid, ocean copy and verticalGridInit boundary.

    Unit scales are identity and the model is Boussinesq. Integer layer count
    and thickness-rescale exponent are static configuration. All floating
    controls are scalar tensors. Coordinate axes remain unset at this boundary.
    """
    if not isinstance(nk, int) or nk < 1 or not isinstance(h_rescale_power, int) or abs(h_rescale_power) > 300:
        raise ValueError("Invalid static vertical-grid configuration")
    if any(value.ndim != 0 for value in (reference_height, gravity, density, angstrom, thickness_to_m)):
        raise ValueError("Initialization controls must be scalar tensors")
    dynamic = fixed_grid(x, y, dx, dy, area, depth, edit_indices, edit_depths,
                         u_channels, v_channels, minimum_depth, maximum_depth, omega, halo)
    grid = _ocean_grid(dynamic, reference_height, halo)
    grid.update(_vertical_units(gravity, density, angstrom, thickness_to_m, nk, h_rescale_power))
    return grid
