# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Native-mass adjoint physics forcing and surface-pressure updates."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch.constants import UFS_CONSTANTS, ConstantsProfile
from mpas_pytorch.diagnostics import physics_interface_surface_pressure
from mpas_pytorch.precision import DeviceChecks

from .containers import NativeAtmosphere, ProjectionMesh, Stateout
from .projection import _working_on_device


@dataclass(frozen=True)
class MomentumMesh:
    """Native one-based closed/interior stencils, excluding allocated padding."""

    n_cells: int
    n_edges_solve: int
    cells_on_edge: torch.Tensor
    east: torch.Tensor
    north: torch.Tensor
    edge_normal_vectors: torch.Tensor
    edges_on_cell: torch.Tensor
    n_edges_on_cell: torch.Tensor
    coeffs_reconstruct: torch.Tensor
    area_cell: torch.Tensor
    dc_edge: torch.Tensor
    dv_edge: torch.Tensor
    vertices_on_edge: torch.Tensor
    cells_on_vertex: torch.Tensor
    kite_areas_on_vertex: torch.Tensor
    area_triangle: torch.Tensor


@dataclass(frozen=True)
class CellWindIncrement:
    """Communication buffers; exchange halos before the edge operator consumes them."""

    zonal: torch.Tensor
    meridional: torch.Tensor


@dataclass(frozen=True)
class MomentumCommit:
    atmosphere: NativeAtmosphere
    u: torch.Tensor
    ru: torch.Tensor
    edge_increment: torch.Tensor
    one_sided_edge_count: torch.Tensor
    edge_density: torch.Tensor


def _wind_extents(native: NativeAtmosphere, stateout: Stateout, checks: DeviceChecks) -> tuple[int, int]:
    n = native.n_cells_solve
    if native.rho_zz.ndim != 2 or type(n) is not int:
        raise ValueError("native wind update requires explicit owned extent")
    levels = native.rho_zz.shape[1]
    if not 0 < n <= native.rho_zz.shape[0] or levels < 1:
        raise ValueError("invalid native wind owned/level extent")
    device = native.rho_zz.device
    # The winds share the working dtype of the native state.
    _working_on_device("rho_zz", native.rho_zz, device)
    dtype = native.rho_zz.dtype
    for name in ("u_reconstruct_zonal", "u_reconstruct_meridional"):
        value = getattr(native, name)
        _working_on_device(name, value, device, dtype)
        if value.ndim != 2 or value.shape[0] < n or value.shape[1] != levels:
            raise ValueError(f"invalid native wind extent: {name}")
    for name in ("gu0", "gv0"):
        value = getattr(stateout, name)
        _working_on_device(name, value, device, dtype)
        if value.ndim != 2 or value.shape[0] < n or value.shape[1] != levels:
            raise ValueError(f"invalid Stateout wind extent: {name}")
        checks.require(torch.isfinite(value[:n]) & (torch.abs(value[:n]) <= 10000.0), "invalid CCPP wind")
    return n, levels


def prepare_cell_wind_increment(
    native: NativeAtmosphere, stateout: Stateout
) -> CellWindIncrement:
    """Match the source temporary buffers, including unchanged allocated tails.

    This does not exchange halo rows. The host must exchange both returned
    buffers, even when a solve edge's second donor is not solve-owned.
    """
    checks = DeviceChecks("invalid wind increment")
    n, _ = _wind_extents(native, stateout, checks)
    checks.finish()
    return CellWindIncrement(
        torch.cat(
            (
                stateout.gu0[:n] - native.u_reconstruct_zonal[:n],
                native.u_reconstruct_zonal[n:],
            ),
            dim=0,
        ),
        torch.cat(
            (
                stateout.gv0[:n] - native.u_reconstruct_meridional[:n],
                native.u_reconstruct_meridional[n:],
            ),
            dim=0,
        ),
    )


def commit_momentum(
    native: NativeAtmosphere,
    stateout: Stateout,
    mesh: MomentumMesh,
    *,
    u: torch.Tensor,
    ru: torch.Tensor,
    exchanged_increment: CellWindIncrement,
    entry_moist_density: torch.Tensor,
) -> MomentumCommit:
    """Apply M_edge**-1 R**T M_cell after increment halo exchange.

    R is the actual native vector reconstruction. M_edge is the gradient of
    Hollingsworth KE on physics-entry moist mass, not donor-mean dry density.
    This preserves instantaneous virtual work, not finite-step kinetic energy.
    Open edges have no closed native KE measure and require a boundary budget.
    The returned cell winds precede the host's subsequent reconstruction.
    """
    # One device assertion for the commit's checks (DeviceChecks): one reduction per shape.
    checks = DeviceChecks("invalid momentum commit")
    n, levels = _wind_extents(native, stateout, checks)
    nc, ne = mesh.n_cells, mesh.n_edges_solve
    if (
        type(nc) is not int
        or type(ne) is not int
        or not n <= nc <= native.rho_zz.shape[0]
        or ne < 1
    ):
        raise ValueError("invalid native momentum mesh extents")
    device = native.rho_zz.device
    for name, value in (
        ("u", u),
        ("ru", ru),
        ("east", mesh.east),
        ("north", mesh.north),
        ("edge_normal_vectors", mesh.edge_normal_vectors),
        ("zonal_increment", exchanged_increment.zonal),
        ("meridional_increment", exchanged_increment.meridional),
        ("entry_moist_density", entry_moist_density),
    ):
        _working_on_device(name, value, device, native.rho_zz.dtype)
    if u.ndim != 2 or u.shape[0] < ne or u.shape[1] != levels or ru.shape != u.shape:
        raise ValueError("invalid native edge momentum extent")
    for name in ("east", "north"):
        value = getattr(mesh, name)
        if value.ndim != 2 or value.shape[0] < nc or value.shape[1] != 3:
            raise ValueError("invalid cell Cartesian basis extent")
    normals = mesh.edge_normal_vectors
    if normals.ndim != 2 or normals.shape[0] < ne or normals.shape[1] != 3:
        raise ValueError("invalid edge-normal extent")
    pairs = mesh.cells_on_edge
    if (
        not isinstance(pairs, torch.Tensor)
        or pairs.dtype != torch.int64
        or pairs.device != device
        or pairs.ndim != 2
        or pairs.shape[0] < ne
        or pairs.shape[1] != 2
    ):
        raise ValueError("native edge donors require device int64 one-based pairs")
    for value, old in (
        (exchanged_increment.zonal, native.u_reconstruct_zonal),
        (exchanged_increment.meridional, native.u_reconstruct_meridional),
    ):
        if value.shape != old.shape or value.shape[0] < nc:
            raise ValueError(
                "exchanged wind increment extent does not match native buffer"
            )
    unchanged = ((exchanged_increment.zonal[:n] == stateout.gu0[:n] - native.u_reconstruct_zonal[:n])
                 & (exchanged_increment.meridional[:n] == stateout.gv0[:n] - native.u_reconstruct_meridional[:n]))
    checks.require(
        unchanged,
        "halo exchange changed owned CCPP wind increments",
    )
    pairs = pairs[:ne]
    valid = (pairs >= 1) & (pairs <= nc)
    checks.require(valid.any(dim=1), "native solve edge has no valid CCPP wind donor")
    # Safe gather indices do not turn an invalid donor into a physical donor.
    indices = (pairs - 1).clamp(0, nc - 1)
    increment = adjoint_wind_increment(exchanged_increment, mesh, entry_moist_density)
    density_sum = torch.zeros_like(increment)
    donor_count = torch.zeros_like(increment)
    for donor in range(2):
        mask = valid[:, donor, None]
        selected = indices[:, donor]
        density = torch.where(
            mask, native.rho_zz[selected], torch.zeros_like(increment)
        )
        density_sum = torch.where(mask, density_sum + density, density_sum)
        donor_count = donor_count + mask.to(dtype=u.dtype)
    updated_u = u[:ne] + increment
    updated_ru = updated_u * density_sum / torch.clamp_min(donor_count, 1.0)
    for value in (increment, updated_u, updated_ru):
        checks.require(torch.isfinite(value), "nonfinite committed edge momentum")
    checks.finish()
    atmosphere = replace(
        native,
        u_reconstruct_zonal=torch.cat(
            (stateout.gu0[:n], native.u_reconstruct_zonal[n:]), dim=0
        ),
        u_reconstruct_meridional=torch.cat(
            (stateout.gv0[:n], native.u_reconstruct_meridional[n:]), dim=0
        ),
    )
    return MomentumCommit(
        atmosphere,
        torch.cat((updated_u, u[ne:]), dim=0),
        torch.cat((updated_ru, ru[ne:]), dim=0),
        increment,
        (valid.sum(dim=1) == 1).sum(),
        torch.cat(
            (density_sum / torch.clamp_min(donor_count, 1.0), torch.zeros_like(u[ne:])),
            dim=0,
        ),
    )


def momentum_entry_density(native: NativeAtmosphere, water_species: tuple[bool, ...]) -> torch.Tensor:
    """Physics-entry moist metric density, including unmodified halo cells."""
    if len(water_species) != native.scalars.shape[2] or not any(water_species):
        raise ValueError("momentum mass requires the native water-species contract")
    water = torch.zeros_like(native.rho_zz)
    for index, enabled in enumerate(water_species):
        if enabled:
            water = water + native.scalars[:, :, index]
    return native.rho_zz * (1.0 + water)


def adjoint_wind_increment(
    increment: CellWindIncrement, mesh: MomentumMesh, density: torch.Tensor,
) -> torch.Tensor:
    """Sparse transpose of reconstruction in the actual native KE mass norm.

    The common per-level rdzw cancels between cell and edge masses. The .625
    cell/.375 vertex KE blend gives .3125/.1875 density coefficients here.
    Closed global meshes and owned interior MPI edges use this same stencil.
    """
    nc, ne = mesh.n_cells, mesh.n_edges_solve
    if density.ndim != 2 or density.shape[0] < nc:
        raise ValueError("invalid physics-entry momentum mass extent")
    device, dtype = density.device, density.dtype
    for name, value in (("zonal", increment.zonal), ("meridional", increment.meridional),
                        ("east", mesh.east), ("north", mesh.north),
                        ("coeffs_reconstruct", mesh.coeffs_reconstruct), ("area_cell", mesh.area_cell),
                        ("dc_edge", mesh.dc_edge), ("dv_edge", mesh.dv_edge),
                        ("kite_areas_on_vertex", mesh.kite_areas_on_vertex), ("area_triangle", mesh.area_triangle)):
        _working_on_device(name, value, device, dtype)
    for value in (mesh.cells_on_edge, mesh.edges_on_cell, mesh.n_edges_on_cell,
                  mesh.vertices_on_edge, mesh.cells_on_vertex):
        if value.dtype != torch.int64 or value.device != device:
            raise ValueError("adjoint momentum requires device int64 native connectivity")
    if (increment.zonal.shape != density.shape or increment.meridional.shape != density.shape
            or mesh.edges_on_cell.ndim != 2 or mesh.edges_on_cell.shape[0] < nc
            or mesh.n_edges_on_cell.shape[0] < nc
            or mesh.coeffs_reconstruct.shape != (*mesh.edges_on_cell.shape, 3)
            or mesh.cells_on_edge.shape[0] < ne or mesh.cells_on_edge.shape[1:] != (2,)
            or mesh.vertices_on_edge.shape[0] < ne or mesh.vertices_on_edge.shape[1:] != (2,)
            or mesh.cells_on_vertex.ndim != 2 or mesh.cells_on_vertex.shape[1] != 3
            or mesh.kite_areas_on_vertex.shape != mesh.cells_on_vertex.shape
            or mesh.area_cell.shape[0] < nc or min(mesh.dc_edge.shape[0], mesh.dv_edge.shape[0]) < ne
            or mesh.area_triangle.shape[0] < mesh.cells_on_vertex.shape[0]):
        raise ValueError("invalid adjoint momentum geometry extent")
    pairs = mesh.cells_on_edge[:ne]-1
    vertices = mesh.vertices_on_edge[:ne]-1
    # One device assertion for these checks (DeviceChecks): one reduction per shape.
    checks = DeviceChecks("invalid momentum increment")
    checks.require((pairs >= 0) & (pairs < nc), "open momentum edge requires an explicit boundary energy budget")
    checks.require((vertices >= 0) & (vertices < mesh.cells_on_vertex.shape[0]), "invalid momentum edge vertices")
    pairs = pairs.clamp(0, nc-1)
    vertices = vertices.clamp(0, mesh.cells_on_vertex.shape[0]-1)
    vertex_cells = mesh.cells_on_vertex[vertices]-1
    checks.require((vertex_cells >= 0) & (vertex_cells < nc), "momentum vertex mass requires all adjacent halo cells")
    vertex_cells = vertex_cells.clamp(0, nc-1)
    edges = mesh.edges_on_cell[pairs]
    slots = torch.arange(edges.shape[2], device=device)[None, None, :]
    match = ((edges == torch.arange(1, ne+1, device=device)[:, None, None])
             & (slots < mesh.n_edges_on_cell[pairs, None]))
    checks.require(match.sum(2) == 1, "momentum donor lacks unique reconstruction edge")
    slot = match.to(torch.int64).argmax(2)
    coeff = mesh.coeffs_reconstruct[pairs, slot]
    message = "invalid or uninitialized active momentum reconstruction coefficient"
    checks.require(torch.isfinite(coeff), message)
    checks.require(coeff.abs().sum(2) > 0., message)
    east, north = mesh.east[pairs], mesh.north[pairs]
    rz = (coeff[:, :, 0]*east[:, :, 0]+coeff[:, :, 1]*east[:, :, 1])+coeff[:, :, 2]*east[:, :, 2]
    rm = (coeff[:, :, 0]*north[:, :, 0]+coeff[:, :, 1]*north[:, :, 1])+coeff[:, :, 2]*north[:, :, 2]
    cell_density = density[pairs]
    vertex_density = density[vertex_cells[:, :, 0]]*mesh.kite_areas_on_vertex[vertices, 0, None]
    for k in (1, 2):
        vertex_density = vertex_density + density[vertex_cells[:, :, k]]*mesh.kite_areas_on_vertex[vertices, k, None]
    vertex_density = vertex_density/mesh.area_triangle[vertices, None]
    edge_density = .3125*(cell_density[:, 0]+cell_density[:, 1])+.1875*(vertex_density[:, 0]+vertex_density[:, 1])
    edge_mass = (mesh.dc_edge[:ne]*mesh.dv_edge[:ne])[:, None]*edge_density
    checks.require(torch.isfinite(edge_mass) & (edge_mass > 0.), "invalid native momentum mass")
    checks.require(torch.isfinite(cell_density) & (cell_density > 0.), "invalid native momentum mass")
    checks.finish()
    force = torch.zeros_like(edge_mass)
    for donor in range(2):
        cell = pairs[:, donor]
        work = rz[:, donor, None]*increment.zonal[cell]+rm[:, donor, None]*increment.meridional[cell]
        force = force + (mesh.area_cell[cell, None]*cell_density[:, donor])*work
    return force/edge_mass


def commit_surface_pressure(
    native: NativeAtmosphere,
    mesh: ProjectionMesh,
    *,
    native_qv_index: int,
    constants: ConstantsProfile = UFS_CONSTANTS,
) -> NativeAtmosphere:
    """Use maintained native surface-pressure numerics after thermodynamic commit."""
    n = native.n_cells_solve
    if (
        native.rho_zz.ndim != 2
        or type(n) is not int
        or not 0 < n <= native.rho_zz.shape[0]
    ):
        raise ValueError("invalid surface commit owned extent")
    count, levels = native.rho_zz.shape
    if (
        native.scalars.ndim != 3
        or native.scalars.shape[:2] != (count, levels)
        or type(native_qv_index) is not int
        or not 0 <= native_qv_index < native.scalars.shape[2]
    ):
        raise ValueError("invalid native surface commit vapor slot")
    _working_on_device("rho_zz", native.rho_zz, native.rho_zz.device)
    for name, value in (
        ("scalars", native.scalars),
        ("zz", mesh.zz),
        ("zgrid", mesh.zgrid),
        ("pressure_p", native.pressure_p),
        ("pressure_base", native.pressure_base),
        ("surface_pressure", native.surface_pressure),
    ):
        _working_on_device(name, value, native.rho_zz.device, native.rho_zz.dtype)
    if native.surface_pressure.shape != (count,):
        raise ValueError("invalid native surface pressure extent")
    result = physics_interface_surface_pressure(
        nCells=n,
        rho_zz=native.rho_zz[:n],
        zz=mesh.zz[:n],
        qv=native.scalars[:n, :, native_qv_index],
        pressure_p=native.pressure_p[:n],
        pressure_base=native.pressure_base[:n],
        zgrid=mesh.zgrid[:n],
        gravity=constants.G,
    )
    torch_compat.assert_async(
        torch.isfinite(result).all(), "nonfinite committed surface pressure"
    )
    return replace(
        native, surface_pressure=torch.cat((result, native.surface_pressure[n:]), dim=0)
    )
