"""Selected global HYCOM1 ALE and post-diabatic halo operations.

MOM.F90 and MOM_ALE.F90 at db16644c. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .ale import remap_target, velocity_pair_widths
from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .hycom import hycom1_geometry
from .regions import primal_region
from .vertical_initialization import shear_startup_halos
from . import wet_columns
from .wet_columns import gather as _gather, scatter as _scatter


def _replace_region(old, new, margin):
    padded = pad(new, (margin, margin, margin, margin))
    inside = pad(torch.ones_like(new, dtype=torch.bool), (margin, margin, margin, margin))
    return torch.where(inside, padded, old)


# Tile results join their field in one compiled pass each: eagerly the selection, the axis move, the tile cat, two
# pads and the replacement are separate full-field operations.
@primal_region
def _joined_geometry(old_h, h_pieces, dz_pieces, margin):
    """new h (old outside the margin) and the padded interface movements, from the geometry tiles."""
    return (_replace_region(old_h, torch.cat(h_pieces, -2), margin),
            pad(torch.cat(dz_pieces, -2), (margin, margin, margin, margin)))


@primal_region
def _joined_remap(old, pieces, margin):
    """old with its interior replaced by the remapped tiles; each piece is (target, source values, active)."""
    tiles = [torch.where(active[..., None], target, q).movedim(-1, -3) for target, q, active in pieces]
    return _replace_region(old, torch.cat(tiles, -2), margin)


@primal_region
def _geometry_tile(columns, wet, depth):
    """Guarded HYCOM1 tile inputs: h (one where dry), T and S (zero where dry) and depth (one where dry)."""
    safe = [torch.where(wet[..., None], x, torch.ones_like(x) if n == 0 else torch.zeros_like(x))
            for n, x in enumerate(columns)]
    return safe, torch.where(wet, depth, torch.ones_like(depth))


@primal_region
def _geometry_pieces(columns_h, output_h, dz, wet):
    return (torch.where(wet[..., None], output_h, columns_h).movedim(-1, -3),
            torch.where(wet[..., None], dz, torch.zeros_like(dz)).movedim(-1, -3))


@primal_region
def _velocity_widths(h_center, h_neighbor, dz_center, dz_neighbor, new_center, new_neighbor, *, old_velocity_widths):
    old, new = velocity_pair_widths(h_center, h_neighbor, dz_center, dz_neighbor)
    if not old_velocity_widths:
        new = 0.5*(new_center+new_neighbor)
    return old, new


def _wet_ale(state, grid, h, temperature, salinity, coordinate_resolution, target_density, maximum_depths,
             maximum_thickness, h_neglect, column_rows, old_velocity_widths, pressure_controls):
    """advance_ocean_ale on wet-column gathers (wet_columns.WET_COLUMNS) in place of row tiles: chunks of about the
    tile size, the same values. Each tile join keeps the old value at a dry column; the scatter keeps it too."""
    ny, nx = h.shape[-2:]
    width = column_rows*nx
    geometry = {"h": [], "dz": []}
    for index, real in wet_columns.chunks(grid["mask2dT"], (3, ny-3), (3, nx-3), width):
        columns = [_gather(x, index) for x in (h, temperature, salinity)]
        wet = torch.ones_like(index, dtype=torch.bool)
        safe, depth = _geometry_tile(columns, wet, _gather(grid["bathyT"], index))
        output = hycom1_geometry(*safe, depth, coordinate_resolution, target_density, maximum_depths,
                                 maximum_thickness, pressure_controls)
        geometry["h"].append((index, real, output["h_new"]))
        geometry["dz"].append((index, real, output["dzInterface"]))
    new_h = _scatter(h, geometry.pop("h"))
    dz = _scatter(h.new_zeros((*h.shape[:-3], h.shape[-3]+1, ny, nx)), geometry.pop("dz"))
    remapped = {"h": new_h}
    for name, value in (("Temp", temperature), ("Salt", salinity)):
        parts = []
        for index, real in wet_columns.chunks(grid["mask2dT"], (4, ny-4), (4, nx-4), width):
            active = torch.ones_like(index, dtype=torch.bool)
            parts.append((index, real, remap_target(_gather(h, index), _gather(value, index),
                                                    _gather(new_h, index), h_neglect, active)))
        remapped[name] = _scatter(value, parts)
    for name, shift, mask in (("u", 1, "mask2dCu"), ("v", nx, "mask2dCv")):
        parts = []
        for index, real in wet_columns.chunks(grid[mask], (4, ny-4), (4, nx-4), width):
            neighbor = index + shift
            old, new = _velocity_widths(_gather(h, index), _gather(h, neighbor), _gather(dz, index),
                                        _gather(dz, neighbor), _gather(new_h, index), _gather(new_h, neighbor),
                                        old_velocity_widths=old_velocity_widths)
            active = torch.ones_like(index, dtype=torch.bool)
            parts.append((index, real, remap_target(old, _gather(state[name], index), new, h_neglect, active)))
        remapped[name] = _scatter(state[name], parts)
    u, v = tripolar_vector_halos(remapped["u"], remapped["v"], halo=4, width=3)
    return {**state, **{n: tripolar_scalar_halos(remapped[n], halo=4, width=3) for n in ("h", "Temp", "Salt")},
            "u": u, "v": v, "ale_work": {**remapped, "dzRegrid": dz}}


def advance_ocean_ale(state, grid, coordinate_resolution, target_density,
                      maximum_depths, maximum_thickness, h_neglect, *, column_rows=32, old_velocity_widths=True,
                      pressure_controls=None):
    """Advance the selected global ALE path, then exchange width-three halos.

    Fields use (..., layer, y, x) and four allocated halo cells. The selected
    configuration has zero regrid timescale, no pre-ALE adjustments, no partial
    cells, no auxiliary remapping and the old delta-z face geometry. Geometry
    covers one halo cell; tracer and velocity remapping cover physical cells.
    Grid depth uses the selected zero reference height and thickness units.
    old_velocity_widths=False selects REMAP_UV_USING_OLD_ALG=False: the new face
    widths are face means of the regridded thickness (MOM.F90:1935-1939,
    MOM_ALE.F90:ALE_remap_set_h_vel), not the delta-z construction.
    pressure_controls (reference_pressure, compressibility_fraction) set the HYCOM1 column
    pressure; None keeps 2e7 Pa and 0.01 (hycom1_geometry).
    """
    if type(column_rows) is not int or column_rows < 1:
        raise ValueError("ALE column_rows must be a positive static integer")
    h, temperature, salinity = (shear_startup_halos(state[n]) for n in ("h", "Temp", "Salt"))
    if wet_columns.enabled(h, temperature, salinity, state["u"], state["v"]) and \
            all(grid[n].ndim == 2 for n in ("mask2dT", "mask2dCu", "mask2dCv", "bathyT")):
        return _wet_ale(state, grid, h, temperature, salinity, coordinate_resolution, target_density,
                        maximum_depths, maximum_thickness, h_neglect, column_rows, old_velocity_widths,
                        pressure_controls)
    ny = h.shape[-2]
    geometry_pieces = {"h_new": [], "dzInterface": []}
    for start in range(3, ny-3, column_rows):
        stop = min(start+column_rows, ny-3)
        wet = grid["mask2dT"][..., start:stop, 3:-3] > 0.0
        columns = [x[..., start:stop, 3:-3].movedim(-3, -1) for x in (h, temperature, salinity)]
        safe, depth = _geometry_tile(columns, wet, grid["bathyT"][..., start:stop, 3:-3])
        output = hycom1_geometry(*safe, depth, coordinate_resolution, target_density, maximum_depths,
                                 maximum_thickness, pressure_controls)
        h_piece, dz_piece = _geometry_pieces(columns[0], output["h_new"], output["dzInterface"], wet)
        geometry_pieces["h_new"].append(h_piece)
        geometry_pieces["dzInterface"].append(dz_piece)
    # Popping each tile list releases it once concatenated.
    new_h, dz = _joined_geometry(h, geometry_pieces.pop("h_new"), geometry_pieces.pop("dzInterface"), 3)
    pieces = {n: [] for n in ("Temp", "Salt", "u", "v")}
    for start in range(4, ny-4, column_rows):
        stop = min(start+column_rows, ny-4)
        center = lambda x: x[..., start:stop, 4:-4].movedim(-3, -1)
        wet = grid["mask2dT"][..., start:stop, 4:-4] > 0.0
        for name, value in (("Temp", temperature), ("Salt", salinity)):
            pieces[name].append((remap_target(center(h), center(value), center(new_h), h_neglect, wet),
                                 center(value), wet))
        for name, neighbor, mask in (
                ("u", lambda x: x[..., start:stop, 5:-3].movedim(-3, -1), "mask2dCu"),
                ("v", lambda x: x[..., start+1:stop+1, 4:-4].movedim(-3, -1), "mask2dCv")):
            old, new = _velocity_widths(center(h), neighbor(h), center(dz), neighbor(dz), center(new_h),
                                        neighbor(new_h), old_velocity_widths=old_velocity_widths)
            active = grid[mask][..., start:stop, 4:-4] > 0.0
            pieces[name].append((remap_target(old, center(state[name]), new, h_neglect, active),
                                 center(state[name]), active))
    remapped = {"h": new_h, **{n: _joined_remap(old, pieces.pop(n), 4)
                 for n, old in (("Temp", temperature), ("Salt", salinity), ("u", state["u"]), ("v", state["v"]))}}
    u, v = tripolar_vector_halos(remapped["u"], remapped["v"], halo=4, width=3)
    return {**state, **{n: tripolar_scalar_halos(remapped[n], halo=4, width=3) for n in ("h", "Temp", "Salt")},
            "u": u, "v": v, "ale_work": {**remapped, "dzRegrid": dz}}
