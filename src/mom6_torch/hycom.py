"""Selected HYCOM1/P1M_H2 geometry, SI units and 20250818 answers.

Translated from NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6.
Only-improves is false; both maximum constraints are active. The selected
time filter has zero old-grid weight and zero transition depths.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .eos import wright_full_density
from .ppm import bound_edge_values
from .regions import region


def column_positions_pressure(h, reference_pressure=2.0e7, compressibility_fraction=0.01,
                              thickness_to_density=1035.0, gravity=9.8):
    """Integrate downward in source order, without a parallel prefix sum."""
    positions = [torch.zeros_like(h[..., 0])]
    pressure = []
    for k in range(h.shape[-1]):
        positions.append(positions[-1] + h[..., k])
        pressure.append(reference_pressure + compressibility_fraction *
                        (0.5 * (positions[-2] + positions[-1]) *
                         (thickness_to_density * gravity) - reference_pressure))
    return torch.stack(positions, -1), torch.stack(pressure, -1)


def p1m_h2(h, q):
    """Return limited continuous edges and extrapolated linear coefficients."""
    denominator = h[..., :-1] + h[..., 1:]
    active = denominator != 0.0
    safe = torch.where(active, denominator, torch.ones_like(denominator))
    middle = torch.where(active,
                         (q[..., :-1] * h[..., 1:] + q[..., 1:] * h[..., :-1]) / safe,
                         0.5 * (q[..., :-1] + q[..., 1:]))
    left = torch.cat((q[..., :1], middle), -1)
    right = torch.cat((middle, q[..., -1:]), -1)
    left, right = bound_edge_values(h, q, torch.stack((left, right), -1)).unbind(-1)
    average = 0.5 * (right[..., :-1] + left[..., 1:])
    discontinuous = right[..., :-1] != left[..., 1:]
    left = torch.cat((left[..., :1], torch.where(discontinuous, average, left[..., 1:])), -1)
    right = torch.cat((torch.where(discontinuous, average, right[..., :-1]), right[..., -1:]), -1)
    slope = 2.0 * (q[..., 1] - q[..., 0])
    slope = torch.where((q[..., 1] - q[..., 0]) *
                        (left[..., 1] - (q[..., 0] + 0.5 * slope)) < 0.0,
                        2.0 * (left[..., 1] - q[..., 0]), slope)
    top = torch.where(h[..., 0] != 0.0, q[..., 0] - 0.5 * slope, q[..., 0])
    left = torch.cat((top[..., None], left[..., 1:]), -1)
    slope = 2.0 * (q[..., -1] - q[..., -2])
    slope = torch.where((q[..., -1] - q[..., -2]) *
                        ((q[..., -1] - 0.5 * slope) - right[..., -2]) < 0.0,
                        2.0 * (q[..., -1] - right[..., -2]), slope)
    bottom = torch.where(h[..., -1] != 0.0, q[..., -1] + 0.5 * slope, q[..., -1])
    right = torch.cat((right[..., :-1], bottom[..., None]), -1)
    edges = torch.stack((left, right), -1)
    return edges, torch.stack((left, right - left), -1)


def interpolate_density_grid(h, z, edges, coefficients, target_density):
    """Preserve first-gap selection and the native eight-step Newton iteration."""
    target = target_density[..., 1:-1] + torch.zeros_like(z[..., :1])
    left, right = edges.unbind(-1)
    # The first gap and the first cell of each target: a scan from the last source level down to the first keeps
    # the lowest matching index (0 when none matches), the argmax of the (target, level) comparison planes,
    # without those planes.
    gap_found = torch.zeros_like(target, dtype=torch.bool)
    cell_found = torch.zeros_like(target, dtype=torch.bool)
    gap_index = torch.zeros_like(target, dtype=torch.int64)
    cell_index = torch.zeros_like(target, dtype=torch.int64)
    for k in range(left.shape[-1]-1, -1, -1):
        if k < left.shape[-1]-1:
            gap = (target >= right[..., k:k+1]) & (target <= left[..., k+1:k+2])
            gap_found = gap_found | gap
            gap_index = torch.where(gap, k, gap_index)
        cell = (target > left[..., k:k+1]) & (target < right[..., k:k+1])
        cell_found = cell_found | cell
        cell_index = torch.where(cell, k, cell_index)
    gap_index = gap_index + 1
    top = target <= left[..., :1]
    bottom = target >= right[..., -1:]
    active = ~top & ~gap_found & ~bottom & cell_found
    a1 = coefficients[..., 0].gather(-1, cell_index)
    a2 = coefficients[..., 1].gather(-1, cell_index)
    safe_a2 = torch.where(active, a2, torch.ones_like(a2))
    xi = torch.full_like(target + a1, 0.5)
    iterating = active
    for _ in range(8):
        delta = -((a1 - target) + xi * a2) / safe_a2
        candidate = xi + delta
        candidate = torch.where(candidate < 0.0, torch.zeros_like(candidate), candidate)
        candidate = torch.where(candidate > 1.0, torch.ones_like(candidate), candidate)
        xi = torch.where(iterating, candidate, xi)
        iterating = iterating & (delta.abs() >= 1.0e-12)
    result = z[..., :-1].gather(-1, cell_index) + xi * h.gather(-1, cell_index)
    result = torch.where(bottom, z[..., -1:], result)
    result = torch.where(gap_found, z.gather(-1, gap_index), result)
    result = torch.where(top, z[..., :1], result)
    return torch.cat((z[..., :1], result, z[..., -1:]), -1)


def constrain_hycom_grid(z, interpolated, depth, coordinate_resolution,
                         maximum_depths, maximum_thickness):
    """Apply the nominal z* floor, then both ordered maximum constraints."""
    stretching = z[..., -1] / depth
    nominal = torch.zeros_like(stretching)
    floor = [interpolated[..., 0]]
    for k in range(coordinate_resolution.shape[-1]):
        nominal = nominal + coordinate_resolution[..., k] * stretching
        floor.append(torch.minimum(torch.maximum(interpolated[..., k + 1], nominal), z[..., -1]))
    constrained = [floor[0]]
    for k in range(1, len(floor) - 1):
        constrained.append(torch.minimum(torch.minimum(floor[k], maximum_depths[..., k]),
                                         constrained[-1] + maximum_thickness[..., k - 1]))
    return torch.stack((*constrained, floor[-1]), -1)


def interface_motion(h, z, new_z, minimum_thickness=0.001):
    """Selected zero-weight filter, then native bottom-up interface correction."""
    old = z[..., 1:]
    delta = new_z[..., 1:] - old
    zr1 = old - z[..., :1]
    # Keep the transition-boundary arithmetic even with both depths equal to zero.
    integral = -zr1
    transition_deep = -zr1 + (delta - integral)
    transition_shallow = -zr1 + (delta - integral)
    movement = torch.where((zr1 > 0.0) & (zr1 + delta > 0.0), delta,
                            torch.where((zr1 < 0.0) & (zr1 + delta < 0.0), delta,
                                        torch.where(delta >= integral, transition_deep, transition_shallow)))
    massless = ((z[..., -1] - z[..., 0]) * (new_z[..., -1] - new_z[..., 0])) == 0.0
    movement = torch.where(massless[..., None], torch.zeros_like(movement), movement)
    dz = list(torch.cat((-torch.zeros_like(z[..., :1]), -movement), -1).unbind(-1))
    eps = torch.finfo(h.dtype).eps
    for k in range(h.shape[-1] - 1, 0, -1):
        new_h = h[..., k] + (dz[k] - dz[k + 1])
        dz[k] = torch.where(new_h < minimum_thickness,
                             (dz[k + 1] - h[..., k]) + minimum_thickness, dz[k])
        new_h = h[..., k] + (dz[k] - dz[k + 1])
        dz[k] = torch.where(new_h < 0.0, (1.0 - eps) * (dz[k + 1] - h[..., k]), dz[k])
    dz = torch.stack(dz, -1)
    return dz, torch.clamp_min(h + (dz[..., :-1] - dz[..., 1:]), 0.0)


_GEOMETRY_INPUTS = ("h", "temperature", "salinity", "depth", "coordinate_resolution",
                    "target_density", "maximum_depths", "maximum_thickness")


_PRESSURE_INPUTS = ("reference_pressure", "compressibility_fraction")


def hycom1_geometry(h, temperature, salinity, depth, coordinate_resolution,
                     target_density, maximum_depths, maximum_thickness, pressure_controls=None):
    """Build same-count wet-column geometry for the selected NOAA configuration.

    Inputs use float64 tensors on one device. Columns have at least two layers,
    nonnegative h and positive depth. Configuration vectors have layer/interface
    lengths. Input-domain checks belong outside the live tensor path.
    The geometry runs as one primal-only region (regions.py); AD runs the plain code.
    pressure_controls holds scalar reference_pressure and compressibility_fraction tensors
    (initialize_ale); without them the column pressure uses 2e7 Pa and 0.01.
    """
    values = dict(zip(_GEOMETRY_INPUTS, (h, temperature, salinity, depth, coordinate_resolution,
                                         target_density, maximum_depths, maximum_thickness)))
    return _geometry(None, {**values, **{n: pressure_controls[n] for n in _PRESSURE_INPUTS}}
                     if pressure_controls is not None else values)


@region(primal_only=True)
def _geometry(_, v):
    h, temperature, salinity, depth, coordinate_resolution, target_density, maximum_depths, maximum_thickness = \
        (v[n] for n in _GEOMETRY_INPUTS)
    # MOM_regridding.F90:2061-2063: P_REF and REGRID_COMPRESSIBILITY_FRACTION of the configuration.
    z, pressure = column_positions_pressure(h, **{n: v[n] for n in _PRESSURE_INPUTS if n in v})
    raw = wright_full_density(temperature, salinity, pressure)
    monotonic = [raw[..., -1]]
    for k in range(h.shape[-1] - 2, -1, -1):
        monotonic.append(torch.minimum(raw[..., k], monotonic[-1]))
    rho = torch.stack(monotonic[::-1], -1)
    edges, coefficients = p1m_h2(h, rho)
    interpolated = interpolate_density_grid(h, z, edges, coefficients, target_density)
    constrained = constrain_hycom_grid(z, interpolated, depth, coordinate_resolution,
                                      maximum_depths, maximum_thickness)
    dz, new_h = interface_motion(h, z, constrained)
    return {"z_col": z, "p_col": pressure, "rho_raw": raw, "rho_monotonic": rho,
            "hycom_interpolated_z": interpolated, "hycom_z": constrained,
            "dzInterface": dz, "h_new": new_h}
