"""Selected HYBRID/FNC1 ALE initialization, with live tensor controls.

Sources: MOM6 MOM_ALE.F90 (ALE_init), MOM_regridding.F90 (dz_function1), coord_hycom.F90 (init_coord_hycom).
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch


def _sum_ordered(values):
    total = torch.zeros_like(values[..., 0])
    for k in range(values.shape[-1]):
        total = total + values[..., k]
    return total


def _anint(value):
    # Fortran ANINT rounds exact halves away from zero, unlike torch.round.
    magnitude = torch.abs(value)
    lower = torch.floor(magnitude)
    rounded = lower + ((magnitude - lower) >= 0.5).to(value.dtype)
    return torch.copysign(rounded, value)


def fnc1_profile(specification, nk):
    """MOM_regridding dz_function1: [minimum, total, power, precision].

    Validate finite inputs, positive power/precision and total > nk*minimum
    outside numerics. Rounding has its native piecewise derivative; this
    operation does not supply a smooth grid-design surrogate.
    """
    if not isinstance(nk, int) or nk < 2 or specification.shape[-1:] != (4,):
        raise ValueError("FNC1 requires four controls and at least two layers")
    minimum, total, power, precision = specification.unbind(-1)
    index = torch.arange(nk, dtype=specification.dtype, device=specification.device)
    fraction = index / (nk - 1)
    # The first entry is identically zero for the admitted positive powers.
    base = torch.where(index == 0, torch.ones_like(fraction), fraction)
    profile = torch.where(index == 0, torch.zeros_like(fraction), base ** power[..., None])
    excess = total - nk * minimum
    for _ in range(2):
        profile = excess[..., None] * (profile / _sum_ordered(profile)[..., None])
        profile = _anint(profile / precision[..., None]) * precision[..., None]
    last = profile[..., -1] + (total - _sum_ordered(profile + minimum[..., None]))
    profile = torch.cat((profile[..., :-1], last[..., None]), -1)
    profile = _anint(profile / precision[..., None]) * precision[..., None]
    return profile + minimum[..., None]


def initialize_ale(grid, target_density, resolution_spec, maximum_depth_spec,
                   maximum_thickness_spec, reference_pressure, compressibility_fraction,
                   minimum_thickness, regrid_time_scale, filter_shallow_depth,
                   filter_deep_depth, bbl_velocity_mask, thin_velocity_mask):
    """Selected Boussinesq HYCOM1/P1M_H2/PPM_H4 ALE_init numerical state.

    Grid comes from initialize_grids/initialize_coordinate. Target densities
    are raw HYBRID file data, not captured derived coordinates. All dimensional
    controls use physical MKS input units; returned limits use model H units.
    Selected static controls match answer date 20250818. Diagnostic registration,
    other coordinate modes and complete initialize_MOM remain outside this cut.
    """
    nk = grid["Rlay"].shape[-1]
    anchor = grid["H_to_MKS"]
    specifications = (resolution_spec, maximum_depth_spec, maximum_thickness_spec)
    scalars = (reference_pressure, compressibility_fraction, minimum_thickness,
               regrid_time_scale, filter_shallow_depth, filter_deep_depth,
               bbl_velocity_mask, thin_velocity_mask)
    if nk < 2 or target_density.shape != (nk + 1,):
        raise ValueError("HYBRID density vector must match the initialized layers")
    if any(value.shape != (4,) for value in specifications) or any(value.ndim != 0 for value in scalars):
        raise ValueError("ALE specifications require four controls; other controls must be scalar")
    if grid["max_depth"].ndim != 0 or anchor.ndim != 0:
        raise ValueError("Selected ALE initialization requires scalar global grid units")
    if any(value.dtype != anchor.dtype or value.device != anchor.device
           for value in (target_density, *specifications, *scalars)):
        raise ValueError("ALE controls must match the grid dtype and device")

    resolution = fnc1_profile(resolution_spec, nk)
    difference = grid["max_depth"] - _sum_ordered(resolution)
    resolution = torch.cat((resolution[:-1], (resolution[-1] + difference).reshape(1)))
    maximum_dz = fnc1_profile(maximum_depth_spec, nk)
    interfaces = [torch.zeros_like(anchor)]
    for k in range(nk):
        interfaces.append(interfaces[-1] + maximum_dz[k])
    maximum_depths = torch.stack(interfaces) * grid["m_to_H"]
    maximum_thickness = fnc1_profile(maximum_thickness_spec, nk) * grid["m_to_H"]
    h_neglect = grid["H_subroundoff"]
    return {
        "coordinate_resolution": resolution, "target_density": target_density.clone(),
        "max_interface_depths": maximum_depths, "max_layer_thickness": maximum_thickness,
        "hycom_coordinate_resolution": resolution.clone(), "hycom_target_density": target_density.clone(),
        "hycom_max_interface_depths": maximum_depths.clone(),
        "hycom_max_layer_thickness": maximum_thickness.clone(),
        "coord_scale": torch.ones_like(anchor), "reference_pressure": reference_pressure,
        "compressibility_fraction": compressibility_fraction,
        "minimum_thickness": minimum_thickness * grid["m_to_H"],
        "old_grid_weight": torch.zeros_like(anchor), "regrid_time_scale": regrid_time_scale,
        "filter_shallow_depth": filter_shallow_depth * grid["m_to_H"],
        "filter_deep_depth": filter_deep_depth * grid["m_to_H"],
        "bbl_velocity_mask": bbl_velocity_mask * grid["m_to_H"],
        "thin_velocity_mask": thin_velocity_mask * grid["m_to_H"],
        "h_neglect": h_neglect, "h_neglect_edge": h_neglect,
        "velocity_h_neglect": h_neglect, "velocity_h_neglect_edge": h_neglect,
        "settings": {
            "nk": nk, "regridding_scheme": 6, "target_density_set": True,
            "interpolation_scheme": 0, "interpolation_boundary_extrapolation": True,
            "interpolation_answer_date": 20250818, "hycom_only_improves": False,
            "hycom_interpolation_scheme": 0, "hycom_boundary_extrapolation": True,
            "hycom_answer_date": 20250818, "remap_answer_date": 20250818,
            "remapping_scheme": 4, "remap_degree": 2,
            "remap_boundary_extrapolation": False, "velocity_boundary_extrapolation": False,
            "check_reconstruction": False, "check_remapping": False,
            "force_bounds_in_subcell": False, "force_bounds_in_target": True,
            "better_force_bounds_in_target": False, "offset_tgt_summation": False,
            "om4_remap_via_sub_cells": True, "remap_uv_using_old_alg": True,
            "partial_cell_vel_remap": False, "remap_after_initialization": True,
            "do_conv_adj": False, "use_hybgen_unmix": False,
            "set_maximum_depths": False, "integrate_downward_for_e": False,
            "conserve_ke": False,
        },
    }
