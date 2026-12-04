"""Selected HYCOM1 tracer and velocity ALE path on supplied native halo patches.

Translated from NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/ALE/MOM_ALE.F90 and src/core/MOM.F90. See SOURCE_NOTICE.md.
The selected case uses the old delta-z velocity geometry, no partial cells,
no open boundaries, no KE correction and no near-bottom velocity mask.
This module does not implement horizontal halo exchange or pre-ALE adjustments.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .hycom import hycom1_geometry
from .regions import primal_region
from .remap import remap_ppm_h4_om4


def velocity_pair_widths(h_left, h_right, dz_left, dz_right):
    """Preserve the selected old-algorithm grouping at either C-grid face."""
    old = 0.5 * (h_left + h_right)
    new = torch.clamp_min(old + 0.5 * ((dz_left[..., :-1] + dz_right[..., :-1]) -
                                      (dz_left[..., 1:] + dz_right[..., 1:])), 0.0)
    return old, new


def _remap_active(h, q, new_h, h_neglect, active):
    target = remap_target(h, q, new_h, h_neglect, active)
    return torch.where(active[..., None], target, q)


def remap_target(h, q, new_h, h_neglect, active):
    """The remapped values of the active columns (the caller keeps q elsewhere: _remap_active)."""
    h, source, new_h, pcm = _guarded(h, q, new_h, active)
    target, _ = remap_ppm_h4_om4(h, source, new_h, h_neglect, pcm)
    return target


# One compiled pass (eagerly six full-volume operations per remap).
@primal_region
def _guarded(h, q, new_h, active):
    # Native loops skip dry cells. Guard their operands before tensor evaluation.
    h = torch.where(active[..., None], h, torch.ones_like(h))
    new_h = torch.where(active[..., None], new_h, torch.ones_like(new_h))
    source = torch.where(active[..., None], q, torch.zeros_like(q))
    pcm = torch.zeros_like(h, dtype=torch.bool)
    return h, source, new_h, pcm


def ale_hycom1_patch(h, temperature, salinity, depth, wet, u, v, wet_u, wet_v,
                     coordinate_resolution, target_density, maximum_depths,
                     maximum_thickness, h_neglect):
    """Advance the patch center through selected geometry and T/S/u/v remapping.

    h/T/S use shape (..., 9, layer), with native west-to-east then south-to-north
    patch order. depth/wet use (..., 9); u/v use (..., layer); face masks use (...).
    wet masks are boolean static inputs. Supplied halos already include native
    periodic/fold transformations. All floating inputs use float64 on one device.
    h_neglect broadcasts over patch centers. It keeps the native value bit for bit.
    """
    if h.shape[-2] != 9 or temperature.shape != h.shape or salinity.shape != h.shape:
        raise ValueError("ALE requires matching nine-column thickness and T/S patches")
    if any(mask.dtype != torch.bool for mask in (wet, wet_u, wet_v)):
        raise TypeError("ALE wet masks must be boolean tensors")
    safe_h = torch.where(wet[..., None], h, torch.ones_like(h))
    safe_t = torch.where(wet[..., None], temperature, torch.zeros_like(temperature))
    safe_s = torch.where(wet[..., None], salinity, torch.zeros_like(salinity))
    safe_depth = torch.where(wet, depth, torch.ones_like(depth))
    geometry = hycom1_geometry(safe_h, safe_t, safe_s, safe_depth, coordinate_resolution,
                               target_density, maximum_depths, maximum_thickness)
    new_h = torch.where(wet[..., None], geometry["h_new"], h)
    dz = torch.where(wet[..., None], geometry["dzInterface"], torch.zeros_like(geometry["dzInterface"]))
    old_u, new_u = velocity_pair_widths(h[..., 4, :], h[..., 5, :], dz[..., 4, :], dz[..., 5, :])
    old_v, new_v = velocity_pair_widths(h[..., 4, :], h[..., 7, :], dz[..., 4, :], dz[..., 7, :])
    center_h, center_new, center_wet = h[..., 4, :], new_h[..., 4, :], wet[..., 4]
    t_new = _remap_active(center_h, temperature[..., 4, :], center_new, h_neglect, center_wet)
    s_new = _remap_active(center_h, salinity[..., 4, :], center_new, h_neglect, center_wet)
    u_new = _remap_active(old_u, u, new_u, h_neglect, wet_u)
    v_new = _remap_active(old_v, v, new_v, h_neglect, wet_v)
    # Native geometry work buffers have no defined dry-face value.
    zero_u, zero_v = torch.zeros_like(old_u), torch.zeros_like(old_v)
    return {"h_new": new_h, "dzRegrid": dz, "Temp": t_new, "Salt": s_new,
            "h_old_u": torch.where(wet_u[..., None], old_u, zero_u),
            "h_new_u": torch.where(wet_u[..., None], new_u, zero_u),
            "h_old_v": torch.where(wet_v[..., None], old_v, zero_v),
            "h_new_v": torch.where(wet_v[..., None], new_v, zero_v), "u": u_new, "v": v_new}
