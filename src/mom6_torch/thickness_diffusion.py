"""Conservative state writes from the pinned MOM6 thickness_diffuse routine.

Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE


def apply_diffusive_transports(h, uhtr, vhtr, uh_diffusive, vh_diffusive, grid, dt,
                              *, uh_gm=None, vh_gm=None, halo=4):
    """Apply already computed GM fluxes, retaining untouched allocation regions.

    All layer arrays use (..., layer, y, x) axes and the same nonsymmetric
    C-grid allocation. The physical tracer rectangle excludes `halo` cells.
    Its west/south face lies one index before its first tracer cell. Fluxes
    use model H L2/T units; accumulated transports use model H L2 units.
    Grid entries IareaT and Angstrom_H use model L-2 and H units. dt is a
    matching scalar tensor in model T units. Optional GM arrays represent
    associated native diagnostic pointers, including their untouched halos.

    This operation does not calculate fluxes, exchange halos, compute MEKE
    tendencies, or update diagnostic remap grids. Call those source-owned
    operations at their actual boundaries. Require finite prepared inputs.
    The strict native floor comparison retains the unfloored branch at
    equality; no classical derivative is claimed at that switching surface.
    """
    if not isinstance(halo, int) or isinstance(halo, bool) or halo < 1:
        raise ValueError("Diffusive transport writes require a static positive halo width")
    if h.ndim < 3 or h.dtype != MODEL_DTYPE or h.shape[-3] < 1:
        raise ValueError("Diffusive transport writes require FP64 layer/y/x arrays")
    ny, nx = h.shape[-2] - 2*halo, h.shape[-1] - 2*halo
    if ny < 1 or nx < 1:
        raise ValueError("Diffusive transport writes require a nonempty physical grid")
    for value in (uhtr, vhtr, uh_diffusive, vh_diffusive, uh_gm, vh_gm):
        if value is not None and (value.shape != h.shape or value.dtype != h.dtype or value.device != h.device):
            raise ValueError("Transport allocations differ from the thickness allocation")
    area = grid["IareaT"]
    if area.shape[-2:] != h.shape[-2:] or area.dtype != h.dtype or area.device != h.device:
        raise ValueError("Inverse area differs from the thickness grid")
    if torch.broadcast_shapes(area.shape[:-2], h.shape[:-3]) != h.shape[:-3]:
        raise ValueError("Inverse area introduces unmatched batch axes")
    floor = grid["Angstrom_H"]
    for value in (floor, dt):
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Thickness floor and interval must be matching scalar tensors")

    center = (..., slice(halo, halo+ny), slice(halo, halo+nx))
    u_faces = (..., slice(halo, halo+ny), slice(halo-1, halo+nx))
    v_faces = (..., slice(halo-1, halo+ny), slice(halo, halo+nx))
    u_flux, v_flux = uh_diffusive[u_faces], vh_diffusive[v_faces]
    divergence = (u_flux[..., 1:] - u_flux[..., :-1]) + (v_flux[..., 1:, :] - v_flux[..., :-1, :])
    candidate = h[center] - (dt * area[center]).unsqueeze(-3) * divergence
    result = {"h": h.clone(), "uhtr": uhtr.clone(), "vhtr": vhtr.clone()}
    result["h"][center] = torch.where(candidate < floor, floor, candidate)
    result["uhtr"][u_faces] = uhtr[u_faces] + u_flux * dt
    result["vhtr"][v_faces] = vhtr[v_faces] + v_flux * dt
    for name, value, region, flux in (("uhGM", uh_gm, u_faces, u_flux), ("vhGM", vh_gm, v_faces, v_flux)):
        if value is not None:
            result[name] = value.clone()
            result[name][region] = flux
    return result
