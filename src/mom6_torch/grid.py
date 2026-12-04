"""Selected unscaled mosaic-grid initialization from raw MOM6 supergrid tensors.

Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .halo import tripolar_scalar_halos, tripolar_vector_halos


def extrapolate_metric(value, jh, missing=0.0):
    """Fill source sentinel values in the ordered south/north/west/east passes."""
    if value.ndim < 2 or min(value.shape[-2:]) <= 2*jh+2:
        raise ValueError("Metric extent is too small for the extrapolation stencil")
    for axis in (-2, -1):
        size = value.shape[axis]
        next_one, next_two = value.select(axis, jh+1), value.select(axis, jh+2)
        rows = []
        for i in range(jh, -1, -1):
            original = value.select(axis, i)
            row = torch.where(original == missing, 2.0*next_one-next_two, original)
            rows.append(row); next_two, next_one = next_one, row
        value = torch.cat((torch.stack(rows[::-1], dim=axis), value.narrow(axis, jh+1, size-jh-1)), dim=axis)
        previous_one, previous_two = value.select(axis, size-jh-2), value.select(axis, size-jh-3)
        rows = []
        for i in range(size-jh-1, size):
            original = value.select(axis, i)
            row = torch.where(original == missing, 2.0*previous_one-previous_two, original)
            rows.append(row); previous_two, previous_one = previous_one, row
        value = torch.cat((value.narrow(axis, 0, size-jh-1), torch.stack(rows, dim=axis)), dim=axis)
    return value


def _reciprocal(value):
    active = value != 0.0
    safe = torch.where(active, value, torch.ones_like(value))
    return torch.where(active, 1.0/safe, torch.zeros_like(value))


def mosaic_grid(x, y, dx, dy, area, halo=4):
    """Construct nonsymmetric coarse metrics from the selected refined mosaic.

    Raw trailing axes are (y, x). Coordinates have both vertex endpoints;
    dx uses north-face extents, dy east-face extents, and area cell extents.
    Unit scales are the selected identity scales; index rotation is disabled.
    """
    ny, nx = area.shape[-2:]
    if nx % 4 or ny % 2 or x.shape != y.shape or x.shape[-2:] != (ny+1, nx+1) or \
       dx.shape[-2:] != (ny+1, nx) or dy.shape[-2:] != (ny, nx+1) or \
       any(value.shape[:-2] != area.shape[:-2] for value in (x, y, dx, dy)):
        raise ValueError("Inconsistent selected mosaic supergrid extents")
    sh, jh = 2*halo+1, 2*halo+2
    pad = (sh, sh, sh, sh)
    longitude = tripolar_scalar_halos(torch.nn.functional.pad(x, pad, value=999.0), halo=sh,
                                     position="corner", symmetric=True, inner_halo=0)
    latitude = tripolar_scalar_halos(torch.nn.functional.pad(y, pad, value=999.0), halo=sh,
                                    position="corner", symmetric=True)
    east, north = tripolar_vector_halos(torch.nn.functional.pad(dy, pad), torch.nn.functional.pad(dx, pad),
                                       halo=sh, scalar_pair=True, symmetric=True)
    cells = tripolar_scalar_halos(torch.nn.functional.pad(area, pad), halo=sh, symmetric=True)
    result = {"supergrid_x": longitude, "supergrid_y": latitude, "supergrid_dx": north,
              "supergrid_dy": east, "supergrid_area": cells}
    longitude = extrapolate_metric(longitude, jh, 999.0)
    latitude = extrapolate_metric(latitude, jh, 999.0)
    north, east = extrapolate_metric(north, jh), extrapolate_metric(east, jh)
    cells = extrapolate_metric(cells, jh)
    for name, value in (("geoLon", longitude), ("geoLat", latitude)):
        result[name+"T"] = value[..., 2:-1:2, 2:-1:2]
        result[name+"Cu"] = value[..., 2:-1:2, 3::2]
        result[name+"Cv"] = value[..., 3::2, 2:-1:2]
        result[name+"Bu"] = value[..., 3::2, 3::2]
    result["dxT"] = north[..., 2:-1:2, 1:-2:2] + north[..., 2:-1:2, 2:-1:2]
    result["dxCu"] = north[..., 2:-1:2, 2:-1:2] + north[..., 2:-1:2, 3::2]
    result["dxCv"] = north[..., 3::2, 1:-2:2] + north[..., 3::2, 2:-1:2]
    result["dxBu"] = north[..., 3::2, 2:-1:2] + north[..., 3::2, 3::2]
    result["dyT"] = east[..., 1:-2:2, 2:-1:2] + east[..., 2:-1:2, 2:-1:2]
    result["dyCu"] = east[..., 1:-2:2, 3::2] + east[..., 2:-1:2, 3::2]
    result["dyCv"] = east[..., 2:-1:2, 2:-1:2] + east[..., 3::2, 2:-1:2]
    result["dyBu"] = east[..., 2:-1:2, 3::2] + east[..., 3::2, 3::2]
    result["areaT"] = (cells[..., 1:-2:2, 1:-2:2] + cells[..., 2:-1:2, 2:-1:2]) + \
                      (cells[..., 2:-1:2, 1:-2:2] + cells[..., 1:-2:2, 2:-1:2])
    result["areaBu"] = (cells[..., 2:-1:2, 2:-1:2] + cells[..., 3::2, 3::2]) + \
                       (cells[..., 3::2, 2:-1:2] + cells[..., 2:-1:2, 3::2])
    for a, b, stagger in (("dyCu", "dxCv", "C"), ("dxCu", "dyCv", "C"), ("dxBu", "dyBu", "B")):
        result[a], result[b] = tripolar_vector_halos(result[a], result[b], halo=halo,
                                                    stagger=stagger, scalar_pair=True)
    result["areaT"] = tripolar_scalar_halos(result["areaT"], halo=halo)
    result["areaBu"] = tripolar_scalar_halos(result["areaBu"], halo=halo, position="corner")
    for name in ("dxT", "dyT", "dxCu", "dyCu", "dxCv", "dyCv", "dxBu", "dyBu"):
        result[name] = torch.where(result[name] < 0.0, torch.zeros_like(result[name]), result[name])
        result["I"+name] = _reciprocal(result[name])
    result["areaBu"] = torch.where(result["areaBu"] <= 0.0, result["dxBu"]*result["dyBu"], result["areaBu"])
    result["IareaT"], result["IareaBu"] = _reciprocal(result["areaT"]), _reciprocal(result["areaBu"])
    result["gridLonT"], result["gridLonB"] = x[..., 2, 1:-1:2], x[..., 1, ::2]
    result["gridLatT"], result["gridLatB"] = y[..., 1:-1:2, nx//4], y[..., ::2, nx//4]
    return result
