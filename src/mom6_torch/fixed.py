"""Selected fixed-grid initialization from raw mosaic and topography tensors.

Sources: MOM6 MOM_fixed_initialization.F90, MOM_grid_initialize.F90 (initialize_masks), MOM_shared_initialization.F90, MOM_dyn_horgrid.F90, MOM_coms.F90.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .grid import mosaic_grid, _reciprocal
from .regions import apply
from .halo import tripolar_scalar_halos, tripolar_vector_halos


_HALF_TURN_DEGREES=torch.tensor(180.,dtype=torch.float64)


def _latitude_sine(latitude):
    # Lift a tensor divisor into compiled graphs; literal /180 becomes reciprocal multiplication.
    divisor=_HALF_TURN_DEGREES.to(dtype=latitude.dtype,device=latitude.device)
    return torch.sin((3.141592653589793*latitude)/divisor)


class _CoriolisGradient(torch.autograd.Function):
    """Native rounded stencil with its algebraically grouped discrete derivative."""

    generate_vmap_rule = True

    @staticmethod
    def forward(omega, b, c, d, a, metric):
        rate = 2.*omega
        return metric*(.5*(rate*b+rate*c)-.5*(rate*d+rate*a))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        omega, b, c, d, a, metric = ctx.saved_tensors
        sine_difference = .5*(b+c)-.5*(d+a)
        angular = ((gradient*metric)*(2.*sine_difference)).sum_to_size(omega.shape)
        corner = gradient*(metric*omega)
        rate = 2.*omega
        metric_gradient = gradient*(.5*(rate*b+rate*c)-.5*(rate*d+rate*a))
        return angular, corner, corner, -corner, -corner, metric_gradient

    @staticmethod
    def jvp(ctx, omega_dot, b_dot, c_dot, d_dot, a_dot, metric_dot):
        omega, b, c, d, a, metric = ctx.saved_tensors
        sine_difference = .5*(b+c)-.5*(d+a)
        rate = 2.*omega
        rounded_difference = .5*(rate*b+rate*c)-.5*(rate*d+rate*a)
        return (metric*omega)*((b_dot+c_dot)-(d_dot+a_dot)) + \
            (2.*omega_dot)*(metric*sine_difference) + metric_dot*rounded_difference


def _sum_positive_areas(value):
    """Compensated pairwise reduction for the selected nonnegative area field."""
    high = value.flatten(-2)
    low = torch.zeros_like(high)
    while high.shape[-1] > 1:
        if high.shape[-1] % 2:
            high = torch.nn.functional.pad(high, (0, 1))
            low = torch.nn.functional.pad(low, (0, 1))
        a, b = high[..., ::2], high[..., 1::2]
        total = a+b
        virtual_b = total-a
        error = (a-(total-virtual_b))+(b-virtual_b)
        correction = (low[..., ::2]+low[..., 1::2])+error
        high = total+correction
        low = correction-(high-total)
    return (high+low).squeeze(-1)


def _channel_width(width, mask, longitude, latitude, channels):
    result = mask*width
    for row in channels.unbind(-2):
        west, east, south, north, opening = row.unbind(-1)
        inside = (latitude >= south[..., None, None]) & (latitude <= north[..., None, None])
        in_longitude = torch.zeros_like(inside)
        for shifted in (longitude, longitude+360.0, longitude-360.0):
            in_longitude = in_longitude | ((shifted >= west[..., None, None]) & (shifted <= east[..., None, None]))
        candidate = mask*torch.minimum(width, opening[..., None, None].clamp_min(0.0))
        result = torch.where(inside & in_longitude, candidate, result)
    return result


def fixed_grid(x, y, dx, dy, area, depth, edit_indices, edit_depths, u_channels, v_channels,
               minimum_depth, maximum_depth, omega, halo=4):
    """Selected file/list/planetary configuration without open boundaries.

    Edit indices are unique zero-based flattened raw-cell indices, with the
    original last value per index. Prepare integer metadata offline, never edited depths.
    Channel rows contain west/east/south/north bounds and open width in meters.
    Masking depth is zero, unit scales are identity, and velocity topography
    and porous barriers are inactive in this configuration.
    """
    ny, nx = depth.shape[-2:]
    if area.shape[-2:] != (2*ny, 2*nx) or depth.shape[:-2] != area.shape[:-2] or \
       edit_indices.ndim != 1 or edit_depths.shape[-1] != edit_indices.shape[0] or \
       u_channels.shape[-1] != 5 or v_channels.shape[-1] != 5:
        raise ValueError("Inconsistent selected fixed-grid inputs")
    g = mosaic_grid(x, y, dx, dy, area, halo)
    edited = depth.flatten(-2).index_copy(-1, edit_indices, edit_depths.abs()).reshape(depth.shape)
    bathy = torch.nn.functional.pad(edited, (halo, halo, halo, halo), value=-9.0e30)
    bathy = torch.where(bathy > 0.0, torch.minimum(torch.maximum(bathy, minimum_depth), maximum_depth),
                        torch.zeros_like(bathy))
    bathy = tripolar_scalar_halos(bathy, halo=halo)
    g["bathyT"] = bathy
    wet = bathy > 0.0
    g["mask2dT"] = wet.to(bathy.dtype)
    cu = torch.nn.functional.pad((wet[..., :, :-1] & wet[..., :, 1:]).to(bathy.dtype), (0, 1))
    cv = torch.nn.functional.pad((wet[..., :-1, :] & wet[..., 1:, :]).to(bathy.dtype), (0, 0, 0, 1))
    bu = torch.nn.functional.pad((wet[..., :-1, :-1] & wet[..., 1:, :-1] &
                                  wet[..., :-1, 1:] & wet[..., 1:, 1:]).to(bathy.dtype), (0, 1, 0, 1))
    g["OBCmaskCu"], g["OBCmaskCv"] = cu, cv
    g["mask2dBu"] = tripolar_scalar_halos(bu, halo=halo, position="corner")
    cu, cv = tripolar_vector_halos(cu, cv, halo=halo, scalar_pair=True)
    g["mask2dCu"], g["mask2dCv"] = cu, cv
    g["dy_Cu"] = _channel_width(g["dyCu"], cu, g["geoLonCu"], g["geoLatCu"], u_channels)
    g["dx_Cv"] = _channel_width(g["dxCv"], cv, g["geoLonCv"], g["geoLatCv"], v_channels)
    for position, spacing, opening, mask in (("Cu", "dxCu", "dy_Cu", cu), ("Cv", "dyCv", "dx_Cv", cv)):
        g["area"+position] = g[spacing]*g[opening]
        g["Iarea"+position] = mask*_reciprocal(g["area"+position])
        for label in ("min", "max", "avg"):
            g["porous_D"+label+("U" if position == "Cu" else "V")] = torch.zeros_like(bathy)
    latitude_sine = _latitude_sine(g["geoLatBu"])
    f = (2.0*omega)*latitude_sine
    g["CoriolisBu"], g["Coriolis2Bu"] = f, f*f
    b, c = latitude_sine[..., halo:halo+ny, halo:halo+nx], latitude_sine[..., halo-1:halo+ny-1, halo:halo+nx]
    a, d = latitude_sine[..., halo-1:halo+ny-1, halo-1:halo+nx-1], latitude_sine[..., halo:halo+ny, halo-1:halo+nx-1]
    gx = apply(_CoriolisGradient, omega, b, c, d, a, g["IdxT"][..., halo:halo+ny, halo:halo+nx])
    gy = apply(_CoriolisGradient, omega, b, d, c, a, g["IdyT"][..., halo:halo+ny, halo:halo+nx])
    gx, gy = (torch.nn.functional.pad(value, (halo, halo, halo, halo)) for value in (gx, gy))
    g["dF_dx"], g["dF_dy"] = tripolar_vector_halos(gx, gy, halo=halo, stagger="A")
    lon, lat = g["geoLonBu"], g["geoLatBu"]
    center = g["geoLonT"][..., halo:halo+ny, halo:halo+nx]
    corners = (lon[..., halo-1:halo+ny-1, halo-1:halo+nx-1], lon[..., halo-1:halo+ny-1, halo:halo+nx],
               lon[..., halo:halo+ny, halo-1:halo+nx-1], lon[..., halo:halo+ny, halo:halo+nx])
    la, lc, ld, lb = (lat[..., halo-1:halo+ny-1, halo-1:halo+nx-1], lat[..., halo-1:halo+ny-1, halo:halo+nx],
                      lat[..., halo:halo+ny, halo-1:halo+nx-1], lat[..., halo:halo+ny, halo:halo+nx])
    lo_a, lo_c, lo_d, lo_b = ((value-(center-180.0)).remainder(360.0)+(center-180.0) for value in corners)
    lon_scale = torch.cos((0.7853981633974483/180.0)*((la+lb)+(lc+ld)))
    angle = torch.atan2(lon_scale*((lo_d-lo_c)+(lo_b-lo_a)), (ld-lc)+(lb-la))
    cosine = torch.nn.functional.pad(torch.cos(angle), (halo, halo, halo, halo), value=1.0)
    sine = torch.nn.functional.pad(torch.sin(angle), (halo, halo, halo, halo))
    g["cos_rot"], g["sin_rot"] = tripolar_vector_halos(cosine, sine, halo=halo, stagger="A")
    g["max_depth"] = maximum_depth.expand(depth.shape[:-2])
    masked_area = g["areaT"][..., halo:halo+ny, halo:halo+nx]*g["mask2dT"][..., halo:halo+ny, halo:halo+nx]
    g["areaT_global"] = _sum_positive_areas(masked_area)
    g["IareaT_global"] = 1.0/g["areaT_global"]
    return {name: value for name, value in g.items() if not name.startswith("supergrid_")}
