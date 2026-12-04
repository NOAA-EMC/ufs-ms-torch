"""Selected Boussinesq PLM pressure quadrature, not the full pressure force.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/core/MOM_density_integrals.F90:int_density_dz_generic_plm and
src/core/MOM_PressureForce_FV.F90:PressureForce_FV_Bouss.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE, policy_device
from torch.nn.functional import pad

from .eos_anomaly import wright_full_density_anomaly
from .regions import primal_region
from .pressure import reconstruct_pressure_tracers


def _boole(a, b, c, d, e):
    return (1.0/90.0)*((7.0*(a+e)+32.0*(b+d))+12.0*c)


# Quadrature points stay within one layer, so any slab of layers repeats each element's
# arithmetic exactly. Slabs hold at most _SLAB_ELEMENTS plane points (at least one layer), which
# bounds the 5- and 15-point work on large grids and takes all layers at once on small ones.
# By device (policy_device): CUDA takes larger slabs, since one-layer slabs lengthen compilation there.
# Every slab size gives byte-equal results.
_SLAB_ELEMENTS = {"cpu": 1 << 21, "cuda": 1 << 23}


def _by_layer_slab(count, evaluate, plane, device):
    """Concatenate each output of evaluate(slab) over consecutive layer slabs of plane points each."""
    size = max(1, min(count, _SLAB_ELEMENTS.get(device, _SLAB_ELEMENTS["cpu"]) // max(plane, 1)))
    pieces = [evaluate(lambda x, k=k: x[..., k:k+size, :, :]) for k in range(0, count, size)]
    return tuple(torch.cat(values, -3) for values in zip(*pieces))


@primal_region
def plm_density_integrals(edges, heights, bathymetry, zero_height, gravity, mean_density,
                          reference_density, depth_subroundoff, halo=4):
    """Original four integrals and face-weight diagnostics from pressure edges.

    edges use (...,layer,y,x), heights use (...,interface,y,x), both haloed.
    Heights and bathymetry use physical meters. Scalars use physical MKS units.
    Selected settings: mass-weight bits3, vanished-only=False, accurate anomaly,
    WRIGHT_FULL, no Stanley corrections. Exchanged input halos are required.
    This returns raw intz_dpa [Pa m]; the composed caller converts it to model H.
    """
    names = ("T_t", "T_b", "S_t", "S_b")
    if set(edges) != set(names) or heights.ndim < 3 or halo < 1:
        raise ValueError("Density integration requires all four pressure edge fields")
    shape = heights.shape[:-3]+(heights.shape[-3]-1,)+heights.shape[-2:]
    arrays = tuple(edges[name] for name in names)
    scalars = (zero_height, gravity, mean_density, reference_density, depth_subroundoff)
    if any(a.shape != shape for a in arrays) or min(heights.shape[-2:]) <= 2*halo:
        raise ValueError("Density integration shapes differ from the haloed layer grid")
    if any(a.dtype != MODEL_DTYPE or a.device != heights.device for a in (*arrays, heights, bathymetry, *scalars)):
        raise TypeError("Density integration requires matching float64 tensors on one device")
    if any(a.ndim != 0 for a in scalars):
        raise ValueError("Selected density integration controls must be scalar tensors")
    plane_shape = heights.shape[:-3]+heights.shape[-2:]
    if torch.broadcast_shapes(bathymetry.shape, plane_shape) != plane_shape:
        raise ValueError("Bathymetry does not broadcast over the pressure grid")
    ny, nx = heights.shape[-2]-2*halo, heights.shape[-1]-2*halo
    bathymetry = bathymetry.expand(plane_shape)
    top = heights[..., :-1, halo:halo+ny+1, halo:halo+nx+1]
    bottom = heights[..., 1:, halo:halo+ny+1, halo:halo+nx+1]
    dz = top-bottom
    tt, tb, st, sb = (a[..., halo:halo+ny+1, halo:halo+nx+1] for a in arrays)
    fractions = torch.arange(5, dtype=heights.dtype, device=heights.device)*.25
    wt_top, wt_bottom = 1.0-fractions, fractions
    layers = dz.shape[-3]

    # Each quadrature point is its own plane: a trailing point axis makes Inductor store and reload every EOS
    # value. The elementwise arithmetic and its order are the same in either layout.
    def vertical_integrals(slab):
        height, width = slab(top)-zero_height, slab(dz)
        t_top, t_bottom, s_top, s_bottom = slab(tt), slab(tb), slab(st), slab(sb)
        anomaly = [wright_full_density_anomaly(wt_top[q]*t_top+wt_bottom[q]*t_bottom, wt_top[q]*s_top+wt_bottom[q]*s_bottom,
                                               -(gravity*mean_density)*(height-fractions[q]*width), reference_density)
                   for q in range(5)]
        average = _boole(*anomaly)
        a, b, _, d, e = anomaly
        return average, ((.5*gravity)*width.square())*(average-(1.0/90.0)*(16.0*(d-b)+7.0*(e-a)))

    average, double = _by_layer_slab(layers, vertical_integrals, top[..., 0, :, :].numel(), policy_device(top))
    dpa = (gravity*dz)*average
    surface = heights[..., :1, halo:halo+ny+1, halo:halo+nx+1]
    depth = bathymetry[..., None, halo:halo+ny+1, halo:halo+nx+1]

    def face(dimension):
        if dimension == "x":
            def sides(value):return value[..., :ny, :nx], value[..., :ny, 1:]
        else:
            def sides(value):return value[..., :ny, :nx], value[..., 1:, :nx]
        dl, dr = sides(depth); surface_l, surface_r = sides(surface)
        # Three horizontal points, each with five vertical quadrature points.
        # (.75, .5, .25), exact in binary, made on the device rather than copied from the host.
        left = .75-.25*torch.arange(3,dtype=heights.dtype,device=heights.device)
        right = 1.0-left

        # The face weights and corner values are made inside each slab too: as full volumes they would be stored and
        # read again by a separate kernel per face, while a slab's values stay in the GPU cache.
        def horizontal_integral(slab):
            ztl, ztr = sides(slab(top)); zbl, zbr = sides(slab(bottom))
            width_l, width_r = sides(slab(dz))
            zero = torch.zeros_like(width_l)
            weight = torch.maximum(torch.maximum(zero, -dl-ztr), -dr-ztl)
            weight_top = torch.maximum(torch.maximum(zero, zbr-surface_l), zbl-surface_r)
            weight = torch.maximum(weight, weight_top)
            active = weight>0.0
            # Avoid inactive divisions and preserve the source's selected arithmetic.
            hl = torch.where(active, width_l+depth_subroundoff, torch.ones_like(width_l))
            hr = torch.where(active, width_r+depth_subroundoff, torch.ones_like(width_r))
            weight = weight*((hl-hr)/(hl+hr)).square()
            inverse = 1.0/(weight*(hr+hl)+hl*hr)
            wl, wr, product = weight*hl, weight*hr, hr*hl

            def corners(value):
                value_l, value_r = sides(slab(value))
                biased_l = (wr*value_r+(wl+product)*value_l)*inverse
                biased_r = (wl*value_l+(wr+product)*value_r)*inverse
                return torch.where(active, biased_l, value_l), torch.where(active, biased_r, value_r)

            ttl, ttr = corners(tt); tbl, tbr = corners(tb)
            stl, str_ = corners(st); sbl, sbr = corners(sb)
            height_l, height_r = ztl-zero_height, ztr-zero_height
            vertical = []
            for i in range(3):
                face_dz = left[i]*width_l+right[i]*width_r
                t_top, t_bottom = left[i]*ttl+right[i]*ttr, left[i]*tbl+right[i]*tbr
                s_top, s_bottom = left[i]*stl+right[i]*str_, left[i]*sbl+right[i]*sbr
                p_first = -(gravity*mean_density)*(left[i]*height_l+right[i]*height_r)
                step = ((gravity*mean_density)*.25)*face_dz
                pressure = [p_first]
                for _ in range(4):pressure.append(pressure[-1]+step)
                t_face = [t_top, *(wt_top[q]*t_top+wt_bottom[q]*t_bottom for q in (1, 2, 3)), t_bottom]
                s_face = [s_top, *(wt_top[q]*s_top+wt_bottom[q]*s_bottom for q in (1, 2, 3)), s_bottom]
                rho_face = [wright_full_density_anomaly(t_face[q],s_face[q],pressure[q],reference_density) for q in range(5)]
                vertical.append((gravity*face_dz)*_boole(*rho_face))
            dpa_left, dpa_right = sides(slab(dpa))
            return _boole(dpa_left,*vertical,dpa_right), torch.where(active,(wr+wl)*inverse,torch.zeros_like(weight))

        integral, mass_fraction = _by_layer_slab(layers, horizontal_integral, dpa[..., 0, :, :].numel(), policy_device(dpa))
        return pad(integral,(halo,halo,halo,halo)), pad(mass_fraction,(halo,halo,halo,halo))

    intx, weight_u = face("x"); inty, weight_v = face("y")
    return {"dpa":pad(dpa,(halo,halo-1,halo,halo-1)),
        "intz_dpa":pad(double,(halo,halo-1,halo,halo-1)), "intx_dpa":intx,"inty_dpa":inty,
        "mass_weight_u":weight_u,"mass_weight_v":weight_v}


@primal_region
def _interface_heights(h, bathymetry, h_to_z, *, halo):
    """Interface heights from the bottom up, padded: one compiled pass (eagerly two operations per layer)."""
    ny, nx = h.shape[-2]-2*halo, h.shape[-1]-2*halo
    bottom = -bathymetry[...,halo:halo+ny+1,halo:halo+nx+1]
    bottom = bottom.expand(h.shape[:-3]+(ny+1,nx+1))
    interfaces = [bottom]
    for k in range(h.shape[-3]-1,-1,-1):
        interfaces.append(interfaces[-1]+h[...,k,halo:halo+ny+1,halo:halo+nx+1]*h_to_z)
    return pad(torch.stack(tuple(reversed(interfaces)),-3),(halo,halo-1,halo,halo-1))


def pressure_density_integrals(h, temperature, salinity, grid, reference_density, halo=4):
    """Compose selected pressure heights, PLM edges and four density integrals.

    h uses model H; T/S use degC/PSU. Grid units are initialized Boussinesq,
    identity length/time/density, with live reciprocal H_to_Z/Z_to_H scales.
    Surface pressure, SAL, tides and final accelerations are outside this function.
    """
    if h.ndim < 3 or temperature.shape != h.shape or salinity.shape != h.shape:
        raise ValueError("Pressure composition requires matching layer/y/x fields")
    edges = reconstruct_pressure_tracers(h,temperature,salinity,grid["H_subroundoff"],halo=halo)
    heights = _interface_heights(h,grid["bathyT"],grid["H_to_Z"],halo=halo)
    integrals = plm_density_integrals(edges,heights,grid["bathyT"],grid["Z_ref"],grid["g_Earth"],
        grid["Rho0"],reference_density,grid["dZ_subroundoff"],halo=halo)
    return {"e":heights,**edges,**integrals,"intz_dpa":integrals["intz_dpa"]*grid["Z_to_H"]}
