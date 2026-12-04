"""Selected Boussinesq FROM_BT_CONT layer weights from MOM6 btcalc.

Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .regions import primal_region


@primal_region
def barotropic_layer_weights(h, grid, effective_u=None, effective_v=None,
                             *, may_use_default=False, halo=4):
    """Return fresh frhatu/frhatv allocations, with zero unused halo cells.

    Inputs use model H units and (..., layer, y, x) axes. Exchange h halos
    before this call. Grid bathymetry uses model Z units. No OBC applies.
    Supplied continuity thicknesses take precedence; the explicit startup
    fallback uses the source's bathymetry-dependent hybrid interpolation.
    This routine does not initialize or replace stored ubtav/vbtav.
    Require nonnegative thicknesses and a positive source H_subroundoff.
    """
    if not isinstance(may_use_default, bool) or not isinstance(halo, int):
        raise ValueError("Fallback selection and halo width must be static controls")
    if halo < 1 or h.ndim < 3 or h.dtype != MODEL_DTYPE or h.shape[-3] < 1:
        raise ValueError("Layer weights require FP64 layer/y/x tensors and positive halo width")
    ny, nx = h.shape[-2] - 2*halo, h.shape[-1] - 2*halo
    if ny < 1 or nx < 1:
        raise ValueError("Layer weights require a nonempty physical grid")
    if (effective_u is None) != (effective_v is None):
        raise ValueError("Selected continuity weights require both effective thicknesses")
    if effective_u is None and not may_use_default:
        raise ValueError("FROM_BT_CONT needs continuity thicknesses or explicit startup fallback")
    for name in ("bathyT", "mask2dCu", "mask2dCv"):
        value = grid[name]
        if value.shape[-2:] != h.shape[-2:] or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Layer weight metrics differ from the state")
        if torch.broadcast_shapes(h.shape[:-3], value.shape[:-2]) != h.shape[:-3]:
            raise ValueError("Layer weight metrics introduce unmatched batch axes")
    for name in ("Z_to_H", "H_subroundoff"):
        value = grid[name]
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Layer weights require matching scalar unit controls")
    for value in (effective_u, effective_v):
        if value is not None and (value.shape != h.shape or value.dtype != h.dtype or value.device != h.device):
            raise ValueError("Effective thicknesses differ from the state")

    def point(value, dy=0, dx=0, u=False):
        ys = halo + dy if u else halo - 1 + dy
        xs = halo - 1 + dx if u else halo + dx
        height, width = (ny, nx + 1) if u else (ny + 1, nx)
        return value[..., ys:ys + height, xs:xs + width]

    neglect = grid["H_subroundoff"]

    def weights(u):
        mask = point(grid["mask2dCu" if u else "mask2dCv"], u=u)
        effective = effective_u if u else effective_v
        if effective is not None:
            thickness = point(effective, u=u)
            total = torch.zeros_like(thickness[..., 0, :, :])
            for k in range(h.shape[-3]):
                total = total + thickness[..., k, :, :]
        else:
            near = point(h, u=u)
            far = point(h, dx=1 if u else 0, dy=0 if u else 1, u=u)
            depth_near = point(grid["bathyT"], u=u)
            depth_far = point(grid["bathyT"], dx=1 if u else 0, dy=0 if u else 1, u=u)
            interface = -0.5*grid["Z_to_H"]*(depth_far + depth_near)
            shallow = -grid["Z_to_H"]*torch.minimum(depth_far, depth_near)
            total = torch.zeros_like(near[..., 0, :, :])
            layers = []
            # Both interpolation and accumulation follow the native bottom-up order.
            for k in range(h.shape[-3] - 1, -1, -1):
                arithmetic = 0.5*(far[..., k, :, :] + near[..., k, :, :])
                next_interface = interface + arithmetic
                harmonic = (far[..., k, :, :]*near[..., k, :, :])/(arithmetic + neglect)
                blend = (next_interface - shallow)/(arithmetic + neglect)
                mixed = blend*arithmetic + (1.0 - blend)*harmonic
                layer = torch.where(interface >= shallow, arithmetic,
                                    torch.where(next_interface <= shallow, harmonic, mixed))
                layers.append(layer)
                total = total + layer
                interface = next_interface
            thickness = torch.stack(layers[::-1], dim=-3)
        fraction = thickness*(mask/(total + neglect)).unsqueeze(-3)
        padding = (halo - 1, halo, halo, halo) if u else (halo, halo, halo - 1, halo)
        return pad(fraction, padding)

    return {"frhatu": weights(True), "frhatv": weights(False)}


def initialize_barotropic_timestep(grid, ssh_extra, bebt, dtbt_input, coriolis_scale,
                                  restart_dtbt=None, *, halo=4):
    """Selected startup set_dtbt estimate and barotropic_init override priority.

    Require initialized file-coordinate g_prime, Boussinesq units and identity
    length/time scaling. SAL and G_BT_EXTRA are zero. No eta, pbce or BT_cont
    is present at this startup cut. Face areas contain only valid physical
    C-grid regions: (..., ny, nx+1) and (..., ny+1, nx).
    Positive DTBT input overrides a positive restart; otherwise use the source
    fraction of the stability limit. No restored value is clamped to the limit.
    Require finite inputs, nonnegative BEBT and valid source metrics outside
    numerics. Exact extrema ties do not define a classical model derivative.
    """
    if not isinstance(halo, int) or halo < 1:
        raise ValueError("Timestep halo width must be positive static metadata")
    bathy = grid["bathyT"]
    if bathy.ndim < 2 or bathy.dtype != MODEL_DTYPE:
        raise ValueError("Timestep requires a nonempty padded FP64 grid")
    ny, nx = bathy.shape[-2] - 2*halo, bathy.shape[-1] - 2*halo
    if ny < 1 or nx < 1:
        raise ValueError("Timestep requires a nonempty padded FP64 grid")
    for name in ("dy_Cu", "dx_Cv", "IareaT", "IdxCu", "IdyCv", "Coriolis2Bu"):
        value = grid[name]
        if value.shape != bathy.shape or value.dtype != bathy.dtype or value.device != bathy.device:
            raise ValueError("Timestep metrics differ from bathymetry")
    for value in (grid["Z_ref"], grid["Z_to_H"], grid["H_to_Z"], ssh_extra, bebt, dtbt_input, coriolis_scale):
        if value.ndim != 0 or value.dtype != bathy.dtype or value.device != bathy.device:
            raise ValueError("Timestep controls must be matching scalar tensors")
    if restart_dtbt is not None and (restart_dtbt.ndim != 0 or restart_dtbt.dtype != bathy.dtype or
                                     restart_dtbt.device != bathy.device):
        raise ValueError("Restart timestep must be a matching scalar tensor")
    gravity = grid["g_prime"]
    if gravity.ndim != 1 or gravity.shape[0] < 2 or gravity.dtype != bathy.dtype or gravity.device != bathy.device:
        raise ValueError("Timestep requires the initialized reduced-gravity vector")

    def point(value, dy=0, dx=0):
        return value[..., halo+dy:halo+ny+dy, halo+dx:halo+nx+dx]

    def uface(value, dx=0):
        return value[..., halo:halo+ny, halo-1+dx:halo+nx+dx]

    def vface(value, dy=0):
        return value[..., halo-1+dy:halo+ny+dy, halo:halo+nx]

    gtot = torch.zeros_like(grid["H_to_Z"])
    physical_gravity = torch.zeros_like(grid["H_to_Z"])
    for k in range(gravity.shape[0] - 1):
        gtot = gtot + grid["H_to_Z"]*gravity[k]
        physical_gravity = physical_gravity + gravity[k]
    height = grid["Z_ref"] + ssh_extra
    depth_u = torch.clamp_min(torch.maximum(uface(bathy, 1), uface(bathy)) + height, 0.0)
    depth_v = torch.clamp_min(torch.maximum(vface(bathy, 1), vface(bathy)) + height, 0.0)
    datu = (uface(grid["dy_Cu"])*grid["Z_to_H"])*depth_u
    datv = (vface(grid["dx_Cv"])*grid["Z_to_H"])*depth_v
    # Cancel reciprocal model-H conversions before AD of the physical rate.
    physical_datu = uface(grid["dy_Cu"])*depth_u
    physical_datv = vface(grid["dx_Cv"])*depth_v
    wave = ((physical_gravity*physical_datu[..., 1:]*point(grid["IdxCu"]) +
             physical_gravity*physical_datu[..., :-1]*point(grid["IdxCu"], dx=-1)) +
            (physical_gravity*physical_datv[..., 1:, :]*point(grid["IdyCv"]) +
             physical_gravity*physical_datv[..., :-1, :]*point(grid["IdyCv"], dy=-1)))
    rotation = ((point(grid["Coriolis2Bu"]) + point(grid["Coriolis2Bu"], -1, -1)) +
                (point(grid["Coriolis2Bu"], dx=-1) + point(grid["Coriolis2Bu"], dy=-1)))
    inverse_dt2 = (.5*(1.0 + 2.0*bebt))*(point(grid["IareaT"])*wave + rotation*coriolis_scale**2)
    huge = torch.full_like(inverse_dt2, 1e38)
    positive = inverse_dt2 > 0.0
    safe_rate = torch.where(positive, inverse_dt2, torch.ones_like(inverse_dt2))
    local_dt2 = torch.where(positive, 1.0/safe_rate, huge)
    dtbt_max = torch.sqrt(torch.minimum(local_dt2, huge).amin(dim=(-2, -1)))
    fraction = torch.where(dtbt_input < 0.0, -dtbt_input, torch.full_like(dtbt_input, .98))
    estimate = fraction*dtbt_max
    restored = torch.full_like(dtbt_input, -1.0) if restart_dtbt is None else restart_dtbt
    dtbt = torch.where(dtbt_input > 0.0, dtbt_input, torch.where(restored > 0.0, restored, estimate))
    return {"Datu": datu, "Datv": datv, "gtot_estimate": gtot, "dtbt_fraction": fraction,
            "dtbt_max": dtbt_max, "dtbt_estimate": estimate, "dtbt": dtbt}


def initialize_barotropic_averages(h, u, v, grid, ubtav=None, vbtav=None, *, halo=4):
    """Selected barotropic_init average pair and BT_NONLIN_STRESS=False constants.

    Require initialized Boussinesq grid units, h halos and primary u/v halos.
    None means a restart field is missing; field availability is static metadata.
    Missing either average recomputes both through the source startup fallback.
    Preserve both restored averages otherwise. Exchange their directional C-grid
    halos after selection. Gradual BT ICs and open boundaries are not selected.
    All six outputs have complete nonsymmetric allocations, including zeros
    outside the source-computed region for weights and inverse depths.
    Require positive depths at active velocity masks outside these numerics.
    """
    if not isinstance(halo, int) or halo < 1 or h.ndim < 3 or h.shape[-3] < 1 or h.dtype != MODEL_DTYPE:
        raise ValueError("Barotropic averages require padded FP64 layer/y/x tensors")
    if any(value.shape != h.shape or value.dtype != h.dtype or value.device != h.device for value in (u, v)):
        raise ValueError("Barotropic primary tensors differ")
    ny, nx = h.shape[-2] - 2*halo, h.shape[-1] - 2*halo
    if ny <= halo or nx <= 2*halo or nx % 2:
        raise ValueError("Barotropic averages require a valid global tripolar grid")
    surface_shape = h.shape[:-3] + h.shape[-2:]
    for value in (ubtav, vbtav):
        if value is not None and (value.shape != surface_shape or value.dtype != h.dtype or value.device != h.device):
            raise ValueError("Barotropic restart average differs from the primary state")
    for name in ("bathyT", "mask2dCu", "mask2dCv"):
        value = grid[name]
        if value.shape[-2:] != h.shape[-2:] or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Barotropic grid differs from the primary state")
    for name in ("Z_ref", "Z_to_H", "H_subroundoff"):
        value = grid[name]
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Barotropic grid units must be matching scalar tensors")

    def face(value, zonal, shift=0):
        ys = halo if zonal else halo-1+shift
        xs = halo-1+shift if zonal else halo
        height, width = (ny, nx+1) if zonal else (ny+1, nx)
        return value[..., ys:ys+height, xs:xs+width]

    def allocated(value, zonal):
        return pad(value, (halo-1, halo, halo, halo) if zonal else (halo, halo, halo-1, halo))

    if ubtav is None or vbtav is None:
        weights = barotropic_layer_weights(h, grid, may_use_default=True, halo=halo)
        averages = []
        for zonal, name, velocity in ((True, "frhatu", u), (False, "frhatv", v)):
            product_weights, speed = face(weights[name], zonal), face(velocity, zonal)
            average = torch.zeros_like(speed[..., 0, :, :])
            for k in range(h.shape[-3]):
                average = average + product_weights[..., k, :, :]*speed[..., k, :, :]
            averages.append(allocated(average, zonal))
        ubtav, vbtav = averages
    else:
        weights = {"frhatu": torch.zeros_like(h), "frhatv": torch.zeros_like(h)}
    ubtav, vbtav = tripolar_vector_halos(ubtav, vbtav, halo=halo)

    inverse_depths = {}
    for zonal, name, mask_name in ((True, "IDatu", "mask2dCu"), (False, "IDatv", "mask2dCv")):
        mask = face(grid[mask_name], zonal)
        active = mask > 0.0
        depth = grid["Z_to_H"]*((face(grid["bathyT"], zonal, 1) +
                                 face(grid["bathyT"], zonal)) + 2.0*grid["Z_ref"])
        safe_depth = torch.where(active, depth, torch.ones_like(depth))
        inverse = torch.where(active, (mask*2.0)/safe_depth, torch.zeros_like(depth))
        inverse_depths[name] = allocated(inverse, zonal)
    return {**weights, "ubtav": ubtav, "vbtav": vbtav, **inverse_depths}


def initialize_barotropic_static(grid, coriolis_scale, *, halo=4):
    """Selected persistent barotropic_init state on the symmetric BT domain.

    Require equal ocean/barotropic halo widths, initialized Boussinesq units,
    LINEARIZED_BT_CORIOLIS=True and MASK_COASTAL_PRESSURE_FORCE=False.
    Open boundaries and linear wave drag are not selected. The correction
    bound is allocated but remains zero with USE_BT_CONT_TYPE and
    BT_CONT_CORR_BOUNDS both true. Exact clipping ties lack classical AD.
    Return complete symmetric allocations; C/B grids retain extra faces.
    """
    bathy = grid["bathyT"]
    if not isinstance(halo, int) or halo < 1 or bathy.ndim < 2 or bathy.dtype != MODEL_DTYPE:
        raise ValueError("Barotropic static state requires padded FP64 geometry")
    ny, nx = bathy.shape[-2]-2*halo, bathy.shape[-1]-2*halo
    if ny <= halo or nx <= 2*halo or nx % 2:
        raise ValueError("Barotropic static state requires a valid global tripolar grid")
    for name in ("areaT", "IareaT", "mask2dT", "CoriolisBu", "IdxCu", "IdyCv", "dy_Cu", "dx_Cv", "OBCmaskCu", "OBCmaskCv"):
        value = grid[name]
        if value.shape != bathy.shape or value.dtype != bathy.dtype or value.device != bathy.device:
            raise ValueError("Barotropic static grid fields differ")
    for value in (grid["Z_ref"], grid["Z_to_H"], grid["H_subroundoff"], coriolis_scale):
        if value.ndim != 0 or value.dtype != bathy.dtype or value.device != bathy.device:
            raise ValueError("Barotropic static controls must be matching scalar tensors")

    def corner(value, dy=0, dx=0):
        return value[..., halo-1+dy:halo+ny+dy, halo-1+dx:halo+nx+dx]

    def uface(value, dx=0):
        return value[..., halo:halo+ny, halo-1+dx:halo+nx+dx]

    def vface(value, dy=0):
        return value[..., halo-1+dy:halo+ny+dy, halo:halo+nx]

    def padded(value):
        return pad(value, (halo, halo, halo, halo))

    static = {}
    for name in ("IareaT", "bathyT"):
        static[name] = tripolar_scalar_halos(grid[name], halo=halo, symmetric=True)
    static["IareaT_OBCmask"] = static["IareaT"]
    for a, b in (("IdxCu", "IdyCv"), ("dy_Cu", "dx_Cv")):
        # The nonsymmetric source buffers lack the symmetric western/southern cell.
        static[a], static[b] = tripolar_vector_halos(pad(grid[a], (1, 0, 0, 0)),
            pad(grid[b], (0, 0, 1, 0)), halo=halo, scalar_pair=True, symmetric=True)
    # MOM6 copies G%OBCmaskCu/Cv (0 at land faces) and passes them like IdxCu/IdyCv (MOM_barotropic.F90
    # barotropic_init, NOAA-EMC/MOM6 f21e9ea65); the Coriolis f_4 weights multiply by them.
    static["OBCmask_u"], static["OBCmask_v"] = tripolar_vector_halos(pad(grid["OBCmaskCu"], (1, 0, 0, 0)),
        pad(grid["OBCmaskCv"], (0, 0, 1, 0)), halo=halo, scalar_pair=True, symmetric=True)
    static["ua_polarity"], static["va_polarity"] = tripolar_vector_halos(
        torch.ones_like(bathy), torch.ones_like(bathy), halo=halo, stagger="A")

    z = grid["Z_ref"]
    zero = torch.zeros_like(z)
    depth_u = .5*(torch.maximum(z+uface(bathy, 1), zero) + torch.maximum(z+uface(bathy), zero))*grid["Z_to_H"]
    depth_v = .5*(torch.maximum(z+vface(bathy, 1), zero) + torch.maximum(z+vface(bathy), zero))*grid["Z_to_H"]
    static["D_u_Cor"], static["D_v_Cor"] = tripolar_vector_halos(padded(depth_u), padded(depth_v),
        halo=halo, scalar_pair=True, symmetric=True)
    a00, a11 = corner(grid["areaT"]), corner(grid["areaT"], 1, 1)
    a10, a01 = corner(grid["areaT"], dx=1), corner(grid["areaT"], dy=1)
    d00, d11 = torch.maximum(z+corner(bathy), zero), torch.maximum(z+corner(bathy, 1, 1), zero)
    d10, d01 = torch.maximum(z+corner(bathy, dx=1), zero), torch.maximum(z+corner(bathy, dy=1), zero)
    mask = grid["mask2dT"]
    active = ((corner(mask) + corner(mask, dy=1)) + corner(mask, dx=1)) + corner(mask, 1, 1) > 0.
    area_sum = (a00+a11) + (a10+a01)
    volume = (a00*d00+a11*d11) + (a10*d10+a01*d01)
    denominator = grid["Z_to_H"]*torch.maximum(volume, grid["H_subroundoff"])
    safe = torch.where(active, denominator, torch.ones_like(denominator))
    pv = torch.where(active, (.25*(coriolis_scale*corner(grid["CoriolisBu"])))*area_sum/safe, torch.zeros_like(volume))
    static["q_D"] = tripolar_scalar_halos(padded(pv), halo=halo, position="corner", symmetric=True)
    static["eta_cor"] = torch.zeros_like(bathy)
    static["eta_cor_bound"] = torch.zeros_like(bathy)
    return static
