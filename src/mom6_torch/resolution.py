"""Selected power-two or step (power >= 100), noninterpolated MOM6 resolution calculation.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_lateral_mixing_coeffs.F90:calc_resoln_function. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from . import wet_columns
from .precision import MODEL_DTYPE

from .halo import tripolar_scalar_halos
from .wave_speed import first_baroclinic_wave_speed
from .resolution_configuration import FIELDS, ZERO_FIELDS


def selected_resolution_functions(cg1, state, visc_coefficient, kh_coefficient, *, halo=4, powers=(2, 2)):
    """Update Rd/dx and h/q/u/v resolution functions from exchanged cg1.

    Supply matching FP64 nonsymmetric (...,y,x) allocations and scalar tensor
    coefficients. Metric denominators must be positive on the source footprint.
    powers = (visc, khth) are static: 2 gives dx/(dx+(c*cg1)**2); >= 100 gives the source step
    function, 0 where (c*cg1)**2 > dx and 1 elsewhere (MOM_lateral_mixing_coeffs.F90:416-434, 452-472).
    INTERPOLATE_RES_FN=False, without EBT/SQG structure.
    Preserve histories outside the source writes. No diagnostic I/O is implemented.
    """
    if any(type(p) is not int or not (p == 2 or p >= 100) for p in powers) or len(powers) != 2:
        raise NotImplementedError("Unselected resolution-function power")
    if not isinstance(halo, int) or isinstance(halo, bool) or halo < 2 or cg1.ndim < 2:
        raise ValueError("Resolution calculation requires plane fields and a static halo")
    if cg1.dtype != MODEL_DTYPE:
        raise TypeError("Resolution calculation requires float64")
    if min(cg1.shape[-2:]) <= 2*halo:
        raise ValueError("Resolution grid is empty")
    for name in (*FIELDS, *ZERO_FIELDS):
        value = state[name]
        if value.shape != cg1.shape or value.dtype != cg1.dtype or value.device != cg1.device:
            raise ValueError("Resolution allocations differ")
    for coefficient in (visc_coefficient, kh_coefficient):
        if coefficient.ndim != 0 or coefficient.dtype != cg1.dtype or coefficient.device != cg1.device:
            raise ValueError("Resolution coefficients require matching scalar tensors")
    ny, nx = cg1.shape[-2:]
    result = dict(state)
    result["cg1"] = cg1
    for point in ("h", "q", "u", "v"):
        y0 = halo-1 if point in ("h", "q", "v") else halo
        x0 = halo-1 if point in ("h", "q", "u") else halo
        y1 = ny-halo+1 if point == "h" else ny-halo
        x1 = nx-halo+1 if point == "h" else nx-halo

        def at(dy=0, dx=0):
            return cg1[..., y0+dy:y1+dy, x0+dx:x1+dx]

        if point == "h":
            speed = at()
        elif point == "q":
            speed = .25*((at()+at(1, 1))+(at(0, 1)+at(1, 0)))
        elif point == "u":
            speed = .5*(at()+at(0, 1))
        else:
            speed = .5*(at()+at(1, 0))
        region = (..., slice(y0, y1), slice(x0, x1))
        denominator = state["f2_dx2_"+point][region]+speed*state["beta_dx2_"+point][region]
        if point == "h":
            radius = state["Rd_dx_h"].clone()
            radius[region] = speed/torch.sqrt(denominator)
            result["Rd_dx_h"] = radius
        coefficient = visc_coefficient if point in ("h", "q") else kh_coefficient
        power = powers[0] if point in ("h", "q") else powers[1]
        value = state["Res_fn_"+point].clone()
        if power == 2:
            value[region] = denominator/(denominator+(coefficient*speed).square())
        else:
            value[region] = torch.where((coefficient*speed).square() > denominator,
                                        torch.zeros_like(denominator), torch.ones_like(denominator))
        result["Res_fn_"+point] = value
    return result


def calculate_resolution(h, temperature, salinity, grid, state, visc_coefficient,
                         kh_coefficient, m_s_to_l_t, min_speed, *, halo=4, min_speed_is_squared=False,
                         better_estimate=False, tolerance=None, powers=(2, 2)):
    """Compose first-baroclinic wave speed, global halo exchange and functions.

    Supply FP64 (...,layer,y,x) state, initialized nonsymmetric grid and raw
    resolution allocations. This selects identity length/time units and no
    modal/SQG structure. It does not close complete VarMix/ocean initialization.
    Derivatives through the wave-speed estimate are not claimed.
    A static min_speed_is_squared flag consumes the native constructor's floor.
    """
    if h.ndim < 3 or temperature.shape != h.shape or salinity.shape != h.shape:
        raise ValueError("Resolution state requires matching layer/y/x tensors")
    if h.shape[:-3]+h.shape[-2:] != state["cg1"].shape:
        raise ValueError("Resolution state and grid planes differ")
    physical = (..., slice(halo, -halo), slice(halo, -halo))
    controls = (grid["H_to_Z"], grid["H_to_RZ"], grid["g_Earth"], grid["Rho0"], m_s_to_l_t, min_speed)
    options = dict(min_speed_is_squared=min_speed_is_squared, better_estimate=better_estimate, tolerance=tolerance)
    cg1 = state["cg1"].clone()
    if wet_columns.enabled(h, temperature, salinity) and grid["mask2dT"].ndim == 2 and h.ndim == 3:
        # Wet-column gathers (wet_columns): a dry column's speed is zero, as the full-plane solve returns.
        ny, nx = h.shape[-2:]
        parts = [(index, real, first_baroclinic_wave_speed(
                     *(wet_columns.gather(x, index) for x in (h, temperature, salinity)),
                     wet_columns.gather(grid["mask2dT"], index), *controls, **options))
                 for index, real in wet_columns.chunks(grid["mask2dT"], (halo, ny-halo), (halo, nx-halo), ny*nx)]
        cg1[physical] = 0.0
        cg1 = wet_columns.scatter(cg1, parts)
    else:
        columns = tuple(value[physical].movedim(-3, -1) for value in (h, temperature, salinity))
        cg1[physical] = first_baroclinic_wave_speed(*columns, grid["mask2dT"][physical], *controls, **options)
    cg1 = tripolar_scalar_halos(cg1, halo=halo)
    return selected_resolution_functions(cg1, state, visc_coefficient, kh_coefficient, halo=halo, powers=powers)
