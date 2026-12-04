"""Selected three-band wave initialization from the ocean grid and parameters.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
MOM_wave_interface_init, set_LF17_wave_params and waves_register_restarts.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .surface_waves import SETTINGS as CONSUMER_SETTINGS


DEFAULTS = {
    "LA_DEPTH_RATIO": .04, "LA_DEPTH_MIN": .1, "VISCOSITY_AIR": 1e-6,
    "VON_KARMAN_WAVES": .4, "RHO_AIR": 1.225, "WAVE_HEIGHT_SCALE_FACTOR": .0246,
    "CHARNOCK_MIN": .028, "CHARNOCK_SLOPE_U10": .0017,
    "CHARNOCK_0_WIND_INTERCEPT": -.005, "SURFBAND_MIN_THICK_AVG": .1,
    "MIN_LANGMUIR": .05, "LANGMUIR_STOKES_BACKGROUND": 1e-10,
}
PARAMETERS = {
    "USE_WAVES": True, "USE_LA_LI2016": True, "WAVE_METHOD": "SURFACE_BANDS",
    "SURFBAND_SOURCE": "COUPLER", "STK_BAND_COUPLER": 3,
    "WAVE_INTERFACE_ANSWER_DATE": 20230101,
    **{name: False for name in ("LAGRANGIAN_MIXING", "STOKES_MIXING", "CORIOLIS_STOKES",
       "STOKES_VF", "PASSIVE_STOKES_VF", "STOKES_PGF", "ROBUST_STOKES_PGF",
       "PASSIVE_STOKES_PGF", "STOKES_DDT", "PASSIVE_STOKES_DDT",
       "LA_MISALIGNMENT", "LA_MISALIGNMENT_BUG")},
}
SETTINGS = {
    **CONSUMER_SETTINGS, "UseWaves": True, "DataOver_initialized": False,
    **{name: False for name in ("LagrangianMixing", "StokesMixing", "CoriolisStokes",
       "Stokes_VF", "Passive_Stokes_VF", "Stokes_PGF", "robust_Stokes_PGF",
       "Passive_Stokes_PGF", "Passive_Stokes_DDT", "LA_Misalignment", "LA_misalign_bug")},
}
NAMES = {
    "LA_DEPTH_RATIO": "LA_FracHBL", "LA_DEPTH_MIN": "LA_HBL_min", "VISCOSITY_AIR": "nu_air",
    "VON_KARMAN_WAVES": "vonKar", "RHO_AIR": "rho_air", "WAVE_HEIGHT_SCALE_FACTOR": "SWH_from_u10sq",
    "CHARNOCK_MIN": "Charnock_min", "CHARNOCK_SLOPE_U10": "Charnock_slope_U10",
    "CHARNOCK_0_WIND_INTERCEPT": "Charnock_intercept", "SURFBAND_MIN_THICK_AVG": "Stokes_min_thick_avg",
    "MIN_LANGMUIR": "La_min", "LANGMUIR_STOKES_BACKGROUND": "La_Stk_backgnd",
}


def initialize_waves(grid, floating_controls=None, parameters=None, *, nk, halo=4):
    """Construct the selected nonsymmetric global wave state with identity units.

    Supply scalar physical-unit FP64 controls and an optional (3,) physical
    SURFBAND_WAVENUMBERS tensor. Omitted wavenumbers use the source's .12566,
    not the application's explicit three distinct values. Omitted RHO_SFC_WAVES
    uses live grid Rho0. USE_LA_LI2016 initializes the LF17 controls before the
    selected SURFACE_BANDS branch. STOKES_DDT=False registers no wave restart
    arrays. Host time/diagnostic handles and undefined inactive members are absent.
    Units, nk, halo and selectors are static choices, not live tensor decisions.
    """
    floating_controls = {} if floating_controls is None else floating_controls
    parameters = {} if parameters is None else parameters
    if set(parameters)-set(PARAMETERS):
        raise NotImplementedError("Unselected wave constructor parameter")
    for name, value in parameters.items():
        if type(value) is not type(PARAMETERS[name]):
            raise TypeError("Wave selectors require static Python metadata")
        if value != PARAMETERS[name]:
            raise NotImplementedError("Unselected wave constructor branch")
    if type(nk) is not int or nk < 1 or type(halo) is not int or halo < 2:
        raise ValueError("Wave layer and halo counts require positive static integers")
    if set(floating_controls)-set(DEFAULTS)-{"RHO_SFC_WAVES", "SURFBAND_WAVENUMBERS"}:
        raise ValueError("Unknown floating wave control")
    plane, gravity, density = grid["dxT"], grid["g_Earth_Z_T2"], grid["Rho0"]
    if plane.ndim < 2 or min(plane.shape[-2:]) <= 2*halo:
        raise ValueError("Wave grid has no physical cells")
    floating = {name: floating_controls.get(name, torch.full_like(gravity, value))
                for name, value in DEFAULTS.items()}
    floating["RHO_SFC_WAVES"] = floating_controls.get("RHO_SFC_WAVES", density)
    bands = floating_controls.get("SURFBAND_WAVENUMBERS", gravity.new_full((3,), .12566))
    scalars = (gravity, density, *floating.values())
    if any(not isinstance(value, torch.Tensor) or value.ndim != 0 for value in scalars):
        raise ValueError("Wave numerical controls require scalar tensors")
    if not isinstance(bands, torch.Tensor) or bands.shape != (3,):
        raise ValueError("Wave initialization requires three wavenumbers")
    if any(value.dtype != MODEL_DTYPE or value.device != plane.device for value in (plane, *scalars, bands)):
        raise TypeError("Wave initialization requires matching FP64 tensors")
    padded = plane.shape
    physical = (*padded[:-2], padded[-2]-2*halo, padded[-1]-2*halo)
    fields = {name: plane.new_zeros((*padded[:-2], 3, *padded[-2:])) for name in ("STKx0", "STKy0")}
    fields.update({name: plane.new_zeros((*physical[:-2], 3, *physical[-2:]))
                   for name in ("UStk_Hb", "VStk_Hb")})
    fields.update({name: plane.new_zeros(physical) for name in ("Omega_w2x", "La_turb")})
    fields.update({name: plane.new_zeros((*padded[:-2], nk, *padded[-2:])) for name in ("Us_x", "Us_y")})
    fields.update({name: torch.zeros_like(plane) for name in ("Us0_x", "Us0_y")})
    controls = {NAMES[name]: floating[name].clone() for name in DEFAULTS}
    controls.update(g_Earth=gravity.clone(), I_g_Earth=1./gravity,
                    rho_ocn=floating["RHO_SFC_WAVES"].clone(), WaveNum_Cen=bands.clone())
    return {"fields": fields, "controls": controls, "settings": dict(SETTINGS),
            "units": {"Z_to_L": torch.ones_like(gravity)}}
