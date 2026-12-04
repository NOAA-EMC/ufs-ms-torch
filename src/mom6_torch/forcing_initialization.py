"""Selected numerical NUOPC surface-forcing constructor with file-based tides.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
MOM_surface_forcing_nuopc.surface_forcing_init. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad


DEFAULTS = {
    "RHO_0": 1035., "LATENT_HEAT_FUSION": 333580., "LATENT_HEAT_VAPORIZATION": 2500000.,
    "MAX_P_SURF": -1., "ICE_SALT_CONCENTRATION": .005, "WIND_STRESS_MULTIPLIER": 1.,
    "CD_TIDES": 1e-4, "GUST_CONST": 0., "G_EARTH": 9.8,
    "SEA_ICE_MEAN_DENSITY": 900., "SEA_ICE_VISCOSITY": 1e9, "SEA_ICE_RIGID_MASS": 1000.,
    "UTIDE": 0.,
}
NAMES = {
    "RHO_0": "Rho0", "LATENT_HEAT_FUSION": "latent_heat_fusion",
    "LATENT_HEAT_VAPORIZATION": "latent_heat_vapor", "MAX_P_SURF": "max_p_surf",
    "ICE_SALT_CONCENTRATION": "ice_salt_concentration", "WIND_STRESS_MULTIPLIER": "wind_stress_multiplier",
    "CD_TIDES": "cd_tides", "GUST_CONST": "gust_const", "G_EARTH": "g_Earth",
    "SEA_ICE_MEAN_DENSITY": "density_sea_ice", "SEA_ICE_VISCOSITY": "Kv_sea_ice",
    "SEA_ICE_RIGID_MASS": "rigid_sea_ice_mass",
}
FLAGS = {
    "ENABLE_THERMODYNAMICS": ("use_temperature", True),
    "USE_LIMITED_PATM_SSH": ("use_limited_P_SSH", True), "USE_CFC_CAP": ("use_CFC", False),
    "USE_MARBL_TRACERS": ("use_marbl_tracers", False), "ENTHALPY_FROM_COUPLER": ("enthalpy_cpl", False),
    "ADJUST_NET_SRESTORE_TO_ZERO": ("adjust_net_srestore_to_zero", False),
    "ADJUST_NET_SRESTORE_BY_SCALING": ("adjust_net_srestore_by_scaling", False),
    "ADJUST_NET_FRESH_WATER_TO_ZERO": ("adjust_net_fresh_water_to_zero", False),
    "ADJUST_NET_FRESH_WATER_BY_SCALING": ("adjust_net_fresh_water_by_scaling", False),
    "READ_TIDEAMP": ("read_tideamp", True), "READ_GUST_2D": ("read_gust_2d", False),
    "USTAR_GUSTLESS_BUG": ("ustar_gustless_bug", False), "USE_RIGID_SEA_ICE": ("rigid_sea_ice", True),
    "ALLOW_FLUX_ADJUSTMENTS": ("allow_flux_adjustments", False),
    "LIQUID_RUNOFF_FROM_DATA": ("liquid_runoff_from_data", True),
}
PARAMETERS = {**{name: value for name, (_, value) in FLAGS.items()}, "WIND_STAGGER": "A",
              "RESTORE_SALINITY": False, "RESTORE_TEMPERATURE": False,
              "ALLOW_ICEBERG_FLUX_DIAGNOSTICS": False, "ALLOW_GLC_RUNOFF_DIAGNOSTICS": False}
SETTINGS = {**{name: value for name, value in FLAGS.values()}, "wind_stagger": "A"}
# MOM6 source defaults (mom_surface_forcing_nuopc.F90:surface_forcing_init) for absent keys.
SOURCE_DEFAULTS = {**{name: False for name in FLAGS}, "ENABLE_THERMODYNAMICS": True,
                   "USE_LIMITED_PATM_SSH": True, "WIND_STAGGER": "C", "RESTORE_SALINITY": False,
                   "RESTORE_TEMPERATURE": False, "ALLOW_ICEBERG_FLUX_DIAGNOSTICS": False,
                   "ALLOW_GLC_RUNOFF_DIAGNOSTICS": False}
# Implemented alternatives to the selected value (mx900: MOM_input_900 defaults).
ALTERNATIVES = {"READ_TIDEAMP": (False,), "USE_RIGID_SEA_ICE": (False,), "LIQUID_RUNOFF_FROM_DATA": (False,)}


def initialize_forcing(grid, tidal_amplitude, floating_controls=None, parameters=None, *, halo=4):
    """Initialize selected defined numerical state with identity dimensional units.

    Supply padded FP64 mask2dT and matching physical (...,y,x) tideamp from
    offline file loading. File reads leave zero halos; this constructor does not
    exchange tides. TKE_tidal uses mask2dT, but ustar_tidal does not.
    Scalar overrides use physical units. Omitted density/gravity use source
    parameter defaults, not live grid values. CD_TIDES must be positive for
    classical AD. Validate numerical admissibility outside this function.
    Selected runoff metadata remains True; host data_override/time/diagnostic/
    restart/user handles and undefined inactive members are not represented.
    This initializes numerical state, not runoff values or complete ocean state.
    """
    floating_controls = {} if floating_controls is None else floating_controls
    parameters = {} if parameters is None else parameters
    if set(parameters)-set(PARAMETERS):
        raise NotImplementedError("Unselected forcing constructor parameter")
    for name, value in parameters.items():
        if type(value) is not type(PARAMETERS[name]):
            raise TypeError("Forcing selectors require static Python metadata")
        if value != PARAMETERS[name] and value not in ALTERNATIVES.get(name, ()):
            raise NotImplementedError("Unselected forcing constructor branch")
    if type(halo) is not int or halo < 1:
        raise ValueError("Forcing halo requires a positive static integer")
    if set(floating_controls)-set(DEFAULTS):
        raise ValueError("Unknown floating forcing control")
    mask = grid["mask2dT"]
    if not isinstance(mask, torch.Tensor) or mask.ndim < 2 or min(mask.shape[-2:]) <= 2*halo:
        raise ValueError("Forcing grid has no physical cells")
    physical = (*mask.shape[:-2], mask.shape[-2]-2*halo, mask.shape[-1]-2*halo)
    settings = dict(SETTINGS)
    settings.update({FLAGS[name][0]: value for name, value in parameters.items() if name in FLAGS})
    if settings["read_tideamp"] != (tidal_amplitude is not None):
        raise ValueError("Supply the file tidal amplitude exactly when READ_TIDEAMP is selected")
    if tidal_amplitude is not None and (not isinstance(tidal_amplitude, torch.Tensor) or tidal_amplitude.shape != physical):
        raise ValueError("Tidal amplitude must match physical grid cells")
    floating = {name: floating_controls.get(name, mask.new_full((), value)) for name, value in DEFAULTS.items()}
    if any(not isinstance(value, torch.Tensor) or value.ndim != 0 for value in floating.values()):
        raise ValueError("Forcing controls require scalar tensors")
    if any(value.dtype != MODEL_DTYPE or value.device != mask.device
           for value in (mask, *([] if tidal_amplitude is None else [tidal_amplitude]), *floating.values())):
        raise TypeError("Forcing initialization requires matching FP64 tensors")
    if tidal_amplitude is not None:
        tide = pad(tidal_amplitude, (halo, halo, halo, halo))
        fields = {"TKE_tidal": mask*floating["RHO_0"]*floating["CD_TIDES"]*((tide*tide)*tide),
                  "ustar_tidal": torch.sqrt(floating["CD_TIDES"])*tide}
        utide = mask.new_zeros(())
    else:
        # mom_surface_forcing_nuopc.F90:1436-1441: constant UTIDE on the full allocation, unmasked.
        utide = floating["UTIDE"]
        tide = torch.zeros_like(mask)+utide
        fields = {"TKE_tidal": floating["RHO_0"]*floating["CD_TIDES"]*((tide*tide)*tide),
                  "ustar_tidal": torch.sqrt(floating["CD_TIDES"])*tide}
    controls = {NAMES[name]: value.clone() for name, value in floating.items() if name in NAMES}
    controls.update(area_surf=mask.new_full((), -1.), utide=utide.clone())
    return {"fields": fields, "controls": controls, "settings": settings}
