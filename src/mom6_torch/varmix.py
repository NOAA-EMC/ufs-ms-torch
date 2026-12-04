"""Selected persistent VarMix updates using the canonical tensor producers.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_lateral_mixing_coeffs.F90:calc_resoln_function/calc_slope_functions.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .resolution import calculate_resolution
from .slope_functions import stored_slope_functions
from .varmix_initialization import SETTINGS, selected_power

_POWERS = ("Res_fn_power_khth", "Res_fn_power_visc")


def _selected(state):
    settings = state["settings"]
    expected = {n: v for n, v in SETTINGS.items() if n not in _POWERS}
    if any(type(settings.get(name)) is not type(value) or settings[name] != value for name, value in expected.items()) or \
            not all(selected_power(settings.get(n)) for n in _POWERS):
        raise NotImplementedError("Unselected VarMix consumer settings")
    wave = state["wave_speed"]["settings"]
    if any(type(wave.get(name)) is not bool or wave[name] != value for name, value in
           (("initialized", True), ("use_ebt_mode", False))) or type(wave.get("better_cg1_est")) is not bool:
        raise NotImplementedError("Unselected VarMix first-mode settings")


def calculate_varmix_resolution(h, temperature, salinity, grid, state, *, halo=4):
    """Update initialized VarMix resolution state before the dynamics call.

    Consume initialize_varmix state and FP64 (...,layer,y,x) physical fields.
    Identity length/time units, WRIGHT_FULL, no EBT/SQG, powers 2 or >= 100 and the old
    wave estimate are selected. Nonresolution arrays, controls and settings
    retain their input values. No host diagnostics or pass objects are returned.
    Derivatives through the wave-speed and resolution functions are not claimed.
    """
    _selected(state)
    controls = state["controls"]
    fields = calculate_resolution(h, temperature, salinity, grid, state["fields"],
                                  controls["Res_coef_visc"], controls["Res_coef_khth"],
                                  torch.ones_like(grid["g_Earth"]), state["wave_speed"]["controls"]["min_speed2"],
                                  halo=halo, min_speed_is_squared=True,
                                  better_estimate=state["wave_speed"]["settings"]["better_cg1_est"],
                                  tolerance=state["wave_speed"]["controls"]["wave_speed_tol"],
                                  powers=tuple(state["settings"][n] for n in ("Res_fn_power_visc", "Res_fn_power_khth")))
    return {**state, "fields": fields}


def calculate_varmix_slopes(h, temperature, salinity, grid, state, dt, *, surface_pressure=None, halo=4):
    """Update stored slopes/SN while preserving the other VarMix histories.

    Consume initialize_varmix state and FP64 (...,layer,y,x) fields with live
    dynamics dt. Source routines preserve slope endpoints/unwritten regions
    and clear SN allocations. Return updated state and transient N2 diagnostics.
    No resolution update, thickness diffusion or complete ocean step occurs.
    """
    _selected(state)
    controls, fields = state["controls"], state["fields"]
    result = stored_slope_functions(h, temperature, salinity, grid, dt, controls["kappa_smooth"],
                                   controls["Visbeck_S_max"], surface_pressure=surface_pressure,
                                   slope_x=fields["slope_x"], slope_y=fields["slope_y"], halo=halo)
    updated = {**fields, **{name: result[name] for name in ("slope_x", "slope_y", "SN_u", "SN_v")}}
    return {"state": {**state, "fields": updated}, "diagnostics": {name: result[name] for name in ("N2_u", "N2_v")}}
