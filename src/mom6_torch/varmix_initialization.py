"""Selected VarMix allocations and numerical controls from raw ocean grids.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_lateral_mixing_coeffs.F90:VarMix_init. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .resolution_configuration import initialize_resolution_metrics


DEFAULTS = {
    "VERY_SMALL_FREQUENCY": 1e-17, "KH_RES_SCALE_COEF": 1.,
    "VISBECK_L_SCALE": 0., "VISBECK_MAX_SLOPE": 0., "KD_SMOOTH": 1e-6,
    "MIN_DZ_FOR_SLOPE_N2": 1., "SQG_EXPO": 1.,
    "INTERNAL_WAVE_SPEED_MIN": 0., "INTERNAL_WAVE_SPEED_TOL": .001,
}
STATIC_DEFAULTS = {
    "GILL_EQUATORIAL_LD": True, "INTERPOLATED_SQG_STRUCTURE": True,
    "FULL_DEPTH_EADY_GROWTH_RATE": False, "ENABLE_BUGS_BY_DEFAULT": True,
    "INTERNAL_WAVE_SPEED_BETTER_EST": True,
    "DEBUG": False, "VARMIX_KTOP": 2, "DEFAULT_ANSWER_DATE": 99991231,
    "KH_RES_FN_POWER": 2,
}
# Resolution-function powers with a selected implementation: 2, or >= 100 (a step function).
def selected_power(power):
    return type(power) is int and (power == 2 or power >= 100)
SETTINGS = {
    "initialized": True, "use_variable_mixing": True, "Resoln_scaling_used": True,
    "Resoln_scaled_Kh": True, "Resoln_scaled_KhTh": True, "Depth_scaled_KhTh": False,
    "Resoln_scaled_KhTr": False, "interpolate_Res_fn": False, "use_stored_slopes": True,
    "Resoln_use_ebt": False, "khth_use_ebt_struct": False, "kdgl90_use_ebt_struct": False,
    "kdgl90_use_sqg_struct": False, "khth_use_sqg_struct": False, "khtr_use_ebt_struct": False,
    "khtr_use_sqg_struct": False, "calculate_cg1": True, "calculate_Rd_dx": True,
    "calculate_res_fns": True, "calculate_depth_fns": False, "calculate_Eady_growth_rate": True,
    "use_stanley_iso": False, "use_simpler_Eady_growth_rate": False,
    "BS_use_sqg_struct": False, "use_Visbeck": False, "use_QG_Leith_GM": False,
    "Res_fn_power_khth": 2, "Res_fn_power_visc": 2,
}


def initialize_varmix(grid, floating_controls=None, parameters=None, *, nk, halo=4):
    """Return selected initial fields, defined controls and wave-speed settings.

    Select USE_MEKE, stored slopes, old Eady rates, positive KHTR_SLOPE_CFF,
    resolution-scaled Kh/KhTh, powers two or >= 100 (step), and the old wave-speed estimate.
    No EBT, SQG, Stanley, depth scaling, Leith or diagnostic-only allocations.
    Validate those allocation choices outside numerics. Identity dimensional
    length/time units and Boussinesq vertical units match initialization.py.
    Floating overrides are physical-unit scalar FP64 tensors on the grid device.
    nk/halo and parameters are static metadata, never tensor-value branches.
    Undefined inactive native members and host diagnostic/pass handles are absent.
    The inactive EBT remap state is not part of this first-mode constructor API.
    No classical derivative at the signed Visbeck length-scale boundary is claimed.
    """
    floating_controls = {} if floating_controls is None else floating_controls
    parameters = {} if parameters is None else parameters
    extra = {"MIXING_COEFS_OBC_BUG", "REMAPPING_ANSWER_DATE", "VISC_RES_FN_POWER"}
    if set(parameters)-set(STATIC_DEFAULTS)-extra:
        raise NotImplementedError("Unselected VarMix constructor option")
    integer_options = {"VARMIX_KTOP", "DEFAULT_ANSWER_DATE", "REMAPPING_ANSWER_DATE", "KH_RES_FN_POWER", "VISC_RES_FN_POWER"}
    if any(type(value) is not (int if name in integer_options else bool) for name, value in parameters.items()):
        raise TypeError("VarMix switches and integer controls must be static Python metadata")
    if type(nk) is not int or nk < 2 or type(halo) is not int or halo < 2:
        raise ValueError("VarMix needs static layer and halo counts")
    if set(floating_controls)-set(DEFAULTS)-{"VISC_RES_SCALE_COEF"}:
        raise ValueError("Unknown floating VarMix control")
    anchor = grid["m_to_H"]
    floating = {name: floating_controls.get(name, torch.full_like(anchor, value))
                for name, value in DEFAULTS.items()}
    floating["VISC_RES_SCALE_COEF"] = floating_controls.get("VISC_RES_SCALE_COEF", floating["KH_RES_SCALE_COEF"])
    if any(value.ndim != 0 or value.dtype != MODEL_DTYPE or value.device != anchor.device
           for value in (*floating.values(), anchor, grid["m2_s_to_HZ_T"])):
        raise ValueError("VarMix controls require matching scalar FP64 tensors")
    plane = grid["dxT"]
    if plane.ndim < 2 or min(plane.shape[-2:]) <= 2*halo:
        raise ValueError("VarMix grid is empty")
    for name in ("areaCu", "areaCv"):
        value = grid[name]
        if value.shape != plane.shape or value.dtype != anchor.dtype or value.device != anchor.device:
            raise ValueError("VarMix area allocations differ")
    static = {**STATIC_DEFAULTS, **parameters}
    # VISC_RES_FN_POWER defaults to KH_RES_FN_POWER (MOM_lateral_mixing_coeffs.F90:1950-1956).
    powers = {"Res_fn_power_khth": static["KH_RES_FN_POWER"],
              "Res_fn_power_visc": static.get("VISC_RES_FN_POWER", static["KH_RES_FN_POWER"])}
    if not all(selected_power(p) for p in powers.values()):
        raise NotImplementedError("Unselected resolution-function power")
    fields = initialize_resolution_metrics(grid, floating["VERY_SMALL_FREQUENCY"], halo=halo,
                                            gill_equatorial_ld=static["GILL_EQUATORIAL_LD"])
    fields.update({name: torch.zeros_like(plane) for name in ("SN_u", "SN_v")})
    fields.update({name: plane.new_zeros((*plane.shape[:-2], nk+1, *plane.shape[-2:]))
                   for name in ("slope_x", "slope_y")})
    scale2 = floating["VISBECK_L_SCALE"].square()
    for point, region in (("u", (slice(halo, -halo), slice(halo-1, -halo))),
                          ("v", (slice(halo-1, -halo), slice(halo, -halo)))):
        area_scaled = torch.zeros_like(plane)
        area_scaled[..., region[0], region[1]] = scale2*grid["areaC"+point][..., region[0], region[1]]
        fields["L2"+point] = torch.where(floating["VISBECK_L_SCALE"] < 0., area_scaled, scale2)
    controls = {
        "BS_EBT_power": torch.zeros_like(anchor), "sqg_expo": floating["SQG_EXPO"],
        "h_min_N2": floating["MIN_DZ_FOR_SLOPE_N2"]*anchor,
        "Visbeck_L_scale": floating["VISBECK_L_SCALE"], "Visbeck_S_max": floating["VISBECK_MAX_SLOPE"],
        "kappa_smooth": floating["KD_SMOOTH"]*grid["m2_s_to_HZ_T"],
        "Res_coef_khth": floating["KH_RES_SCALE_COEF"], "Res_coef_visc": floating["VISC_RES_SCALE_COEF"],
    }
    settings = {**SETTINGS, **powers, "VarMix_Ktop": static["VARMIX_KTOP"], "debug": static["DEBUG"],
                "interpolated_sqg_struct": static["INTERPOLATED_SQG_STRUCTURE"],
                "full_depth_Eady_growth_rate": static["FULL_DEPTH_EADY_GROWTH_RATE"],
                "OBC_friendly": not static.get("MIXING_COEFS_OBC_BUG", static["ENABLE_BUGS_BY_DEFAULT"])}
    wave_speed = {
        "controls": {"min_speed2": floating["INTERNAL_WAVE_SPEED_MIN"].square(),
                     "wave_speed_tol": floating["INTERNAL_WAVE_SPEED_TOL"],
                     "c1_thresh": torch.full_like(anchor, -1.), "mono_N2_column_fraction": torch.zeros_like(anchor)},
        "settings": {"initialized": True, "use_ebt_mode": False,
                     "better_cg1_est": static["INTERNAL_WAVE_SPEED_BETTER_EST"],
                     "remap_answer_date": static.get("REMAPPING_ANSWER_DATE", static["DEFAULT_ANSWER_DATE"])},
    }
    return {"fields": fields, "controls": controls, "settings": settings, "wave_speed": wave_speed}
