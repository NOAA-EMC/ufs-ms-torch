"""Selected GFSv17 barotropic startup state, composed from tensor kernels.

Sources: MOM6 MOM_barotropic.F90 (barotropic_init), MOM_variables.F90 (alloc_BT_cont_type).
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .barotropic import (initialize_barotropic_averages, initialize_barotropic_static,
                         initialize_barotropic_timestep)


CONTROL_NAMES = ("bebt", "dtbt_input", "ssh_extra", "coriolis_scale", "density",
                 "ice_length", "minimum_depth", "dynamic_pressure_factor",
                 "cfl_truncate", "maximum_velocity", "correction_cfl",
                 "velocity_underflow", "filter_time")
CONTINUITY_NAMES = ("FA_u_EE", "FA_u_E0", "FA_u_W0", "FA_u_WW", "uBT_EE", "uBT_WW",
                    "FA_v_NN", "FA_v_N0", "FA_v_S0", "FA_v_SS", "vBT_NN", "vBT_SS")
SETTINGS = {
    "split": True, "bound_BT_corr": True, "gradual_BT_ICs": False, "Sadourny": True,
    "integral_bt_cont": False, "integral_OBCs": False, "Nonlinear_continuity": False,
    "Nonlin_cont_update_period": 1, "BT_project_velocity": True, "nonlin_stress": False,
    "answer_date": 20250818, "dynamic_psurf": False, "calculate_SAL": False,
    "tidal_sal_bug": False, "hvel_scheme": 4, "strong_drag": False,
    "linear_wave_drag": False, "linearized_BT_PV": True, "use_filter": False,
    "linear_freq_drag": False, "use_wide_halos": True, "min_stencil": 0,
    "clip_velocity": False, "debug": False, "debug_bt": False, "debug_wide_halos": True,
    "BT_cont_bounds": True, "visc_rem_u_uh0": False, "adjust_BT_cont": False,
    "use_old_coriolis_bracket_bug": False, "tidal_sal_flather": False,
    "wt_uv_bug": False, "exterior_OBC_bug": False, "module_is_initialized": True,
    "nstep_last": 0,
}


def allocate_barotropic_continuity(h):
    """MOM_variables:alloc_BT_cont_type with FROM_BT_CONT face allocation.

    Use the ocean's nonsymmetric (..., layer, y, x) allocation, not the
    wider symmetric BT domain. Every array starts at zero, including halos.
    Continuity must populate these arrays before the barotropic solver uses
    them. Zero startup face areas are not bathymetric transport estimates.
    """
    if h.ndim < 3 or h.shape[-3] < 1 or h.dtype != MODEL_DTYPE:
        raise ValueError("BT_cont allocation requires FP64 layer/y/x state")
    surface = h.shape[:-3] + h.shape[-2:]
    return {**{name: h.new_zeros(surface) for name in CONTINUITY_NAMES},
            "h_u": torch.zeros_like(h), "h_v": torch.zeros_like(h)}


def initialize_barotropic(h, u, v, grid, controls, ubtav=None, vbtav=None,
                         restart_dtbt=None, *, halo=4):
    """Compose the selected barotropic_init persistent numerical state.

    Supply initialized raw-grid/file-coordinate state and restored primary
    fields, with h halos and width-three primary velocity halos already set.
    Controls are matching FP64 scalar tensors in physical MKS units. This
    selected cut requires identity length/time/density units and Boussinesq
    thickness conversion. All source options match SETTINGS; no OBC applies.
    Diagnostic registration and preceding configured constructors remain
    outside this cut. Tensor calc_dtbt preserves native override semantics.
    """
    anchor = grid["Z_ref"]
    if set(controls) != set(CONTROL_NAMES):
        raise ValueError("Barotropic controls differ from the selected inventory")
    if any(value.ndim != 0 or value.dtype != MODEL_DTYPE or value.device != anchor.device
           for value in (*controls.values(), grid["m_to_H"], anchor)):
        raise ValueError("Barotropic controls require matching FP64 scalar tensors")
    timestep = initialize_barotropic_timestep(grid, controls["ssh_extra"], controls["bebt"],
        controls["dtbt_input"], controls["coriolis_scale"], restart_dtbt, halo=halo)
    restored = torch.full_like(anchor, -1.) if restart_dtbt is None else restart_dtbt
    numeric = {
        "bebt": controls["bebt"], "BT_Coriolis_scale": controls["coriolis_scale"],
        "Rho_BT_lin": controls["density"], "ice_strength_length": controls["ice_length"],
        "Dmin_dyn_psurf": controls["minimum_depth"]*grid["m_to_H"],
        "const_dyn_psurf": controls["dynamic_pressure_factor"], "CFL_trunc": controls["cfl_truncate"],
        "maxvel": controls["maximum_velocity"], "maxCFL_BT_cont": controls["correction_cfl"],
        "vel_underflow": controls["velocity_underflow"], "dt_bt_filter": controls["filter_time"],
        "G_extra": torch.zeros_like(anchor), "dtbt": timestep["dtbt"],
        "dtbt_max": timestep["dtbt_max"], "dtbt_fraction": timestep["dtbt_fraction"],
        "calc_dtbt": ~((restored > 0.) & (controls["dtbt_input"] > 0.)),
    }
    return {
        "averages": initialize_barotropic_averages(h, u, v, grid, ubtav, vbtav, halo=halo),
        "static": initialize_barotropic_static(grid, controls["coriolis_scale"], halo=halo),
        "controls": numeric, "BT_cont": allocate_barotropic_continuity(h), "settings": dict(SETTINGS),
    }
