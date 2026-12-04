"""Selected prognostic MEKE allocation and post-restoration initialization.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_MEKE.F90:MEKE_alloc_register_restart and MEKE_init. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .halo import tripolar_scalar_halos


# Native physical-unit defaults. The selected GM source requires an explicit
# nonnegative GM coefficient; the source default would not allocate that field.
DEFAULTS = {
    "MEKE_DAMPING": 0., "MEKE_CD_SCALE": 0., "MEKE_CB": 25.,
    "MEKE_MIN_GAMMA2": .0001, "MEKE_CT": 50., "MEKE_GMCOEFF": -1.,
    "MEKE_GEOMETRIC_ALPHA": .05, "MEKE_FRCOEFF": -1., "MEKE_BHFRCOEFF": -1.,
    "MEKE_GMECOEFF": -1., "MEKE_BGSRC": 0., "MEKE_KH": -1., "MEKE_K4": -1.,
    "MEKE_DTSCALE": 1., "MEKE_KHCOEFF": 1., "MEKE_USCALE": 0.,
    "MEKE_MIN_DEPTH_TOT": 1., "MEKE_KHTH_FAC": 0., "MEKE_KHTR_FAC": 0.,
    "MEKE_KHMEKE_FAC": 0., "MEKE_LSCALE_MAX_VAL": 1e7,
    "MEKE_VISCOSITY_COEFF_KU": 0., "MEKE_VISCOSITY_COEFF_AU": 0.,
    "MEKE_FIXED_MIXING_LENGTH": 0., "MEKE_ALPHA_DEFORM": 0.,
    "MEKE_ALPHA_RHINES": 0., "MEKE_ALPHA_EADY": 0., "MEKE_ALPHA_FRICT": 0.,
    "MEKE_ALPHA_GRID": 0., "MEKE_BACKSCAT_RO_C": 0., "MEKE_BACKSCAT_RO_POW": 0.,
    "MEKE_ADVECTION_FACTOR": 0., "MEKE_TOPOGRAPHIC_BETA": 0., "CDRAG": .003,
}
NAMES = {
    "MEKE_DAMPING": "MEKE_damping", "MEKE_CD_SCALE": "MEKE_Cd_scale",
    "MEKE_CB": "MEKE_Cb", "MEKE_MIN_GAMMA2": "MEKE_min_gamma", "MEKE_CT": "MEKE_Ct",
    "MEKE_GMCOEFF": "MEKE_GMcoeff", "MEKE_GEOMETRIC_ALPHA": "MEKE_GEOMETRIC_alpha",
    "MEKE_FRCOEFF": "MEKE_FrCoeff", "MEKE_BHFRCOEFF": "MEKE_bhFrCoeff",
    "MEKE_GMECOEFF": "MEKE_GMECoeff", "MEKE_BGSRC": "MEKE_BGsrc", "MEKE_KH": "MEKE_KH",
    "MEKE_K4": "MEKE_K4", "MEKE_DTSCALE": "MEKE_dtScale", "MEKE_KHCOEFF": "MEKE_KhCoeff",
    "MEKE_USCALE": "MEKE_Uscale", "MEKE_MIN_DEPTH_TOT": "MEKE_min_depth_tot",
    "MEKE_KHTH_FAC": "KhTh_fac", "MEKE_KHTR_FAC": "KhTr_fac", "MEKE_KHMEKE_FAC": "KhMEKE_Fac",
    "MEKE_LSCALE_MAX_VAL": "lscale_maxval", "MEKE_VISCOSITY_COEFF_KU": "viscosity_coeff_Ku",
    "MEKE_VISCOSITY_COEFF_AU": "viscosity_coeff_Au", "MEKE_FIXED_MIXING_LENGTH": "Lfixed",
    "MEKE_ALPHA_DEFORM": "aDeform", "MEKE_ALPHA_RHINES": "aRhines", "MEKE_ALPHA_EADY": "aEady",
    "MEKE_ALPHA_FRICT": "aFrict", "MEKE_ALPHA_GRID": "aGrid", "MEKE_BACKSCAT_RO_C": "backscatter_Ro_c",
    "MEKE_BACKSCAT_RO_POW": "backscatter_Ro_pow", "MEKE_ADVECTION_FACTOR": "MEKE_advection_factor",
    "MEKE_TOPOGRAPHIC_BETA": "MEKE_topographic_beta",
}
STATIC_DEFAULTS = {
    "MEKE_IN_DYNAMICS": True, "MEKE_VISC_DRAG": True, "MEKE_POSITIVE": False,
    "MEKE_GM_SRC_ALT": False, "MEKE_OLD_LSCALE": False, "MEKE_MIN_LSCALE": False,
    "MEKE_RD_MAX_SCALE": False, "MEKE_FIXED_TOTAL_DEPTH": True, "MEKE_COLD_START": False,
    "MEKE_ADVECTION_BUG": False, "DEBUG": False,
}
STATIC_NAMES = {
    "MEKE_IN_DYNAMICS": "meke_in_dynamics", "MEKE_VISC_DRAG": "visc_drag",
    "MEKE_POSITIVE": "MEKE_positive", "MEKE_GM_SRC_ALT": "GM_src_alt",
    "MEKE_OLD_LSCALE": "use_old_lscale", "MEKE_MIN_LSCALE": "use_min_lscale",
    "MEKE_RD_MAX_SCALE": "Rd_as_max_scale", "MEKE_FIXED_TOTAL_DEPTH": "fixed_total_depth",
    "MEKE_ADVECTION_BUG": "MEKE_advection_bug", "DEBUG": "debug",
}


def initialize_meke(grid, restored, floating_controls, parameters=None, *, halo=4, gm_source=True):
    """Initialize the selected prognostic MEKE fields and controls.

    Grid uses Boussinesq and identity length/time/density units, with live
    m_to_H/Rho0. Restored values and initialized flags follow state.py.
    Floating overrides are scalar FP64 tensors in physical units. Require
    explicit MEKE_GMCOEFF>=0, MEKE_KHCOEFF>=0, negative FR/BHFR/GME coefficients,
    and zero KU/AU coefficients. Validate this selection outside numerics.
    No SQG/Kh_diff allocation, GEOMETRIC, equilibrium restoring or file/ML EKE.
    An absent MEKE restart requests the original later equilibrium solve;
    this constructor does not perform that solve or advance MEKE.
    Diagnostic I/O and host group-pass handles remain outside the tensor API.
    gm_source is the static source allocation of MEKE%GM_src (MOM_MEKE.F90:2079,
    MEKE_GMCOEFF >= 0). Without it MEKE has no GM source and the thickness
    diffusion work is not accumulated (MOM_thickness_diffuse.F90:870).
    """
    parameters = {} if parameters is None else parameters
    if set(parameters)-set(STATIC_DEFAULTS):
        raise NotImplementedError("Unselected MEKE constructor option")
    if any(type(value) is not bool for value in parameters.values()):
        raise TypeError("MEKE switches require static Python booleans")
    if type(gm_source) is not bool or (gm_source and "MEKE_GMCOEFF" not in floating_controls):
        raise ValueError("The selected MEKE GM allocation requires its explicit coefficient")
    if set(floating_controls)-set(DEFAULTS)-{"MEKE_CDRAG", "MEKE_TOTAL_DEPTH_RHO"}:
        raise ValueError("Unknown floating MEKE control")
    anchor = grid["Rho0"]
    floating = {name: floating_controls.get(name, torch.full_like(anchor, value))
                for name, value in DEFAULTS.items()}
    floating["MEKE_CDRAG"] = floating_controls.get("MEKE_CDRAG", floating["CDRAG"])
    floating["MEKE_TOTAL_DEPTH_RHO"] = floating_controls.get("MEKE_TOTAL_DEPTH_RHO", anchor)
    if any(value.ndim != 0 or value.dtype != MODEL_DTYPE or value.device != anchor.device
           for value in (*floating.values(), anchor, grid["m_to_H"])):
        raise ValueError("MEKE controls require matching scalar FP64 tensors")
    plane = grid["bathyT"]
    if type(halo) is not int or halo < 2 or plane.ndim < 2 or min(plane.shape[-2:]) <= 2*halo:
        raise ValueError("MEKE needs nonsymmetric grid planes and a static halo")
    if plane.dtype != anchor.dtype or plane.device != anchor.device:
        raise ValueError("MEKE grid and controls differ")
    fields = {name: torch.zeros_like(plane) for name in ("MEKE", "Kh", "GM_src", "Rd_dx_h")}
    for name, source in (("MEKE", "MEKE"), ("Kh", "MEKE_Kh")):
        initialized = restored["initialized"].get(source, False)
        if type(initialized) is not bool:
            raise TypeError("MEKE restart presence must be static metadata")
        if initialized:
            value = restored["values"][source]
            if value.shape != plane.shape or value.dtype != plane.dtype or value.device != plane.device:
                raise ValueError("MEKE restart allocation differs")
            fields[name] = value
    settings = {STATIC_NAMES[name]: parameters.get(name, default)
                for name, default in STATIC_DEFAULTS.items() if name != "MEKE_COLD_START"}
    settings.update(initialized=True, eke_src=1, gm_src_allocated=gm_source, MEKE_GEOMETRIC=False, MEKE_equilibrium_alt=False,
                    MEKE_equilibrium_restoring=False, sqg_use_MEKE=False,
                    initialize=not restored["initialized"].get("MEKE", False) and
                    not parameters.get("MEKE_COLD_START", False))
    settings["kh_flux_enabled"] = ((floating["MEKE_KH"] >= 0.) | (floating["MEKE_KHMEKE_FAC"] > 0.) |
                                   (floating["MEKE_ADVECTION_FACTOR"] > 0.))
    if not settings["initialize"]:
        fields["MEKE"] = tripolar_scalar_halos(fields["MEKE"], halo=halo)
    fields["Kh"] = tripolar_scalar_halos(fields["Kh"], halo=halo)
    controls = {NAMES[name]: value for name, value in floating.items() if name in NAMES}
    controls["MEKE_min_depth_tot"] = floating["MEKE_MIN_DEPTH_TOT"]*grid["m_to_H"]
    controls["cdrag"] = floating["MEKE_CDRAG"]*grid["m_to_H"]
    controls["rho_fixed_total_depth"] = floating["MEKE_TOTAL_DEPTH_RHO"]
    return {"fields": fields, "controls": controls, "settings": settings}
