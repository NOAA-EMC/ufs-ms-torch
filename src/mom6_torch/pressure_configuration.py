"""Finite-volume pressure initialization for the selected Boussinesq model.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_PressureForce.F90:PressureForce_init and
MOM_PressureForce_FV.F90:PressureForce_FV_init. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE


def initialize_pressure(grid, reference_density=None, nonvanished_thickness=None,
                        parameters=None, requested_diagnostics=()):
    """Initialize pressure controls from physical inputs and static parameters.

    Grid includes the initialized coordinate and identity length/time/density
    units. Floating controls are scalar FP64 tensors; thickness is in meters.
    Missing floating controls retain the source defaults. Static parameters use
    native parameter names. SAL, tides and Stanley constructors are not ported.
    This initializes controls, not pressure forces or the complete model.
    Diagnostic records describe the two native registration attempts. Host I/O,
    diagnostic remapping and FMS handle numbers are outside this constructor.
    """
    parameters = {} if parameters is None else parameters
    booleans = {
        "ANALYTIC_FV_PGF", "DEBUG", "ENABLE_BUGS_BY_DEFAULT", "RHO_PGF_REF_BUG",
        "TIDES", "CALCULATE_SAL", "ENABLE_THERMODYNAMICS", "USE_EOS",
        "SSH_IN_EOS_PRESSURE_FOR_PGF", "USE_REGRIDDING", "MASS_WEIGHT_IN_PRESSURE_GRADIENT",
        "MASS_WEIGHT_IN_PRESSURE_GRADIENT_TOP", "MASS_WEIGHT_IN_PGF_NONBOUS_BUG",
        "MASS_WEIGHT_IN_PGF_VANISHED_ONLY", "CORRECTION_INTXPA", "RESET_INTXPA_INTEGRAL",
        "RESET_INTXPA_INTEGRAL_FLATTEST", "USE_INACCURATE_PGF_RHO_ANOM",
        "RECONSTRUCT_FOR_PRESSURE", "BOUNDARY_EXTRAPOLATION_PRESSURE", "USE_STANLEY_PGF",
    }
    if set(parameters)-booleans-{"PRESSURE_RECONSTRUCTION_SCHEME"}:
        raise ValueError("Unknown static pressure parameter")
    if any(type(value) is not bool for name, value in parameters.items() if name in booleans):
        raise TypeError("Pressure switches must be static Python booleans")
    scheme = parameters.get("PRESSURE_RECONSTRUCTION_SCHEME", 1)
    if type(scheme) is not int or scheme not in (0, 1, 2):
        raise ValueError("Pressure reconstruction scheme must be 0, 1 or 2")
    get = parameters.get
    if not get("ANALYTIC_FV_PGF", True) or get("TIDES", False) or get("CALCULATE_SAL", False) or get("USE_STANLEY_PGF", False):
        raise NotImplementedError("Montgomery, SAL, tides and Stanley initialization are not ported")
    if set(requested_diagnostics)-{"MassWt_u", "MassWt_v"}:
        raise ValueError("Unsupported pressure diagnostic request")
    anchor = grid["Rho0"]
    reference_density = anchor if reference_density is None else reference_density
    nonvanished_thickness = torch.full_like(anchor, 1e-6) if nonvanished_thickness is None else nonvanished_thickness
    controls = (anchor, grid["g_Earth"], grid["m_to_H"], reference_density, nonvanished_thickness)
    if any(value.ndim != 0 or value.dtype != MODEL_DTYPE or value.device != anchor.device for value in controls):
        raise ValueError("Pressure controls must be scalar FP64 tensors on one device")
    if grid["g_prime"].ndim != 1 or grid["g_prime"].numel() < 1 or grid["g_prime"].dtype != anchor.dtype or grid["g_prime"].device != anchor.device:
        raise ValueError("Pressure initialization requires the coordinate gravity vector")
    mass_bottom = get("MASS_WEIGHT_IN_PRESSURE_GRADIENT", False)
    mass_top = get("MASS_WEIGHT_IN_PRESSURE_GRADIENT_TOP", mass_bottom)
    use_eos = get("USE_EOS", get("ENABLE_THERMODYNAMICS", True))
    settings = {
        "Analytic_FV_PGF": True, "initialized": True, "debug": get("DEBUG", False),
        "rho_ref_bug": get("RHO_PGF_REF_BUG", get("ENABLE_BUGS_BY_DEFAULT", True)),
        "calculate_SAL": False, "sal_use_bpa": False, "tides": False, "bq_sal_tides": False,
        "tides_answer_date": 99991231, "use_SSH_in_Z0p": get("SSH_IN_EOS_PRESSURE_FOR_PGF", False),
        "MassWghtInterp": int(mass_bottom)+2*int(mass_top),
        "MassWghtInterpVanOnly": get("MASS_WEIGHT_IN_PGF_VANISHED_ONLY", False),
        "correction_intxpa": use_eos and get("CORRECTION_INTXPA", False),
        "reset_intxpa_integral": use_eos and get("RESET_INTXPA_INTEGRAL", False),
        "reset_intxpa_flattest": use_eos and get("RESET_INTXPA_INTEGRAL_FLATTEST", False),
        "use_inaccurate_pgf_rho_anom": get("USE_INACCURATE_PGF_RHO_ANOM", False),
        "reconstruct": get("RECONSTRUCT_FOR_PRESSURE", get("USE_REGRIDDING", False)),
        "Recon_Scheme": scheme, "boundary_extrap": get("BOUNDARY_EXTRAPOLATION_PRESSURE", True),
        "use_stanley_pgf": False,
    }
    diagnostics = {name: {"module": "ocean_model", "axes": axes, "units": "nondim",
                         "active": name in requested_diagnostics}
                   for name, axes in (("MassWt_u", "CuL"), ("MassWt_v", "CvL"))}
    # The source's equality shortcut has the same primal value as the ratio.
    # Keep the ratio live so independent gravity controls retain their derivatives.
    return {"rho_ref": reference_density, "h_nonvanished": nonvanished_thickness*grid["m_to_H"],
            "GFS_scale": grid["g_prime"][0]/grid["g_Earth"],
            "settings": settings, "diagnostics": diagnostics}
