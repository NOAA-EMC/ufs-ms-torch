"""Raw-state first pressure and provisional split-RK2 velocity dependency.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:initialize_dyn_split_RK2 and step_MOM_dyn_split_RK2.
See SOURCE_NOTICE.md. This ends before mixed-layer/vertical-viscosity updates.
Translated from MOM6 (Apache-2.0) with modifications.
"""

from torch.nn.functional import pad

from .bottom_initialization import first_bottom_boundary
from .dynamics import initialize_rk2_history
from .halo import tripolar_scalar_halos
from .mechanical_forcing import CONTROL_NAMES, import_mechanical_forcing
from .pressure_force import boussinesq_pressure_force
from .regions import checkpointed, primal_region


PRESSURE_SETTINGS = {"Analytic_FV_PGF": True, "initialized": True, "debug": False, "rho_ref_bug": False,
    "calculate_SAL": False, "sal_use_bpa": False, "tides": False, "bq_sal_tides": False,
    "tides_answer_date": 99991231, "use_SSH_in_Z0p": False, "MassWghtInterp": 3,
    "MassWghtInterpVanOnly": False, "correction_intxpa": False, "reset_intxpa_integral": False,
    "reset_intxpa_flattest": False, "use_inaccurate_pgf_rho_anom": False, "reconstruct": True,
    "Recon_Scheme": 1, "boundary_extrap": True, "use_stanley_pgf": False}


def initialize_first_prediction(restored, grid, pressure, *, halo=4):
    """Selected history and first pressure allocations from registered restore.

    Require the restored diffu/diffv pair, u2/v2 and stored or historical CA.
    Pressure controls come from initialize_pressure with PRESSURE_SETTINGS.
    The selected surface gravity equals g_Earth; verify values at the input
    boundary. Keep all floating tensors live.
    This is not full RK2/barotropic/viscosity initialization.
    """
    if pressure["settings"] != PRESSURE_SETTINGS:
        raise NotImplementedError("Unselected first prediction pressure settings")
    if not all(restored["initialized"][name] for name in ("diffu", "diffv")):
        raise NotImplementedError("Missing diffusion history needs the horizontal viscosity producer")
    return {"history": initialize_rk2_history(restored, grid, halo=halo),
            "diffusion": {name: restored["values"][name] for name in ("diffu", "diffv")}, "pressure": pressure}


@checkpointed
def provisional_velocity(physical, grid, state, surface_pressure, dt, *, halo=4):
    """First pressure, summed acceleration and pre-viscosity up/vp/hp.

    Require first-call zero pressure allocations, stored CA, no OBC, no
    Stokes PGF and no interpolated atmospheric pressure. State comes from
    initialize_first_prediction, not a supplied acceleration.
    Surface pressure already has the parent full scalar halo exchange.
    Return complete defined PFu/PFv/pbce/eta/up/vp/hp allocations.
    Acceleration exterior zeros are target storage, not native-defined values.
    No barotropic correction or complete RK2 predictor is implemented here.
    """
    if state["pressure"]["settings"] != PRESSURE_SETTINGS:
        raise NotImplementedError("Unselected provisional pressure settings")
    h = physical["h"]
    if dt.ndim != 0 or dt.dtype != h.dtype or dt.device != h.device:
        raise ValueError("Prediction dt must match the FP64 layer state")
    pressure_grid = {**grid, "Z_ref": grid["Z_ref"].reshape(-1)[0]}
    fields = boussinesq_pressure_force(h, physical["Temp"], physical["Salt"], pressure_grid,
        state["pressure"]["rho_ref"], surface_pressure, halo=halo)
    return {**fields, **_provisional_fields(h, {n: physical[n] for n in ("u", "v")},
        {n: state["history"][n] for n in ("CAu", "CAv")}, {n: fields[n] for n in ("PFu", "PFv")},
        {n: state["diffusion"][n] for n in ("diffu", "diffv")}, {n: grid[n] for n in ("mask2dCu", "mask2dCv")},
        dt, halo=halo)}


# One compiled pass, in place of a separate eager h copy, four sums, two products and four pads per call.
@primal_region
def _provisional_fields(h, velocity, coriolis, pressure, diffusion, masks, dt, *, halo):
    p = (..., slice(halo, -halo), slice(halo, -halo))
    result = {"hp": h.clone()}
    for name, ca, force, diffu, mask in (("u", "CAu", "PFu", "diffu", "mask2dCu"),
                                         ("v", "CAv", "PFv", "diffv", "mask2dCv")):
        acceleration = (coriolis[ca][p]+pressure[force][p])+diffusion[diffu][p]
        result[name+"_bc_accel"] = pad(acceleration, (halo, halo, halo, halo))
        predicted = masks[mask][p].unsqueeze(-3)*(velocity[name][p]+dt*acceleration)
        result[name+"p"] = pad(predicted, (halo, halo, halo, halo))
    return result


def first_prediction(physical, grid, mixing, bottom, state, boundary, forcing,
                     dynamics_dt, tracer_dt, *, halo=4):
    """Compose raw first bottom state through pressure and provisional velocity.

    Boundary is the original physical mechanical import buffer set. Forcing
    comes from initialize_forcing with raw scalar parameters and tidal data.
    Only the mechanical-pressure dependency is consumed here. Thermal import,
    pending forcing/wave histories and other pre-step effects remain excluded.
    In this selected first call, those paths do not change p_surf; Stokes PGF
    is disabled in the original configuration. Preserve raw restart history.
    """
    mechanical = import_mechanical_forcing(boundary, grid,
        {name: forcing["controls"][name] for name in CONTROL_NAMES}, halo=halo,
        rigid_sea_ice=forcing["settings"]["rigid_sea_ice"])
    surface_pressure = tripolar_scalar_halos(mechanical["fields"]["p_surf"], halo=halo)
    prefix = first_bottom_boundary(physical, grid, mixing, bottom, dynamics_dt, tracer_dt, halo=halo,
        surface_pressure=surface_pressure if bottom.get("p_surf_in_EOS", False) else None)
    predictor = provisional_velocity(prefix["physical"], grid, state, surface_pressure, dynamics_dt, halo=halo)
    return {"prefix": prefix, "state": state, "surface_pressure": surface_pressure, "predictor": predictor}
