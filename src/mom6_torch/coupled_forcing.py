"""Selected NUOPC pre-step forcing sequence, without an ocean consumer.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
mom_ocean_model_nuopc.F90:update_ocean_model. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

from .forcing_initialization import initialize_forcing
from .forcing_history import accumulate_forcing, derive_forcing
from .mechanical_forcing import CONTROL_NAMES, import_mechanical_forcing
from .surface_waves import update_surface_waves
from .thermodynamic_forcing import BOUNDARY_NAMES, import_thermodynamic_forcing
from .wave_initialization import initialize_waves


MECHANICAL_BOUNDARY = ("u_flux", "v_flux", "p", "ustkb", "vstkb", "stk_wavenumbers")


def initialize_coupled_forcing(grid, tides, forcing_controls=None, wave_controls=None, *, nk, halo=4):
    """Construct selected forcing/wave state from raw numerical inputs.

    Grid, controls, selectors and dimensional units follow the existing
    forcing/wave constructors. Mechanical and thermal imports allocate on
    their first use. The caller must bind grid Rho0 and RHO_0 to the same
    raw parameter, as both native constructors read that parameter.
    """
    return {"forcing": initialize_forcing(grid, tides, forcing_controls, halo=halo),
            "waves": initialize_waves(grid, wave_controls, nk=nk, halo=halo),
            "mechanical": None, "thermal": None, "temporary": None}


def prepare_coupled_forcing(boundary, grid, state, runoff, duration, heat_capacity, *, halo=4):
    """Prepare selected forcing in the parent's actual pre-step call order.

    Supply the union of BOUNDARY_NAMES and MECHANICAL_BOUNDARY with shared p,
    interpolated physical runoff and a positive scalar interval in seconds.
    Mechanical import precedes every thermal import. The thermal fluxes_used
    flag is static Python metadata set by an actual completed ocean consumer.
    Initial/consumed fluxes receive a fresh import; pending fluxes accumulate
    through the persistent temporary allocation. Derived fields and surface
    bands follow copy-back, so the waves receive the saved pending wind angle.
    No input storage is changed. Returned thermal fluxes remain unused.
    The caller owns clocks, startup lag, consumer execution and restart rules.
    No consumer completion or coupled trajectory is asserted here.
    """
    if set(boundary) != {*BOUNDARY_NAMES, *MECHANICAL_BOUNDARY} or \
            set(state) != {"forcing", "waves", "mechanical", "thermal", "temporary"}:
        raise ValueError("Incomplete selected coupled forcing inputs/state")
    old = state["thermal"]
    if old is not None and type(old["settings"]["fluxes_used"]) is not bool:
        raise TypeError("Forcing consumption requires static boolean metadata")
    consumed = old is None or old["settings"]["fluxes_used"]
    controls = {name: state["forcing"]["controls"][name] for name in CONTROL_NAMES}
    mechanical = import_mechanical_forcing({name: boundary[name] for name in MECHANICAL_BOUNDARY},
                                           grid, controls, state["mechanical"], halo=halo,
                                           rigid_sea_ice=state["forcing"]["settings"]["rigid_sea_ice"])
    temporary = state["temporary"]
    if not consumed and temporary is not None:
        temporary = {**temporary, "controls": {**temporary["controls"], "C_p": old["controls"]["C_p"]}}
    thermal = import_thermodynamic_forcing({name: boundary[name] for name in BOUNDARY_NAMES},
        {name: mechanical["fields"][name] for name in ("ustar", "tau_mag", "omega_w2x")},
        grid, state["forcing"], runoff, duration,
        heat_capacity if consumed else old["controls"]["C_p"],
        old if consumed else temporary, halo=halo, copy_common=consumed)
    forcing_state = thermal["forcing_state"]
    weight = duration.new_ones(())
    if not consumed:
        temporary = thermal
        thermal, fields, weight = accumulate_forcing(thermal, mechanical["fields"], old, grid, halo=halo)
        mechanical = {**mechanical, "fields": fields}
    thermal, fields = derive_forcing(thermal, mechanical["fields"], grid, grid["Rho0"], halo=halo)
    mechanical = {**mechanical, "fields": fields}
    waves = update_surface_waves(fields, state["waves"], halo=halo)
    return {"forcing": forcing_state, "waves": waves, "mechanical": mechanical,
            "thermal": thermal, "temporary": temporary}, weight
