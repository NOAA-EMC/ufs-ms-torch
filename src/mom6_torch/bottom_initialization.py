"""Selected bottom constructor and raw-state first-call composition.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_set_viscosity.F90:set_visc_init and MOM.F90:step_MOM_dynamics.
See SOURCE_NOTICE.md. This is not the full viscosity constructor or RK2.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .bottom_boundary import CONTROL_FIELDS, SETTINGS, STATE_FIELDS, bottom_boundary_layer
from .halo import tripolar_vector_halos
from .lateral_mixing import first_thickness_diffusion


DEFAULTS = {"CDRAG": .003, "DRAG_BG_VEL": 0., "BBL_THICK_MIN": 0., "SMAG_LAP_CONST": -1.}
OPTIONAL = ("KV_BBL_MIN", "SMAG_CONST_CHANNEL", "CHANNEL_DRAG_MAX_BBL_THICK")
HELD_FIELDS = ("ustar_bbl", "BBL_meanKE_loss", "BBL_meanKE_loss_sqrtCd")


def initialize_bottom_boundary(grid, h, floating_controls):
    """Selected numerical controls and nine independent zero allocations.

    Require HBBL and KV as scalar physical-unit tensors. Optional scalar
    overrides use original parameter names. Select SETTINGS, with active
    Jackson shear and no body-force, tidal-background, vertex or porous path.
    Length/time/height units are identity; Boussinesq H conversion stays live.
    The grid's Z_ref is one spatially constant, possibly expanded scalar.
    This cut excludes mixed-layer/shear initialization and host diagnostics.
    """
    if not {"HBBL", "KV"} <= floating_controls.keys():
        raise ValueError("The source requires HBBL and KV")
    if set(floating_controls)-set(DEFAULTS)-set(OPTIONAL)-{"HBBL", "KV"}:
        raise NotImplementedError("Unselected bottom constructor control")
    anchor = grid["m2_s_to_HZ_T"]
    values = {name: floating_controls.get(name, torch.full_like(anchor, value))
              for name, value in DEFAULTS.items()}
    values.update(floating_controls)
    unit_names = CONTROL_FIELDS[:9]
    if h.ndim < 3 or any(value.ndim != 0 or value.dtype != MODEL_DTYPE or value.device != h.device
                        for value in (anchor, *(grid[name] for name in unit_names), *values.values())):
        raise ValueError("Bottom constructor requires layer state and matching scalar FP64 controls")
    if h.dtype != MODEL_DTYPE or grid["Z_ref"].dtype != h.dtype or grid["Z_ref"].device != h.device:
        raise ValueError("Bottom constructor reference height differs from layer state")
    smag = values.get("SMAG_CONST_CHANNEL", torch.where(values["SMAG_LAP_CONST"] >= 0.,
                     values["SMAG_LAP_CONST"], torch.full_like(anchor, .15)))
    controls = {name: grid[name] for name in unit_names}
    controls.update(HBBL=values["HBBL"], cdrag=values["CDRAG"], drag_bg_vel=values["DRAG_BG_VEL"],
        BBL_thick_min=values["BBL_THICK_MIN"],
        Kv_BBL_min=values.get("KV_BBL_MIN", values["KV"])*anchor,
        c_Smag=torch.where(smag < 0., torch.full_like(anchor, .15), smag),
        Chan_drag_max_vol=values.get("CHANNEL_DRAG_MAX_BBL_THICK", .5*values["HBBL"]),
        Z_ref=grid["Z_ref"].reshape(-1)[0])
    shape = h.shape[:-3]+h.shape[-2:]
    fields = {name: torch.zeros_like(h) if name.startswith("Ray_") else
              torch.zeros(shape, dtype=h.dtype, device=h.device) for name in (*STATE_FIELDS, *HELD_FIELDS)}
    return {"controls": controls, "fields": fields, "settings": dict(SETTINGS)}


def first_bottom_boundary(physical, grid, mixing, bottom, dynamics_dt, tracer_dt, *, halo=4, surface_pressure=None):
    """Raw primary state through first diffusion and selected bottom update.

    Supply restored h/Temp/Salt and padded primary u/v with unexchanged halos.
    The source prepares primary velocity halos at width three during startup.
    With USE_PSURF_IN_EOS=False the first bottom call reads unassociated tv%p_surf;
    otherwise supply surface_pressure = tv%p_surf, the exchanged forces%p_surf
    (MOM.F90:764-765), which the GM density and BBL EOS pressures then include.
    Require the selected initial cycle and SETTINGS. Hold the three MEKE
    bottom-energy allocations until the later vertical-friction consumer.
    No later time scheduler or RK2 stage is supplied.
    """
    if bottom["settings"] != SETTINGS:
        raise NotImplementedError("Unselected first bottom boundary settings")
    u, v = tripolar_vector_halos(physical["u"], physical["v"], halo=halo, width=3)
    diffusion = first_thickness_diffusion(physical["h"], physical["Temp"], physical["Salt"],
        grid, mixing, dynamics_dt, tracer_dt, halo=halo, surface_pressure=surface_pressure)
    fields = bottom_boundary_layer(diffusion["h"], u, v, physical["Temp"], physical["Salt"],
        grid, bottom["controls"], bottom["fields"], halo=halo, surface_pressure=surface_pressure)
    return {"physical": {**physical, "h": diffusion["h"], "u": u, "v": v},
            "mixing": diffusion["state"], "bottom": {**bottom, "fields": {**bottom["fields"], **fields}},
            "uhtr": diffusion["uhtr"], "vhtr": diffusion["vhtr"]}
