"""Selected vertical-friction constructor and raw first-call composition.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_vert_friction.F90:vertvisc_init and MOM.F90:initialize_MOM.
See SOURCE_NOTICE.md. This is not complete viscosity or dynamics initialization.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .first_prediction import first_prediction
from .halo import tripolar_scalar_halos
from .vertical_friction import CONTROL_FIELDS, SETTINGS, STATE_FIELDS, vertical_friction


DEFAULTS = {"KVML": -1., "HARMONIC_BL_SCALE": 0.}
OPTIONAL = ("KV_ML_INVZ2",)
HELD_FIELDS = ("a_u_gl90", "a_v_gl90")


def shear_startup_halos(value, *, halo=4):
    """MOM.F90:3813-3814 scalar width-one To_All+Omit_Corners exchange."""
    exchanged = tripolar_scalar_halos(value, halo=halo, width=1)
    x = torch.arange(value.shape[-1], device=value.device)
    y = torch.arange(value.shape[-2], device=value.device)[:, None]
    interior_x = (x >= halo) & (x < value.shape[-1]-halo)
    interior_y = (y >= halo) & (y < value.shape[-2]-halo)
    return torch.where(interior_x | interior_y, exchanged, value)


def initialize_vertical_friction(grid, restored, floating_controls, *, halo=4):
    """Eight independent zero allocations and selected restored shear history.

    Require physical-unit KV, HMIX_FIXED and HBBL scalar FP64 tensors.
    KV_ML_INVZ2 overrides the nonnegative deprecated KVML fallback.
    Require the selected Boussinesq nkml=0 branch, identity Z/L/T units,
    active center shear registration, no vertex/KPP/GL90/shelf alternatives.
    Missing Kv_shear retains its registered source zero allocation; presence
    metadata does not select a replacement when the raw field exists.
    Other diabatic restart fields remain owned by their original constructors.
    """
    required = {"KV", "HMIX_FIXED", "HBBL"}
    if not required <= floating_controls.keys():
        raise ValueError("The source requires KV, HMIX_FIXED and HBBL")
    if set(floating_controls)-required-set(DEFAULTS)-set(OPTIONAL):
        raise NotImplementedError("Unselected vertical-friction constructor control")
    h = restored["values"]["h"]
    anchor = grid["m2_s_to_HZ_T"]
    values = {name: floating_controls.get(name, torch.full_like(anchor, value)) for name, value in DEFAULTS.items()}
    values.update(floating_controls)
    units = {name: grid[name] for name in CONTROL_FIELDS[:4]}
    if h.ndim < 3 or h.dtype != MODEL_DTYPE or halo != 4 or any(
            value.ndim != 0 or value.dtype != h.dtype or value.device != h.device
            for value in (anchor, *units.values(), *values.values())):
        raise ValueError("Vertical constructor requires matching scalar FP64 controls and halo=4")
    old_ml = torch.where(values["KVML"] >= 0., values["KVML"], torch.zeros_like(anchor))
    controls = {**units, "Kv": values["KV"]*anchor, "Hmix": values["HMIX_FIXED"],
        "Kvml_invZ2": values.get("KV_ML_INVZ2", old_ml)*anchor,
        "harm_BL_val": values["HARMONIC_BL_SCALE"], "Hbbl": values["HBBL"]}
    interface_shape = h.shape[:-3]+(h.shape[-3]+1,)+h.shape[-2:]
    fields = {name: torch.zeros(interface_shape, dtype=h.dtype, device=h.device)
              if name.startswith("a_") else torch.zeros_like(h) for name in (*STATE_FIELDS, *HELD_FIELDS)}
    shear = restored["values"]["Kv_shear"]
    if shear.shape != interface_shape or shear.dtype != h.dtype or shear.device != h.device:
        raise ValueError("Restored center shear differs from layer state")
    return {"controls": controls, "settings": dict(SETTINGS), "fields": fields,
            "shear": shear_startup_halos(shear, halo=halo),
            "shear_restored": restored["initialized"]["Kv_shear"]}


def first_vertical_friction(physical, grid, mixing, bottom, prediction_state, boundary, forcing,
                            friction, dynamics_dt, tracer_dt, *, halo=4):
    """Raw prefix through first coefficient/remnant production, before btcalc.

    The selected set_viscous_ML returns without writes: DYNAMIC_VISCOUS_ML
    is False and both shelf-fraction pointers are absent. Its selected fixed
    viscosity path does not consume find_ustar's diagnostic/work result.
    Preserve restored center shear, held GL90 allocations and bottom energy.
    This does not implement barotropic correction, implicit velocity solve,
    complete forcing/wave pre-step, later cycles or complete ocean stepping.
    """
    if friction["settings"] != SETTINGS:
        raise NotImplementedError("Unselected first vertical-friction settings")
    prediction = first_prediction(physical, grid, mixing, bottom, prediction_state,
                                  boundary, forcing, dynamics_dt, tracer_dt, halo=halo)
    prefix, predicted = prediction["prefix"], prediction["predictor"]
    viscosity = {**prefix["bottom"]["fields"], "Kv_shear": friction["shear"]}
    fields = vertical_friction(prefix["physical"]["h"], predicted["up"], predicted["vp"],
        grid, viscosity, friction["controls"], dynamics_dt, friction["fields"], halo=halo)
    return {**prediction, "friction": {**friction, "fields": {**friction["fields"], **fields}}}
