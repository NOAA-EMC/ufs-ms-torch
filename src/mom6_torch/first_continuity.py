"""Selected raw first RK2 continuity and continuity-derived barotropic weights.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2, MOM_continuity_PPM and MOM_barotropic.
See SOURCE_NOTICE.md. This ends before set_dtbt/btstep and implicit velocity.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .barotropic import barotropic_layer_weights
from .barotropic_initialization import allocate_barotropic_continuity
from .continuity import SETTINGS, continuity_ppm
from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .vertical_initialization import first_vertical_friction
from .regions import primal_region


PARAMETERS = ("ETA_TOLERANCE", "VELOCITY_TOLERANCE", "CONTINUITY_CFL_LIMIT")


def initialize_first_continuity(h, grid, floating_controls, *, surface_height, first_direction=0, halo=4):
    """Selected constructor, with categorical direction resolved at input boundary.

    Require the warm branch with both restored barotropic velocity averages:
    startup frhat allocations therefore remain zero before first continuity.
    First_direction takes precedence over FIRST_DIRECTION when registered
    restart metadata is present. No end-of-step alternation occurs here.
    surface_height is the registered sfc allocation in model thickness units,
    not the pressure-force eta_PF. Length/time units are identity.
    This constructs only the fields consumed or changed at this first cut.
    """
    if set(floating_controls)-set(PARAMETERS):
        raise NotImplementedError("Unselected continuity constructor control")
    if type(first_direction) is not int or first_direction not in (0, 1) or halo != 4:
        raise ValueError("First continuity requires static direction 0/1 and halo=4")
    if h.ndim < 3 or h.shape[-3] < 1 or h.dtype != MODEL_DTYPE:
        raise ValueError("First continuity requires FP64 layer/y/x state")
    if surface_height.shape != h.shape[:-3]+h.shape[-2:] \
            or surface_height.dtype != h.dtype or surface_height.device != h.device:
        raise ValueError("First continuity requires matching restored surface height")
    anchor = grid["Angstrom_m"]
    if any(value.ndim != 0 or value.dtype != h.dtype or value.device != h.device
           for value in (anchor, grid["m_to_H"], *floating_controls.values())):
        raise ValueError("Continuity constructor requires matching scalar FP64 controls")
    eta = floating_controls.get("ETA_TOLERANCE", (.5*h.shape[-3])*anchor)
    controls = {"tol_eta": eta*grid["m_to_H"],
        "tol_vel": floating_controls.get("VELOCITY_TOLERANCE", torch.full_like(anchor, 3e8)),
        "CFL_limit_adjust": floating_controls.get("CONTINUITY_CFL_LIMIT", torch.full_like(anchor, .5))}
    return {"controls": controls, "settings": dict(SETTINGS), "first_direction": first_direction,
        "BT_cont": allocate_barotropic_continuity(h), "eta": surface_height.clone(),
        "eta_cor": torch.zeros_like(h[..., 0, :, :]),
        "weights": {name: torch.zeros_like(h) for name in ("frhatu", "frhatv")}}


@primal_region
def barotropic_mass_correction(h, eta, grid, eta_cor, *, halo=4):
    """Boussinesq bt_mass_source(set_cor=True), retaining exterior allocation.

    Subtract bathymetry from the first layer before ordered top-down addition.
    Summing the column first changes native rounding. No OBC applies.
    """
    if h.ndim < 3 or h.shape[-3] < 1 or h.dtype != MODEL_DTYPE or halo != 4:
        raise ValueError("Mass correction requires FP64 layers and halo=4")
    for value in (eta, eta_cor, grid["bathyT"]):
        if value.shape != h.shape[:-3]+h.shape[-2:] or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Mass correction surface differs from the state")
    conversion = grid["Z_to_H"]
    if conversion.ndim != 0 or conversion.dtype != h.dtype or conversion.device != h.device:
        raise ValueError("Mass correction requires matching scalar Z_to_H")
    p = (..., slice(halo, -halo), slice(halo, -halo))
    surface = h[..., 0, :, :][p]-grid["bathyT"][p]*conversion
    for k in range(1, h.shape[-3]):
        surface = surface+h[..., k, :, :][p]
    result = eta_cor.clone()
    result[p] = surface-eta[p]
    return result


def advance_first_continuity(physical, grid, prediction, friction, continuity, dt, *, halo=4):
    """Actual unconstrained first continuity uses u_inst/v_inst, not up/vp.

    Preserve the source width-one eta and width-three CGRID_NE SCALAR_PAIR
    remnant exchanges, mass correction, continuity and FROM_BT_CONT order.
    Return only actual supplied/produced state. Fluxes have source-defined
    rectangles; fresh zeros elsewhere are padding, not source automatic storage.
    All persistent BT_cont exterior cells retain their supplied allocations.
    """
    if continuity["settings"] != SETTINGS:
        raise NotImplementedError("Unselected first continuity settings")
    eta = tripolar_scalar_halos(continuity["eta"], halo=halo, width=1)
    rem_u, rem_v = tripolar_vector_halos(friction["fields"]["visc_rem_u"],
        friction["fields"]["visc_rem_v"], halo=halo, width=3, scalar_pair=True)
    eta_cor = barotropic_mass_correction(physical["h"], eta, grid, continuity["eta_cor"], halo=halo)
    fields = continuity_ppm(physical["h"], physical["u"], physical["v"], grid, dt,
        continuity["controls"], first_direction=continuity["first_direction"],
        visc_rem_u=rem_u, visc_rem_v=rem_v, bt_state=continuity["BT_cont"], halo=halo)
    bt = {name: fields[name] for name in continuity["BT_cont"]}
    weights = barotropic_layer_weights(physical["h"], grid, bt["h_u"], bt["h_v"], halo=halo)
    return {"prediction": {**prediction, "hp": fields["h"]},
        "friction": {**friction, "fields": {**friction["fields"], "visc_rem_u": rem_u, "visc_rem_v": rem_v}},
        "continuity": {**continuity, "BT_cont": bt, "eta": eta, "eta_cor": eta_cor, "weights": weights},
        "fluxes": {name: fields[name] for name in ("uh", "vh")}}


def first_continuity(physical, grid, mixing, bottom, prediction_state, boundary, forcing,
                     friction, continuity, dynamics_dt, tracer_dt, *, halo=4):
    """Compose the raw first vertical prefix through continuity-derived weights.

    This is not a complete barotropic step, RK2 update or ocean interval.
    Later implicit velocity, transport correction and history remain outside.
    """
    vertical = first_vertical_friction(physical, grid, mixing, bottom, prediction_state,
        boundary, forcing, friction, dynamics_dt, tracer_dt, halo=halo)
    advanced = advance_first_continuity(vertical["prefix"]["physical"], grid,
        vertical["predictor"], vertical["friction"], continuity, dynamics_dt, halo=halo)
    return {**vertical, "predictor": advanced["prediction"],
        **{name: advanced[name] for name in ("friction", "continuity", "fluxes")}}
