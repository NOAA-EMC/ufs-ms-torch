"""Selected stateful NUOPC thermodynamic import and common mechanical copy.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
convert_IOB_to_fluxes and copy_common_forcing_fields(skip_pres=True).
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .fixed import _sum_positive_areas
from .forcing_initialization import SETTINGS as CONSTRUCTOR_SETTINGS


BOUNDARY_NAMES = ("q_flux", "t_flux", "lw_flux", "sw_flux_vis_dir", "sw_flux_vis_dif",
                  "sw_flux_nir_dir", "sw_flux_nir_dif", "lprec", "fprec", "lrunoff", "frunoff",
                  "seaice_melt_heat", "seaice_melt", "p", "salt_flux", "ice_fraction", "u10_sqr")
PLANE_NAMES = ("ustar", "ustar_gustless", "tau_mag", "tau_mag_gustless", "evap", "lprec", "fprec",
    "vprec", "lrunoff", "frunoff", "lrunoff_glc", "frunoff_glc", "seaice_melt", "netMassOut", "netMassIn",
    "seaice_melt_heat", "sw", "lw", "latent", "sens", "latent_evap_diag", "latent_fprec_diag",
    "latent_frunoff_diag", "latent_frunoff_glc_diag", "heat_content_cond", "heat_content_lprec",
    "heat_content_fprec", "heat_content_vprec", "heat_content_lrunoff", "heat_content_frunoff",
    "heat_content_lrunoff_glc", "heat_content_frunoff_glc", "heat_content_massout", "heat_content_massin",
    "p_surf", "omega_w2x", "sw_vis_dir", "sw_vis_dif", "sw_nir_dir", "sw_nir_dif", "p_surf_full",
    "salt_flux", "salt_flux_in", "salt_flux_added", "BBL_tidal_dis", "ustar_tidal", "ice_fraction")
ZERO_CONTROLS = ("vPrecGlobalAdj", "vPrecGlobalScl", "saltFluxGlobalAdj", "saltFluxGlobalScl",
                 "netFWGlobalAdj", "netFWGlobalScl")
SETTINGS = {"fluxes_used": False, "gustless_accum_bug": False, "accumulate_p_surf": True}
# Without file tides the constant UTIDE fields enter unchanged; without data runoff the
# host supplies the incoming IOB lrunoff; rigid sea ice is a mechanical-only selection.
_ALTERNATIVE_SETTINGS = {"read_tideamp", "liquid_runoff_from_data", "rigid_sea_ice"}


def import_thermodynamic_forcing(boundary, mechanical, grid, forcing_state, runoff,
                                valid_time, heat_capacity, previous=None, *, halo=4, copy_common=True):
    """Import selected fluxes, then copy physical ustar/tau_mag/omega_w2x.

    Supply the exact BOUNDARY_NAMES physical (...,y,x) tensors, three padded
    mechanical fields, initialized forcing state, padded areaT/mask2dT,
    interpolated physical runoff and scalar valid_time/heat_capacity tensors.
    Use matching FP64 tensors and identity dimensional units. The file runoff
    overrides incoming lrunoff; u10_sqr is ignored because it is unallocated
    for this wave-only, non-CFC/non-MARBL branch. ice_ncat=0; no CESM fields,
    restoration, flux adjustments, custom user forcing or passive tracers.
    Supply nonnegative valid_time and nonnegative area outside numerics.
    The first call allocates 47 independent planes and copies tidal two-cell
    halos. Later calls preserve unwritten values, tides and original C_p.
    The constructor's area_surf changes only while its value is negative.
    Returned p_surf_SSH aliases p_surf. boundary_lrunoff represents the source
    IOB mutation without modifying an input tensor. This import does not
    accumulate unused fluxes or calculate water/enthalpy exchanges downstream.
    Set static copy_common=False for the parent's temporary import before
    forcing_accumulate; that branch does not copy mechanical fields here.
    """
    if type(copy_common) is not bool:
        raise TypeError("Common-copy selection requires static boolean metadata")
    if set(boundary) != set(BOUNDARY_NAMES) or set(mechanical) != {"ustar", "tau_mag", "omega_w2x"}:
        raise ValueError("Selected thermal imports require exact boundary/mechanical keys")
    if set(forcing_state["settings"]) != set(CONSTRUCTOR_SETTINGS) or any(
            type(forcing_state["settings"][name]) is not type(value) or (forcing_state["settings"][name] != value and
                name not in _ALTERNATIVE_SETTINGS)
            for name, value in CONSTRUCTOR_SETTINGS.items()):
        raise NotImplementedError("Unselected thermal forcing constructor")
    mask = grid["mask2dT"]
    if type(halo) is not int or halo < 2 or mask.ndim < 2 or min(mask.shape[-2:]) <= 2*halo:
        raise ValueError("Invalid thermal forcing grid/halo")
    physical = (*mask.shape[:-2], mask.shape[-2]-2*halo, mask.shape[-1]-2*halo)
    if grid["areaT"].shape != mask.shape or any(value.shape != physical for value in (*boundary.values(), runoff)):
        raise ValueError("Thermal boundary extents differ from the physical grid")
    if any(value.shape != mask.shape for value in (*mechanical.values(), *forcing_state["fields"].values())):
        raise ValueError("Thermal mechanical/tidal extents differ from the grid")
    scalars = (*forcing_state["controls"].values(), valid_time, heat_capacity)
    if any(value.ndim != 0 for value in scalars):
        raise ValueError("Thermal numerical controls require scalar tensors")
    tensors = (*boundary.values(), *mechanical.values(), mask, grid["areaT"], runoff,
               *forcing_state["fields"].values(), *scalars)
    if any(value.dtype != MODEL_DTYPE or value.device != mask.device for value in tensors):
        raise TypeError("Thermal imports require matching FP64 tensors")
    state = {"fields": {name: value.clone() for name, value in forcing_state["fields"].items()},
             "controls": {name: value.clone() for name, value in forcing_state["controls"].items()},
             "settings": dict(CONSTRUCTOR_SETTINGS)}
    if previous is None:
        fields = {name: torch.zeros_like(mask) for name in PLANE_NAMES}
        capacity = heat_capacity.clone()
        tide = (..., slice(halo-2, -halo+2), slice(halo-2, -halo+2))
        # A zero stop means the allocation end, not an empty slice.
        if halo == 2: tide = (..., slice(None), slice(None))
        fields["BBL_tidal_dis"][tide] = state["fields"]["TKE_tidal"][tide]
        fields["ustar_tidal"][tide] = state["fields"]["ustar_tidal"][tide]
    else:
        if set(previous["settings"]) != set(SETTINGS) or any(
                type(previous["settings"][name]) is not type(value) or
                (name != "fluxes_used" and previous["settings"][name] != value)
                for name, value in SETTINGS.items()) or set(previous["fields"]) != {*PLANE_NAMES, "p_surf_SSH"}:
            raise NotImplementedError("Unselected thermal forcing history")
        fields = {name: previous["fields"][name].clone() for name in PLANE_NAMES}
        if any(value.shape != mask.shape or value.dtype != mask.dtype or value.device != mask.device for value in fields.values()):
            raise ValueError("Thermal history extents/precision differ from the grid")
        if set(previous["controls"]) != {*ZERO_CONTROLS, "C_p", "dt_buoy_accum"}:
            raise ValueError("Incomplete thermal scalar history")
        if any(value.ndim != 0 or value.dtype != mask.dtype or value.device != mask.device for value in previous["controls"].values()):
            raise ValueError("Thermal scalar history requires matching FP64 scalars")
        capacity = previous["controls"]["C_p"].clone()
    p = (..., slice(halo, -halo), slice(halo, -halo)); wet = mask[p]
    area = state["controls"]["area_surf"]
    state["controls"]["area_surf"] = torch.where(area < 0., _sum_positive_areas(grid["areaT"][p]*wet), area)
    fields["vprec"][p].zero_()
    for target, source in (("lprec", "lprec"), ("fprec", "fprec"), ("evap", "q_flux"),
                           ("frunoff", "frunoff"), ("lw", "lw_flux"), ("sens", "t_flux")):
        fields[target][p] = boundary[source]*wet
    fields["lrunoff"][p] = runoff*wet
    fields["seaice_melt_heat"][p] = wet*boundary["seaice_melt_heat"]
    fields["seaice_melt"][p] = wet*boundary["seaice_melt"]
    fusion, vapor = state["controls"]["latent_heat_fusion"], state["controls"]["latent_heat_vapor"]
    latent = torch.zeros_like(wet)-boundary["fprec"]*fusion
    latent = latent-boundary["frunoff"]*fusion
    latent = latent+boundary["q_flux"]*vapor
    fields["latent"][p] = wet*latent
    fields["latent_fprec_diag"][p] = (-wet*boundary["fprec"])*fusion
    fields["latent_frunoff_diag"][p] = (-wet*boundary["frunoff"])*fusion
    fields["latent_evap_diag"][p] = (wet*boundary["q_flux"])*vapor
    for name in ("vis_dir", "vis_dif", "nir_dir", "nir_dif"):
        fields["sw_"+name][p] = wet*boundary["sw_flux_"+name]
    fields["sw"][p] = ((fields["sw_vis_dir"][p]+fields["sw_vis_dif"][p])+fields["sw_nir_dir"][p])+fields["sw_nir_dif"][p]
    fields["ice_fraction"][p] = wet*boundary["ice_fraction"]
    pressure = wet*boundary["p"]; cap = state["controls"]["max_p_surf"]
    fields["p_surf_full"][p] = pressure
    fields["p_surf"][p] = torch.where(cap >= 0., torch.where(pressure <= cap, pressure, cap), pressure)
    # Source salt_flux is reset before adding the incoming salt flux.
    fields["salt_flux"][p] = wet*(torch.zeros_like(wet)+boundary["salt_flux"])
    fields["salt_flux_in"][p] = wet*boundary["salt_flux"]
    if copy_common:
        for name, value in mechanical.items(): fields[name][p] = value[p]
    fields["p_surf_SSH"] = fields["p_surf"]
    controls = {name: valid_time.new_zeros(()) for name in ZERO_CONTROLS}
    controls.update(C_p=capacity, dt_buoy_accum=valid_time.clone())
    return {"fields": fields, "controls": controls, "settings": dict(SETTINGS),
            "forcing_state": state, "boundary_lrunoff": runoff.clone()}


# fluxes_accumulate's running-mean planes (MOM_forcing_type.F90:2446-2528), in source order, as far as this selection
# allocates them (no heat_added, heat_content_evap, ice-shelf or coupler tracer fluxes).
ACCUMULATED = ("evap", "lprec", "fprec", "vprec", "lrunoff", "frunoff", "lrunoff_glc", "frunoff_glc", "seaice_melt",
               "sw", "sw_vis_dir", "sw_vis_dif", "sw_nir_dir", "sw_nir_dif", "lw", "latent", "sens", "salt_flux",
               "heat_content_cond", "heat_content_lprec", "heat_content_fprec", "heat_content_vprec",
               "heat_content_lrunoff", "heat_content_frunoff", "heat_content_lrunoff_glc", "heat_content_frunoff_glc")


def forcing_accumulate(flux_tmp, forces, fluxes, *, halo=4):
    """forcing_accumulate (fluxes_accumulate with forces) then copy_back_forcing_fields (MOM_forcing_type.F90:2360-2644,
    2667-2691), as update_ocean_model calls them while fluxes_used is false (mom_ocean_model_nuopc.F90:604-627).

    flux_tmp is this coupling interval's import (copy_common=False), fluxes the running mean of the earlier intervals
    of the thermodynamic cycle, forces the mechanical fields ("fields" planes with halos). Physical cells only, as the
    source loops; halos keep their values. Returns new (fluxes, forces) dicts; the inputs are not modified. The new
    fluxes' weight wt2 is not returned: only generic tracer fluxes read it, which this selection does not have."""
    if fluxes["settings"]["fluxes_used"]:
        raise ValueError("forcing_accumulate augments unused fluxes only")
    old, new = fluxes["controls"]["dt_buoy_accum"], flux_tmp["controls"]["dt_buoy_accum"]
    wt1 = old/(old+new)
    wt2 = 1.0-wt1
    p = (..., slice(halo, -halo), slice(halo, -halo))
    a, t, m = fluxes["fields"], flux_tmp["fields"], forces["fields"]
    out = {n: x.clone() for n, x in a.items() if n != "p_surf_SSH"}
    for name in ("p_surf", "p_surf_full"):
        out[name][p] = m[name][p]
    for name in ("ustar", "tau_mag"):
        out[name][p] = wt1*a[name][p]+wt2*m[name][p]
    out["ustar_gustless"][p] = (t["ustar_gustless"][p] if fluxes["settings"]["gustless_accum_bug"] else
                                wt1*a["ustar_gustless"][p]+wt2*t["ustar_gustless"][p])
    out["tau_mag_gustless"][p] = wt1*a["tau_mag_gustless"][p]+wt2*t["tau_mag_gustless"][p]
    for name in ACCUMULATED:
        out[name][p] = wt1*a[name][p]+wt2*t[name][p]
    out["p_surf_SSH"] = out["p_surf"]
    mechanical = dict(m)
    for name in ("ustar", "omega_w2x", "tau_mag"):
        mechanical[name] = m[name].clone()
        mechanical[name][p] = out[name][p]
    return ({**fluxes, "fields": out, "controls": {**fluxes["controls"], "dt_buoy_accum": old+new}},
            {**forces, "fields": mechanical})
