# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Host-side CCPP interstitial rules shared by the SA-SAS deep and shallow ports.

* ``ConvectionTracerLayout``: the convective-tracer bookkeeping of
  ``CCPP_typedefs.F90::gfs_interstitial_setup_tracers`` (``otsptflag``,
  ``tracers_total``, ``ntk``, ``nn``, ``nsamftrac``, ``nscav``) for a tracer table.
* ``build_clw``: the ``clw`` construction of ``GFS_suite_interstitial_3_run`` (and the
  identical refresh in ``GFS_DCNV_generic_post_run``): transported tracers in
  ``otsptflag`` order from slot 3, ice/water in slots 1/2 by microphysics code.
* ``samf_water_reconciliation``: the MPAS SAMF water reconciliation of the Fortran reference
  ``GFS_DCNV_generic_post_run`` / ``GFS_SCNV_generic_post_run``. Column sums run level by level in the
  Fortran order; there is no host synchronisation and its fail-closed guards are
  returned as an ``errflg`` tensor.

All tracer indices below are 1-based CCPP indices; 0 means "absent".

Two terms used in the conservation helpers below:

* Physics-group entry state: the temperature and specific humidity of each cell when the physics group that
  contains convection starts (``phase_entry_temperature`` and ``q``). It stays fixed for the whole group, so the
  dry-air mass of a cell and the heat of a phase change do not depend on what earlier schemes of the group did.
* Moist thermodynamics: water uses mixing ratios per dry-air mass and constant-kappa
  atmospheric heat capacities. Phase heat uses the frozen group-entry temperature,
  including the finite change in mixture heat capacity at the native commit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from ufs_physics_common.thermo import (
    FUSION_HEAT, moist_heat_capacity, phase_latent_heat, water_heat_capacities, water_internal_energies,
)

from sa_sas_deep_convection_torch.constants import HVAP, TTP


def reconstruct_vapor_heat_flux(heat, vapor_flux, mass_flux, interface_vapor,
                                layer_mass, active_faces, active_layers, latent):
    """Replace centered environmental latent transport with the consumed TVD flux.

    SAMF's heat feedback already contains ``latent*mass_flux*interface_vapor``.
    Its water feedback instead consumes the limited ``vapor_flux``. Replace that
    face contribution before forming temperature, rather than cancelling a
    column heat residual. Dry-static heat, plume phase changes and boundary
    sources are untouched. This is the source's dilute caloric equation, not a
    complete native moist-enthalpy/pressure-work mapping.
    """
    difference = torch.where(active_faces, latent*(vapor_flux-mass_flux*interface_vapor), 0.)
    faces = torch.nn.functional.pad(difference, (1, 0))
    increment = torch.where(active_layers, (faces[:, 1:]-faces[:, :-1])/layer_mass[:, :-1], 0.)
    return heat + torch.nn.functional.pad(increment, (0, 1))


def environment_vapor_heat(vapor_flux, mass_flux, temperature, vapor, entry_temperature,
                           entry_vapor, layer_mass, active_faces, active_layers, cp, rd, rv,
                           layer_geopotential, liquid=0., ice=0.):
    """Native caloric RHS for the consumed environmental return, per pressure mass.

    The dilute heat ledger already pairs Lv with this water divergence. Its
    temperature feedback therefore supplies no vapor transport heat. The native
    commit supplies receiver e_v(T_entry)*dq. Add donor h_v(T_native)*F minus
    that receiver term, with the common latent reference cancelled analytically.
    Plume/launch transfers, phase changes, dry-static heat and borrowing remain
    separate. Both unit-cloud closure and final feedback consume this RHS;
    the dilute heat ledger itself keeps its original meaning.
    """
    read_faces = active_faces & (mass_flux != 0.)
    read_cells = (torch.nn.functional.pad(read_faces, (0, 1))
                  | torch.nn.functional.pad(read_faces, (1, 0)))
    native, anchor = _native_environment_temperature(
        temperature, vapor, entry_temperature, entry_vapor, read_cells, cp, rd, rv,
        liquid=liquid, ice=ice)
    donor = torch.where(mass_flux >= 0., native[:, 1:], native[:, :-1])
    heat = vapor_transport_heat(vapor_flux, donor, anchor, layer_mass, active_faces, active_layers, cp, rd, rv)
    layers = torch.nn.functional.pad(active_layers, (0, 1))
    face_geopotential = .5*(layer_geopotential[:, :-1]+layer_geopotential[:, 1:])
    return heat + water_transport_work(vapor_flux, layer_geopotential, face_geopotential,
                                      layer_mass, active_faces, layers)


def momentum_transport_heat(u_before, v_before, u_after, v_after):
    """Kinetic-energy change (J/kg) of a layer under the convective momentum transport; its negative returns as
    local heat.

    The PBL and GWD return the resolved kinetic energy they remove. Upstream SAMF does not, which leaves a deficit in
    the global energy budget of the convection step. The matching Fortran statement uses the same operation order."""
    return 0.5*((u_after-u_before)*(u_after+u_before)+(v_after-v_before)*(v_after+v_before))


def vapor_borrowing_heat(before, after, temperature, entry_temperature, entry_vapor,
                         layer_mass, layer_geopotential, active, cp, rd, rv,
                         liquid=0., ice=0.):
    """Carry donor enthalpy and PE with the actual positivity-borrowing mass.

    Vapor amounts use frozen entry pressure mass. Positive layers donate in
    proportion to the existing borrowing rule. Negative layers receive that
    donor mixture. This supplies the explicit transfer's heat,not a column
    energy residual. The final native temperature retains the finite capacity
    change. Only donating layers enter the donor-temperature calculation.
    """
    from ufs_physics_common.ordered_sum import level_sum

    change = torch.where(active, after-before, 0.)
    take, give = torch.clamp_min(-change, 0.), torch.clamp_min(change, 0.)
    donors = take > 0.
    anchor = torch.where(active, entry_temperature, 273.16)
    donor_anchor = torch.where(donors, anchor, 273.16)
    dry = torch.where(donors, 1.-entry_vapor, 1.)
    ratio = torch.where(donors, before, 0.)/dry
    liquid = torch.where(donors, liquid+torch.zeros_like(before), 0.)
    ice = torch.where(donors, ice+torch.zeros_like(before), 0.)
    capacity = moist_heat_capacity(ratio, liquid, ice, cp=cp, rd=rd, rv=rv)
    donor = donor_anchor+cp*(torch.where(donors, temperature, 273.16)-donor_anchor)/(dry*capacity)
    cv_vapor, _, _ = water_heat_capacities(cp=cp, rd=rd, rv=rv)
    sensible = (cv_vapor+rv)*(donor-273.16)
    mass = torch.where(active, layer_mass, 1.)
    phi = torch.where(active, layer_geopotential, 0.)
    donor_mass = mass*take
    total = level_sum(donor_mass, dim=1)
    mean = level_sum(donor_mass*(sensible+phi), dim=1)/torch.where(total > 0., total, 1.)
    receiver_reference = rv*273.16-cv_vapor*(anchor-273.16)
    return give*(mean[:, None]+receiver_reference-phi)-take*(sensible+receiver_reference)


def water_transport_work(water_flux, layer_geopotential, face_geopotential,
                          layer_mass, active_faces, active_layers):
    """Internal-energy work of an explicit water flux on fixed native geometry.

    Positive flux enters the lower cell. Water carries h_water + Phi at the
    face; its added receiver mass already carries Phi_cell. This adds their
    difference to heat, before any endpoint state exists. Local phase changes
    transfer no total water and are not gravitational work. Condensate fluxes,
    precipitation drag and momentum exchange need their own actual operands.
    """
    flux = torch.where(active_faces, water_flux, 0.)
    face = torch.where(active_faces, face_geopotential, 0.)
    lower = torch.where(active_faces, layer_geopotential[:, :-1], 0.)
    upper = torch.where(active_faces, layer_geopotential[:, 1:], 0.)
    work = (torch.nn.functional.pad((face-lower)*flux, (0, 1))
            -torch.nn.functional.pad((face-upper)*flux, (1, 0)))
    return torch.where(active_layers, work/torch.where(active_layers, layer_mass, 1.), 0.)


def rain_face_geopotentials(layer_geopotential):
    """Use SAMF's native-center faces and its host's zero ground geopotential.

    microphysics_prefix.get_phi supplies geometry relative to the surface.
    The top face has no incoming rain; use its native center there.
    """
    face = .5*(layer_geopotential[:, :-1]+layer_geopotential[:, 1:])
    lower = torch.nn.functional.pad(face, (1, 0))
    upper = (torch.nn.functional.pad(face, (0, 1))
             +torch.nn.functional.pad(layer_geopotential[:, -1:], (face.shape[1], 0)))
    return upper, lower


def rain_transport_work(incoming, outgoing, cell_geopotential, upper_geopotential,
                        lower_geopotential, layer_mass, active):
    """Convert actual downward rain fall to heat per frozen pressure mass.

    Rain amounts are kg/m2. Generation and evaporation change local water PE;
    this face work leaves exactly the explicit upper/lower energy flux.
    Liquid sensible energy uses a separate flux with these same mass faces.
    """
    rain_in = torch.where(active, incoming, 0.)
    rain_out = torch.where(active, outgoing, 0.)
    cell = torch.where(active, cell_geopotential, 0.)
    upper = torch.where(active, upper_geopotential, 0.)
    lower = torch.where(active, lower_geopotential, 0.)
    mass = torch.where(active, layer_mass, 1.)
    return ((upper-cell)*rain_in-(lower-cell)*rain_out)/mass


def convective_native_temperature(temperature, vapor, entry_temperature, entry_vapor,
                                  host, cloud, layout, cp, rd, rv):
    """Actual native temperature before rain, including all retained water."""
    liquid, ice = convective_condensate_ratios(vapor, host, cloud, layout)
    return _native_environment_temperature(temperature, vapor, entry_temperature,
        entry_vapor, torch.ones_like(vapor, dtype=torch.bool), cp, rd, rv,
        liquid=liquid, ice=ice)[0]


def convective_condensate_ratios(vapor, host, cloud, layout):
    """Cloud plus untransported precipitation on native dry-air mass."""
    dry = 1.-vapor
    liquid = torch.clamp_min(cloud[..., 1], 0.)/dry
    ice = torch.clamp_min(cloud[..., 0], 0.)/dry
    host_dry = 1.-host[..., 0]
    for name in ("ntrw", "ntsw", "ntgl"):
        index = layout.index(name)
        if index > 0:
            amount = host[..., index-1]/host_dry
            if name == "ntrw":
                liquid = liquid+amount
            else:
                ice = ice+amount
    return liquid, ice


def _native_environment_temperature(temperature, vapor, entry_temperature, entry_vapor,
                                     read_cells, cp, rd, rv, *, liquid=0., ice=0.):
    """Use the native commit's temperature for a masked environmental donor."""
    anchor = torch.where(read_cells, entry_temperature, 273.16)
    source_temperature = torch.where(read_cells, temperature, 273.16)
    current_vapor = torch.where(read_cells, vapor, 0.)
    entry_dry = torch.where(read_cells, 1.-entry_vapor, 1.)
    ratio = current_vapor/(1.-current_vapor)
    liquid = torch.where(read_cells, liquid+torch.zeros_like(temperature), 0.)
    ice = torch.where(read_cells, ice+torch.zeros_like(temperature), 0.)
    capacity = moist_heat_capacity(ratio, liquid, ice, cp=cp, rd=rd, rv=rv)
    native = anchor + cp*(source_temperature-anchor)/(entry_dry*capacity)
    return native, anchor


def vapor_transport_heat(vapor_flux, donor_temperature, entry_temperature,
                         layer_mass, active_faces, active_layers, cp, rd, rv):
    """Native thermal RHS for an explicit vapor stream, per pressure mass.

    Positive face flux enters the lower cell. The caller supplies the actual
    native donor temperature, not the receiver's temperature or total plume
    water interpreted as vapor. Callers mask nonphysical operands before this
    algebra; environmental return does so before its native-state conversion.
    The frozen-entry composition contribution is already in the native commit.
    Cancel its common latent reference before forming the donor-enthalpy RHS.
    This operator does not derive plume vapor, phase heat or dry-air work.
    """
    flux = torch.where(active_faces, vapor_flux, 0.)
    cp_vapor = water_heat_capacities(cp=cp, rd=rd, rv=rv)[0]+rv
    lower = (rv*entry_temperature[:, :-1]
             + cp_vapor*(donor_temperature-entry_temperature[:, :-1]))*flux
    upper = (rv*entry_temperature[:, 1:]
             + cp_vapor*(donor_temperature-entry_temperature[:, 1:]))*flux
    exchange = (torch.nn.functional.pad(lower, (0, 1))
                - torch.nn.functional.pad(upper, (1, 0)))
    layers = torch.nn.functional.pad(active_layers, (0, 1))
    return torch.where(layers, exchange/torch.where(layers, layer_mass, 1.), 0.)


def updraft_vapor_partition(total, saturation, temperature, buoyancy_heat,
                            cloud_layers, el2orc, latent):
    """Recover vapor before downdraft processing overwrites updraft buoyancy.

    SAMF carries vapor plus retained liquid in qcko. Its saturation solve
    defines the vapor part; export alone does not identify phase production.
    Below cloud base no saturation adjustment occurs.
    """
    t = torch.where(cloud_layers, temperature, 1.)
    qs = torch.where(cloud_layers, saturation, 0.)
    buoyancy = torch.where(cloud_layers, buoyancy_heat, 0.)
    gamma = el2orc*qs/(t**2)
    saturated = qs+gamma*buoyancy/(latent*(1.+gamma))
    return torch.where(cloud_layers, torch.minimum(total, saturated), total)


def plume_vapor_heat(cnvflg, kb, jmin, ktcon, eta, etad, edto, updraft_vapor,
                     downdraft_vapor, updraft_heat, downdraft_heat, height,
                     launch_vapor, water_rate, entry_temperature, layer_mass,
                     cp, rd, rv, latent, grav, layer_geopotential,
                     updraft_total, cloud_top_liquid, downdraft_total):
    """Conservative native calorics of the explicit deep-plume vapor streams.

    The source's Cp*T+Lv*q+gz ledger stays unchanged. Replace its vapor
    reference-energy flux Lv*Fv with h_v(T_plume)*Fv, and replace the
    receiver Lv*dq with e_v(T_entry)*dq supplied by the native commit.
    Thus the added RHS is div((h_v-Lv)*Fv)+(Lv-e_v)*dq. dq includes
    launch withdrawals and non-face vapor sources, not just face divergence.
    No endpoint energy or diagnosed energy residual enters this operator.
    Plume temperatures come from the source's vapor-only static heat.
    Retained updraft liquid, including separated cloud-top liquid, carries its
    sensible enthalpy. Actual detrainment and rain production supply the local
    liquid reference term. Downdraft water is vapor, not retained liquid.
    This does not change diagnostic buoyancy or momentum work.
    """
    levels = torch.arange(1, layer_mass.shape[1], dtype=kb.dtype, device=kb.device)[None]
    active = cnvflg[:, None] != 0
    up = active & (levels >= kb[:, None]) & (levels < ktcon[:, None])
    down = active & (levels <= jmin[:, None]) & (levels < ktcon[:, None])
    up_mass = torch.where(up, eta[:, :-1], 0.)
    down_mass = torch.where(down, edto[:, None], 0.)*torch.where(down, etad[:, :-1], 0.)
    up_v = torch.where(up, updraft_vapor[:, :-1], 0.)
    down_v = torch.where(down, downdraft_vapor[:, :-1], 0.)
    up_t = (torch.where(up, updraft_heat[:, :-1], cp*273.16)
            -grav*torch.where(up, height[:, :-1], 0.)-latent*up_v)/cp
    down_t = (torch.where(down, downdraft_heat[:, :-1], cp*273.16)
              -grav*torch.where(down, height[:, :-1], 0.)-latent*down_v)/cp
    cp_vapor = water_heat_capacities(cp=cp, rd=rd, rv=rv)[0]+rv
    flux = cp_vapor*((up_t-273.16)*(-up_mass*up_v)
                       +(down_t-273.16)*(down_mass*down_v))
    # Use the same launch operands as N, before it adds the environmental return.
    launch_q = torch.where(up | down, launch_vapor[:, :-1], 0.)
    launch_up = torch.where(up & (levels == kb[:, None]), up_mass*launch_q, 0.)
    launch_down = torch.where(down & (levels == jmin[:, None]), down_mass*launch_q, 0.)
    launch = (torch.nn.functional.pad(launch_up, (0, 1))
              +torch.nn.functional.pad(launch_down, (1, 0)))
    layer = active & (torch.arange(1, layer_mass.shape[1]+1, device=kb.device)[None] <= ktcon[:, None])
    heat = plume_reference_heat(flux, water_rate, entry_temperature, layer_mass, layer, cp, rd, rv, launch)
    top_liquid = torch.where(up & (levels == ktcon[:, None]-1), cloud_top_liquid[:, None], 0.)
    up_total = torch.where(up, updraft_total[:, :-1], 0.)+top_liquid
    down_total = torch.where(down, downdraft_total[:, :-1], 0.)
    water_flux = -up_mass*up_total+down_mass*down_total
    face_geopotential = .5*(layer_geopotential[:, :-1]+layer_geopotential[:, 1:])
    return heat + water_transport_work(water_flux, layer_geopotential, face_geopotential,
                                      layer_mass, up | down, layer)


def plume_reference_heat(reference_flux, water_rate, entry_temperature, layer_mass,
                         active_layers, cp, rd, rv, launch=None):
    """Convert an explicit plume's Lv ledger to native vapor calorics.

    The caller masks its face flux before arithmetic. The actual water rate
    includes non-face sources. Deep convection supplies N's launch withdrawals;
    shallow convection instead has an explicit base face outside its feedback.
    """
    divergence = (torch.nn.functional.pad(reference_flux, (0, 1))
                  -torch.nn.functional.pad(reference_flux, (1, 0)))
    mass = torch.where(active_layers, layer_mass, 1.)
    anchor = torch.where(active_layers, entry_temperature, 273.16)
    rate = torch.where(active_layers, water_rate, 0.)
    if launch is not None:
        rate = rate-launch/mass
    reference_change = rv*273.16-water_heat_capacities(cp=cp, rd=rd, rv=rv)[0]*(anchor-273.16)
    return torch.where(active_layers, divergence/mass+reference_change*rate, 0.)


def shallow_plume_vapor_heat(cnvflg, kb, kbcon, ktcon, eta, total, saturation,
                             temperature, buoyancy_heat, plume_heat, height,
                             water_rate, entry_temperature, layer_mass,
                             environment_temperature, environment_vapor, entry_vapor,
                             cp, rd, rv, latent, el2orc, grav, layer_geopotential,
                             cloud_top_liquid, environment_liquid=0., environment_ice=0.):
    """Native shallow-plume calorics before the environmental return is added.

    qcko includes retained liquid. Recover the source's saturation-defined vapor
    before evaluating its diagnostic plume temperature. The base face remains
    explicit; cells at and below kb receive no shallow feedback. Its vapor has
    no phase adjustment and uses the native donor of the opposite return flux,
    not the diagnostic temperature interpolated onto the launch interface.
    Gravitational work uses total transported water, including separated
    cloud-top liquid. Liquid sensible enthalpy uses these same mass faces.
    """
    levels = torch.arange(1, layer_mass.shape[1]+1, dtype=kb.dtype, device=kb.device)[None]
    active = cnvflg[:, None] != 0
    cloud = active & (levels > kb[:, None]) & (levels >= kbcon[:, None]) & (levels < ktcon[:, None])
    vapor = updraft_vapor_partition(total, saturation, temperature, buoyancy_heat, cloud, el2orc, latent)
    faces = active & (levels[:, :-1] >= kb[:, None]) & (levels[:, :-1] < ktcon[:, None])
    base = faces & (levels[:, :-1] == kb[:, None])
    interior = faces & ~base
    source_vapor = torch.where(faces, vapor[:, :-1], 0.)
    source_temperature = (torch.where(interior, plume_heat[:, :-1], cp*273.16)
                          -grav*torch.where(interior, height[:, :-1], 0.)
                          -latent*torch.where(interior, source_vapor, 0.))/cp
    donor, _ = _native_environment_temperature(
        environment_temperature[:, 1:], environment_vapor[:, 1:], entry_temperature[:, 1:],
        entry_vapor[:, 1:], base & (eta[:, :-1] != 0.), cp, rd, rv,
        liquid=(environment_liquid+torch.zeros_like(environment_vapor))[:, 1:],
        ice=(environment_ice+torch.zeros_like(environment_vapor))[:, 1:])
    source_temperature = torch.where(base, donor, source_temperature)
    flux = -torch.where(faces, eta[:, :-1], 0.)*source_vapor
    cp_vapor = water_heat_capacities(cp=cp, rd=rd, rv=rv)[0]+rv
    reference_flux = cp_vapor*(source_temperature-273.16)*flux
    layers = active & (levels > kb[:, None]) & (levels <= ktcon[:, None])
    heat = plume_reference_heat(reference_flux, water_rate, entry_temperature, layer_mass, layers, cp, rd, rv)
    face_geopotential = .5*(layer_geopotential[:, :-1]+layer_geopotential[:, 1:])
    top_liquid = torch.where(faces & (levels[:, :-1] == ktcon[:, None]-1), cloud_top_liquid[:, None], 0.)
    mass_flux = -torch.where(faces, eta[:, :-1], 0.)
    total_water = torch.where(faces, total[:, :-1], 0.)+top_liquid
    water_flux = mass_flux*total_water
    return heat + water_transport_work(water_flux, layer_geopotential, face_geopotential,
                                      layer_mass, faces, layers)


def pressure_mass_vapor(vapor, entry_vapor, active):
    """Express current native vapor on the frozen feedback pressure mass."""
    denominator = torch.where(active, 1. - vapor, 1.)
    entry_dry = torch.where(active, 1. - entry_vapor, 1.)
    return torch.where(active, vapor * entry_dry / denominator, vapor)


def gas_mass_vapor(pressure_vapor, entry_vapor, active):
    """Restore gas-specific humidity after pressure-mass feedback and borrowing."""
    entry_dry = torch.where(active, 1. - entry_vapor, 1.)
    amount = torch.where(active, pressure_vapor, 0.)
    return torch.where(active, amount / (entry_dry + amount), pressure_vapor)


def pressure_mass_condensate(amount, vapor, entry_vapor, active):
    """Convert known detrainment per entry pressure mass to current gas mass."""
    denominator = torch.where(active, 1. - entry_vapor, 1.)
    current_dry = torch.where(active, 1. - vapor, 1.)
    return torch.where(active, amount, 0.) * current_dry / denominator


def detrain_cloud_condensate(ice, liquid, temperature, vapor, entry_vapor, amount, active, cp,
                            phase_temperature=None):
    """Add detrained condensate to the ice and liquid tracers, and heat the cell by the fusion heat of the ice part.

    Deliberate change from GFS v17 (samfdeepcnv.F, samfshalcnv.F):
    upstream adds the condensate without heating, so the newly frozen part gives no fusion heat. Here it warms the
    cell by the temperature-dependent fusion heat per unit of ice on the
    physics-group entry gas mass. The finite native commit uses the same
    frozen temperature to account for the change in water heat capacity.
    """
    fraction = torch.clamp((263.16 - temperature) * (1.0 / (263.16 - 233.16)), min=0., max=1.)
    has_liquid = liquid > -999.
    ice_amount = torch.where(has_liquid, amount * fraction, amount)
    ice = torch.where(active, ice + ice_amount, ice)
    liquid = torch.where(active & has_liquid, liquid + amount * (1. - fraction), liquid)
    # Tracers use current gas mass; Cp heat uses frozen group-entry gas mass.
    denominator = torch.where(active, 1. - vapor, 1.)
    latent = FUSION_HEAT  # constant-kappa: liquid and ice heat capacities are zero
    heat = (latent / cp) * (1. - entry_vapor) * ice_amount / denominator
    temperature = torch.where(active, temperature + heat, temperature)
    return ice, liquid, temperature


def evaporate_convective_rain(vapor, temperature, amount, entry_vapor, entry_temperature, active, cp, rd, rv):
    """Evaporate ``amount`` of convective rain into the cell's vapour and cool the cell by its latent heat.

    Deliberate change from GFS v17 (samfdeepcnv.F, samfshalcnv.F):
    upstream adds ``amount`` to the specific humidity and cools by ``hvap/cp`` at any temperature. Here the vapour
    increment adds exactly ``amount`` of water on the physics-group entry dry-air mass, the other tracers keep their
    dry ratios (``rescale_convective_tracers``), and the cooling uses the latent heat at the entry temperature, so
    the transfer conserves water and MPAS internal energy. It changes the evaporating cells' humidity and
    temperature by a small fraction of the increment.
    """
    before_den = torch.where(active, 1. - vapor, 1.)
    entry_den = torch.where(active, 1. - entry_vapor, 1.)
    amount = torch.where(active, amount, 0.)
    increment = amount * before_den * before_den / (entry_den + amount * before_den)
    changed_vapor = torch.where(active, vapor + increment, vapor)
    anchor = torch.where(active, entry_temperature, 273.16)
    latent = phase_latent_heat(HVAP, anchor, cp, rd, rv, TTP)
    cooling = (latent / cp) * amount
    changed_temperature = torch.where(active, temperature - cooling, temperature)
    return changed_vapor, changed_temperature, cooling


def convective_rain_scale(before_vapor, after_vapor):
    """Moist-to-moist ratio factor ``(1 - after)/(1 - before)`` of a vapour change; 1 where the vapour did not change
    (the inactive denominator is replaced before the division, so its derivative stays finite)."""
    changed = before_vapor != after_vapor
    denominator = torch.where(changed, 1. - before_vapor, 1.)
    return torch.where(changed, (1. - after_vapor) / denominator, 1.)


def rescale_convective_tracers(tracers, before_vapor, after_vapor, tke_slot):
    """Rescale the non-vapour tracers so their dry-air ratios stay fixed when rain evaporates into vapour (the TKE
    slot and absent condensate slots are left as they are)."""
    scale = convective_rain_scale(before_vapor, after_vapor)
    slots = torch.arange(tracers.shape[2], device=tracers.device)
    preserve = (slots == tke_slot) | ((slots < 2) & (tracers <= -999.))
    return torch.where(preserve, tracers, tracers * scale[..., None])


def native_tracer_feedback(tendency, entry_vapor, active, tke_slot):
    """Map a TKE flux divergence from entry pressure mass to native dry mass."""
    denominator = torch.where(active, 1. - entry_vapor, 1.)
    slots = torch.arange(tendency.shape[2], device=tendency.device)
    return torch.where(slots == tke_slot, tendency / denominator[..., None], tendency)


def rain_host_tracer_tendencies(host, scale, vapor_tendency, dt):
    """Carry the known mass-basis transfer through untransported host species.

    The post replaces cloud/transported slots with their full core tendencies.
    """
    other = (host[..., 1:] * scale[..., None] - host[..., 1:]) / dt
    return torch.cat((vapor_tendency[..., None], other), dim=2)

# CCPP GFS_typedefs.F90 microphysics codes.
IMP_PHYSICS_CODES = {
    "wsm6": 6,
    "thompson": 8,
    "mg": 10,
    "gfdl": 11,
    "fer_hires": 15,
    "nssl": 17,
    "nssl2mccn": 18,
    "tempo": 88,
}

INDEX_NAMES = (
    "ntqv", "ntcw", "ntiw", "ntrw", "ntsw", "ntgl", "ntclamt", "ntrnc", "ntsnc", "ntgnc",
    "ntlnc", "ntinc", "ntoz", "ntke", "nthl", "nthnc", "ntgv", "nthv", "ntccn", "ntccna",
    "ntrz", "ntgz", "nthz", "ntsigma", "ntomega",
)
# CCPP_typedefs.F90: tracers that are never convectively transported.
OTSPT_EXCLUDED = (
    "ntcw", "ntiw", "ntclamt", "ntrw", "ntsw", "ntrnc", "ntlnc", "ntinc", "ntsnc", "ntgl", "ntgnc",
    "nthl", "nthnc", "ntgv", "nthv", "ntccn", "ntccna", "ntrz", "ntgz", "nthz", "ntsigma", "ntomega",
)
# MPAS host tracer table (qv qc qr qi qs qg ni nr sgs_tke o3mr).
MPAS_TEMPO_TRACERS = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
MPAS_TEMPO_INDICES = {
    "ntqv": 1, "ntcw": 2, "ntrw": 3, "ntiw": 4, "ntsw": 5, "ntgl": 6,
    "ntinc": 7, "ntrnc": 8, "ntke": 9, "ntoz": 10,
}
MPAS_NWAT = 6  # MPAS atmos_model.F90 Cfg%nwat


@dataclass(frozen=True)
class ConvectionTracerLayout:
    """Convective tracer bookkeeping for one tracer table (all indices 1-based)."""

    name: str
    ntrac: int
    nn: int
    ntr: int
    ntk: int
    itc: int
    ntc: int
    otsptflag: tuple[bool, ...]
    tracers_total: int
    indices: tuple[tuple[str, int], ...]

    def index(self, name: str) -> int:
        return dict(self.indices).get(name, 0)

    def as_config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ntrac": self.ntrac,
            "nn": self.nn,
            "ntr": self.ntr,
            "ntk": self.ntk,
            "itc": self.itc,
            "ntc": self.ntc,
            "otsptflag": list(self.otsptflag),
            "tracers_total": self.tracers_total,
            "indices": dict(self.indices),
        }


def ccpp_convective_tracers(
    ntrac: int, indices: Mapping[str, int], *, satmedmf: bool, trans_trac: bool, ncnd: int
) -> dict[str, Any]:
    """``CCPP_typedefs.F90`` rule (cscnv=ras=do_shoc=.false., trans_aero=.false.)."""

    otsptflag = [True] * ntrac
    tracers_total = 0
    ntk = 0
    if satmedmf or trans_trac:
        excluded = {int(indices.get(name, 0)) for name in OTSPT_EXCLUDED} - {0}
        tracers = 2
        for n in range(2, ntrac + 1):
            transported = n not in excluded
            otsptflag[n - 1] = transported
            if transported:
                tracers += 1
                if int(indices.get("ntke", 0)) == n:
                    ntk = tracers
        tracers_total = tracers - 2
    if int(indices.get("ntiw", 0)) > 0:
        absent = sum(1 for name in ("ntclamt", "ntsigma", "ntomega") if int(indices.get(name, 0)) > 0)
        nn = ntrac - 1 - absent
    elif int(indices.get("ntcw", 0)) > 0:
        nn = ntrac
    else:
        nn = ntrac + 1
    return {
        "otsptflag": tuple(otsptflag),
        "tracers_total": tracers_total,
        "nsamftrac": tracers_total if (satmedmf or trans_trac) else 0,
        "ntk": ntk,
        "nn": nn,
        "nscav": ntrac - ncnd + 2,
        "itc": 0,
    }


def mpas_tempo_layout(*, ntc: int | None = None) -> ConvectionTracerLayout:
    """MPAS/TEMPO transport layout; pass the actual cap's ntchm as ntc.

    Without ``ntc`` the chemistry extent is nscav.
    """

    rule = ccpp_convective_tracers(
        len(MPAS_TEMPO_TRACERS), MPAS_TEMPO_INDICES, satmedmf=True, trans_trac=True, ncnd=MPAS_NWAT - 1
    )
    # nscav sizes a different host work array. The SAMF cap passes ntchm,
    # which is zero without chemistry; the chemistry test case passes nscav instead.
    if ntc is not None and (type(ntc) is not int or ntc < 0):
        raise ValueError("MPAS convection chemistry extent must be a static nonnegative integer")
    return ConvectionTracerLayout(
        name="mpas_tempo",
        ntrac=len(MPAS_TEMPO_TRACERS),
        nn=rule["nn"],
        ntr=rule["nsamftrac"],
        ntk=rule["ntk"],
        itc=rule["itc"],
        ntc=rule["nscav"] if ntc is None else ntc,
        otsptflag=rule["otsptflag"],
        tracers_total=rule["tracers_total"],
        indices=tuple(sorted(MPAS_TEMPO_INDICES.items())),
    )


def legacy_layout(ntrac: int, *, indices: Mapping[str, int], ntk: int, itc: int, ntc: int) -> ConvectionTracerLayout:
    """The default tracer table: nn=ntrac+2, all tracers but qv transported."""

    return ConvectionTracerLayout(
        name="legacy",
        ntrac=ntrac,
        nn=ntrac + 2,
        ntr=ntrac,
        ntk=ntk,
        itc=itc,
        ntc=ntc,
        otsptflag=(False, *([True] * (ntrac - 1))),
        tracers_total=ntrac,
        indices=tuple(sorted((k, int(v)) for k, v in indices.items() if int(v) > 0)),
    )


def layout_from_config(value: Any) -> ConvectionTracerLayout | None:
    """Decode ``config['tracer_layout']`` (a layout, a mapping, or ``'mpas_tempo'``)."""

    if value is None:
        return None
    if isinstance(value, ConvectionTracerLayout):
        return value
    if isinstance(value, str):
        if value == "mpas_tempo":
            return mpas_tempo_layout()
        raise ValueError(f"unknown tracer layout {value!r}")
    if isinstance(value, Mapping):
        indices = {str(k): int(v) for k, v in dict(value["indices"]).items() if int(v) > 0}
        return ConvectionTracerLayout(
            name=str(value.get("name", "custom")),
            ntrac=int(value["ntrac"]),
            nn=int(value["nn"]),
            ntr=int(value["ntr"]),
            ntk=int(value["ntk"]),
            itc=int(value["itc"]),
            ntc=int(value["ntc"]),
            otsptflag=tuple(bool(v) for v in value["otsptflag"]),
            tracers_total=int(value["tracers_total"]),
            indices=tuple(sorted(indices.items())),
        )
    raise TypeError(f"tracer_layout must be a layout, mapping or name, got {type(value).__name__}")


def transported_slots(layout: ConvectionTracerLayout) -> tuple[tuple[int, int], ...]:
    """(gq0 0-based index, clw 0-based slot) pairs of the otsptflag loop (n=2..ntrac)."""

    pairs = []
    tracers = 2
    for n in range(2, layout.ntrac + 1):
        if layout.otsptflag[n - 1]:
            tracers += 1
            pairs.append((n - 1, tracers - 1))
    return tuple(pairs)


def refreshes_ice_water(imp_physics: int | None) -> bool:
    if imp_physics is None:
        return True
    return imp_physics in {IMP_PHYSICS_CODES[name] for name in ("thompson", "tempo", "nssl", "wsm6", "mg", "fer_hires")}


def build_clw(
    gq0: torch.Tensor,
    clw: torch.Tensor,
    layout: ConvectionTracerLayout,
    *,
    imp_physics: int | None,
    transport: bool,
) -> torch.Tensor:
    """``GFS_suite_interstitial_3`` / ``GFS_DCNV_generic_post`` clw refresh (pure tensor ops)."""

    clw = clw.clone()
    if transport:
        for source, slot in transported_slots(layout):
            clw[:, :, slot] = gq0[:, :, source]
    ntcw, ntiw = layout.index("ntcw"), layout.index("ntiw")
    if imp_physics == IMP_PHYSICS_CODES["gfdl"]:
        clw[:, :, 0] = gq0[:, :, ntcw - 1]
    elif refreshes_ice_water(imp_physics):
        clw[:, :, 0] = gq0[:, :, ntiw - 1]
        clw[:, :, 1] = gq0[:, :, ntcw - 1]
    return clw


def tendencies_from_dclw(
    ten_q: torch.Tensor, dclw: torch.Tensor, layout: ConvectionTracerLayout, *, is_gfdl: bool
) -> torch.Tensor:
    """The post-scheme ``ten_q`` fill from ``dclw`` (identical in DCNV and SCNV post)."""

    ten_q = ten_q.clone()
    if layout.tracers_total > 0:
        for target, slot in transported_slots(layout):
            ten_q[:, :, target] = dclw[:, :, slot]
    ntcw, ntiw = layout.index("ntcw"), layout.index("ntiw")
    if ntcw > 0:
        if is_gfdl:
            ten_q[:, :, ntcw - 1] = dclw[:, :, 0] + dclw[:, :, 1]
        elif ntiw > 0:
            ten_q[:, :, ntiw - 1] = dclw[:, :, 0]
            ten_q[:, :, ntcw - 1] = dclw[:, :, 1]
        else:
            ten_q[:, :, ntcw - 1] = dclw[:, :, 0] + dclw[:, :, 1]
    return ten_q


def interface_pressure(psp: torch.Tensor, delp: torch.Tensor) -> torch.Tensor:
    """prsi(:,1)=ps, prsi(:,k+1)=prsi(:,k)-delp(:,k), one level at a time."""

    levels = [psp]
    for k in range(delp.shape[1]):
        levels.append(levels[-1] - delp[:, k])
    return torch.stack(levels, dim=1)


def _container_water_levels(values: torch.Tensor, km: int, water_slots: tuple[int, ...]) -> torch.Tensor:
    # Same slot order as _container_water, for all levels at once. The sum starts at +0.0 (a -0.0
    # first slot becomes +0.0, as in _container_water) without a zero-filled temporary.
    if not water_slots:
        return torch.zeros_like(values[:, :km, 0])
    total = values[:, :km, water_slots[0]] + 0.0
    for slot in water_slots[1:]:
        total = total + values[:, :km, slot]
    return total


def _native_water_change_levels(before, after, water_slots, vapour_slot):
    """Difference of native water ratios without subtracting nearly equal totals."""
    q_before, q_after = before[:, :, vapour_slot], after[:, :, vapour_slot]
    before_den = torch.where(q_before < 1.0, 1.0 - q_before, 1.0)
    after_den = torch.where(q_after < 1.0, 1.0 - q_after, 1.0)
    increment = torch.zeros_like(q_before)
    for slot in water_slots:
        increment = increment + (after[:, :, slot] - before[:, :, slot])
    water_before = _container_water_levels(before, before.shape[1], water_slots)
    return (increment * before_den + water_before * (q_after - q_before)) / (after_den * before_den)


def samf_water_reconciliation(
    gq0: torch.Tensor,
    gt0: torch.Tensor,
    save_q: torch.Tensor,
    rain1: torch.Tensor,
    area: torch.Tensor,
    prsi: torch.Tensor,
    frain: torch.Tensor,
    con_g: torch.Tensor,
    con_cp: torch.Tensor,
    con_hvap: torch.Tensor,
    layout: ConvectionTracerLayout,
    *,
    delt: torch.Tensor,
    entry_qv: torch.Tensor,
    entry_temperature: torch.Tensor,
    con_rd: torch.Tensor,
    con_rv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MPAS SAMF water reconciliation; returns (gq0, gt0, errflg).

    The convective rain that leaves a column must equal the water the column lost. The reconciliation (an MPAS
    coupling step in the GFS_DCNV/SCNV generic post, not in upstream GFS v17) moves the column's residual into its
    vapour, as a fraction of the column vapour limited per step. Deliberate changes in this port and its Fortran
    reference: the residual is measured and applied as water mass on the physics-group entry dry-air mass, the
    other tracers keep their dry ratios, and the vapour change exchanges constant-kappa vapour internal energy at
    the entry temperature. This preserves the correction's internal energy, not convection's full budget.
    Reconciliation remains a water-residual workaround, not a causal repair of its mass transport.
    The Fortran error returns become ``errflg = 1`` without a host read.
    """

    ncol, km, ntrac = gq0.shape
    qv = layout.index("ntqv")
    if not 1 <= qv <= ntrac:
        raise ValueError("water reconciliation requires a valid ntqv")
    water_slots = tuple(
        index - 1
        for index in (layout.index(name) for name in ("ntqv", "ntcw", "ntiw", "ntrw", "ntsw", "ntgl"))
        if 1 <= index <= ntrac
    )
    zero = torch.zeros_like(rain1)
    positive_geometry = (area > 0.0) & (con_g > 0.0)
    if entry_qv.shape != gq0.shape[:2]:
        raise ValueError("water reconciliation requires frozen group-entry humidity")
    if entry_temperature.shape != gt0.shape:
        raise ValueError("water reconciliation requires frozen group-entry temperature")
    safe_g = torch.where(con_g > 0.0, con_g, 1.0)
    layer_mass = torch.where(positive_geometry[:, None], area[:, None] * torch.abs(prsi[:, :km] - prsi[:, 1:km + 1]) / safe_g, 0.0)
    layer_mass = layer_mass * (1.0 - entry_qv)
    requested = area * 1000.0 * frain * rain1
    qv_all = gq0[:, :km, qv - 1]
    before_qv = save_q[:, :km, qv - 1]
    valid_mass = (entry_qv >= 0.0) & (entry_qv < 1.0) & (qv_all < 1.0) & (before_qv < 1.0)
    denominator = torch.where(qv_all < 1.0, 1.0 - qv_all, 1.0)
    # Column sums in level order, read level by level from the [ncol, km] terms (no level-major copy).
    water_change = layer_mass * _native_water_change_levels(save_q, gq0, water_slots, qv - 1)
    positive_qv = torch.clamp_min(qv_all, 0.0)
    vapour_mass = layer_mass * positive_qv / denominator
    column_delta, column_qv_mass = requested, zero
    for k in range(km):
        column_delta = column_delta + water_change[:, k]
        column_qv_mass = column_qv_mass + vapour_mass[:, k]
    # The relative bounds below count float64 rounding steps (5e-13 = 2252 ulp); in float32 the
    # same count is scaled by the epsilon ratio (``relative`` is 5e-13 exactly in float64).
    # MPS forward AD in 2.8 cannot create this constant through a dual tensor's new_tensor. A fill, not
    # torch.tensor: a tensor from host data is a host-to-device copy, which CUDA/ROCm graph capture refuses.
    relative = torch.full((), 5.0e-13 * (torch.finfo(gq0.dtype).eps / 2.0 ** -52), dtype=gq0.dtype, device=gq0.device)
    # A closed column's storage rounding is bounded below by the producer-conditioned storage_roundoff term (after
    # the reconciliation), not by a blanket multiple of the column vapour.
    column_tol = torch.clamp_min(relative * (torch.abs(column_delta) + requested), 1.0)
    has_vapour = column_qv_mass > 0.0
    fraction = torch.where(has_vapour, -column_delta / torch.where(has_vapour, column_qv_mass, 1.0), zero)
    error = ((~has_vapour) & (torch.abs(column_delta) > column_tol)
             | ~valid_mass.all(dim=1) | ~positive_geometry | (con_cp <= con_rd) | (con_hvap <= 0.0)
             | (con_rd <= 0.0) | (con_rv <= 0.0) | (entry_temperature <= 0.0).any(dim=1))
    # The residual of a call grows with the call: 1% of column vapour at dt 300 s, the same bound per second at any step.
    safe_fraction = (torch.abs(fraction) <= 1.0e-2 * delt / 300.0) & (fraction >= -1.0)
    error = error | ~safe_fraction
    fraction = torch.where(safe_fraction, fraction, 0.0)

    eps64 = torch.finfo(gq0.dtype).eps
    safe_rd = torch.where(con_rd > 0.0, con_rd, 1.0)
    native_latent = water_internal_energies(entry_temperature, cp=con_cp, rd=safe_rd, rv=con_rv, l0=con_hvap, ttp=TTP)[0]
    # Solve the moist/dry transformation exactly, without a no-op ratio round trip.
    requested_dry = fraction[:, None] * positive_qv / denominator
    requested_k = fraction[:, None] * positive_qv * (1.0 - qv_all) / (1.0 + fraction[:, None] * positive_qv)
    reconciled = qv_all + requested_k
    roundoff_tol = 64.0 * eps64 * torch.maximum(torch.maximum(torch.ones_like(qv_all), torch.abs(qv_all)), torch.abs(requested_k))
    error = error | (reconciled < -roundoff_tol).any(dim=1)
    floored = reconciled < 0.0
    reconciled = torch.where(floored, 0.0, reconciled)
    new_denominator = torch.where(reconciled < 1.0, 1.0 - reconciled, 1.0)
    dry_correction = (reconciled - qv_all) / (new_denominator * denominator)
    native_phase_energy = native_latent * dry_correction
    temperature_correction = -(1.0 - entry_qv) * native_phase_energy / torch.where(con_cp > 0.0, con_cp, 1.0)
    error = error | (reconciled >= 1.0).any(dim=1)
    # Storage rounds q + dq even when dq is smaller than one q ULP. Bound that
    # absolute error, not a multiple of dq. Other water slots also round the
    # denominator ratio and product (four eps is conservative for these three
    # operations). The two denominators retain the native-ratio conditioning.
    other_water = torch.zeros_like(qv_all)
    for slot in water_slots:
        if slot != qv - 1:
            other_water = other_water + torch.abs(gq0[:, :km, slot])
    storage_roundoff = (eps64 * layer_mass
        * (torch.maximum(positive_qv, reconciled) + 4.0 * other_water)
        / (denominator * new_denominator))
    # The running minimum only feeds the fail-closed min_qv < 0 guard; min is exact in any order.
    min_qv = torch.minimum(torch.full_like(rain1, torch.finfo(gq0.dtype).max), reconciled.amin(dim=1))
    terms = (
        layer_mass * dry_correction,
        torch.where(floored, layer_mass * (dry_correction - requested_dry), 0.0),
        layer_mass * con_cp * temperature_correction / (1.0 - entry_qv),
        layer_mass * native_phase_energy,
        storage_roundoff,
    )
    sums = [zero] * len(terms)  # +0.0 starts, as the zero-filled sums before
    for k in range(km):
        sums = [total + term[:, k] for total, term in zip(sums, terms)]
    applied, floor_water, thermal, latent, column_storage_roundoff = sums
    qv_new = reconciled
    t_new = gt0[:, :km] + temperature_correction
    slots = torch.arange(ntrac, device=gq0.device)
    rescale = (1.0 - qv_new) / denominator
    gq0 = torch.where(slots == qv - 1, qv_new[:, :, None],
                     torch.where(slots == layout.index("ntke") - 1, gq0, gq0 * rescale[:, :, None]))
    actual_change = layer_mass * _native_water_change_levels(save_q, gq0, water_slots, qv - 1)
    actual_residual = requested
    for k in range(km):
        actual_residual = actual_residual + actual_change[:, k]
    column_tol = torch.maximum(column_tol, column_storage_roundoff)
    error = error | (torch.abs(actual_residual) > column_tol)
    # Aggregate fail-closed guards (column totals; reduction order is not Fortran's,
    # these only decide errflg and never change state).
    raw_total = column_delta.sum()
    applied_total = applied.sum()
    thermal_total = thermal.sum()
    latent_total = latent.sum()
    # The totals are sums of cancelling column values, so their rounding follows the size of those values and not of
    # the totals: in FP32 a chunk total near zero can fail by rounding alone.
    water_scale = torch.abs(column_delta).sum() + torch.abs(applied).sum()
    energy_scale = torch.abs(thermal).sum() + torch.abs(latent).sum()
    # The applied change of a reconciled column rounds as its stored vapour does (column_tol above): the total
    # admits eight steps of the reconciled columns' vapour too. Without it, a few reconciled columns of a coarse
    # mesh failed by rounding alone (x1.162 FP32, two columns at 0.03-0.05 steps, above the change-scaled bound).
    reconciled_vapour = torch.where(fraction != 0.0, column_qv_mass, 0.0).sum()
    # A tensor constant, as ``relative``: MPS forward AD makes a Python float times a 0-d dual tensor float64.
    vapour_steps = torch.full((), 8.0 * torch.finfo(gq0.dtype).eps, dtype=gq0.dtype, device=gq0.device)
    # The storage rounding of the reconciled columns only: a column without a water change stores its water unchanged.
    water_tol = torch.maximum(
        torch.clamp_min(relative * water_scale + vapour_steps * reconciled_vapour, 1.0),
        torch.where(fraction != 0.0, column_storage_roundoff, 0.0).sum())
    energy_tol = torch.clamp_min(relative * energy_scale, 1.0)
    aggregate_error = (
        (torch.abs(raw_total + applied_total) > water_tol)
        | (torch.abs(floor_water.sum()) > water_tol)
        | (torch.abs(thermal_total + latent_total) > energy_tol)
        | (min_qv.min() < 0.0)
    )
    gt0 = t_new
    errflg = (error.any() | aggregate_error).to(gq0.dtype)
    return gq0, gt0, errflg
