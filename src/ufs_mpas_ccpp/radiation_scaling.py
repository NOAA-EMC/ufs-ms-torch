# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""dcyc2t3: consume held radiation inside the physics group.

The selected source disables the LW Jacobian adjustment. Its optional Jacobian
branch remains unsupported; it must not silently use unadjusted heating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping

import torch
from mpas_pytorch import _torch_compat as torch_compat
from rrtmgp_radiation_torch.post import compute_heating_rate
from sa_tke_edmf_torch.diagnostics import add_diagnostic_

from .containers import Statein, Stateout
from .grid import Grid
from .radiation import RadiationCarry
from .surface_containers import Sfcprop
from .runtime_policy import glue
from .precision import working_like


@dataclass(frozen=True)
class RadiationScalingControl:
    dtf: float
    dtp: float
    fhswr: float
    tend_opt_rad_scaler: int
    lssav: bool
    ldiag3d: bool
    lsidea: bool
    use_LW_jacobian: bool
    use_med_flux: bool
    do_sppt: bool
    ca_global: bool
    pert_radtend: bool
    index_of_temperature: int
    index_of_process_longwave: int
    index_of_process_shortwave: int

    def __post_init__(self):
        for name in (
            "lssav",
            "ldiag3d",
            "lsidea",
            "use_LW_jacobian",
            "use_med_flux",
            "do_sppt",
            "ca_global",
            "pert_radtend",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError("radiation scaling switches must be static booleans")
        if self.use_LW_jacobian:
            raise NotImplementedError("LW Jacobian adjustment is not ported")
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in (self.dtf, self.dtp, self.fhswr)
        ):
            raise ValueError("radiation scaling intervals must be positive and static")
        if type(
            self.tend_opt_rad_scaler
        ) is not int or self.tend_opt_rad_scaler not in (1, 2, 3, 4):
            raise ValueError("radiation tendency application control must be 1-4")
        if any(
            type(v) is not int or v < 1
            for v in (
                self.index_of_temperature,
                self.index_of_process_longwave,
                self.index_of_process_shortwave,
            )
        ):
            raise ValueError(
                "radiation diagnostic indices use source one-based numbering"
            )


def lw_surface_boundary(up, down, response_up, response_down, air_scale, emission, emissivity, active):
    """Close a gray surface against its frozen, normalized spectral response.

    The existing lowest-air-temperature proxy scales the atmospheric-source part
    of both profiles. It is an approximation, not a new full radiation solve.
    """
    positive = response_up > 0.0
    denominator = torch.where(positive, response_up, 1.0)
    reflectivity = response_down / denominator
    feedback_denominator = 1.0 - (1.0 - emissivity) * reflectivity
    admitted = (positive & torch.isfinite(reflectivity) & (reflectivity >= 0.0)
        & (reflectivity < 1.0) & torch.isfinite(air_scale) & (air_scale > 0.0)
        & torch.isfinite(emission) & (emission >= 0.0)
        & (emissivity > 0.0) & (emissivity <= 1.0)
        & (feedback_denominator > 0.0))
    torch_compat.assert_async((~active | admitted).all(), "invalid held LW surface response")
    safe = torch.where(active, feedback_denominator, 1.0)
    updated_down = (air_scale * (down - reflectivity * up) + reflectivity * emission) / safe
    updated_up = emission + (1.0 - emissivity) * updated_down
    return updated_up, updated_down, reflectivity / safe


def held_lw_fluxes(up, down, response_up, response_down, scale, up_surface, *, active=None):
    """Scale the atmospheric emission of the held profiles and replace their surface emission by ``up_surface``."""
    denominator = (response_up[:, :1] if active is None else
        torch.where(active, response_up[:, 0], 1.0)[:, None])
    normalized_up, normalized_down = response_up / denominator, response_down / denominator
    updated_up = scale[:, None] * (up - normalized_up * up[:, :1]) + normalized_up * up_surface[:, None]
    updated_down = scale[:, None] * (down - normalized_down * up[:, :1]) + normalized_down * up_surface[:, None]
    return updated_up, updated_down


def ice_lw_boundary(statein, prefix):
    """Shared composite emission and downward flux for the actual ice boundary."""
    work, surface, carry = prefix.interstitial, prefix.sfcprop, prefix.carry
    active = (work["islmsk_cice"] == 2) & (surface.use_lake_model != 1)
    land = torch.where(active, work["frland"], 0.0)
    fraction = torch.where(active, surface.fice, 1.0)
    ice_area = (1.0 - land) * fraction
    water_area = 1.0 - land - ice_area
    ice_t = torch.where(active, surface.tisfc, 260.0)
    land_t = torch.where(active & (land > 0.0), surface.tsfcl, 260.0)
    ice_eps = torch.where(active, surface.emis_ice, 1.0)
    water_eps = torch.where(active, surface.emis_wat, 1.0)
    land_eps = torch.where(active & (land > 0.0), surface.emis_lnd, 1.0)
    eps = land * land_eps + ice_area * ice_eps + water_area * water_eps
    ice_squared, land_squared = ice_t * ice_t, land_t * land_t
    water_squared = torch.full_like(ice_t, 271.2) * 271.2
    emission = (land * land_eps * 5.670400e-8 * land_squared * land_squared
        + ice_area * ice_eps * 5.670400e-8 * ice_squared * ice_squared
        + water_area * water_eps * 5.670400e-8 * water_squared * water_squared)
    ratio = statein.tgrs[:, 0] / carry.radtend["tsflw"]
    ratio_squared = ratio * ratio
    scale = ratio_squared * ratio_squared
    coupling = carry.coupling
    up, down, response = lw_surface_boundary(coupling["fluxlwUP_radtime"][:, 0],
        coupling["fluxlwDOWN_radtime"][:, 0], coupling["fluxlwUP_response"][:, 0],
        coupling["fluxlwDOWN_response"][:, 0], scale, emission, eps, active)
    return active, up, down, ice_eps * ice_area * response, scale


def apply_ice_lw_exchange(statein, prefix, *, dtidx, control):
    """Apply the solved ice flux profile before PBL, with one matching heat increment."""
    active, up_surface, down_surface, _, scale = ice_lw_boundary(statein, prefix)
    return _apply_lw_flux_profile(statein, prefix, active, up_surface, down_surface, scale,
        dtidx=dtidx, control=control)


def land_lw_boundary(statein, prefix):
    """Use the actual Noah-MP net flux, not a temperature-based reconstruction."""
    work, surface, carry = prefix.interstitial, prefix.sfcprop, prefix.carry
    active = (work["frland"] == 1.) & (work["islmsk_cice"] == 1) & (surface.use_lake_model != 1)
    eps = torch.where(active, surface.emis_lnd, 1.)
    used_down = torch.where(active, carry.coupling["land_lw_down"], 0.)
    emission = torch.where(active, carry.coupling["land_net_lw"], 0.) + eps * used_down
    ratio = statein.tgrs[:, 0] / carry.radtend["tsflw"]
    ratio_squared = ratio * ratio
    scale = ratio_squared * ratio_squared
    coupling = carry.coupling
    up, down, _ = lw_surface_boundary(coupling["fluxlwUP_radtime"][:, 0],
        coupling["fluxlwDOWN_radtime"][:, 0], coupling["fluxlwUP_response"][:, 0],
        coupling["fluxlwDOWN_response"][:, 0], scale, emission, eps, active)
    return active, up, down, scale


def water_lw_boundary(statein, prefix, emission):
    """Solve the water boundary from the emission actually consumed by NSST."""
    work, surface, carry = prefix.interstitial, prefix.sfcprop, prefix.carry
    active = (work["islmsk_cice"] == 0) & (surface.use_lake_model != 1)
    torch_compat.assert_async((~active | (work["frland"] == 0.)).all(),
        "shared NSST LW solve requires nonfractional ocean columns")
    eps = torch.where(active, surface.emis_wat, 1.)
    emitted = torch.where(active, emission, 0.)
    ratio = statein.tgrs[:, 0] / carry.radtend["tsflw"]
    squared = ratio * ratio
    scale = squared * squared
    c = carry.coupling
    up, down, _ = lw_surface_boundary(c["fluxlwUP_radtime"][:, 0], c["fluxlwDOWN_radtime"][:, 0],
        c["fluxlwUP_response"][:, 0], c["fluxlwDOWN_response"][:, 0], scale, emitted, eps, active)
    return active, up, down, scale


def apply_surface_lw_exchange(statein, prefix, *, dtidx, control):
    """Commit solved ice, land and water LW profiles once before PBL."""
    prefix = apply_ice_lw_exchange(statein, prefix, dtidx=dtidx, control=control)
    active, up, down, scale = land_lw_boundary(statein, prefix)
    prefix = _apply_lw_flux_profile(statein, prefix, active, up, down, scale, dtidx=dtidx, control=control)
    return apply_water_lw_exchange(statein, prefix, dtidx=dtidx, control=control)


def apply_water_lw_exchange(statein, prefix, *, dtidx, control):
    """Apply the committed NSST boundary, not the subsequently updated skin temperature."""
    active, up, down, scale = water_lw_boundary(statein, prefix, prefix.carry.coupling["water_lw_emission"])
    return _apply_lw_flux_profile(statein, prefix, active, up, down, scale, dtidx=dtidx, control=control)


def _apply_lw_flux_profile(statein, prefix, active, up_surface, down_surface, scale, *, dtidx, control):
    """Apply one disjoint surface boundary without overwriting another tile's update."""
    carry = prefix.carry
    coupling, diag, work = dict(carry.coupling), dict(carry.intdiag), dict(prefix.interstitial)
    response_up = coupling["fluxlwUP_response"]
    response_down = coupling["fluxlwDOWN_response"]
    reference_up, reference_down = coupling["fluxlwUP_radtime"], coupling["fluxlwDOWN_radtime"]
    up, down = held_lw_fluxes(reference_up, reference_down, response_up, response_down, scale, up_surface,
        active=active)
    heating = compute_heating_rate(up.T, down.T, statein.prsi.T).T
    heating = torch.where(active[:, None], heating, coupling["htrlw"])
    # Subtract the mass-corrected heat already applied this step, not the reference K/s.
    baseline = held_heating_on_current_mass(carry.radtend["htrlw"], coupling["radiation_dp"],
        statein.prsi[:, :-1] - statein.prsi[:, 1:])
    delta = torch.where(active[:, None], heating-baseline, 0.)
    coupling["htrlw"] = heating
    work["ten_t"] = work["ten_t"] + delta
    stateout = prefix.stateout
    option = control.tend_opt_rad_scaler
    if option in (1, 3):
        stateout = replace(stateout, gt0=stateout.gt0 + control.dtp * delta)
    elif option == 2:
        work["dtdt"] = work["dtdt"] + delta
    for name, value in (("ulwsfci", up_surface), ("dlwsfci", down_surface)):
        current = torch.where(active, value, diag[name])
        if control.lssav:
            bucket = name[:-1]
            diag[bucket] = diag[bucket] + (current - diag[name]) * control.dtf
        diag[name] = current
    diag["topflw_upfxc"] = torch.where(active, up[:, -1], diag["topflw_upfxc"])
    for suffix, eps in (("ice", prefix.sfcprop.emis_ice), ("water", prefix.sfcprop.emis_wat),
                        ("land", prefix.sfcprop.emis_lnd)):
        name = f"gabsbdlw_{suffix}"
        if name in work:
            work[name] = torch.where(active, eps * down_surface, work[name])
    if control.lssav and control.ldiag3d and not control.lsidea:
        diagnostic = diag["dtend"].clone()
        index = dtidx[control.index_of_temperature - 1, control.index_of_process_longwave - 1]
        add_diagnostic_(diagnostic, delta * control.dtf, index)
        diag["dtend"] = diagnostic
    return replace(prefix, stateout=stateout, carry=replace(carry, coupling=coupling, intdiag=diag), interstitial=work)


def scale_radiation(
    inputs: Mapping[str, torch.Tensor],
    control: RadiationScalingControl,
) -> dict[str, torch.Tensor]:
    """Column-first source arguments and writes, without a host numerical bridge."""
    ncol, nlev = inputs["gt0"].shape
    device = inputs["gt0"].device
    for name, value in inputs.items():
        if value.device != device or (value.dtype not in (torch.int32, torch.bool)
                                      and not working_like(value, inputs["gt0"])):
            raise ValueError(f"invalid radiation scaling operand {name}")
    for name in ("gt0", "gq0", "dqdt"):
        torch_compat.assert_async(
            torch.isfinite(inputs[name]).all(), f"non-finite dcyc2t3 entry {name}"
        )
    torch_compat.assert_async(
        (inputs["tsflw"] > 0).all(), "invalid held LW surface-air temperature"
    )

    # These loop bounds depend only on the source's static timestep configuration.
    tem1 = control.fhswr / control.dtf
    nstp = max(6, math.floor(tem1) + int(tem1 - math.floor(tem1) >= 0.5))
    ratio = nstp / tem1
    nstl = max(1, math.floor(ratio) + int(ratio - math.floor(ratio) >= 0.5))
    pid12 = math.pi / 12.0
    if nstl == 1:
        cns = (
            pid12 * (inputs["solhr"] + control.dtf * (1.0 / 7200.0) - 12.0)
            + inputs["slag"]
        )
        xcosz = inputs["sdec"] * inputs["sinlat"] + inputs["cdec"] * inputs[
            "coslat"
        ] * torch.cos(cns + inputs["xlon"])
    elif nstl == nstp:
        xcosz = inputs["coszen"]
    else:
        rstl = 1.0 / nstl
        solang = pid12 * (inputs["solhr"] - 12.0)
        anginc = pid12 * control.dtf * (1.0 / 3600.0) * rstl
        xcosz = torch.zeros_like(inputs["coszen"])
        istsun = torch.zeros_like(inputs["coszen"], dtype=torch.int32)
        for it in range(1, nstl + 1):
            cns = solang + (it - 0.5) * anginc + inputs["slag"]
            coszn = inputs["sdec"] * inputs["sinlat"] + inputs["cdec"] * inputs[
                "coslat"
            ] * torch.cos(cns + inputs["xlon"])
            xcosz = xcosz + torch.clamp_min(coszn, 0.0)
            istsun = istsun + (coszn > 0.0001).to(torch.int32)
        xcosz = torch.where(istsun > 0, xcosz / torch.clamp_min(istsun, 1), xcosz)

    daylight = (xcosz > 0.0001) & (inputs["coszen"] > 0.0001)
    xmu = torch.where(
        daylight, xcosz / torch.where(daylight, inputs["coszen"], 1.0), 0.0
    )
    tem1 = inputs["tf"] / inputs["tsflw"]
    tem2 = tem1 * tem1
    down_lw = inputs["sfcdlw"] * tem2 * tem2
    out = dict(inputs)
    out.update(xcosz=xcosz, xmu=xmu, adjsfcdlw=down_lw)
    for surface, mask in (("lnd", "dry"), ("ice", "icy"), ("wat", "wet")):
        active = inputs[mask]
        skin = torch.where(active, inputs[f"tsfc_{surface}"], 1.0)
        squared = skin * skin
        emissivity = inputs[f"sfcemis_{surface}"]
        up_lw = (
            emissivity * 5.670400e-8 * squared * squared + (1.0 - emissivity) * down_lw
        )
        if surface == "wat" and control.use_med_flux:
            up_lw = torch.where(
                inputs["sfculw_med"] > 0.0001, inputs["sfculw_med"], up_lw
            )
        name = f"adjsfculw_{surface}"
        out[name] = torch.where(active, up_lw, inputs[name])
    for output, source in (
        ("adjsfcnsw", "sfcnsw"),
        ("adjsfcdsw", "sfcdsw"),
        ("adjsfcdswc", "sfcdswc"),
        ("adjnirbmu", "sfcnirbmu"),
        ("adjnirdfu", "sfcnirdfu"),
        ("adjvisbmu", "sfcvisbmu"),
        ("adjvisdfu", "sfcvisdfu"),
        ("adjnirbmd", "sfcnirbmd"),
        ("adjnirdfd", "sfcnirdfd"),
        ("adjvisbmd", "sfcvisbmd"),
        ("adjvisdfd", "sfcvisdfd"),
    ):
        out[output] = inputs[source] * xmu

    sw = inputs["swh"] * xmu[:, None]
    out["ten_t"] = sw + inputs["hlw"]
    for name in ("ten_u", "ten_v"):
        out[name] = torch.zeros_like(inputs["gt0"])
    out["ten_q"] = torch.zeros_like(inputs["gq0"])
    if control.do_sppt or control.ca_global:
        if control.pert_radtend:
            out["dtdtnp"] = (
                inputs["dtdtnp"] + inputs["swhc"] * xmu[:, None] + inputs["hlwc"]
            )
        else:
            out["dtdtnp"] = inputs["dtdtnp"] + sw + inputs["hlw"]
    for state, accumulated, tendency in (
        ("gt0", "dtdt", "ten_t"),
        ("gu0", "dudt", "ten_u"),
        ("gv0", "dvdt", "ten_v"),
        ("gq0", "dqdt", "ten_q"),
    ):
        option = control.tend_opt_rad_scaler
        if option == 1:
            out[state] = inputs[state] + control.dtp * out[tendency]
        elif option == 2:
            out[accumulated] = inputs[accumulated] + out[tendency]
        elif option == 3:
            out[state] = inputs[state] + control.dtp * (
                inputs[accumulated] + out[tendency]
            )
            out[accumulated] = torch.zeros_like(inputs[accumulated])

    if control.lssav and control.ldiag3d and not control.lsidea:
        dtend = inputs["dtend"].clone()
        if dtend.shape[:2] != (ncol, nlev) or inputs["dtidx"].dtype != torch.int32:
            raise ValueError("invalid source radiation diagnostic layout")
        for process, heating in (
            (control.index_of_process_longwave, inputs["hlw"]),
            (control.index_of_process_shortwave, sw),
        ):
            index = inputs["dtidx"][control.index_of_temperature - 1, process - 1]
            torch_compat.assert_async(
                (index <= dtend.shape[2]),
                "radiation diagnostic slot outside allocation",
            )
            add_diagnostic_(dtend, heating * control.dtf, index)
        out["dtend"] = dtend
    for name in ("gt0", "gq0", "dqdt"):
        torch_compat.assert_async(
            torch.isfinite(out[name]).all(), f"non-finite dcyc2t3 exit {name}"
        )
    return out


@dataclass(frozen=True)
class RadiationScalingResult:
    stateout: Stateout
    carry: RadiationCarry
    interstitial: Mapping[str, torch.Tensor]


def held_heating_on_current_mass(heating, reference_dp, current_dp):
    """Preserve held layer absorption as its pressure-coordinate mass changes."""
    if reference_dp.shape != heating.shape or current_dp.shape != heating.shape:
        raise ValueError("held radiation pressure thickness must match layer heating")
    if any(v.device != heating.device or not working_like(v, heating) for v in (reference_dp, current_dp)):
        raise ValueError("held radiation pressure thickness must share device and working precision")
    torch_compat.assert_async((torch.isfinite(reference_dp) & (reference_dp > 0.)
        & torch.isfinite(current_dp) & (current_dp > 0.)).all(),
        "invalid held radiation pressure thickness")
    return heating * (reference_dp / current_dp)


def apply_held_radiation(
    statein: Statein,
    stateout: Stateout,
    grid: Grid,
    sfcprop: Sfcprop,
    carry: RadiationCarry,
    interstitial: Mapping[str, torch.Tensor],
    solar: Mapping[str, torch.Tensor],
    dtidx: torch.Tensor,
    control: RadiationScalingControl,
) -> RadiationScalingResult:
    """Generated-cap bindings; caller owns pre-surface scratch and diagnostic reset."""
    if control.do_sppt or control.ca_global:
        raise NotImplementedError("native Tbd.dtdtnp copyback is not implemented")
    inputs = {name: solar[name] for name in ("solhr", "slag", "sdec", "cdec")}
    inputs.update({name: getattr(grid, name) for name in ("sinlat", "coslat", "xlon")})
    inputs.update(
        coszen=carry.radtend["coszen"],
        tsflw=carry.radtend["tsflw"],
        tf=statein.tgrs[:, 0],
        tsfc_lnd=sfcprop.tsfcl,
        tsfc_ice=sfcprop.tisfc,
        tsfc_wat=interstitial["tsfc_water"],
        dtidx=dtidx,
    )
    for surface in ("lnd", "ice", "wat"):
        inputs[f"sfcemis_{surface}"] = getattr(sfcprop, f"emis_{surface}")
        suffix = {"lnd": "land", "ice": "ice", "wat": "water"}[surface]
        inputs[f"adjsfculw_{surface}"] = interstitial[f"adjsfculw_{suffix}"]
    for name in ("sfcdsw", "sfcnsw", "sfcdswc", "sfcdlw"):
        inputs[name] = carry.coupling[name]
    current_dp = statein.prsi[:, :-1] - statein.prsi[:, 1:]
    reference_dp = carry.coupling["radiation_dp"]
    for wave, held in (
        ("swh", "htrsw"),
        ("hlw", "htrlw"),
        ("swhc", "swhc"),
        ("hlwc", "lwhc"),
    ):
        inputs[wave] = glue(held_heating_on_current_mass)(carry.radtend[held], reference_dp, current_dp)
    for component in (
        "nirbmu",
        "nirdfu",
        "visbmu",
        "visdfu",
        "nirbmd",
        "nirdfd",
        "visbmd",
        "visdfd",
    ):
        inputs[f"sfc{component}"] = carry.coupling[component + "i"]
    for name in ("gt0", "gu0", "gv0", "gq0"):
        inputs[name] = getattr(stateout, name)
    for name in ("dudt", "dvdt", "dtdt", "dqdt", "dry", "icy", "wet"):
        inputs[name] = interstitial[name]
    if control.use_med_flux:
        inputs["sfculw_med"] = carry.coupling["ulwsfcin_med"]
    if control.lssav and control.ldiag3d and not control.lsidea:
        inputs["dtend"] = carry.intdiag["dtend"]
    out = glue(scale_radiation)(inputs, control)
    diag = dict(carry.intdiag)
    for source, target in (
        ("adjsfcdsw", "dswsfci"),
        ("adjsfcdswc", "dswsfcci"),
        ("adjsfcnsw", "nswsfci"),
        ("adjsfcdlw", "dlwsfci"),
    ):
        diag[target] = out[source]
    if "dtend" in out:
        diag["dtend"] = out["dtend"]
    scratch = dict(interstitial)
    for name in (
        "dudt",
        "dvdt",
        "dtdt",
        "dqdt",
        "ten_u",
        "ten_v",
        "ten_t",
        "ten_q",
        "xmu",
        "xcosz",
        "adjnirbmu",
        "adjnirdfu",
        "adjvisbmu",
        "adjvisdfu",
        "adjnirbmd",
        "adjnirdfd",
        "adjvisbmd",
        "adjvisdfd",
        "dtdtnp",
    ):
        if name in out:
            scratch[name] = out[name]
    for source, target in (("lnd", "land"), ("ice", "ice"), ("wat", "water")):
        scratch[f"adjsfculw_{target}"] = out[f"adjsfculw_{source}"]
    coupling = dict(carry.coupling)
    coupling["htrlw"] = inputs["hlw"]
    return RadiationScalingResult(
        replace(stateout, **{n: out[n] for n in ("gt0", "gu0", "gv0", "gq0")}),
        replace(carry, intdiag=diag, coupling=coupling),
        scratch,
    )
