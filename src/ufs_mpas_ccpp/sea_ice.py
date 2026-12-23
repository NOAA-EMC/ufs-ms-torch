# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""sfc_sice fluxes and Winton ice3lay, in source arithmetic order."""

from __future__ import annotations

import torch
from mpas_pytorch import _torch_compat as torch_compat
from gfs_surface_layer_torch.driver import CP, EPS, EPSM1, RD, RV, RVRDM1, fpvs

from .physics_prefix import PhysicsPrefixResult, merge_prefix_writes
from .precision import WORKING_DTYPES
from .radiation_scaling import ice_lw_boundary
from .runtime_policy import scheme

T0C = 273.15
TGICE = 271.2
HVAP = 2.5e6
SBC = 5.670400e-8
DS, DW, KI, KS, DI, CI, LI = 330.0, 1000.0, 2.03, 0.31, 917.0, 2054.0, 3.34e5
TFI, TFW = -0.054, -1.8
DICI, DILI, DSLI, KI4 = DI * CI, DI * LI, DS * LI, KI * 4.0

SURFACE_BINDINGS = {
    "hice": "hice",
    "fice": "fice",
    "tice": "tisfc",
    "weasd": "weasdi",
    "tiice": "tiice",
    "snwdph": "snodi",
}
WORK_BINDINGS = {
    "tsfc_wat": "tsfc_water",
    "tprcp": "tprcp_ice",
    "ep": "ep1d_ice",
    "qss_i": "qss_ice",
    "qss_w": "qss_water",
    "snowmt": "snowmt",
    "gflux": "gflx_ice",
    "cmm": "cmm_ice",
    "chh": "chh_ice",
    "evapi": "evap_ice",
    "evapw": "evap_water",
    "hflxi": "hflx_ice",
    "hflxw": "hflx_water",
}


def ice_celsius(kelvin):
    """Subtract the offset without promoting its FP32 rounding to physical heat."""
    small = kelvin - 273.0
    large = small - 0.15
    back = large - small
    remainder = (small - (large - back)) - (0.15 + back)
    # FP32(0.15)-0.15; the dtype choice is static, not a device-value branch.
    offset_low = 5.960464477539063e-9 if kelvin.dtype == torch.float32 else 0.0
    return large + (remainder + offset_low)


def ice_kelvin(celsius):
    """Recover the addition's lost low part before the final Kelvin rounding."""
    large = celsius + 273.0
    remainder = celsius - (large - 273.0)
    return large + (remainder + 0.15)


def sea_ice_fluxes(fields, table, *, thsfc_loc: bool):
    """Pre-flux stage, including precipitation and source ice/snow limits."""
    if type(thsfc_loc) is not bool:
        raise TypeError("sea-ice potential-temperature control must be static")
    active = (
        (fields["islmsk"] == 2) & fields["flag_iter"] & (fields["use_lake_model"] != 1)
    )
    # Source-inactive columns must not evaluate singular flux operands.
    defaults = {
        "ps": 100000.0,
        "t1": 260.0,
        "q1": 0.001,
        "sfcemis": 0.98,
        "dlwflx": 200.0,
        "sfcnsw": 0.0,
        "sfcdsw": 0.0,
        "srflag": 0.0,
        "cm": 0.001,
        "ch": 0.001,
        "prsl1": 98000.0,
        "prslki": 1.0,
        "prsik1": 1.0,
        "prslk1": 1.0,
        "wind": 5.0,
        "hice": 1.0,
        "fice": 1.0,
        "tice": 260.0,
        "weasd": 0.0,
        "tprcp": 0.0,
        "ep": 0.0,
    }
    f = {n: torch.where(active, fields[n], d) for n, d in defaults.items()}
    f["lw_feedback"] = torch.where(active, fields.get("lw_feedback", torch.zeros_like(f["tice"])), 0.0)
    torch_compat.assert_async(((f["lw_feedback"] >= 0.0) & (f["lw_feedback"] < 1.0)).all(),
        "invalid sea-ice LW feedback")
    f["tiice"] = torch.where(active[:, None], fields["tiice"], 260.0)
    torch_compat.assert_async(
        (~active | ((f["fice"] > 0.0) & (f["ch"] * f["wind"] > 0.0))).all(),
        "active sea ice needs nonzero concentration and heat exchange",
    )
    precip_snow = f["srflag"] > 0.0
    f["ep"] = torch.where(precip_snow, f["ep"] * (1.0 - f["srflag"]), f["ep"])
    f["weasd"] = torch.where(
        precip_snow, f["weasd"] + 1000.0 * f["tprcp"] * f["srflag"], f["weasd"]
    )
    f["tprcp"] = torch.where(precip_snow, f["tprcp"] * (1.0 - f["srflag"]), f["tprcp"])
    q0 = torch.clamp_min(f["q1"], 1.0e-8)
    theta1 = f["t1"] * f["prslki"] if thsfc_loc else f["t1"] / f["prslk1"]
    rho = f["prsl1"] / (RD * f["t1"] * (1.0 + RVRDM1 * q0))
    vapor = fpvs(f["t1"], table)
    qs1 = torch.clamp_min(EPS * vapor / (f["prsl1"] + EPSM1 * vapor), 1.0e-8)
    q0 = torch.minimum(qs1, q0)
    ffw = 1.0 - f["fice"]
    vi = fpvs(f["tice"], table)
    vw = fpvs(torch.full_like(f["tice"], TGICE), table)
    qssi = EPS * vi / (f["ps"] + EPSM1 * vi)
    qssw = EPS * vw / (f["ps"] + EPSM1 * vw)
    cmm = f["cm"] * f["wind"]
    chh = rho * f["ch"] * f["wind"]
    rch = chh * CP
    evapi = (HVAP / CP) * rch * (qssi - q0)
    evapw = (HVAP / CP) * rch * (qssw - q0)
    snetw = torch.minimum(
        3.0 * f["sfcnsw"] / (1.0 + 2.0 * ffw), f["sfcdsw"] * (1.0 - 0.06)
    )
    sneti = (f["sfcnsw"] - ffw * snetw) / f["fice"]
    t12 = f["tice"] * f["tice"]
    t14 = t12 * t12
    surface_t = f["tice"] if thsfc_loc else f["tice"] / f["prsik1"]
    hfi = -f["dlwflx"] + f["sfcemis"] * SBC * t14 + evapi + rch * (surface_t - theta1)
    # Vapor mass is explicit and shared with PBL; only heat exchange is implicit.
    heat_slope = rch if thsfc_loc else rch / f["prsik1"]
    hfd = 4.0 * f["sfcemis"] * SBC * (1.0 - f["lw_feedback"]) * f["tice"] * t12 + heat_slope
    hice = torch.clamp(f["hice"], min=0.1, max=8.0)
    snowd = torch.clamp_max(f["weasd"] * 0.001, 2.0)
    snowd = torch.where(snowd > 2.0 * hice, hice + hice, snowd)
    return {
        **f,
        "flag": active,
        "theta1": theta1,
        "rho": rho,
        "rch": rch,
        "cmm": cmm,
        "chh": chh,
        "evapi": evapi,
        "evapw": evapw,
        "sneti": sneti,
        "hfi": hfi,
        "hfd": hfd,
        "snowd": snowd,
        "hice": hice,
        "stsice": f["tiice"],
        "focn": torch.full_like(hice, 2.0),
        "snof": torch.zeros_like(hice),
    }


def ice_temperature(f, delt: torch.Tensor):
    """ice3lay temperature solve and top/bottom melt energies."""
    dt2 = delt + delt
    dt4 = dt2 + dt2
    dt6 = dt2 + dt4
    dt2i = 1.0 / dt2
    snowd = f["snowd"] * (DW / DS)
    hice = f["hice"]
    snof = f["snof"] * (DW / DS)
    t1 = torch.clamp_max(ice_celsius(f["stsice"][:, 0]), TFI - 0.0001)
    t2 = torch.clamp_max(ice_celsius(f["stsice"][:, 1]), TFI - 0.0001)
    snowy = snowd > 0.0
    tsf = torch.where(snowy, torch.zeros_like(hice), torch.full_like(hice, TFI))
    ip = torch.where(snowy, 0.0, 0.3 * f["sneti"])
    k12 = torch.div(KI4 * KS, KS * hice + KI4 * snowd)
    k32 = torch.div(KI + KI, hice)
    wrk = 1.0 / (dt6 * k32 + DICI * hice)
    a10 = DICI * hice * dt2i + k32 * (dt4 * k32 + DICI * hice) * wrk
    b10 = (
        -DI * hice * (CI * t1 + torch.div(LI * TFI, t1)) * dt2i
        - ip
        - k32 * (dt4 * k32 * TFW + DICI * hice * t2) * wrk
    )
    c1 = DILI * TFI * dt2i * hice
    reference = f["tice"]
    squared = reference * reference
    emissivity = f["sfcemis"] if "sfcemis" in f else torch.zeros_like(reference)
    feedback = f.get("lw_feedback", torch.zeros_like(reference))
    radiation = emissivity * SBC * (1.0 - feedback)
    derivative = 4.0 * emissivity * SBC * (1.0 - feedback)
    heat_slope = f["hfd"] - derivative * reference * squared
    trial = reference
    # Each Newton solve uses the same initial layers and mass. Only the LW reference changes.
    for _ in range(5 if "sfcemis" in f else 1):
        trial_squared = trial * trial
        bi = f["hfd"] + derivative * (trial * trial_squared - reference * squared)
        boundary = (f["hfi"] + heat_slope * (trial - reference)
                    + radiation * (trial_squared * trial_squared - squared * squared))
        ai = boundary - f["sneti"] + ip - ice_celsius(trial) * bi
        wrk1 = k12 / (k12 + bi)
        a1 = a10 + bi * wrk1
        b1 = b10 + ai * wrk1
        t1 = -(torch.sqrt(b1 * b1 - 4.0 * a1 * c1) + b1) / (a1 + a1)
        tice = (k12 * t1 - ai) / (k12 + bi)
        melting = tice > tsf
        melt_a1 = a10 + k12
        melt_b1 = b10 - k12 * tsf
        melt_t1 = -(torch.sqrt(melt_b1 * melt_b1 - 4.0 * melt_a1 * c1) + melt_b1) / (
            melt_a1 + melt_a1
        )
        t1 = torch.where(melting, melt_t1, t1)
        tice = torch.where(melting, tsf, tice)
        trial = ice_kelvin(tice)
    tmelt = torch.where(melting, (k12 * (t1 - tsf) - (ai + bi * tsf)) * delt, 0.0)
    solved = ice_kelvin(tice)
    solved_squared = solved * solved
    boundary = (f["hfi"] + heat_slope * (solved - reference)
                + radiation * (solved_squared * solved_squared - squared * squared))
    residual = boundary - f["sneti"] + ip + tmelt / delt - k12 * (t1 - tice)
    torch_compat.assert_async((residual.abs() <= 0.01).all(), "sea-ice LW surface balance did not converge")
    snowd = torch.where(melting, snowd, snowd + snof * delt)
    t2 = (dt2 * k32 * (t1 + TFW + TFW) + DICI * hice * t2) * wrk
    bmelt = (f["focn"] + KI4 * (t2 - TFW) / hice) * delt
    return {
        **f,
        "hice": hice,
        "snowd": snowd,
        "snof": snof,
        "tice": tice,
        "t1": t1,
        "t2": t2,
        "tmelt": tmelt,
        "bmelt": bmelt,
    }


def _melt_layer(thickness, heat, melting_energy):
    """Consume a donor's enthalpy before passing unused melt heat onward."""
    frozen = melting_energy > 0.0
    cost = torch.where(frozen, melting_energy, 1.0)
    melted = torch.where(frozen, torch.minimum(thickness, heat / cost), thickness)
    return thickness - melted, torch.clamp_min(heat - melted * melting_energy, 0.0), melted


def ice_vapor_exchange(h1, h2, snowd, t1, t2, mass, heat):
    """Remove actual solid donors and exchange their fusion/sensible enthalpy.

    ``mass`` is integrated upward vapor mass. ``heat`` is (Lv-h_v)*mass;
    the thermal solve already consumes Lv*mass. Frost deposits as snow.
    Any energy with no remaining ice enters the prescribed ocean explicitly.
    """
    snow_mass = DS * snowd
    sublimation = torch.clamp_min(mass, 0.0)
    snow_loss = torch.minimum(snow_mass, sublimation)
    upper_loss = torch.minimum(DI * h1, sublimation - snow_loss)
    lower_loss = torch.minimum(DI * h2, sublimation - snow_loss - upper_loss)
    deposition = sublimation - mass
    upper_e = CI * (t1 - TFI) - LI * (1.0 - torch.div(TFI, t1))
    lower_e = CI * (t2 - TFI) - LI
    # Subtracting a negative solid enthalpy must not create surface energy.
    phase_heat = (-LI * (snow_loss - deposition) + upper_e * upper_loss
                  + lower_e * lower_loss + heat)
    snowd = (snow_mass - snow_loss + deposition) / DS
    h1 = h1 - upper_loss / DI
    h2 = h2 - lower_loss / DI
    upper = h1 > 0.0
    lower = ~upper & (h2 > 0.0)
    increment = phase_heat / (DI * torch.where(upper, h1, 1.0)) / CI
    brine = torch.div(LI * TFI, CI * t1)
    mixed = t1 + brine + increment
    # Rationalize the root difference: retain both the zero-flux value and tangent.
    denominator = t1 - brine - increment - torch.sqrt(mixed * mixed - 4.0 * TFI * LI / CI)
    t1 = t1 + torch.where(upper, (2.0 * t1 * increment) / denominator, 0.0)
    increment = phase_heat / (DICI * torch.where(lower, h2, 1.0))
    t2 = torch.where(lower, t2 + increment, t2)
    ocean_heat = torch.where(upper | lower, 0.0, phase_heat)
    return h1, h2, snowd, t1, t2, ocean_heat


def ice_mass_changes(f, delt: torch.Tensor):
    """ice3lay snow/top/bottom melt, layer redistribution and heat copyback."""
    h1, h2 = 0.5 * f["hice"], 0.5 * f["hice"]
    snowd, t1, t2 = f["snowd"], f["t1"], f["t2"]
    vapor_ocean_heat = torch.zeros_like(h1)
    vapor_ice_loss = torch.zeros_like(h1)
    if "vapor_mass" in f:
        vapor_ice_loss = torch.clamp_min(f["vapor_mass"] - DS * snowd, 0.0) / DI
        h1, h2, snowd, t1, t2, vapor_ocean_heat = ice_vapor_exchange(
            h1, h2, snowd, t1, t2, f["vapor_mass"], f["vapor_heat"])
    freezing = f["bmelt"] < 0.0
    dh = torch.where(freezing, -f["bmelt"] / (DILI + DICI * (TFI - TFW)), 0.0)
    t2 = torch.where(freezing, (h2 * t2 + dh * TFW)
                     / torch.where(freezing, h2 + dh, 1.0), t2)
    h2 = h2 + dh
    upper_cost = DI * (CI - torch.div(LI, t1)) * (TFI - t1)
    lower_cost = DILI + DICI * (TFI - t2)
    snow_initial = snowd
    # Winton Eq27-34: an exhausted donor passes heat to the next layer.
    # A nonpositive ice enthalpy deficit means that layer is already melted.
    snowd, top, _ = _melt_layer(snowd, f["tmelt"], torch.full_like(snowd, DSLI))
    h1, top, top1 = _melt_layer(h1, top, upper_cost)
    h2, top, top2 = _melt_layer(h2, top, lower_cost)
    h2, bottom, bottom1 = _melt_layer(h2, torch.clamp_min(f["bmelt"], 0.0), lower_cost)
    h1, bottom, bottom2 = _melt_layer(h1, bottom, upper_cost)
    snowd, bottom, _ = _melt_layer(snowd, bottom, torch.full_like(snowd, DSLI))
    ocean_heat = top + bottom + vapor_ocean_heat
    snowmt = snow_initial - snowd
    # Round the physical total once; summing updated half-layers loses small growth twice.
    hice = torch.where(h1 + h2 > 0.0,
        torch.clamp_min(f["hice"] + (dh - vapor_ice_loss - top1 - top2 - bottom1 - bottom2), 0.0), 0.0)
    # Winton Eq35-39: add flooded snow after melt, at its donor enthalpy -LI.
    draft = (DS / DW) * snowd + (DI / DW) * hice
    snow_ice = torch.clamp_min(draft - hice, 0.0)
    snowd = snowd - snow_ice * (DI / DS)
    upper_h = h1 + snow_ice
    fraction = h1 / torch.where(upper_h > 0.0, upper_h, 1.0)
    mixed = fraction * (t1 + torch.div(LI * TFI, CI * t1)) + (1.0 - fraction) * TFI
    flooded_t1 = (mixed - torch.sqrt(mixed * mixed - 4.0 * TFI * LI / CI)) * 0.5
    t1 = torch.where(snow_ice > 0.0, flooded_t1, t1)
    h1 = upper_h
    hice = hice + snow_ice
    upper_cost = DI * (CI - torch.div(LI, t1)) * (TFI - t1)
    remaining = hice > 0.0
    upper_larger = remaining & (h1 > 0.5 * hice)
    lower_larger = remaining & ~upper_larger
    safe_hice = torch.where(remaining, hice, 1.0)
    f1 = 1.0 - (h2 + h2) / safe_hice
    redistributed_t2 = f1 * (t1 + torch.div(LI * TFI, CI * t1)) + (1.0 - f1) * t2
    t2 = torch.where(upper_larger, redistributed_t2, t2)
    overheated = upper_larger & (t2 > TFI)
    excess = torch.where(overheated, 0.5 * hice * DICI * (t2 - TFI), 0.0)
    melt_cost = 0.5 * (upper_cost + DILI)
    cooled_hice, unused, _ = _melt_layer(hice, excess, melt_cost)
    hice = torch.where(overheated, cooled_hice, hice)
    ocean_heat = ocean_heat + torch.where(overheated, unused, 0.0)
    t2 = torch.where(overheated, TFI, t2)
    f1 = (h1 + h1) / safe_hice
    mixed_t1 = f1 * (t1 + torch.div(LI * TFI, CI * t1)) + (1.0 - f1) * t2
    redistributed_t1 = (
        mixed_t1 - torch.sqrt(mixed_t1 * mixed_t1 - 4.0 * TFI * LI / CI)
    ) * 0.5
    t1 = torch.where(lower_larger, redistributed_t1, t1)
    remaining = hice > 0.0
    denominator = torch.where(remaining, KS * hice + KI4 * snowd, 1.0)
    gflux = torch.where(remaining, torch.div(KI4 * KS, denominator) * (t1 - f["tice"]), 0.0)
    # Keep any unconsumed snow; do not create cold ice from its latent inventory.
    t1 = torch.where(remaining, t1, TFW)
    t2 = torch.where(remaining, t2, TFW)
    return {
        **f,
        "hice": hice,
        "snowd": snowd * (DS / DW),
        "tice": ice_kelvin(f["tice"]),
        "stsice": torch.stack((ice_kelvin(t1), ice_kelvin(t2)), dim=1),
        "snowmt": snowmt * (DS / DW),
        "gflux": f["fice"] * gflux,
        "ocean_melt_heat": ocean_heat,
    }


def ice3lay(f, delt: torch.Tensor):
    return ice_mass_changes(ice_temperature(f, delt), delt)


def sea_ice_copyback(fields, flux, ice, *, thsfc_loc: bool):
    """Post-thermodynamics limits, flux units, and exact inactive retention."""
    tice = torch.clamp_min(ice["tice"], 173.0)
    tiice = torch.clamp(ice["stsice"], min=173.0, max=T0C)
    if thsfc_loc:
        hflxi = flux["rch"] * (tice - flux["theta1"])
        hflxw = flux["rch"] * (TGICE - flux["theta1"])
    else:
        tem = 1.0 / flux["prsik1"]
        hflxi = flux["rch"] * (tice * tem - flux["theta1"])
        hflxw = flux["rch"] * (TGICE * tem - flux["theta1"])
    qss_i = flux["q1"] + flux["evapi"] / ((HVAP / CP) * flux["rch"])
    qss_w = flux["q1"] + flux["evapw"] / ((HVAP / CP) * flux["rch"])
    weasd = ice["snowd"] * 1000.0
    tem = 1.0 / flux["rho"]
    values = {
        "hice": ice["hice"],
        "fice": flux["fice"],
        "tice": tice,
        "weasd": weasd,
        "tiice": tiice,
        "snwdph": weasd * (1.0 / 0.33),
        "tsfc_wat": torch.full_like(tice, TGICE),
        "tprcp": flux["tprcp"],
        "ep": flux["ep"],
        "qss_i": qss_i,
        "qss_w": qss_w,
        "snowmt": ice["snowmt"],
        "gflux": ice["gflux"],
        "cmm": flux["cmm"],
        "chh": flux["chh"],
        "evapi": flux["evapi"] * tem * (1.0 / HVAP),
        "evapw": flux["evapw"] * tem * (1.0 / HVAP),
        "hflxi": hflxi * tem * (1.0 / CP),
        "hflxw": hflxw * tem * (1.0 / CP),
    }
    return {
        n: torch.where(
            flux["flag"][:, None] if v.ndim == 2 else flux["flag"], v, fields[n]
        )
        for n, v in values.items()
    }


def sfc_sice_run(fields, table, delt: torch.Tensor, *, thsfc_loc: bool, iteration: int = 1):
    """Complete selected two-ice-layer sfc_sice_run, without host activity reads."""
    if type(iteration) is not int or iteration not in (1, 2):
        raise ValueError("sea-ice surface iteration must be 1 or 2")
    # The second surface pass revisits NSST, not a second ice timestep.
    if iteration == 2:
        return {name: fields[name] for name in (*SURFACE_BINDINGS, *WORK_BINDINGS)}
    if fields["tiice"].shape != (fields["t1"].numel(), 2):
        raise ValueError("the selected sea-ice model requires two ice layers")
    if (
        delt.shape != ()
        or delt.device != fields["t1"].device
        or delt.dtype not in WORKING_DTYPES
    ):
        raise ValueError(
            "sea-ice timestep must be a scalar float32/float64 tensor on the numerical device"
        )
    torch_compat.assert_async(
        (torch.isfinite(delt) & (delt > 0.0)), "invalid sea-ice timestep"
    )
    flux = sea_ice_fluxes(fields, table, thsfc_loc=thsfc_loc)
    # Limit the published demand before either thermodynamics or PBL consumes it.
    available = DI * flux["hice"] + DW * flux["snowd"]
    accepted = torch.minimum(flux["evapi"], (available / delt) * HVAP)
    flux = {**flux, "evapi": accepted,
        "hfi": flux["hfi"] + (accepted - flux["evapi"]),
        "vapor_mass": (accepted / HVAP) * delt,
        "vapor_heat": -CP * (RV / RD) * (flux["t1"] - 273.16) * ((accepted / HVAP) * delt)}
    return sea_ice_copyback(fields, flux, ice3lay(flux, delt), thsfc_loc=thsfc_loc)


def sea_ice_inputs(statein, prefix: PhysicsPrefixResult):
    _, _, down, feedback, _ = ice_lw_boundary(statein, prefix)
    f = {n: getattr(prefix.sfcprop, m) for n, m in SURFACE_BINDINGS.items()}
    f.update({n: prefix.interstitial[m] for n, m in WORK_BINDINGS.items()})
    f.update(
        ps=statein.pgr,
        t1=statein.tgrs[:, 0],
        q1=statein.qgrs[:, 0, 0],
        sfcemis=prefix.sfcprop.emis_ice,
        dlwflx=prefix.sfcprop.emis_ice * down,
        lw_feedback=feedback,
        sfcnsw=prefix.carry.intdiag["nswsfci"],
        sfcdsw=prefix.carry.intdiag["dswsfci"],
        srflag=prefix.sfcprop.srflag,
        cm=prefix.interstitial["cd_ice"],
        ch=prefix.interstitial["cdq_ice"],
        prsl1=statein.prsl[:, 0],
        prslki=prefix.interstitial["work3"],
        prsik1=statein.prsik[:, 0],
        prslk1=statein.prslk[:, 0],
        wind=prefix.interstitial["wind"],
        flag_iter=prefix.interstitial["flag_iter"],
        use_lake_model=prefix.sfcprop.use_lake_model,
        islmsk=prefix.interstitial["islmsk_cice"],
    )
    return f


def apply_sea_ice(
    statein, prefix: PhysicsPrefixResult, table, delt: torch.Tensor, *, thsfc_loc: bool,
    iteration: int = 1,
):
    """sfc_sice on the live prefix; the compiled region (``scheme``) is ``sea_ice_writes``. The second surface pass
    revisits NSST, not a second ice timestep: every field keeps its value, so no region runs."""
    if iteration == 2:
        return prefix
    return merge_prefix_writes(prefix, scheme(sea_ice_writes)(statein, prefix, table, delt,
        thsfc_loc=thsfc_loc, iteration=iteration))


def sea_ice_writes(
    statein, prefix: PhysicsPrefixResult, table, delt: torch.Tensor, *, thsfc_loc: bool,
    iteration: int = 1,
) -> tuple[dict, dict]:
    """The sfcprop and interstitial fields sfc_sice writes (``apply_sea_ice``)."""
    out = sfc_sice_run(
        sea_ice_inputs(statein, prefix), table, delt, thsfc_loc=thsfc_loc, iteration=iteration
    )
    return ({m: out[n] for n, m in SURFACE_BINDINGS.items()},
            {m: out[n] for n, m in WORK_BINDINGS.items()})
