# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Post-dycore projection and the selected pre-convection cap sequence."""

from dataclasses import replace

import torch
from mpas_pytorch.precision import DeviceChecks
from gfs_surface_layer_torch.driver import RVRDM1

from .containers import NativeAtmosphere, ProjectionMesh, Stateout
from .ozone import h2o_level_minimum, h2o_local_minimum
from .physics_prefix import _get_prs
from .photochemistry import apply_photochemistry
from .projection import project_atmosphere, tracer_contract
from .precision import working_like
from .runtime_policy import glue


def reset_microphysics_scratch(statein, prefix, *, nn):
    """CCPP_step resets each group; retain initialized tracer transport metadata.

    These are the reset members consumed through convection. Later cap stages
    must bind their own complete reset inventory before they become runnable.
    """
    if type(nn) is not int or nn < 2:
        raise ValueError("microphysics requires a static clw extent >=2")
    shape = statein.tgrs.shape
    work = dict(prefix.interstitial)
    # Every reset is a stride-0 view of one element per dtype and value (physics_prefix._zero_like: their readers
    # write new tensors, and a write into one raises): one fill each, where each field's own fill was a kernel.
    zero = statein.tgrs.new_zeros(())
    for name in ("dtdt", "dudt", "dvdt", "del", "rhc", "save_tcp"):
        work[name] = zero.expand(shape)
    for name in ("dqdt", "save_q"):
        work[name] = zero.expand(statein.qgrs.shape)
    work["del_gz"] = zero.expand(statein.phii.shape)
    channels = torch.arange(nn, device=zero.device)
    work["clw"] = torch.where(channels == 1, -999.9, zero.expand((*shape, nn)))
    work["dclw"] = zero.expand((*shape, nn))
    work["dvdftra"] = zero.expand(statein.qgrs.shape)
    work["tkeh"] = zero.expand(statein.phii.shape)
    for name in ("dd_mf", "dt_mf", "cnvc", "ten_t", "ten_u", "ten_v"):
        work[name] = zero.expand(shape)
    work["ten_q"] = zero.expand(statein.qgrs.shape)
    for name in ("raincd", "raincs", "cld1d", "work1", "work2"):
        work[name] = zero.expand(shape[0])
    levels, integer_zero = (torch.full((), value, dtype=torch.int32, device=zero.device) for value in (shape[1], 0))
    for name, value in (("kbot", integer_zero), ("ktop", integer_zero), ("kcnv", integer_zero), ("kpbl", integer_zero),
                        ("islmsk", integer_zero), ("kinver", levels)):
        work[name] = value.expand(shape[0])
    return replace(prefix, interstitial=work)


def get_phi(statein, prefix):
    """get_phi_fv3: reset surface geopotential and retain the top del_gz carry."""
    state = prefix.stateout
    work = prefix.interstitial
    increments = work["del_gz"][:, :-1] * state.gt0 * (
        1.0 + RVRDM1 * torch.clamp_min(state.gq0[:, :, 0], 0.0)
    )
    interfaces = [torch.zeros_like(state.gt0[:, 0])]
    for k in range(state.gt0.shape[1]):
        interfaces.append(interfaces[-1] + increments[:, k])
    phii = torch.stack(interfaces, dim=1)
    phil = 0.5 * (phii[:, :-1] + phii[:, 1:])
    return replace(statein, phii=phii, phil=phil), replace(prefix,
        interstitial={**work, "del_gz": torch.cat((increments, work["del_gz"][:, -1:]), dim=1)})


def interstitial_3(statein, prefix, *, control, crtrh, rhcmax):
    """TEMPO ice/liquid save fields, masked tracer packing and critical RH."""
    for name in ("imp_physics", "imp_physics_tempo"):
        if type(control[name]) is not int:
            raise TypeError("interstitial3 microphysics identifiers must be static integers")
    if control["imp_physics"] != 88 or control["imp_physics_tempo"] != 88:
        raise NotImplementedError("interstitial3 selects the TEMPO branch")
    for name in ("progsigma", "progomega", "cscnv", "satmedmf", "trans_trac", "ras", "ltaerosol"):
        if type(control[name]) is not bool:
            raise TypeError("interstitial3 switches must be static booleans")
    if control["progsigma"] or control["progomega"]:
        raise NotImplementedError("prognostic convection fractions/velocities are not bound")
    work, state = prefix.interstitial, prefix.stateout
    q, t = state.gq0, state.gt0
    if q.ndim != 3 or q.shape[:2] != t.shape or min(q.shape) < 1 or q.shape[2] != 10:
        raise ValueError("invalid interstitial3 model dimensions")
    ncol, nlev, ntrac = q.shape
    ice, liquid = control["ntiw"], control["ntcw"]
    if any(type(v) is not int or not 1 <= v <= ntrac for v in (ice, liquid)):
        raise ValueError("invalid TEMPO cloud tracer indices")
    if work["clw"].ndim != 3 or work["clw"].shape[:2] != t.shape or work["clw"].shape[2] < 2:
        raise ValueError("invalid interstitial3 clw dimensions")
    # One device assertion for these checks (DeviceChecks): one reduction per shape.
    checks = DeviceChecks("invalid interstitial3 input")
    for name, value, shape in (
        ("Stateout tracers", q, q.shape), ("temperature", t, t.shape),
        ("prslk", statein.prslk, t.shape), ("clw", work["clw"], work["clw"].shape),
        ("save_q", work["save_q"], q.shape), ("save_tcp", work["save_tcp"], t.shape),
        ("rhc", work["rhc"], t.shape), ("work1", work["work1"], (ncol,)),
        ("work2", work["work2"], (ncol,)), ("crtrh", crtrh, (3,)), ("rhcmax", rhcmax, ()),
    ):
        if value.shape != shape or not working_like(value, q) or value.device != q.device:
            raise ValueError(f"invalid interstitial3 {name}")
        checks.require(torch.isfinite(value), f"nonfinite interstitial3 {name}")
    flags, kpbl = work["otsptflag"], work["kpbl"]
    if flags.shape != (ntrac,) or flags.dtype != torch.bool or flags.device != q.device:
        raise ValueError("invalid interstitial3 tracer transport flags")
    if kpbl.shape != (ncol,) or kpbl.dtype != torch.int32 or kpbl.device != q.device:
        raise ValueError("invalid interstitial3 PBL indices")
    kk = torch.clamp_min(kpbl.to(torch.int64), 10)
    checks.require(kk <= nlev, "interstitial3 PBL top exceeds model levels")
    pbl_pressure = torch.gather(statein.prslk, 1, (kk - 1)[:, None])
    checks.require((pbl_pressure > 0.) & (pbl_pressure < 1.), "invalid interstitial3 PBL pressure")
    levels = torch.arange(1, nlev + 1, device=q.device)[None, :]
    bottom = crtrh[0] - (crtrh[0] - crtrh[1]) * (1.0 - statein.prslk) / (1.0 - pbl_pressure)
    top = crtrh[1] - (crtrh[1] - crtrh[2]) * (pbl_pressure - statein.prslk) / pbl_pressure
    rhc = torch.clamp(rhcmax * work["work1"][:, None]
        + torch.where(levels < kk[:, None], bottom, top) * work["work2"][:, None], 0., 1.)

    clw = work["clw"]
    channels = torch.arange(clw.shape[2], device=q.device)
    if control["cscnv"] or control["satmedmf"] or control["trans_trac"] or control["ras"]:
        destinations = torch.cumsum(flags[1:].to(torch.int64), dim=0) + 1
        checks.require(destinations[-1] < clw.shape[2], "interstitial3 transport exceeds clw allocation")
        for n in range(1, ntrac):
            mask = flags[n] & (channels == destinations[n - 1])
            clw = torch.where(mask, q[:, :, n:n+1], clw)
    checks.finish()
    # Ice and liquid take slots 1 and 2 in the same selection, so a compiled region writes the clw once (a cat of the
    # selected slots stored the whole selection first: 324 MB written and read again per 60 km step). Same values.
    clw = torch.where(channels == 0, q[:, :, ice-1:ice],
                      torch.where(channels == 1, q[:, :, liquid-1:liquid], clw))
    slots = torch.arange(ntrac, device=q.device)
    save_q = torch.where(slots == ice - 1, q, work["save_q"])
    if control["ltaerosol"]:
        save_q = torch.where(slots == liquid - 1, q, save_q)
    return replace(prefix, interstitial={**work, "rhc": rhc, "clw": clw,
        "save_q": save_q, "save_tcp": t.clone()})


def prepare_microphysics_prefix(native_state, mesh, statein, grid, prefix, *,
    log_pressure, forcing, dtp, control, crtrh, rhcmax, h2o_log_pressure=None, h2o_forcing=None):
    """Project live dycore output, seed Stateout and execute E6a in cap order.

    The caller retains the projection's native surface pressure. Deformation,
    soil state and all unrelated radiation/surface carries remain live. Source
    CCPP_step resets the microphysics scratch before entering this cap.

    Two glue regions: with h2o_phys, the per-level minimum log pressure of all ranks' columns
    (``h2o_level_minimum``) is gathered between them, outside compiled code, where a recording XPU graph can
    cut out its transfer.
    """
    projection, seeded, local_minimum = glue(_project_and_seed)(native_state, mesh, statein, prefix,
        nn=control["nn"], h2o_phys=control["h2o_phys"])
    level_minimum = None if local_minimum is None else h2o_level_minimum(local_minimum)
    return glue(_chemistry_and_interstitial)(projection, grid, seeded, log_pressure=log_pressure,
        forcing=forcing, dtp=dtp, control=control, crtrh=crtrh, rhcmax=rhcmax,
        h2o_log_pressure=h2o_log_pressure, h2o_forcing=h2o_forcing, h2o_level_minimum=level_minimum)


def _project_and_seed(native_state, mesh, statein, prefix, *, nn, h2o_phys):
    """The projection, the reset and seeded prefix, and (h2o_phys) this rank's minimum log pressure per level."""
    projection = project_atmosphere(
        NativeAtmosphere.from_mpas_state(native_state, n_cells_solve=statein.tgrs.shape[0]),
        ProjectionMesh.from_mpas_state({**mesh, **native_state}), statein,
        tracers=tracer_contract())
    projected = projection.statein
    reset = reset_microphysics_scratch(projected, prefix, nn=nn)
    seeded = replace(reset, stateout=Stateout.from_statein(projected),
        interstitial=_get_prs(projected, reset.interstitial))
    return projection, seeded, h2o_local_minimum(projected.prsl) if h2o_phys else None


def _chemistry_and_interstitial(projection, grid, seeded, *, log_pressure, forcing, dtp, control, crtrh, rhcmax,
                                h2o_log_pressure, h2o_forcing, h2o_level_minimum):
    projected = projection.statein
    chemistry = apply_photochemistry(projected, grid, seeded, log_pressure=log_pressure,
        forcing=forcing, dtp=dtp, control=control,
        h2o_log_pressure=h2o_log_pressure, h2o_forcing=h2o_forcing, h2o_level_minimum=h2o_level_minimum)
    heights, chemistry = get_phi(projected, chemistry)
    result = interstitial_3(heights, chemistry, control=control, crtrh=crtrh, rhcmax=rhcmax)
    return replace(projection, statein=heights), result
