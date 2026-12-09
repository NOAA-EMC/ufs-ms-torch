# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Segment R: momentum tridiagonal solve and diagnostics."""

from __future__ import annotations

import torch

from sa_tke_edmf_torch.compile import run_compile_island
from sa_tke_edmf_torch.constants import CP, FV, GRAV, NTQV, QMIN, RD
from sa_tke_edmf_torch.state import SaTkeEdmfState, require_float64
from sa_tke_edmf_torch.diagnostics import diagnostic_slots, add_diagnostic_


_MOMENTUM_INPUTS = ("u1", "v1", "del", "prsl", "zi", "rdzt", "dku", "xmf", "xmfd",
    "ucko", "vcko", "ucdo", "vcdo", "stress", "spd1", "kpbl", "mrad", "krad",
    "pcnvflg", "scuflg", "delt", "q1", "t1")


def _tridi2_momentum(
    lower: torch.Tensor,
    diagonal: torch.Tensor,
    upper: torch.Tensor,
    rhs_u: torch.Tensor,
    rhs_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    KM = diagonal.shape[0]
    # Level-major rows (``_momentum_system_rhs`` writes them): each sweep step reads one contiguous row per
    # coefficient.
    fk = 1.0 / diagonal[0]
    upper_cols = [fk * upper[0]]
    u_cols = [fk * rhs_u[0]]
    v_cols = [fk * rhs_v[0]]
    for k in range(1, KM - 1):
        fk = 1.0 / (diagonal[k] - lower[k - 1] * upper_cols[-1])
        upper_cols.append(fk * upper[k])
        u_cols.append(fk * (rhs_u[k] - lower[k - 1] * u_cols[-1]))
        v_cols.append(fk * (rhs_v[k] - lower[k - 1] * v_cols[-1]))
    fk = 1.0 / (diagonal[KM - 1] - lower[KM - 2] * upper_cols[-1])
    u_cols.append(fk * (rhs_u[KM - 1] - lower[KM - 2] * u_cols[-1]))
    v_cols.append(fk * (rhs_v[KM - 1] - lower[KM - 2] * v_cols[-1]))
    u_solution_cols = [u_cols[-1]]
    v_solution_cols = [v_cols[-1]]
    for k in range(KM - 2, -1, -1):
        u_solution_cols.append(u_cols[k] - upper_cols[k] * u_solution_cols[-1])
        v_solution_cols.append(v_cols[k] - upper_cols[k] * v_solution_cols[-1])
    return (torch.stack(list(reversed(u_solution_cols)), dim=0).t().contiguous(),
            torch.stack(list(reversed(v_solution_cols)), dim=0).t().contiguous())


def _momentum_system_rhs(
    u1: torch.Tensor,
    v1: torch.Tensor,
    delp: torch.Tensor,
    prsl: torch.Tensor,
    zi: torch.Tensor,
    rdzt: torch.Tensor,
    dku: torch.Tensor,
    xmf: torch.Tensor,
    xmfd: torch.Tensor,
    ucko: torch.Tensor,
    vcko: torch.Tensor,
    ucdo: torch.Tensor,
    vcdo: torch.Tensor,
    stress: torch.Tensor,
    spd1: torch.Tensor,
    kpbl: torch.Tensor,
    mrad: torch.Tensor,
    krad: torch.Tensor,
    pcnvflg: torch.Tensor,
    scuflg: torch.Tensor,
    dt2: torch.Tensor,
    q1: torch.Tensor,
    t1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    KM = u1.shape[1]
    dtype = u1.dtype
    device = u1.device
    ncol = u1.shape[0]
    km1 = KM - 1

    qv_surface = torch.clamp_min(q1[:, 0, NTQV - 1], QMIN)
    rho_a = prsl[:, 0] / (RD * t1[:, 0] * (1.0 + FV * qv_surface))
    # Match the pressure mass used by every interior momentum transfer.
    dtdz1 = dt2 * rho_a * GRAV / delp[:, 0]
    dtodsd = dt2 / delp[:, :km1]
    dtodsu = dt2 / delp[:, 1:KM]
    dsig = prsl[:, :km1] - prsl[:, 1:KM]
    rdz = rdzt[:, :km1]
    dsdz2 = dsig * dku[:, :km1] * rdz * rdz
    upper = -dtodsd * dsdz2
    lower = -dtodsu * dsdz2
    # Level-major outputs [level, column] for the Thomas sweep, each written once (no zero-filled matrix or
    # row-by-row slice assignments); every element keeps the source's terms in the source's order.
    diagonal = torch.cat(((1.0 + dtdz1 * stress / spd1 - upper[:, 0])[None],
                          (1.0 - lower[:, : km1 - 1] - upper[:, 1:km1]).t(), (1.0 - lower[:, km1 - 1])[None]), dim=0)
    tem2 = dsig * rdz

    levels = torch.arange(1, KM, dtype=torch.int64, device=device)
    updraft_active = pcnvflg[:, None] & (levels[None, :] < kpbl[:, None])
    ptem = 0.5 * tem2 * xmf[:, :km1]
    ptem1 = dtodsd * ptem
    ptem2 = dtodsu * ptem
    delta_u = (ucko[:, :km1] + ucko[:, 1:KM]) - (u1[:, :km1] + u1[:, 1:KM])
    delta_v = (vcko[:, :km1] + vcko[:, 1:KM]) - (v1[:, :km1] + v1[:, 1:KM])
    zeros_2d = torch.zeros((ncol, km1), dtype=dtype, device=device)
    rhs_u_left_delta = torch.where(updraft_active, -delta_u * ptem1, zeros_2d)
    rhs_u_right_delta = torch.where(updraft_active, delta_u * ptem2, zeros_2d)
    rhs_v_left_delta = torch.where(updraft_active, -delta_v * ptem1, zeros_2d)
    rhs_v_right_delta = torch.where(updraft_active, delta_v * ptem2, zeros_2d)

    downdraft_active = scuflg[:, None] & (levels[None, :] >= mrad[:, None]) & (levels[None, :] < krad[:, None])
    ptem = 0.5 * tem2 * xmfd[:, :km1]
    ptem1 = dtodsd * ptem
    ptem2 = dtodsu * ptem
    delta_u = (ucdo[:, :km1] + ucdo[:, 1:KM]) - (u1[:, :km1] + u1[:, 1:KM])
    delta_v = (vcdo[:, :km1] + vcdo[:, 1:KM]) - (v1[:, :km1] + v1[:, 1:KM])
    down_u_left = torch.where(downdraft_active, delta_u * ptem1, zeros_2d)
    down_u_right = torch.where(downdraft_active, -delta_u * ptem2, zeros_2d)
    down_v_left = torch.where(downdraft_active, delta_v * ptem1, zeros_2d)
    down_v_right = torch.where(downdraft_active, -delta_v * ptem2, zeros_2d)

    def rhs(wind, right, down_right, left, down_left):
        # Keep below/above interface order and separate source plume additions: levels 1..KM-1 add their lower
        # interface's terms first, then levels 0..KM-2 their upper interface's.
        from_below = (wind[:, 1:KM] + right) + down_right
        bottom = (wind[:, 0] + left[:, 0]) + down_left[:, 0]
        middle = (from_below[:, : km1 - 1] + left[:, 1:]) + down_left[:, 1:]
        return torch.cat((bottom[None], middle.t(), from_below[:, km1 - 1][None]), dim=0)

    rhs_u = rhs(u1, rhs_u_right_delta, down_u_right, rhs_u_left_delta, down_u_left)
    rhs_v = rhs(v1, rhs_v_right_delta, down_v_right, rhs_v_left_delta, down_v_left)
    return lower.t().contiguous(), diagonal, upper.t().contiguous(), rhs_u, rhs_v


def prepare_momentum(state: SaTkeEdmfState) -> SaTkeEdmfState:
    """Solve once before TKE production; segments N--Q do not change these operands."""
    u1, v1 = state.require("u1"), state.require("v1")
    arguments = tuple(state.require(name) for name in
        ("u1", "v1", "del", "prsl", "zi", "rdzt", "dku", "xmf", "xmfd"))
    for name, wind in (("ucko", u1), ("vcko", v1), ("ucdo", u1), ("vcdo", v1)):
        value = state.fields.get(name)
        arguments += (torch.zeros_like(wind) if value is None else value,)
    arguments += (state.require("stress"), state.require("spd1"))
    arguments += tuple(state.require(name).to(torch.int64) for name in ("kpbl", "mrad", "krad"))
    arguments += (state.require("pcnvflg") > 0.5, state.require("scuflg") > 0.5,
                  state.require("delt")[0], state.require("q1"), state.require("t1"))
    system = run_compile_island("tridiagonal", "momentum_system_rhs", _momentum_system_rhs, *arguments)
    solved_u, solved_v = run_compile_island("tridiagonal", "momentum_thomas", _tridi2_momentum, *system)
    return state.with_updates({"momentum_u_solution":solved_u, "momentum_v_solution":solved_v,
        **{"_momentum_entry_" + name:state.require(name) for name in _MOMENTUM_INPUTS if name in state.fields}})


def _momentum_shear_production(u1, v1, solved_u, solved_v, delp, prsl, rdzt, dku,
        xmf, xmfd, ucko, vcko, ucdo, vcdo, kpbl, mrad, krad, pcnvflg, scuflg, qv):
    """Allocate each interior face's finite mean-flow work to its two dry-mass cells."""
    level = torch.arange(1, u1.shape[1], dtype=torch.int64, device=u1.device)[None]
    up = pcnvflg[:, None] & (level < kpbl[:, None])
    down = scuflg[:, None] & (level >= mrad[:, None]) & (level < krad[:, None])
    dsig = prsl[:, :-1] - prsl[:, 1:]
    coefficient = dsig * dku[:, :-1] * rdzt * rdzt
    plume_coefficient = 0.5 * (dsig * rdzt)
    power = torch.zeros_like(rdzt)
    for old, new, rising, sinking in ((u1, solved_u, ucko, ucdo), (v1, solved_v, vcko, vcdo)):
        midpoint = 0.5 * (old + new)
        flux = -coefficient * (new[:, 1:] - new[:, :-1])
        delta = (rising[:, :-1] + rising[:, 1:]) - (old[:, :-1] + old[:, 1:])
        flux = flux + torch.where(up, plume_coefficient * xmf[:, :-1] * delta, 0.)
        delta = (sinking[:, :-1] + sinking[:, 1:]) - (old[:, :-1] + old[:, 1:])
        flux = flux - torch.where(down, plume_coefficient * xmfd[:, :-1] * delta, 0.)
        power = power - (midpoint[:, 1:] - midpoint[:, :-1]) * flux
    # The missing exterior faces carry no interior shear work, including at the lid.
    half = 0.5 * power
    zero = torch.zeros_like(half[:, :1])
    layer_power = torch.cat((zero, half), 1) + torch.cat((half, zero), 1)
    return layer_power / (delp * (1.0 - qv))


def run(state: SaTkeEdmfState) -> SaTkeEdmfState:
    KM = state.require("q1").shape[1]
    NTRAC = state.require("q1").shape[2]
    q1 = state.require("q1")
    t1 = state.require("t1")
    u1 = state.require("u1")
    v1 = state.require("v1")
    delp = state.require("del")
    prsl = state.require("prsl")
    zi = state.require("zi")
    rdzt = state.require("rdzt")
    dku = state.require("dku")
    xmf = state.require("xmf")
    xmfd = state.require("xmfd")
    ucko = state.require("ucko")
    vcko = state.require("vcko")
    ucdo = state.fields.get("ucdo")
    if ucdo is None:
        ucdo = torch.zeros_like(u1)
    vcdo = state.fields.get("vcdo")
    if vcdo is None:
        vcdo = torch.zeros_like(v1)
    stress = state.require("stress")
    spd1 = state.require("spd1")
    usfco = state.require("usfco")
    vsfco = state.require("vsfco")
    hpbl = state.fields.get("hpblx", state.require("hpbl"))
    kpbl_out = state.fields.get("kpblx", state.require("kpbl"))
    dku_h = state.require("dku_h")
    dkq_h = state.require("dkq_h")
    ten_u = state.require("ten_u").clone()
    ten_v = state.require("ten_v").clone()
    dtend = state.require("dtend").clone()
    delt = state.require("delt")
    IM = q1.shape[0]
    require_float64("q1", q1, (IM, KM, NTRAC))
    require_float64("t1", t1, (IM, KM))
    require_float64("u1", u1, (IM, KM))
    require_float64("v1", v1, (IM, KM))
    require_float64("del", delp, (IM, KM))
    require_float64("prsl", prsl, (IM, KM))
    require_float64("zi", zi, (IM, KM + 1))
    require_float64("rdzt", rdzt, (IM, KM - 1))
    require_float64("dku", dku, (IM, KM))
    require_float64("xmf", xmf, (IM, KM))
    require_float64("xmfd", xmfd, (IM, KM))
    require_float64("ucko", ucko, (IM, KM))
    require_float64("vcko", vcko, (IM, KM))
    require_float64("ucdo", ucdo, (IM, KM))
    require_float64("vcdo", vcdo, (IM, KM))
    require_float64("spd1", spd1, (IM,))
    require_float64("usfco", usfco, (IM,))
    require_float64("vsfco", vsfco, (IM,))
    require_float64("dku_h", dku_h, (IM, KM))
    require_float64("dkq_h", dkq_h, (IM, KM))
    require_float64("ten_u", ten_u, (IM, KM))
    require_float64("ten_v", ten_v, (IM, KM))
    slots = diagnostic_slots(state)

    dtype = u1.dtype
    device = u1.device
    dt2 = delt[0]
    rdt = 1.0 / dt2
    # Reuse a momentum solution only if it was solved from these same inputs.
    prepared = "momentum_u_solution" in state.fields and all(
        state.fields.get("_momentum_entry_" + name) is state.fields.get(name) for name in _MOMENTUM_INPUTS)
    if not prepared:
        state = prepare_momentum(state)
    solved_u = state.require("momentum_u_solution")
    solved_v = state.require("momentum_v_solution")
    ten_u = (solved_u - u1) * rdt
    ten_v = (solved_v - v1) * rdt
    # Friction heat: the resolved kinetic energy that the momentum solve removes returns as local heat, as the
    # GWD schemes return theirs. With dspheat off, as the cases run it, upstream satmedmfvdifq returns none; the
    # matching Fortran statement follows the momentum tendencies in the same operation order.
    friction = 0.5 * ((solved_u - u1) * (solved_u + u1) + (solved_v - v1) * (solved_v + v1))
    ten_t = state.require("ten_t") - friction * rdt / CP

    qv_surface = torch.clamp_min(q1[:, 0, NTQV - 1], QMIN)
    rho_a = prsl[:, 0] / (RD * t1[:, 0] * (1.0 + FV * qv_surface))
    if bool(state.config.get("use_oceanuv", False)):
        spd1_m = torch.sqrt((u1[:, 0] - usfco) ** 2 + (v1[:, 0] - vsfco) ** 2)
        dusfc = -rho_a * stress * (u1[:, 0] - usfco) / spd1_m
        dvsfc = -rho_a * stress * (v1[:, 0] - vsfco) / spd1_m
    else:
        # The implicit boundary applies stress to the solved wind, not the entry wind.
        dusfc = -rho_a * stress * solved_u[:, 0] / spd1
        dvsfc = -rho_a * stress * solved_v[:, 0] / spd1

    if bool(state.config.get("ldiag3d", False)) and not bool(state.config.get("gen_tend", False)):
        dtend = dtend.clone()
        add_diagnostic_(dtend, ten_u * dt2, slots[1])
        add_diagnostic_(dtend, ten_v * dt2, slots[2])

    dku3d_h = torch.zeros((IM, KM), dtype=dtype, device=device)
    dku3d_e = torch.zeros((IM, KM), dtype=dtype, device=device)
    if bool(state.config.get("sa3dtke", False)):
        dku3d_h = dku_h
        dku3d_e = dkq_h

    return state.with_updates(
        {
            "ten_t": ten_t,
            "ten_u": ten_u,
            "ten_v": ten_v,
            "dusfc": dusfc,
            "dvsfc": dvsfc,
            "hpbl": hpbl,
            "kpbl": kpbl_out,
            "dku3d_h": dku3d_h,
            "dku3d_e": dku3d_e,
            "momentum_u_solution": solved_u,
            "momentum_v_solution": solved_v,
            "dtend": dtend,
        }
    )


