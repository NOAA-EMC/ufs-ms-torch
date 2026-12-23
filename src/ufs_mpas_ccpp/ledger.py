# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Owned-cell native commit ledgers and persistent limiter state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices

from .containers import NativeAtmosphere, assert_all_finite, static_tensor
from .distributed import chain_total, current, global_rows, rank_values
from .projection import TracerContract, _working_on_device
from .reverse import ThermodynamicCommit


@dataclass(frozen=True)
class CumulativeLimiter:
    count: torch.Tensor
    added_dry_weighted: torch.Tensor

    @classmethod
    def allocate(cls, *, ntrac: int, device: torch.device | str, dtype: torch.dtype = torch.float64) -> CumulativeLimiter:
        if type(ntrac) is not int or ntrac < 1:
            raise ValueError("limiter allocation requires a positive tracer extent")
        return cls(
            torch.zeros(ntrac, dtype=torch.int32, device=device),
            torch.zeros(ntrac, dtype=dtype, device=device),
        )


@dataclass(frozen=True)
class CommitLedgers:
    """Totals over all cells: on a partition, sums in global-ID order and global counts and minima."""

    limiter_count: torch.Tensor
    limiter_min_proposed: torch.Tensor
    limiter_added_mixing_ratio: torch.Tensor
    limiter_added_dry_weighted: torch.Tensor
    dry_air_mass: torch.Tensor
    water_before_mass: torch.Tensor
    water_after_mass: torch.Tensor
    water_delta_mass: torch.Tensor
    tracer_before_dry_weighted: torch.Tensor
    tracer_after_dry_weighted: torch.Tensor
    tracer_delta_dry_weighted: torch.Tensor
    ccpp_tracer_delta: torch.Tensor
    basis_reconciliation: torch.Tensor
    cumulative: CumulativeLimiter


def _ordered_totals(values: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Column totals of ``values`` (rows of ``initial.numel()``) after the carry ``initial``.

    Float64: the source accumulator, including positive zero and restart carries, adds the
    rows in order; the CPU scan does (``_observer_totals`` runs it on the CPU only), and a level loop over every
    cell's rows would cost one op per row. Float32: the exact fixed-point total rounded once (``_fixed_point_totals``),
    on every device and in any row order; an FP32 accumulator in source order would carry ~n*eps of the total.
    """
    rows = values.reshape(-1, initial.numel())
    if rows.dtype != torch.float64:
        return _fixed_point_totals(torch.cat((initial[None, :], rows), dim=0))
    return torch.cumsum(torch.cat((initial[None, :], rows), dim=0), dim=0)[-1]


def owned_totals(values: torch.Tensor, initial: torch.Tensor, exchanger=None) -> torch.Tensor:
    """``_ordered_totals`` of every rank's owned rows in global-ID order (``global_rows``), after ``initial``.

    Float32 on a partition does not build the global rows: each rank adds its own rows exactly
    (``_fixed_point_totals`` with the ranks' count, peaks and integer sums combined), which gives the global rows'
    bits; only the residual below each value's represented part (zero for most values) is added in rank order. The
    global rows and their sum hold about 1.8 KB per mesh cell on every rank. Float64 keeps the source-ordered scan
    over the global rows, each block of global IDs on its rank in turn (``chain_total``; case preparation runs it in
    float64 for every run): the same totals, and each owned row's derivative is the ranks' cotangents summed in rank
    order, as with the global rows on every rank. The derivative of the replicated ``initial`` goes to rank 0's copy
    (the global-rows scan gave each rank its own cotangent)."""
    exchanger = current() if exchanger is None else exchanger
    rows = values.reshape(-1, initial.numel())
    if exchanger is None:
        return _ordered_totals(rows, initial)
    if rows.dtype == torch.float64:  # the scan in global-ID order, block by block along the ranks
        return chain_total(rows, initial, _ordered_totals, exchanger)
    local = torch.cat((initial[None, :], rows), dim=0) if exchanger.transport.rank == 0 else rows
    return _fixed_point_totals(local, count=exchanger.partition.cells.global_count + 1,
                               combine=lambda value: rank_values(value, exchanger))


def _fixed_point_totals(rows: torch.Tensor, *, count: int | None = None, combine=None) -> torch.Tensor:
    """The float32 column sums of ``rows [N, k]``: the exact sum rounded once, on every device and in any row order.

    Each column in units of a power of two 2**shift that puts its largest magnitude near 2**bits
    (``N * 2**bits <= 2**62``); each value as an int64 whole part and a 24-bit fraction, both summed exactly in int64,
    then the exact sum rounded once to float32. The fraction of each value is kept to 2**(shift - 24): the sum is
    exact to N * 2**(shift - 25), about 2**-45 of the column's largest magnitude at x1.10242 (3.4M water terms), so
    the result is the correctly rounded sum unless the sum lies that close to a rounding boundary. A column whose
    largest magnitude is below 2**(bits - 102) (shift clamped at -102, about 4e-19) keeps the absolute error
    N * 2**-127. A nonfinite column is NaN.

    The integer parts carry no derivative (``round``'s is zero, the integers none); the result adds the float32 sum
    of each value minus its represented part, the bits below 2**(shift - 24) (zero for most values, at most
    N * 2**(shift - 25) in all), so autograd differentiates the total as the plain sum in both modes.

    On a partition, ``rows`` are this rank's, ``count`` the rows of all ranks, and ``combine`` stacks each rank's
    value (``rank_values``): the finite flags, peaks and integer sums of the ranks then give the global rows' bits.
    """
    n = rows.shape[0] if count is None else count
    bits = 62 - n.bit_length()
    finite = torch.isfinite(rows).all(dim=0)
    if combine is not None:
        finite = combine(finite.to(torch.int32)).amin(dim=0) > 0
    clean = torch.where(finite, rows, 0.0)
    peak = clean.abs().amax(dim=0)
    if combine is not None:
        peak = combine(peak).amax(dim=0)
    exponent = torch.ceil(torch.log2(torch.where(peak > 0.0, peak, 1.0))).to(torch.int32)
    shift = torch.clamp_min(exponent - bits, -102)  # at most 128 - bits <= 126 for N below 2**60: a normal power

    def power(e):  # 2**e (a normal float32 exponent) from its bit pattern: an exact scaling
        return ((127 + e) << 23).view(torch.float32)

    scaled = clean * power(-shift)  # |scaled| < 2**(bits + 1): exact
    whole = torch.round(scaled)
    # scaled - whole is exact (|.| <= 1/2, Sterbenz); its 24-bit fraction is an integer below 2**23.
    part = torch.round((scaled - whole) * 16777216.0)
    fraction = part.to(torch.int64).sum(dim=0)
    whole_sum = whole.to(torch.int64).sum(dim=0)
    # The represented part of each value is exact in float32 (scaled has 24 significant bits), so the remainder
    # clean - represented is exact: the bits the integers dropped.
    represented = (whole + part * 2.0**-24) * power(shift)
    residual = (clean - represented).sum(dim=0)
    if combine is not None:  # integer sums are exact in any order
        fraction, whole_sum, residual = (combine(value).sum(dim=0) for value in (fraction, whole_sum, residual))
    carry = torch.div(fraction, 16777216, rounding_mode="floor")
    remainder = fraction - carry * 16777216  # [0, 2**24)
    units = whole_sum + carry  # the sum is units + remainder / 2**24, times 2**shift
    # |units| < 2**38: the exact sum as one int64 of 2**(shift - 24) units, rounded once. Above, every float32 and
    # rounding midpoint at that size is an integer: 2 * units + (remainder > 0) rounds as the exact sum does.
    small = torch.abs(units) < 2**38
    fine = (units * 16777216 + remainder).to(torch.float32) * power(shift - 24)
    coarse = (2 * units + (remainder > 0).to(torch.int64)).to(torch.float32) * power(shift - 1)
    total = torch.where(small, fine, coarse) + residual
    return torch.where(finite, total, float("nan")).to(rows.dtype)


def _observer_totals(values: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Source-ordered observer totals; off (NaN) on CUDA and XPU.

    The ordered scan runs serially per column on a GPU (about 5.5 s of a 60 km CUDA
    cycle), and no physics reads these totals.
    """
    if devices.is_accelerator(values.device):
        return torch.full_like(initial, float("nan"))
    # On a partition: every cell's rows in global-ID order, as one rank sums them.
    return _ordered_totals(global_rows(values), initial)


def commit_ledgers(
    before: NativeAtmosphere,
    committed: ThermodynamicCommit,
    *,
    tracers: TracerContract,
    water_species: tuple[bool, ...],
    cumulative: CumulativeLimiter | None = None,
) -> CommitLedgers:
    """Accumulate iCol -> iLay -> iTracer, using the source's commit operands.

    Per-tracer sums retain cell/level order; water sums also retain tracer order.
    Direct increments do not subtract two globally integrated reservoirs.
    This does not perform MPI transport, mutate carries or accept host-valued
    tensor controls. CPU accumulation is checked against the original loop.
    On CUDA the ordered observer totals are off: they and the carried
    cumulative limiter mass are NaN by design (no physics reads them), so a
    CUDA-run carry cannot resume a CPU run. The CUDA path instead checks that
    every per-cell operand is finite.
    """
    n, levels = committed.dry_layer_mass.shape
    if (
        type(before.n_cells_solve) is not int
        or n != before.n_cells_solve
        or n < 1
        or levels < 1
    ):
        raise ValueError("commit ledger operands do not cover owned cells")
    device = committed.dry_layer_mass.device
    _working_on_device("dry_layer_mass", committed.dry_layer_mass, device)
    # Every operand and the carried mass share the working dtype; a mixed carry would promote silently.
    dtype = committed.dry_layer_mass.dtype
    _working_on_device("native scalars", before.scalars, device, dtype)
    _working_on_device("committed scalars", committed.atmosphere.scalars, device, dtype)
    if (
        before.scalars.ndim != 3
        or before.scalars.shape[0] < n
        or before.scalars.shape[1] != levels
        or committed.atmosphere.scalars.shape != before.scalars.shape
        or committed.proposed_tracers.ndim != 3
    ):
        raise ValueError("invalid commit ledger scalar extents")
    nt = committed.proposed_tracers.shape[2]
    if tracers.validate(native_count=before.scalars.shape[2], target_count=nt) != nt:
        raise ValueError("commit ledger tracer extent differs from native commit")
    if len(water_species) != nt or any(type(v) is not bool for v in water_species):
        raise ValueError("commit ledger requires the source water-species map")
    shape = (n, levels, nt)
    for name in (
        "proposed_tracers",
        "limiter_correction",
        "native_tracer_increment",
        "ccpp_tracer_increment",
    ):
        value = getattr(committed, name)
        _working_on_device(name, value, device, dtype)
        if value.shape != shape:
            raise ValueError(f"invalid commit ledger operand extent: {name}")
    previous = cumulative or CumulativeLimiter.allocate(ntrac=nt, device=device, dtype=dtype)
    _working_on_device("cumulative limiter mass", previous.added_dry_weighted, device, dtype)
    if (
        previous.count.dtype != torch.int32
        or previous.count.device != device
        or previous.count.shape != (nt,)
        or previous.added_dry_weighted.shape != (nt,)
    ):
        raise ValueError("invalid cumulative limiter metadata")
    bindings = tracers.bindings[:nt]
    owned = static_tensor(
        tuple(b.ccpp_owned for b in bindings), dtype=torch.bool, device=device
    )
    slots = static_tensor(tuple(b.mpas_index for b in bindings), dtype=torch.int64, device=device)
    old = torch.where(owned, before.scalars[:n].index_select(2, slots), 0.0)
    new = torch.where(owned, committed.atmosphere.scalars[:n].index_select(2, slots), 0.0)
    mass = committed.dry_layer_mass[..., None]
    before_terms, after_terms = old * mass, new * mass
    negative = owned & (committed.proposed_tracers < 0.0)
    correction = torch.where(negative, committed.limiter_correction, 0.0)
    weighted = correction * mass
    native_delta = torch.where(owned, committed.native_tracer_increment, 0.0)
    ccpp_delta = torch.where(owned, committed.ccpp_tracer_increment, 0.0)
    zeros = mass.new_zeros((nt,))
    before_sum = _observer_totals(before_terms, zeros)
    after_sum = _observer_totals(after_terms, zeros)
    delta_sum = _observer_totals(native_delta, zeros)
    ccpp_sum = _observer_totals(ccpp_delta, zeros)
    added = _observer_totals(correction, zeros)
    added_weighted = _observer_totals(weighted, zeros)
    # Over all ranks (one rank: unchanged); integer counts and minima do not depend on the order.
    count = rank_values(negative.to(torch.int32).sum(dim=(0, 1), dtype=torch.int32)).sum(dim=0, dtype=torch.int32)
    minimum = rank_values(torch.where(negative, committed.proposed_tracers, 0.0).amin(dim=(0, 1))).amin(dim=0)
    cumulative_added = _observer_totals(weighted, previous.added_dry_weighted)
    # The source does not touch an inactive cumulative slot, even its zero sign.
    cumulative_added = torch.where(
        count > 0, cumulative_added, previous.added_dry_weighted
    )
    water = tuple(i for i, active in enumerate(water_species) if active)
    if water and devices.is_accelerator(mass.device):
        water_sums = mass.new_full((3,), float("nan"))  # observer totals are off on CUDA and XPU
    elif water:
        water_index = static_tensor(water, dtype=torch.int64, device=device)
        water_terms = torch.stack(
            (
                before_terms.index_select(-1, water_index),
                after_terms.index_select(-1, water_index),
                native_delta.index_select(-1, water_index),
            ),
            dim=-1,
        )
        water_sums = _observer_totals(water_terms, mass.new_zeros((3,)))
    else:
        water_sums = mass.new_zeros((3,))
    dry_sum = _observer_totals(
        committed.dry_layer_mass[..., None], mass.new_zeros((1,))
    )[0]
    result = CommitLedgers(
        count,
        minimum,
        added,
        added_weighted,
        dry_sum,
        water_sums[0],
        water_sums[1],
        water_sums[2],
        before_sum,
        after_sum,
        delta_sum,
        ccpp_sum,
        delta_sum - ccpp_sum,
        CumulativeLimiter(previous.count + count, cumulative_added),
    )
    if devices.is_accelerator(mass.device):  # the totals are off; check the operands they would sum instead
        assert_all_finite(dict(before_terms=before_terms, after_terms=after_terms, weighted=weighted,
                               native_delta=native_delta, ccpp_delta=ccpp_delta, correction=correction,
                               dry_layer_mass=committed.dry_layer_mass), "native commit ledger operand")
    # On CUDA and XPU only the limiter minimum is computed; the ordered totals are off.
    for value in (minimum,) if devices.is_accelerator(mass.device) else (
        minimum,
        added,
        added_weighted,
        dry_sum,
        water_sums,
        before_sum,
        after_sum,
        delta_sum,
        ccpp_sum,
        result.basis_reconciliation,
        cumulative_added,
    ):
        torch_compat.assert_async(
            torch.isfinite(value).all(), "nonfinite native commit ledger"
        )
    return result
