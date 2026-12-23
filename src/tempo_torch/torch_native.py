# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Torch-native TEMPO microphysics: the segments B-S of ``tempo_main`` as tensor operations (CPU and GPU, both AD
modes).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from mpas_pytorch import _torch_compat as torch_compat
from ufs_physics_common import compaction
from ufs_physics_common.compaction import buffer_positions, merge_by_gather, note_overflow
from ufs_physics_common.compile_policy import stored
from ufs_physics_common.ordered_sum import level_prefix
from ufs_physics_common.precision import wide_dtype, working_power
from ufs_physics_common.thermo import (
    FUSION_HEAT, water_heat_capacities,
    moist_heat_capacity, phase_latent_heat,
)

from tempo_torch.coefficients import constants
from tempo_torch.coefficients import CHECKPOINT_FIELDS


_TORCH_TABLE_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_TORCH_STATIC_NDARRAY_FAST_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
# Working dtypes of the native backend: float64 (the parity dtype) and float32 (profiling).
WORKING_DTYPES = (torch.float32, torch.float64)
_TORCH_SCALAR_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_TORCH_INT_SCALAR_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_TORCH_INT_ARANGE_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_TORCH_STATIC_TENSOR_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


DEFAULT_EULERIAN_SEDIMENTATION_SUBSTEPS = 4
DEFAULT_LONG_DT_EULERIAN_SEDIMENTATION_SUBSTEPS = 24
DEFAULT_LONG_DT_EULERIAN_THRESHOLD_SECONDS = 120.0
DEFAULT_PRODUCTION_SEMI_SEDIMENTATION_SUBSTEPS = 1
DEFAULT_SNOW_SEDIMENTATION_SUBSTEPS = 4
DEFAULT_CLOUD_SEDIMENTATION_SUBSTEPS = 4
DEFAULT_CLOUD_FALL_SPEED = 0.2
# The caps above were checked against the Fortran TEMPO only for dt <= 120 s,
# nz=59. Fortran substeps each column int(dt*vt/dz + 1) times
# (module_mp_tempo_main.F90 rain/graupel/snow_fallspeed), divided by 10 on the
# semi-Lagrangian path (main.F90:601,642). A caller that knows its grid passes
# ``min_layer_depth``; the loop count then becomes max(cap, bound), where the
# bound uses this fall-speed ceiling. TEMPO limits rain size (d0r_max=2.5 mm,
# module_mp_tempo_params.F90:76, enforced at main.F90:1015-1019; 7.09 m/s at
# rhof=1) and two-moment graupel size (25.4 mm, main.F90:1186-1189), but not
# snow or one-moment graupel, and every fall speed carries the unbounded factor
# rhof=sqrt(rho_not/rho) (main.F90:1282). The ceiling is therefore a host
# assumption, not a source guarantee: the runtime always reports
# ``diagnostics[SEDIMENTATION_SUBSTEP_OVERFLOW]`` (per column, on device, no
# host sync) so a violated assumption is detectable instead of silent.
DEFAULT_MAX_SEDIMENTATION_FALL_SPEED = 20.0
SEDIMENTATION_SUBSTEP_OVERFLOW = "sedimentation_substep_overflow"
# Overflow regions of the static loop bounds: rain and graupel share one bound, snow has its own.
SEDIMENTATION_BOUND_RAIN_GRAUPEL = "tempo.bound.rain_graupel"
SEDIMENTATION_BOUND_SNOW = "tempo.bound.snow"
SEDIMENTATION_BOUND_CLOUD = "tempo.bound.cloud"
# Sources a semi-Lagrangian destination may span (kt - kb + 1). Unbounded by default: every supported vertical
# depth retains its full source range. A caller sets a bound for a call (mp_tempo_run's
# semi_lagrangian_window_sources); a wider destination sets overflow region tempo.window and is rerun.
SEMI_LAGRANGIAN_ORDERED_WINDOW_SOURCES: int | None = None

from tempo_torch.coefficients import (
    _HOMOGENEOUS_FREEZING_TEMPERATURE,
    _SCALAR_CIE,
    _SCALAR_CIG,
    _SCALAR_CLOUD_WATER_THRESHOLDS,
    _SCALAR_CRE,
    _SCALAR_CRG,
    _SCALAR_CSE,
    _SCALAR_CSG,
    _SCALAR_GRAUPEL_AM_G,
    _SCALAR_GRAUPEL_CGE,
    _SCALAR_GRAUPEL_CGG,
    _SCALAR_GRAUPEL_RHO_G,
    _SCALAR_GRAUPEL_SINGLE_MOMENT_LAMG_SCALE,
    _SCALAR_GRAUPEL_WATER_THRESHOLDS,
    _SCALAR_RAIN_WATER_THRESHOLDS,
    _SCALAR_SNOW_WATER_THRESHOLDS,
    _SNOW_MOMENT_COMPILE_FIELDS,
    _STATIC_CLOUD_CCG,
    _STATIC_CLOUD_NUMBER_BINS,
    _STATIC_CLOUD_OCG1,
    _STATIC_CLOUD_OCG2,
    _STATIC_D0I,
    _STATIC_DROP_EVAP_NUMBER_TABLE,
    _STATIC_GRAUPEL_AM_G,
    _STATIC_GRAUPEL_AV_G,
    _STATIC_GRAUPEL_BV_G,
    _STATIC_GRAUPEL_CGE,
    _STATIC_GRAUPEL_CGG,
    _STATIC_GRAUPEL_RHO_G,
    _STATIC_ICE_AUTOCONVERSION_TABLES,
    _STATIC_NDARRAY_IDS,
    _STATIC_RAIN_DIAMETER_BINS,
    _STATIC_SNOW_A,
    _STATIC_SNOW_B,
    _STATIC_SNOW_CLOUD_WATER_EFFICIENCY,
    _STATIC_SNOW_CSE,
    _STATIC_SNOW_CSG,
    _STATIC_SNOW_DIAMETER_BINS,
    _STATIC_WARM_RAIN_EFFICIENCY,
)


# Sedimentation substep compaction. Each column runs exactly its own (Fortran) substep count;
# the static loop bound only caps it. With tiers {kind: ((first, fraction), ...)} for kind
# "rain_graupel" (rain and graupel semi-Lagrangian, one shared loop), "rain" or "graupel" (one of
# them alone, as in the P2/P4 segment functions) or "snow" (Eulerian), substeps from ``first`` on
# run on a buffer of ceil(fraction * ncol) columns gathered from those that still need them, instead
# of on every column under a mask. Tiers nest: a tier's buffer is gathered from the previous tier's
# buffer and written back into it, so only the outermost buffer copies to and from the full
# arrays. Column-local arithmetic is unchanged; a tier whose buffer is too small sets its overflow
# bit and the driver reruns the step. A kind without tiers runs every substep on every column; a
# tier of at least the enclosing buffer's (or MIN) columns runs there uncompacted.
SEDIMENTATION_COMPACTION_KINDS = ("rain_graupel", "rain", "graupel", "snow")
SEDIMENTATION_COMPACTION: dict[str, tuple[tuple[int, float], ...]] = {}
SEDIMENTATION_COMPACTION_MIN_COLUMNS = 512

# Lane compaction of masked FP64 groups. Some FP64 power groups run per [column, level] lane but keep
# their results only on the lanes of a mask: group "snow", the snow moments (segment E, the sedimentation
# moments of segment N; mask l_qs) and the snow fall speed (rs > R1); group "cloud", the cloud slope of
# the cloud checks (l_qc) and the warm-rain xdc (cloud_auto, within l_qc); group "melt", the snow-melt number
# factor (snow_melt); group "rain", the rain slope of the rain checks outside the semi-Lagrangian substeps (their
# active lanes); group "ice", the ice slope of the ice checks (their active lanes). With {group: fraction}
# those lanes, in lane order, go to a buffer of compaction.capacity(lanes, fraction) lanes, where the
# same per-lane expressions run; a gather writes them back (merge_by_gather). Outputs keep their dense
# values on every lane (lanes outside the mask take the template or a placeholder that no output reads).
# A buffer too small for the mask sets overflow region tempo.lanes.<group>; the driver reruns the step
# one capacity-ladder rung up. A group without a fraction evaluates every lane, as the dense code.
LANE_COMPACTION_GROUPS = ("snow", "cloud", "melt", "rain", "ice")
LANE_COMPACTION: dict[str, float] = {}


def set_lane_compaction(fractions: Mapping[str, float]) -> dict[str, float]:
    """Set the lane buffer fractions {group: fraction in (0, 1]}; return the previous."""
    global LANE_COMPACTION
    checked = {}
    for group, fraction in fractions.items():
        if group not in LANE_COMPACTION_GROUPS or type(fraction) is not float or not 0.0 < fraction <= 1.0:
            raise ValueError("lane compaction needs known groups and float fractions in (0, 1]")
        checked[group] = fraction
    previous, LANE_COMPACTION = LANE_COMPACTION, checked
    return previous


def _lane_buffer(active: torch.Tensor, group: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """(order, position, take) of group's lane buffer for mask ``active``; None when it holds every lane.

    ``order`` lists the active lanes in lane order (the stable ``argsort`` order of ``buffer_positions``):
    exact integer ranks and a binary search, no sort. Filler row k reads lane k. ``position`` ([column, level],
    as ``active``) is each active lane's buffer row (its ``buffer_positions`` value) and ``take`` the active
    lanes the buffer holds. The other lanes discard their row, so any row is right; each reads its lane number
    modulo the size. Both spreads are for the backward, where every read adds into its source: reads that share
    one row serialize on a GPU, also when what they add is zero. Only the rank scan and the buffer run over
    flattened lanes: Inductor's CPU loop split (torch 2.8) fails on a flattened pointwise node fused beside
    [column, level] nodes when the column count is not a multiple of the levels.
    """
    # Plain lookups, not dict.get: compile-reachable code keeps no .get calls (structural ratchet).
    fraction = LANE_COMPACTION[group] if group in LANE_COMPACTION else 1.0
    lanes = active.numel()
    size = compaction.capacity(lanes, fraction)
    if size >= lanes:
        return None
    note_overflow(f"tempo.lanes.{group}", active.sum() > size)
    # The scan reads the stored mask, not the mask's expression over flattened lanes: a flattened node reading
    # [column, level] inputs, fused beside [column, level] nodes, also fails that loop split.
    rank = torch.cumsum(stored(active).reshape(-1), 0, dtype=torch.int32)
    row = torch.arange(size, dtype=torch.int32, device=rank.device)
    found = torch.searchsorted(rank, row + 1, out_int32=True)
    order = torch.where(found < lanes, found, row)
    rank = rank.view(active.shape)
    take = active & (rank <= size)
    levels = active.shape[1]
    lane = (torch.arange(0, lanes, levels, dtype=torch.int32, device=rank.device)[:, None]
            + torch.arange(levels, dtype=torch.int32, device=rank.device))
    return order, torch.where(take, rank - 1, lane % size), take


def _lane_gather(buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                 *values: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(value.reshape(-1).index_select(0, buffer[0]) for value in values)


def _lane_merge(buffer: tuple[torch.Tensor, torch.Tensor, torch.Tensor], bases: Sequence[torch.Tensor],
                updates: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """``bases`` with the buffered lanes replaced by their rows of ``updates``: ``merge_by_gather`` over
    [column, level] lanes (a gather and a select, never a scatter; values copied unchanged).

    Each update is ``stored`` in its buffer first: otherwise Inductor inlines the buffer expression into the
    gather and evaluates its FP64 powers again on every [column, level] lane."""
    _, position, take = buffer
    return tuple(torch.where(take, stored(update)[position], base)
                 for base, update in zip(bases, updates, strict=True))


def _power_lanes(value: torch.Tensor, exponent: float, active: torch.Tensor, group: str | None) -> torch.Tensor:
    """``working_power(value, exponent)`` on the lanes of ``active`` (lane group ``group``; ``None``: every lane);
    1 elsewhere, where the caller masks every output by ``active``."""
    buffer = None if group is None else _lane_buffer(active, group)
    if buffer is None:
        return working_power(value, exponent)
    (lanes,) = _lane_gather(buffer, value)
    return _lane_merge(buffer, (torch.ones_like(value),), (working_power(lanes, exponent),))[0]


def set_sedimentation_compaction(
    tiers: Mapping[str, tuple[tuple[int, float], ...]],
) -> dict[str, tuple[tuple[int, float], ...]]:
    """Set the substep compaction tiers {kind: ((first substep, column fraction), ...)}; return the previous."""
    global SEDIMENTATION_COMPACTION
    checked = {}
    for kind, kind_tiers in tiers.items():
        kind_tiers = tuple((int(first), float(fraction)) for first, fraction in kind_tiers)
        firsts = [first for first, _ in kind_tiers]
        if (kind not in SEDIMENTATION_COMPACTION_KINDS or any(first < 0 for first in firsts)
                or firsts != sorted(set(firsts)) or any(not 0.0 < f <= 1.0 for _, f in kind_tiers)):
            raise ValueError("compaction tiers need a known kind, increasing first substeps >= 0 "
                             "and fractions in (0, 1]")
        checked[kind] = kind_tiers
    previous, SEDIMENTATION_COMPACTION = SEDIMENTATION_COMPACTION, checked
    return previous


def sedimentation_compaction() -> dict[str, tuple[tuple[int, float], ...]]:
    return dict(SEDIMENTATION_COMPACTION)


def _sedimentation_substep_tiers(
    run: Callable[[dict[str, torch.Tensor], int, int], dict[str, torch.Tensor]],
    columns: dict[str, torch.Tensor],
    *,
    kind: str,
    need: Callable[[dict[str, torch.Tensor], int], torch.Tensor],
    bound: int,
    axes: Mapping[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Substeps [0, bound) of a column-local recurrence, later tiers on nested compacted buffers.

    ``run(columns, first, stop)`` runs substeps [first, stop) and returns the entries it
    updates; ``columns`` holds every per-column input (column axis 0, or ``axes[name]``).
    ``need(columns, first)`` is the [ncol] mask of the columns that need substep ``first``; a
    column needing a substep needs every earlier one, so each tier's columns are a subset of the
    previous tier's. A buffer takes those columns first (stable order), then columns that need
    nothing, which the recurrence's own masks leave unchanged; gather and write-back copy values
    exactly. A tier whose buffer is too small sets overflow region ``tempo.<kind>.<first>``; that
    step's results are not exact and the driver reruns it with a larger buffer.
    """
    # Plain lookups, not dict.get: compile-reachable code keeps no .get calls (structural ratchet).
    axes = {name: axes[name] if axes is not None and name in axes else 0 for name in columns}
    kind_tiers = SEDIMENTATION_COMPACTION[kind] if kind in SEDIMENTATION_COMPACTION else ()
    tiers = [(first, fraction) for first, fraction in kind_tiers if first < bound]
    edges = [0, *(first for first, _ in tiers), bound]
    segments = [(first, stop, fraction)
                for (first, stop), fraction in zip(zip(edges[:-1], edges[1:]), (1.0, *(f for _, f in tiers)))
                if first < stop]  # a tier from substep 0 leaves no uncompacted range
    name = next(iter(columns))
    ncol = columns[name].shape[axes[name]]
    return _sedimentation_nested_tiers(run, columns, segments, kind=kind, need=need, axes=axes, ncol=ncol)[0]


def _sedimentation_nested_tiers(
    run: Callable[[dict[str, torch.Tensor], int, int], dict[str, torch.Tensor]],
    columns: dict[str, torch.Tensor],
    segments: list[tuple[int, int, float]],
    *,
    kind: str,
    need: Callable[[dict[str, torch.Tensor], int], torch.Tensor],
    axes: Mapping[str, int],
    ncol: int,
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    """Run ``segments`` on ``columns`` (a buffer of the full arrays); return them and the updated names."""
    if not segments:
        return columns, ()
    (first, stop, fraction), inner = segments[0], segments[1:]
    name = next(iter(columns))
    size = columns[name].shape[axes[name]]
    capacity = max(math.ceil(fraction * ncol), SEDIMENTATION_COMPACTION_MIN_COLUMNS)
    if capacity >= size:
        updated = run(columns, first, stop)
        columns, names = _sedimentation_nested_tiers(run, {**columns, **updated}, inner, kind=kind, need=need,
                                                     axes=axes, ncol=ncol)
        return columns, tuple(dict.fromkeys((*updated, *names)))
    needed = need(columns, first)
    # An undersized buffer does not stop the run: the tier sets its overflow bit and the
    # driver reruns the step with a larger buffer (ufs_physics_common.compaction).
    note_overflow(f"tempo.{kind}.{first}", needed.sum() > capacity)
    order = torch.argsort(needed.to(torch.int8), descending=True, stable=True)[:capacity]
    part = {name: value.index_select(axes[name], order) for name, value in columns.items()}
    updated = run(part, first, stop)
    part, names = _sedimentation_nested_tiers(run, {**part, **updated}, inner, kind=kind, need=need,
                                              axes=axes, ncol=ncol)
    names = tuple(dict.fromkeys((*updated, *names)))
    # Every buffer row goes back (filler columns come back unchanged), by gather (merge_by_gather).
    position = buffer_positions(needed)
    take = position < capacity
    return {**columns, **{name: merge_by_gather(columns[name], part[name], axes[name], position, take)
                          for name in names}}, names


def set_semi_lagrangian_window_sources(sources: int | None) -> int | None:
    """Set the sources a semi-Lagrangian destination may span (None: unbounded); return the previous."""
    global SEMI_LAGRANGIAN_ORDERED_WINDOW_SOURCES
    if sources is not None and (type(sources) is not int or sources < 1):
        raise ValueError("the semi-Lagrangian window needs at least one source")
    previous, SEMI_LAGRANGIAN_ORDERED_WINDOW_SOURCES = SEMI_LAGRANGIAN_ORDERED_WINDOW_SOURCES, sources
    return previous


def sedimentation_substep_bound(
    *,
    dt: float,
    min_layer_depth: float,
    semi_sedi_flag: bool,
    max_fall_speed: float = DEFAULT_MAX_SEDIMENTATION_FALL_SPEED,
) -> int:
    """Static upper bound on TEMPO's per-column sedimentation substep count.

    Mirrors Fortran ``int(dt/(dz/vt) + 1)`` with ``vt <= max_fall_speed`` and
    ``dz >= min_layer_depth``, plus one guard step for floating-point rounding
    of that quotient; the semi-Lagrangian path then applies ``int(n/10) + 1``.
    Inputs are Python numbers known at preparation time, so no tensor is read.
    """
    if not min_layer_depth > 0.0:
        raise ValueError("min_layer_depth must be positive")
    if not max_fall_speed > 0.0:
        raise ValueError("max_fall_speed must be positive")
    steps = int(abs(float(dt)) * float(max_fall_speed) / float(min_layer_depth) + 1.0) + 1
    if semi_sedi_flag:
        steps = max(int(steps / 10.0) + 1, 1)
    return steps


def _record_sedimentation_substep_overflow(
    diagnostics: dict[str, torch.Tensor],
    required_steps: torch.Tensor,
    loop_count: int,
    branch_active: torch.Tensor,
    *,
    region: str,
) -> None:
    """Flag columns whose Fortran substep count exceeds the static loop bound.

    ORs the per-column flag into ``diagnostics[SEDIMENTATION_SUBSTEP_OVERFLOW]`` and sets the
    bound's overflow region (``tempo.bound.<kind>``, ``ufs_physics_common.compaction``), so a
    driver reruns the step with a larger bound instead of keeping a truncated result. The flag
    is device state, not ``torch._assert_async`` (which compiled code drops).
    """
    overflow = (required_steps > loop_count) & branch_active.reshape(-1)
    note_overflow(region, overflow.any())
    if SEDIMENTATION_SUBSTEP_OVERFLOW in diagnostics:
        overflow = diagnostics[SEDIMENTATION_SUBSTEP_OVERFLOW] | overflow
    diagnostics[SEDIMENTATION_SUBSTEP_OVERFLOW] = overflow


def _select_sedimentation_substeps(
    *,
    dt: float,
    semi_sedi_flag: bool,
    override: int | None,
    eulerian_cap: int,
    long_dt_eulerian_cap: int,
    long_dt_eulerian_threshold: float,
    semi_cap: int,
    min_layer_depth: float | None = None,
    max_fall_speed: float = DEFAULT_MAX_SEDIMENTATION_FALL_SPEED,
) -> int:
    selected = _select_sedimentation_cap(
        dt=dt,
        semi_sedi_flag=semi_sedi_flag,
        override=override,
        eulerian_cap=eulerian_cap,
        long_dt_eulerian_cap=long_dt_eulerian_cap,
        long_dt_eulerian_threshold=long_dt_eulerian_threshold,
        semi_cap=semi_cap,
    )
    if min_layer_depth is None:
        return selected
    return max(
        selected,
        sedimentation_substep_bound(
            dt=dt,
            min_layer_depth=min_layer_depth,
            semi_sedi_flag=semi_sedi_flag,
            max_fall_speed=max_fall_speed,
        ),
    )


def _select_sedimentation_cap(
    *,
    dt: float,
    semi_sedi_flag: bool,
    override: int | None,
    eulerian_cap: int,
    long_dt_eulerian_cap: int,
    long_dt_eulerian_threshold: float,
    semi_cap: int,
) -> int:
    if eulerian_cap < 1:
        raise ValueError("max_eulerian_sedimentation_substeps must be positive")
    if long_dt_eulerian_cap < 1:
        raise ValueError("max_long_dt_eulerian_sedimentation_substeps must be positive")
    if long_dt_eulerian_threshold <= 0.0:
        raise ValueError("long_dt_eulerian_threshold must be positive")
    if semi_cap < 1:
        raise ValueError("max_semi_sedimentation_substeps must be positive")
    if override is not None:
        if override < 1:
            raise ValueError("max_sedimentation_substeps must be positive")
        return override
    if semi_sedi_flag:
        return semi_cap
    if abs(float(dt)) >= long_dt_eulerian_threshold:
        return long_dt_eulerian_cap
    return eulerian_cap


def _default_sedimentation_substeps(
    *,
    dt: float,
    semi_sedi_flag: bool,
    override: int | None,
) -> int:
    return _select_sedimentation_substeps(
        dt=dt,
        semi_sedi_flag=semi_sedi_flag,
        override=override,
        eulerian_cap=DEFAULT_EULERIAN_SEDIMENTATION_SUBSTEPS,
        long_dt_eulerian_cap=DEFAULT_LONG_DT_EULERIAN_SEDIMENTATION_SUBSTEPS,
        long_dt_eulerian_threshold=DEFAULT_LONG_DT_EULERIAN_THRESHOLD_SECONDS,
        semi_cap=DEFAULT_PRODUCTION_SEMI_SEDIMENTATION_SUBSTEPS,
    )


def _default_snow_sedimentation_substeps(
    *,
    semi_sedi_flag: bool,
    branch_cap: int,
    override: int | None,
    snow_cap: int | None,
) -> int:
    if snow_cap is not None and snow_cap < 1:
        raise ValueError("max_snow_sedimentation_substeps must be positive")
    if snow_cap is not None:
        return snow_cap
    if override is not None:
        return branch_cap
    if semi_sedi_flag:
        return DEFAULT_SNOW_SEDIMENTATION_SUBSTEPS
    return branch_cap


def _production_snow_sedimentation_substeps(
    *,
    dt: float,
    semi_sedi_flag: bool,
    branch_substeps: int,
    override: int | None,
    snow_cap: int,
    min_layer_depth: float | None,
    max_fall_speed: float,
) -> int:
    if snow_cap < 1:
        raise ValueError("max_snow_sedimentation_substeps must be positive")
    selected = (
        branch_substeps
        if override is not None
        else snow_cap if semi_sedi_flag else branch_substeps
    )
    if min_layer_depth is None:
        return selected
    # Snow always sediments with the Eulerian scheme (main.F90:696-703), so its
    # bound has no semi-Lagrangian reduction even when semi_sedi_flag is set.
    return max(
        selected,
        sedimentation_substep_bound(
            dt=dt,
            min_layer_depth=min_layer_depth,
            semi_sedi_flag=False,
            max_fall_speed=max_fall_speed,
        ),
    )


@dataclass(frozen=True)
class TorchSegmentBResult:
    state: Mapping[str, torch.Tensor]
    ncol: int
    nz: int
    is_first_step: bool


@dataclass(frozen=True)
class TorchSegmentCWorkspace:
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    snow_moments: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    vtboost: torch.Tensor
    temp: torch.Tensor
    pres: torch.Tensor
    qv: torch.Tensor
    rho: torch.Tensor
    diagnostics: Mapping[str, torch.Tensor]
    do_micro: torch.Tensor
    supersaturated: torch.Tensor
    local_first_step: bool
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentCResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentCWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentDWorkspace:
    base: TorchSegmentCWorkspace
    local_first_step: bool
    dt: float


@dataclass(frozen=True)
class TorchSegmentDResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentDWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentEWorkspace:
    base: TorchSegmentDWorkspace
    l_qr: torch.Tensor
    l_qi: torch.Tensor
    l_qs: torch.Tensor
    rr: torch.Tensor
    ri: torch.Tensor
    rs: torch.Tensor
    nr: torch.Tensor
    ni: torch.Tensor
    ilamr: torch.Tensor
    ilami: torch.Tensor
    mvd_r: torch.Tensor
    tendencies: Mapping[str, torch.Tensor]
    snow_moments: Mapping[str, torch.Tensor]
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentEResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentEWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentFWorkspace:
    base: TorchSegmentEWorkspace
    l_qc: torch.Tensor
    rc: torch.Tensor
    nc: torch.Tensor
    ncsave: torch.Tensor
    ilamc: torch.Tensor
    mvd_c: torch.Tensor
    tendencies: Mapping[str, torch.Tensor]
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentFResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentFWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentGWorkspace:
    base: TorchSegmentFWorkspace
    l_qg: torch.Tensor
    rg: torch.Tensor
    ng: torch.Tensor
    rb: torch.Tensor
    idx_bg: torch.Tensor
    ilamg: torch.Tensor
    mvd_g: torch.Tensor
    tendencies: Mapping[str, torch.Tensor]
    thermo: Mapping[str, torch.Tensor]
    do_micro: torch.Tensor
    supersaturated: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentGResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentGWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentHWorkspace:
    base: TorchSegmentGWorkspace
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    dt: float
    odt: float
    # (idx_r, idx_r1) of G's rain (rr, ilamr): H's rain-snow/graupel and I's rain-freezing tables
    # share them. None when H ran no microphysics.
    rain_table_indices: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True)
class TorchSegmentHResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentHWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentIWorkspace:
    base: TorchSegmentHWorkspace
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    idx_in: torch.Tensor
    idx_tc: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentIResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentIWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentJWorkspace:
    base: TorchSegmentIWorkspace
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    t1_subl: torch.Tensor
    idx_i: torch.Tensor
    idx_i1: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentJResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentJWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentKWorkspace:
    base: TorchSegmentJWorkspace
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    vtboost: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentKResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentKWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentLWorkspace:
    base: TorchSegmentKWorkspace
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentLResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentLWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentMWorkspace:
    base: TorchSegmentLWorkspace
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentMResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentMWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentNWorkspace:
    base: TorchSegmentMWorkspace
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    tables: Any
    temp: torch.Tensor
    qv: torch.Tensor
    rho: torch.Tensor
    l_qc: torch.Tensor
    rc: torch.Tensor
    nc: torch.Tensor
    ncsave: torch.Tensor
    ilamc: torch.Tensor
    mvd_c: torch.Tensor
    l_qr: torch.Tensor
    rr: torch.Tensor
    nr: torch.Tensor
    nr1d: torch.Tensor
    ilamr: torch.Tensor
    mvd_r: torch.Tensor
    l_qi: torch.Tensor
    ri: torch.Tensor
    ni: torch.Tensor
    ni1d: torch.Tensor
    ilami: torch.Tensor
    l_qs: torch.Tensor
    rs: torch.Tensor
    snow_moments: Mapping[str, torch.Tensor]
    l_qg: torch.Tensor
    rg: torch.Tensor
    ng: torch.Tensor
    rb: torch.Tensor
    idx_bg: torch.Tensor
    ilamg: torch.Tensor
    mvd_g: torch.Tensor
    thermo: Mapping[str, torch.Tensor]
    do_micro: torch.Tensor
    supersaturated: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentNResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentNWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentOWorkspace:
    base: TorchSegmentNWorkspace | None
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    tables: Any
    vtboost: torch.Tensor
    temp: torch.Tensor
    qv: torch.Tensor
    rho: torch.Tensor
    l_qc: torch.Tensor
    rc: torch.Tensor
    nc: torch.Tensor
    ncsave: torch.Tensor
    ilamc: torch.Tensor
    mvd_c: torch.Tensor
    l_qr: torch.Tensor
    rr: torch.Tensor
    nr: torch.Tensor
    nr1d: torch.Tensor
    ilamr: torch.Tensor
    mvd_r: torch.Tensor
    l_qi: torch.Tensor
    ri: torch.Tensor
    ni: torch.Tensor
    ni1d: torch.Tensor
    ilami: torch.Tensor
    l_qs: torch.Tensor
    rs: torch.Tensor
    snow_moments: Mapping[str, torch.Tensor]
    l_qg: torch.Tensor
    rg: torch.Tensor
    ng: torch.Tensor
    rb: torch.Tensor
    idx_bg: torch.Tensor
    ilamg: torch.Tensor
    mvd_g: torch.Tensor
    thermo: Mapping[str, torch.Tensor]
    idx_d: torch.Tensor
    idx_c: torch.Tensor
    idx_n: torch.Tensor
    active_columns: torch.Tensor
    do_micro: torch.Tensor
    supersaturated: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentOResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentOWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentP1Workspace:
    base: TorchSegmentOWorkspace
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    rr: torch.Tensor
    nr: torch.Tensor
    vtrr: torch.Tensor
    vtnr: torch.Tensor
    substeps_sedi: torch.Tensor
    ktop_sedi: torch.Tensor
    rain_precip: torch.Tensor
    semi_sedi_flag: bool
    branch_active: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentP1Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentP1Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentP2Workspace:
    base: TorchSegmentOWorkspace
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    l_qr: torch.Tensor
    rr: torch.Tensor
    nr: torch.Tensor
    nr1d: torch.Tensor
    ilamr: torch.Tensor
    mvd_r: torch.Tensor
    vtrr: torch.Tensor
    vtnr: torch.Tensor
    substeps_sedi: torch.Tensor
    ktop_sedi: torch.Tensor
    rain_precip: torch.Tensor
    semi_sedi_flag: bool
    branch_active: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentP2Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentP2Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentP3Workspace:
    base: TorchSegmentP1Workspace
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    rg: torch.Tensor
    ng: torch.Tensor
    rb: torch.Tensor
    vtrg: torch.Tensor
    vtng: torch.Tensor
    substeps_sedi: torch.Tensor
    ktop_sedi: torch.Tensor
    graupel_liquid_equiv_precip: torch.Tensor
    semi_sedi_flag: bool
    branch_active: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentP3Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentP3Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentP4Workspace:
    base: TorchSegmentP2Workspace
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    l_qg: torch.Tensor
    rg: torch.Tensor
    ng: torch.Tensor
    rb: torch.Tensor
    idx_bg: torch.Tensor
    ilamg: torch.Tensor
    mvd_g: torch.Tensor
    vtrg: torch.Tensor
    vtng: torch.Tensor
    substeps_sedi: torch.Tensor
    ktop_sedi: torch.Tensor
    graupel_liquid_equiv_precip: torch.Tensor
    semi_sedi_flag: bool
    branch_active: torch.Tensor
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentP4Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentP4Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentP5Workspace:
    base: TorchSegmentP3Workspace | TorchSegmentP4Workspace | None
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    l_qs: torch.Tensor
    rs: torch.Tensor
    l_qi: torch.Tensor
    ri: torch.Tensor
    ni: torch.Tensor
    ilami: torch.Tensor
    l_qc: torch.Tensor
    rc: torch.Tensor
    nc: torch.Tensor
    ilamc: torch.Tensor
    vtrs: torch.Tensor
    vtri: torch.Tensor
    vtni: torch.Tensor
    vtrc: torch.Tensor
    vtnc: torch.Tensor
    snow_liquid_equiv_precip: torch.Tensor
    ice_liquid_equiv_precip: torch.Tensor
    cloud_precip: torch.Tensor
    path_id: str
    semi_sedi_flag: bool
    dt: float
    odt: float
    q_temp: torch.Tensor | None = None
    q_qv: torch.Tensor | None = None
    q_rho: torch.Tensor | None = None
    q_ncsave: torch.Tensor | None = None
    q_snow_moments: Mapping[str, torch.Tensor] | None = None
    q_active_columns: torch.Tensor | None = None


@dataclass(frozen=True)
class TorchSegmentP5Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentP5Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentQWorkspace:
    base: TorchSegmentP5Workspace | None
    tend_work: torch.Tensor
    tend: Mapping[str, torch.Tensor]
    tendencies: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]
    fallspeeds: Mapping[str, torch.Tensor]
    temp: torch.Tensor
    qv: torch.Tensor
    rho: torch.Tensor
    t1d: torch.Tensor
    qv1d: torch.Tensor
    l_qc: torch.Tensor
    qc1d: torch.Tensor
    rc: torch.Tensor
    nc: torch.Tensor
    ncsave: torch.Tensor
    ilamc: torch.Tensor
    mvd_c: torch.Tensor
    l_qr: torch.Tensor
    qr1d: torch.Tensor
    rr: torch.Tensor
    nr: torch.Tensor
    nr1d: torch.Tensor
    ilamr: torch.Tensor
    mvd_r: torch.Tensor
    l_qi: torch.Tensor
    qi1d: torch.Tensor
    ni: torch.Tensor
    ni1d: torch.Tensor
    ri: torch.Tensor
    ilami: torch.Tensor
    l_qs: torch.Tensor
    qs1d: torch.Tensor
    rs: torch.Tensor
    snow_moments: Mapping[str, torch.Tensor]
    l_qg: torch.Tensor
    qg1d: torch.Tensor
    rg: torch.Tensor
    ng: torch.Tensor
    rb: torch.Tensor
    idx_bg: torch.Tensor
    ilamg: torch.Tensor
    mvd_g: torch.Tensor
    frozen_fraction: torch.Tensor
    active_columns: torch.Tensor
    path_id: str
    semi_sedi_flag: bool
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentQResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentQWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentR1Workspace:
    base: TorchSegmentQWorkspace
    diagnostics: Mapping[str, torch.Tensor]
    rain_precip: torch.Tensor
    cloud_precip: torch.Tensor
    ice_liquid_equiv_precip: torch.Tensor
    snow_liquid_equiv_precip: torch.Tensor
    graupel_liquid_equiv_precip: torch.Tensor
    frozen_fraction: torch.Tensor
    frz_rain_precip: torch.Tensor
    cloud_number_mixing_ratio: torch.Tensor
    rain_med_vol_diam: torch.Tensor
    graupel_med_vol_diam: torch.Tensor
    refl10cm: torch.Tensor
    path_id: str
    semi_sedi_flag: bool
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentR1Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentR1Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentR2Workspace:
    base: TorchSegmentR1Workspace
    diagnostics: Mapping[str, torch.Tensor]
    refl10cm: torch.Tensor | None  # None: reflectivity skipped (run_r2 compute_reflectivity=False)
    path_id: str
    semi_sedi_flag: bool
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentR2Result:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentR2Workspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchSegmentSWorkspace:
    base: TorchSegmentR2Workspace | None
    diagnostics: Mapping[str, torch.Tensor]
    tempo_diags: Mapping[str, torch.Tensor]
    re_cloud: torch.Tensor | None  # None: radii skipped (run_s compute_effective_radii=False)
    re_ice: torch.Tensor | None
    re_snow: torch.Tensor | None
    path_id: str
    semi_sedi_flag: bool
    dt: float
    odt: float


@dataclass(frozen=True)
class TorchSegmentSResult:
    state: Mapping[str, torch.Tensor]
    workspace: TorchSegmentSWorkspace
    ncol: int
    nz: int


@dataclass(frozen=True)
class TorchFrozenTables:
    arrays: Mapping[str, torch.Tensor]
    file_records: tuple[Any, ...] = ()
    mmap_enabled: bool = False


def compact_s_result(final: TorchSegmentSResult) -> TorchSegmentSResult:
    """Return final Segment S outputs without the upstream workspace chain."""
    workspace = final.workspace
    if not isinstance(workspace, TorchSegmentSWorkspace):
        raise TypeError("compact_s_result requires a final Segment S result")
    compact_workspace = TorchSegmentSWorkspace(
        base=None,
        diagnostics=workspace.diagnostics,
        tempo_diags=workspace.tempo_diags,
        re_cloud=workspace.re_cloud,
        re_ice=workspace.re_ice,
        re_snow=workspace.re_snow,
        path_id=workspace.path_id,
        semi_sedi_flag=workspace.semi_sedi_flag,
        dt=workspace.dt,
        odt=workspace.odt,
    )
    return TorchSegmentSResult(
        state=final.state,
        workspace=compact_workspace,
        ncol=final.ncol,
        nz=final.nz,
    )


def compact_q_result(result: TorchSegmentQResult) -> TorchSegmentQResult:
    """Drop Q data that downstream R/S no longer consume."""
    workspace = result.workspace
    if not isinstance(workspace, TorchSegmentQWorkspace):
        raise TypeError("compact_q_result requires a Segment Q result")
    empty = torch.empty((0,), **_factory(workspace.temp))
    return TorchSegmentQResult(
        state=result.state,
        workspace=replace(
            workspace,
            base=None,
            tend_work=empty,
            tend={},
            tendencies={},
            fallspeeds={},
        ),
        ncol=result.ncol,
        nz=result.nz,
    )


def compact_o_result(result: TorchSegmentOResult) -> TorchSegmentOResult:
    """Drop the B-N workspace chain once O has denormalized P/Q inputs."""
    workspace = result.workspace
    if not isinstance(workspace, TorchSegmentOWorkspace):
        raise TypeError("compact_o_result requires a Segment O result")
    return TorchSegmentOResult(
        state=result.state,
        workspace=replace(workspace, base=None),
        ncol=result.ncol,
        nz=result.nz,
    )


# State keys of the optional Fortran TEMPO inputs that this port does not support: aerosol fields, the prognostic
# cloud number, the land mask and the hail-aware graupel number and volume.
_OPTIONAL_STATE_FIELDS = ("nwfa", "nwfa1d", "nifa", "nifa1d", "nc", "nc1d", "land", "ng", "ng1d", "qb", "qb1d")


def run_tempo_native(
    state: Mapping[str, torch.Tensor],
    *,
    dt: float = 1.0,
    is_first_step: bool = True,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = True,
    max_sedimentation_substeps: int | None = None,
    max_eulerian_sedimentation_substeps: int = DEFAULT_EULERIAN_SEDIMENTATION_SUBSTEPS,
    max_long_dt_eulerian_sedimentation_substeps: int = DEFAULT_LONG_DT_EULERIAN_SEDIMENTATION_SUBSTEPS,
    long_dt_eulerian_threshold: float = DEFAULT_LONG_DT_EULERIAN_THRESHOLD_SECONDS,
    max_semi_sedimentation_substeps: int = DEFAULT_PRODUCTION_SEMI_SEDIMENTATION_SUBSTEPS,
    max_snow_sedimentation_substeps: int = DEFAULT_SNOW_SEDIMENTATION_SUBSTEPS,
    min_layer_depth: float | None = None,
    max_sedimentation_fall_speed: float = DEFAULT_MAX_SEDIMENTATION_FALL_SPEED,
    max_snow_sedimentation_fall_speed: float | None = None,
    max_cloud_sedimentation_fall_speed: float = DEFAULT_CLOUD_FALL_SPEED,
    radar_and_effective_radii: bool = True,
    parameter_scales: Mapping[str, torch.Tensor] | None = None,
) -> TorchSegmentSResult:
    """Run the full torch-native TEMPO step: segments B-S in order, returning only the final S outputs.

    ``state`` carries, besides the species, ``terminal_heat_mass_scale`` and ``phase_heat_reference_temperature``:
    the entry gas mass and temperature with which the phase changes heat (``mp_tempo_run`` forms both).
    ``min_layer_depth`` (m, the host grid's thinnest layer) raises each
    sedimentation loop to ``sedimentation_substep_bound`` when that exceeds
    the default cap, with fall-speed ceiling ``max_sedimentation_fall_speed``
    for rain and graupel and ``max_snow_sedimentation_fall_speed`` (default:
    the same) for snow. ``diagnostics[SEDIMENTATION_SUBSTEP_OVERFLOW]`` flags any
    column whose Fortran substep count exceeded the loop actually run, and the
    bound's overflow region (``SEDIMENTATION_BOUND_RAIN_GRAUPEL`` or
    ``SEDIMENTATION_BOUND_SNOW``) is set so a driver can rerun with a larger bound.
    ``radar_and_effective_radii=False`` skips the R2 reflectivity and the S effective
    radii (their diagnostics are then absent) for a caller that reads neither.
    ``parameter_scales`` holds trainable scales by name, 0-d or 1-element (an absent name is no op): ``nt_c`` multiplies
    the constant cloud number (``ncsave``, segment F), ``demott_nuc_ssati`` the DeMott ice-supersaturation threshold
    (segment I), ``av_s`` and ``av_g`` the snow and graupel fall-speed prefactors (sedimentation and the process
    rates of segments J-L that derive from them; the collection tables stay unscaled).
    TEMPO runs here as ``mp_tempo_run`` calls it: without aerosol fields, a prognostic cloud number, a land mask
    or hail-aware graupel. A ``state`` with any of ``_OPTIONAL_STATE_FIELDS`` raises ``ValueError``.
    """

    unsupported = [name for name in _OPTIONAL_STATE_FIELDS if name in state]
    if unsupported:
        raise ValueError(f"TEMPO runs only without aerosol fields, cloud number, land and hail-aware graupel inputs "
                         f"(mp_tempo_run is_aerosol_aware=False, is_hail_aware=False): remove {unsupported}")
    scales = parameter_scales or {}
    # A caller's compiled region takes the scales as 1-element views (ufs_mpas_ccpp.parameters.region_views: a 0-d
    # CPU argument costs a guard host read per call); they act as 0-d tensors from here (a 0-d scale is unchanged).
    nt_c_scale, demott_scale, av_s_scale, av_g_scale = (
        scales[name].reshape(()) if name in scales else None for name in ("nt_c", "demott_nuc_ssati", "av_s", "av_g"))
    sedimentation_substeps = _select_sedimentation_substeps(
        dt=dt,
        semi_sedi_flag=semi_sedi_flag,
        override=max_sedimentation_substeps,
        eulerian_cap=max_eulerian_sedimentation_substeps,
        long_dt_eulerian_cap=max_long_dt_eulerian_sedimentation_substeps,
        long_dt_eulerian_threshold=long_dt_eulerian_threshold,
        semi_cap=max_semi_sedimentation_substeps,
        min_layer_depth=min_layer_depth,
        max_fall_speed=max_sedimentation_fall_speed,
    )
    snow_sedimentation_substeps = _production_snow_sedimentation_substeps(
        dt=dt,
        semi_sedi_flag=semi_sedi_flag,
        branch_substeps=sedimentation_substeps,
        override=max_sedimentation_substeps,
        snow_cap=max_snow_sedimentation_substeps,
        min_layer_depth=min_layer_depth,
        max_fall_speed=(max_sedimentation_fall_speed if max_snow_sedimentation_fall_speed is None
                        else max_snow_sedimentation_fall_speed),
    )
    cloud_sedimentation_substeps = DEFAULT_CLOUD_SEDIMENTATION_SUBSTEPS
    if min_layer_depth is not None:
        cloud_sedimentation_substeps = max(cloud_sedimentation_substeps, sedimentation_substep_bound(
            dt=dt, min_layer_depth=min_layer_depth, semi_sedi_flag=False,
            max_fall_speed=max_cloud_sedimentation_fall_speed))

    b_result = run_b(state, is_first_step=is_first_step)
    c_result = run_c(b_result, dt=dt, is_first_step=is_first_step)
    del b_result
    d_result = run_d(c_result, dt=dt, is_first_step=is_first_step)
    del c_result
    e_result = run_e(d_result, dt=dt, is_first_step=is_first_step)
    del d_result
    f_result = run_f(e_result, dt=dt, is_first_step=is_first_step, nt_c_scale=nt_c_scale)
    del e_result
    g_result = run_g(f_result, dt=dt, is_first_step=is_first_step)
    del f_result
    h_result = run_h(
        g_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    del g_result
    i_result = run_i(
        h_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        demott_scale=demott_scale,
    )
    del h_result
    j_result = run_j(
        i_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        av_s_scale=av_s_scale, av_g_scale=av_g_scale,
    )
    del i_result
    k_result = run_k(
        j_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        av_s_scale=av_s_scale, av_g_scale=av_g_scale,
    )
    del j_result
    l_result = run_l(
        k_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        av_s_scale=av_s_scale, av_g_scale=av_g_scale,
    )
    del k_result
    m_result = run_m(
        l_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    del l_result
    n_result = run_n(
        m_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        production_sedimentation_moments=True,
    )
    del m_result
    o_result = run_o(
        n_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
    )
    del n_result
    o_result = compact_o_result(o_result)
    if semi_sedi_flag:
        p4_result = run_p2_p4(
            o_result,
            dt=dt,
            is_first_step=is_first_step,
            tables=tables,
            turn_off_micro=turn_off_micro,
            cloud_condensation=cloud_condensation,
            max_sedimentation_substeps=sedimentation_substeps,
            av_g_scale=av_g_scale,
        )
        p5_input: TorchSegmentP3Result | TorchSegmentP4Result = p4_result
        del p4_result
    else:
        p1_result = run_p1(
            o_result,
            dt=dt,
            is_first_step=is_first_step,
            tables=tables,
            turn_off_micro=turn_off_micro,
            cloud_condensation=cloud_condensation,
            semi_sedi_flag=False,
            max_sedimentation_substeps=sedimentation_substeps,
        )
        p3_result = run_p3(
            p1_result,
            dt=dt,
            is_first_step=is_first_step,
            tables=tables,
            turn_off_micro=turn_off_micro,
            cloud_condensation=cloud_condensation,
            semi_sedi_flag=False,
            max_sedimentation_substeps=sedimentation_substeps,
            av_g_scale=av_g_scale,
        )
        del p1_result
        p5_input = p3_result
        del p3_result
    del o_result
    p5_result = run_p5(
        p5_input,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=sedimentation_substeps,
        max_snow_sedimentation_substeps=snow_sedimentation_substeps,
        max_cloud_sedimentation_substeps=cloud_sedimentation_substeps,
        compact_base=True,
        av_s_scale=av_s_scale,
    )
    del p5_input
    q_result = run_q(
        p5_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=sedimentation_substeps,
        compact_base=True,
    )
    del p5_result
    q_result = compact_q_result(q_result)
    return _finish_tempo_native_from_q(
        q_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        sedimentation_substeps=sedimentation_substeps,
        radar_and_effective_radii=radar_and_effective_radii,
    )


def _finish_tempo_native_from_q(
    q_result: TorchSegmentQResult,
    *,
    dt: float,
    is_first_step: bool,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    sedimentation_substeps: int,
    radar_and_effective_radii: bool = True,
) -> TorchSegmentSResult:
    """Finish the single production science path after the graph-stable Q boundary."""
    r1_result = run_r1(
        q_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=sedimentation_substeps,
        defer_reflectivity_to_r2=True,
    )
    del q_result
    r2_result = run_r2(
        r1_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=sedimentation_substeps,
        compute_reflectivity=radar_and_effective_radii,
    )
    del r1_result
    s_result = run_s(
        r2_result,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=sedimentation_substeps,
        compute_effective_radii=radar_and_effective_radii,
    )
    del r2_result
    compact = compact_s_result(s_result)
    del s_result
    return compact


def run_b(
    state: Mapping[str, torch.Tensor],
    *,
    is_first_step: bool = True,
) -> TorchSegmentBResult:
    staged = dict(state)
    _require_checkpoint_fields(staged, "B")
    ncol, nz = _validate_state(staged, CHECKPOINT_FIELDS, "B")
    return TorchSegmentBResult(
        state=staged,
        ncol=ncol,
        nz=nz,
        is_first_step=is_first_step,
    )


def run_c(
    state: Mapping[str, torch.Tensor] | TorchSegmentBResult,
    *,
    dt: float = 1.0,
    is_first_step: bool | None = None,
) -> TorchSegmentCResult:
    input_state = _state_mapping(state)
    _require_checkpoint_fields(input_state, "C")
    ncol, nz = _validate_state(input_state, CHECKPOINT_FIELDS, "C")
    if dt == 0.0:
        raise ZeroDivisionError("Segment C dt must be nonzero")
    result_state = dict(input_state)
    profile_shape = (ncol, nz)
    reference = input_state["t"]
    tend = _zero_tensor_mapping(profile_shape, reference, constants.TEND_WORK_FIELDS)
    tend_work, tend = _contiguous_tend_work_tensor(tend)
    tendencies = _zero_tensor_mapping(profile_shape, reference, constants.TENDENCY_FIELDS)
    snow_moments = _zero_tensor_mapping(profile_shape, reference, constants.SNOW_MOMENT_FIELDS)
    zero_fallspeed = torch.zeros((1, 1), **_factory(reference)).expand(ncol, nz + 1)
    fallspeeds = {name: zero_fallspeed for name in constants.FALLSPEED_FIELDS}
    zero_diagnostic = torch.zeros((1,), **_factory(reference)).expand(ncol)
    diagnostics = {name: zero_diagnostic for name in constants.PRECIP_DIAG_FIELDS}

    qv = torch.clamp_min(input_state["qv"], _scalar(constants.MIN_QV, reference))
    rho = _dry_air_density(input_state)
    temp, pres = _native_temperature_pressure(input_state, input_state["t"], qv, rho)
    if rho.shape != temp.shape or rho.dtype != temp.dtype or rho.device != temp.device:
        raise ValueError("TEMPO dry density must match the column fields")
    torch._assert_async((torch.isfinite(rho) & (rho > 0.)).all(), "invalid TEMPO dry density")
    false_tensor = torch.zeros(profile_shape, dtype=torch.bool, device=reference.device)
    workspace = TorchSegmentCWorkspace(
        tend_work=tend_work,
        tend=tend,
        tendencies=tendencies,
        snow_moments=snow_moments,
        fallspeeds=fallspeeds,
        vtboost=torch.ones(profile_shape, **_factory(reference)),
        temp=temp,
        pres=pres,
        qv=qv,
        rho=rho,
        diagnostics=diagnostics,
        do_micro=false_tensor,
        supersaturated=false_tensor,
        local_first_step=bool(is_first_step) if is_first_step is not None else False,
        dt=float(dt),
        odt=1.0 / float(dt),
    )
    return TorchSegmentCResult(result_state, workspace, ncol, nz)


def run_d(
    state: Mapping[str, torch.Tensor] | TorchSegmentCResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
) -> TorchSegmentDResult:
    c_result = _segment_c_result(state, dt=dt, is_first_step=is_first_step)
    ncol, nz = c_result.ncol, c_result.nz
    input_state = c_result.state
    result_state = dict(input_state)
    resolved_dt = c_result.workspace.dt if dt is None else float(dt)
    local_first_step = c_result.workspace.local_first_step if is_first_step is None else bool(is_first_step)
    workspace = TorchSegmentDWorkspace(
        base=c_result.workspace,
        local_first_step=local_first_step,
        dt=resolved_dt,
    )
    return TorchSegmentDResult(result_state, workspace, ncol, nz)


def run_e(
    state: Mapping[str, torch.Tensor] | TorchSegmentDResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
) -> TorchSegmentEResult:
    d_result = _segment_d_result(state, dt=dt, is_first_step=is_first_step)
    input_state = d_result.state
    result_state = dict(input_state)
    resolved_dt = d_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    base = d_result.workspace.base
    tendencies = dict(base.tendencies)
    rain = rain_check_and_update(
        rho=base.rho,
        qr1d=input_state["qr"],
        nr1d=input_state["nr"],
        qrten=tendencies["qrten"],
        nrten=tendencies["nrten"],
        dt=resolved_dt,
        odt=odt,
    )
    ice = ice_check_and_update(
        rho=base.rho,
        qi1d=input_state["qi"],
        ni1d=input_state["ni"],
        qiten=tendencies["qiten"],
        niten=tendencies["niten"],
        dt=resolved_dt,
        odt=odt,
    )
    snow = snow_check_and_update(
        rho=base.rho,
        qs1d=input_state["qs"],
        qsten=tendencies["qsten"],
        dt=resolved_dt,
        odt=odt,
    )
    snow_moment_values = compute_snow_moments(
        rs=snow["rs"],
        temp=base.temp,
        l_qs=snow["l_qs"],
        template=base.snow_moments,
    )
    result_state.update(
        {
            "qr": rain["qr1d"],
            "nr": rain["nr1d"],
            "qi": ice["qi1d"],
            "ni": ice["ni1d"],
            "qs": snow["qs1d"],
        }
    )
    tendencies.update(
        {
            "qrten": rain["qrten"],
            "nrten": rain["nrten"],
            "qiten": ice["qiten"],
            "niten": ice["niten"],
            "qsten": snow["qsten"],
        }
    )
    workspace = TorchSegmentEWorkspace(
        base=d_result.workspace,
        l_qr=rain["l_qr"],
        l_qi=ice["l_qi"],
        l_qs=snow["l_qs"],
        rr=rain["rr"],
        ri=ice["ri"],
        rs=snow["rs"],
        nr=rain["nr"],
        ni=ice["ni"],
        ilamr=rain["ilamr"],
        ilami=ice["ilami"],
        mvd_r=rain["mvd_r"],
        tendencies=tendencies,
        snow_moments=snow_moment_values,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentEResult(result_state, workspace, d_result.ncol, d_result.nz)


def rain_check_and_update(
    *,
    rho: torch.Tensor,
    qr1d: torch.Tensor,
    nr1d: torch.Tensor,
    qrten: torch.Tensor,
    nrten: torch.Tensor,
    dt: float,
    odt: float,
) -> dict[str, torch.Tensor]:
    values = _rain_check_and_update_kernel(rho, qr1d, nr1d, qrten, nrten, float(dt), float(odt), _tensor(constants.BM_R, rho))
    names = ("l_qr", "qr1d", "nr1d", "rr", "nr", "qrten", "nrten", "ilamr", "mvd_r")
    return dict(zip(names, values, strict=True))


def _rain_check_and_update_kernel(
    rho: torch.Tensor,
    qr_old: torch.Tensor,
    nr_old: torch.Tensor,
    qrt_old: torch.Tensor,
    nrt_old: torch.Tensor,
    dt: float,
    odt: float,
    rain_power: torch.Tensor,
    lane_group: str | None = "rain",
    _const_SCALAR_CRG_1=_SCALAR_CRG[1],
    _const_SCALAR_CRG_2=_SCALAR_CRG[2],
    *,
    transported: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    if transported is None:
        qr_active = qr_old + qrt_old * dt
        rr_active = qr_active * rho
        raw_nr = (nr_old + nrt_old * dt) * rho
    else:
        # Reconstructing an accepted number floor from tendencies can cross the floor by roundoff.
        rr_active, raw_nr = transported
        qr_active = rr_active / rho
    active = qr_active > constants.R1
    nr0 = torch.clamp_min(raw_nr, constants.R2)
    hit0 = nr0 <= constants.R2
    lam_hit0 = float(3.0 + constants.MU_R + 0.672) / 0.001
    # Retain the source division after the products; number-limit branches amplify reassociation.
    nr_hit0 = float(_const_SCALAR_CRG_1 * constants.ORG3) * rr_active * (lam_hit0 * lam_hit0 * lam_hit0) / constants.AM_R
    nr1 = torch.where(hit0, nr_hit0, nr0)
    raw_ratio = float(constants.AM_R * _const_SCALAR_CRG_2 * constants.ORG2) * nr1 / torch.where(
        active, rr_active, torch.ones_like(rr_active)
    )
    # The number-floor branch prescribes 1 mm. Re-inverting its mass-scaled number creates false FP32 slopes.
    size_from_number = active & ~hit0
    lam_candidate = _power_lanes(torch.where(size_from_number, raw_ratio, torch.ones_like(raw_ratio)),
                                 constants.OBMR, size_from_number, lane_group)
    lam1 = torch.where(hit0, lam_hit0, lam_candidate)
    mvd1 = torch.where(hit0, 0.001, torch.div(float(3.0 + constants.MU_R + 0.672), lam1))
    high = mvd1 > constants.D0R_MAX
    low = ~high & (mvd1 < float(constants.D0R * 0.75))
    mvd_limit = torch.clamp(mvd1, min=float(constants.D0R * 0.75), max=constants.D0R_MAX)
    lam_limit = torch.div(float(3.0 + constants.MU_R + 0.672), mvd_limit)
    nr_limit = float(_const_SCALAR_CRG_1 * constants.ORG3) * rr_active * torch.pow(lam_limit, rain_power) / constants.AM_R
    hit_limit = hit0 | high | low
    nr_active = torch.where(high | low, nr_limit, nr1)
    lam_active = torch.where(high | low, lam_limit, lam1)
    mvd_active = torch.where(high | low, mvd_limit, mvd1)
    nrt_active = torch.where(hit_limit, (nr_active / rho - nr_old) * odt, nrt_old)
    # BM_R is a REAL source operand, not an integer multiplication shortcut.
    nr1_active = float(_const_SCALAR_CRG_1 * constants.ORG3) * qr_active * torch.pow(lam_active, rain_power) / constants.AM_R
    return (active, torch.where(active, qr_active, 0.0), torch.where(active, nr1_active, 0.0), torch.where(active, rr_active, constants.R1), torch.where(active, nr_active, constants.R2), torch.where(active, qrt_old, -qr_old * odt), torch.where(active, nrt_active, -nr_old * odt), torch.where(active, 1.0 / lam_active, 0.0), torch.where(active, mvd_active, constants.D0R))


def ice_check_and_update(
    *,
    rho: torch.Tensor,
    qi1d: torch.Tensor,
    ni1d: torch.Tensor,
    qiten: torch.Tensor,
    niten: torch.Tensor,
    dt: float,
    odt: float,
) -> dict[str, torch.Tensor]:
    values = _ice_check_and_update_kernel(rho, qi1d, ni1d, qiten, niten, float(dt), float(odt), _tensor(constants.BM_I, rho))
    names = ("l_qi", "qi1d", "ni1d", "ri", "ni", "qiten", "niten", "ilami")
    return dict(zip(names, values, strict=True))


def _ice_check_and_update_kernel(
    rho: torch.Tensor,
    qi_old: torch.Tensor,
    ni_old: torch.Tensor,
    qit_old: torch.Tensor,
    nit_old: torch.Tensor,
    dt: float,
    odt: float,
    ice_power: torch.Tensor,
    lane_group: str | None = "ice",
    _const_SCALAR_CIE_1=_SCALAR_CIE[1],
    _const_SCALAR_CIG_0=_SCALAR_CIG[0],
    _const_SCALAR_CIG_1=_SCALAR_CIG[1],
) -> tuple[torch.Tensor, ...]:
    active = qi_old + qit_old * dt > constants.R1
    qi_active = qi_old + qit_old * dt
    ri_active = qi_active * rho
    # Fortran ice_check_and_update (module_mp_tempo_main.F90:1066-1067, 1080, 1092-1093) uses the unfloored
    # ri = (qi+qiten*dt)*rho and qi on active points, even when ri < R1 (rho < 1). The
    # guard only replaces inactive elements, keeping masked branches finite for autograd.
    ri_safe = torch.where(active, ri_active, constants.R1)
    qi_safe = torch.where(active, qi_active, constants.R1)
    raw_ni = (ni_old + nit_old * dt) * rho
    ni0 = torch.clamp_min(raw_ni, constants.R2)
    hit0 = ni0 <= constants.R2
    lami_min = float(_const_SCALAR_CIE_1 / 5e-06)
    ni_hit0 = torch.clamp_max(float(_const_SCALAR_CIG_0 * constants.OIG2) * ri_safe / constants.AM_I * torch.pow(torch.full_like(ri_safe, lami_min), ice_power), constants.MAX_NI)
    ni1 = torch.where(hit0, ni_hit0, ni0)
    # Lane group "ice" (``lane_group``): every output is masked by ``active``; inactive lanes take 1.
    lami1 = _power_lanes(float(constants.AM_I * _const_SCALAR_CIG_1 * constants.OIG1) * ni1 / ri_safe,
                         constants.OBMI, active, lane_group)
    xdi = float(constants.BM_I + constants.MU_I + 1.0) / lami1
    small = xdi < 5e-06
    large = ~small & (xdi > constants.D0S)
    lami_small = float(_const_SCALAR_CIE_1 / 5e-06)
    ni_small = ni_hit0
    lami_large = float(_const_SCALAR_CIE_1 / constants.D0S)
    ni_large = float(_const_SCALAR_CIG_0 * constants.OIG2) * ri_safe / constants.AM_I * torch.pow(torch.full_like(ri_safe, lami_large), ice_power)
    lami_active = torch.where(large, lami_large, lami1)
    ni_active = torch.where(large, ni_large, ni1)
    lami_active = torch.where(small, lami_small, lami_active)
    ni_active = torch.where(small, ni_small, ni_active)
    hit_limit = hit0 | small | large
    nit_active = torch.where(hit_limit, (ni_active / rho - ni_old) * odt, nit_old)
    # BM_I is real in Fortran. A scalar 3.0 selects Torch's integer-cube
    # shortcut, whose one-ULP error survives the later tendency subtraction.
    ni1_candidate = float(_const_SCALAR_CIG_0 * constants.OIG2) * qi_safe / constants.AM_I * torch.pow(lami_active, ice_power)
    # Python scalar / Tensor lowers to reciprocal multiplication in eager mode.
    ni1_active = torch.maximum(torch.div(constants.R2, rho), torch.minimum(ni1_candidate, torch.div(constants.MAX_NI, rho)))
    return (active, torch.where(active, qi_active, 0.0), torch.where(active, ni1_active, 0.0), torch.where(active, ri_active, constants.R1), torch.where(active, ni_active, constants.R2), torch.where(active, qit_old, -qi_old * odt), torch.where(active, nit_active, -ni_old * odt), torch.where(active, 1.0 / lami_active, 0.0))


def snow_check_and_update(
    *,
    rho: torch.Tensor,
    qs1d: torch.Tensor,
    qsten: torch.Tensor,
    dt: float,
    odt: float,
) -> dict[str, torch.Tensor]:
    values = _snow_check_and_update_kernel(rho, qs1d, qsten, float(dt), float(odt))
    names = ("l_qs", "qs1d", "rs", "qsten")
    return dict(zip(names, values, strict=True))


def _snow_check_and_update_kernel(rho: torch.Tensor, qs_old: torch.Tensor, qst_old: torch.Tensor, dt: float, odt: float) -> tuple[torch.Tensor, ...]:
    active = qs_old + qst_old * dt > constants.R1
    qs_active = qs_old + qst_old * dt
    rs_active = qs_active * rho
    return (active, torch.where(active, qs_active, 0.0), torch.where(active, rs_active, constants.R1), torch.where(active, qst_old, -qs_old * odt))


def _production_precipitation_checks_tensor(
    *,
    rho: torch.Tensor,
    qr1d: torch.Tensor,
    nr1d: torch.Tensor,
    qrten: torch.Tensor,
    nrten: torch.Tensor,
    qi1d: torch.Tensor,
    ni1d: torch.Tensor,
    qiten: torch.Tensor,
    niten: torch.Tensor,
    qs1d: torch.Tensor,
    qsten: torch.Tensor,
    dt: float,
    odt: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    values = _production_precipitation_checks_kernel(rho, qr1d, nr1d, qrten, nrten, qi1d, ni1d, qiten, niten, qs1d, qsten, float(dt), float(odt), _tensor(constants.BM_I, rho), _tensor(constants.BM_R, rho))
    rain_names = ("l_qr", "qr1d", "nr1d", "rr", "nr", "qrten", "nrten", "ilamr", "mvd_r")
    ice_names = ("l_qi", "qi1d", "ni1d", "ri", "ni", "qiten", "niten", "ilami")
    snow_names = ("l_qs", "qs1d", "rs", "qsten")
    return (
        dict(zip(rain_names, values[:9], strict=True)),
        dict(zip(ice_names, values[9:17], strict=True)),
        dict(zip(snow_names, values[17:], strict=True)),
    )


def _production_precipitation_checks_kernel(
    rho: torch.Tensor,
    qr1d: torch.Tensor,
    nr1d: torch.Tensor,
    qrten: torch.Tensor,
    nrten: torch.Tensor,
    qi1d: torch.Tensor,
    ni1d: torch.Tensor,
    qiten: torch.Tensor,
    niten: torch.Tensor,
    qs1d: torch.Tensor,
    qsten: torch.Tensor,
    dt: float,
    odt: float,
    ice_power: torch.Tensor,
    rain_power: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    rain = _rain_check_and_update_kernel(rho, qr1d, nr1d, qrten, nrten, dt, odt, rain_power)
    ice = _ice_check_and_update_kernel(rho, qi1d, ni1d, qiten, niten, dt, odt, ice_power)
    snow = _snow_check_and_update_kernel(rho, qs1d, qsten, dt, odt)
    return (*rain, *ice, *snow)


def compute_snow_moments(
    *,
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    template: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    template_values = tuple(template[name] for name in _SNOW_MOMENT_COMPILE_FIELDS)
    snow_a, snow_b = _static("SNOW_A", rs), _static("SNOW_B", rs)
    buffer = _lane_buffer(l_qs, "snow")
    if buffer is None:
        values = _compute_snow_moments_kernel(rs, temp, l_qs, *template_values, snow_a, snow_b)
    else:
        lanes = _lane_gather(buffer, rs, temp, l_qs)
        part = _snow_moment_values(*lanes, snow_a, snow_b)
        values = _lane_merge(buffer, template_values, part)
    return dict(zip(_SNOW_MOMENT_COMPILE_FIELDS, values, strict=True))


def _compute_sedimentation_snow_moments(
    *,
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    template: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    snow_a, snow_b = _static("SNOW_A", rs), _static("SNOW_B", rs)
    buffer = _lane_buffer(l_qs, "snow")
    if buffer is None:
        smob, smoc = _compute_sedimentation_snow_moments_kernel(rs, temp, l_qs, template["smob"], template["smoc"], snow_a, snow_b)
    else:
        lanes = _lane_gather(buffer, rs, temp, l_qs)
        part = _sedimentation_snow_moment_values(*lanes, snow_a, snow_b)
        smob, smoc = _lane_merge(buffer, (template["smob"], template["smoc"]), part)
    values = dict(template)
    values["smob"] = smob
    values["smoc"] = smoc
    return values


def _compute_sedimentation_snow_moments_kernel(
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    template_smob: torch.Tensor,
    template_smoc: torch.Tensor,
    snow_a: torch.Tensor,
    snow_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    smob, smoc = _sedimentation_snow_moment_values(rs, temp, l_qs, snow_a, snow_b)
    return torch.where(l_qs, smob, template_smob), torch.where(l_qs, smoc, template_smoc)


def _sedimentation_snow_moment_values(
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    snow_a: torch.Tensor,
    snow_b: torch.Tensor,
    _t0: float = float(constants.T0),
    _oams: float = float(constants.OAMS),
    _bm_s: float = float(constants.BM_S),
    _cse0: float = float(_SCALAR_CSE[0]),
) -> tuple[torch.Tensor, torch.Tensor]:
    # Masked columns (no snow) compute on a placeholder mixing ratio: their results are discarded by the final where,
    # but 0 ** b there would send 0 * inf = NaN into the reverse pass. Kept columns are unchanged bitwise.
    rs = torch.where(l_qs, rs, torch.ones_like(rs))
    tc = torch.minimum(temp.new_full((), -0.1), temp - _t0)
    smob = rs * _oams
    # bm_s is 2 (a TEMPO parameter): Fortran's snow_moments takes this branch.
    loga = _snow_poly(snow_a, tc, _bm_s)
    a_value = working_power(10.0, loga)
    b_value = _snow_poly(snow_b, tc, _bm_s)
    smo2 = working_power(smob / a_value, 1.0 / b_value)
    smoc = working_power(10.0, _snow_poly(snow_a, tc, _cse0)) * working_power(
        smo2,
        _snow_poly(snow_b, tc, _cse0),
    )
    return smob, smoc


def _compute_snow_moments_kernel(rs: torch.Tensor, temp: torch.Tensor, l_qs: torch.Tensor, template_smo0: torch.Tensor, template_smo1: torch.Tensor, template_smo2: torch.Tensor, template_smob: torch.Tensor, template_smoc: torch.Tensor, template_smoe: torch.Tensor, template_smof: torch.Tensor, template_smog: torch.Tensor, template_smoz: torch.Tensor, template_ns: torch.Tensor, snow_a: torch.Tensor, snow_b: torch.Tensor) -> tuple[torch.Tensor, ...]:
    templates = (template_smo0, template_smo1, template_smo2, template_smob, template_smoc, template_smoe, template_smof, template_smog, template_smoz, template_ns)
    values = _snow_moment_values(rs, temp, l_qs, snow_a, snow_b)
    return tuple(torch.where(l_qs, value, template) for value, template in zip(values, templates, strict=True))


def _snow_moment_values(
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    snow_a: torch.Tensor,
    snow_b: torch.Tensor,
    _const_SCALAR_CSE_0=_SCALAR_CSE[0],
    _const_SCALAR_CSG_14=_SCALAR_CSG[14],
    _const_SCALAR_CSE_14=_SCALAR_CSE[14],
    _const_SCALAR_CSE_12=_SCALAR_CSE[12],
    _const_SCALAR_CSE_15=_SCALAR_CSE[15],
    _const_SCALAR_CSE_16=_SCALAR_CSE[16],
    _const_SCALAR_CSE_2=_SCALAR_CSE[2],
) -> tuple[torch.Tensor, ...]:
    # Masked columns (no snow) compute on a placeholder mixing ratio: their results are discarded by the final where,
    # but 0 ** b there would send 0 * inf = NaN into the reverse pass. Kept columns are unchanged bitwise.
    rs = torch.where(l_qs, rs, torch.ones_like(rs))
    tc = torch.minimum(temp.new_full((), -0.1), temp - constants.T0)
    smob = rs * constants.OAMS
    # bm_s is 2 (a TEMPO parameter): Fortran's snow_moments takes this branch.
    loga = _snow_poly(snow_a, tc, constants.BM_S)
    a_value = working_power(10.0, loga)
    b_value = _snow_poly(snow_b, tc, constants.BM_S)
    smo2 = working_power(smob / a_value, 1.0 / b_value)
    smoc = working_power(10.0, _snow_poly(snow_a, tc, _const_SCALAR_CSE_0)) * working_power(smo2, _snow_poly(snow_b, tc, _const_SCALAR_CSE_0))
    smo0 = working_power(10.0, _snow_poly_no_shape(snow_a, tc)) * working_power(smo2, _snow_poly_no_shape(snow_b, tc))
    smo1 = working_power(10.0, _snow_poly(snow_a, tc, 1.0)) * working_power(smo2, _snow_poly(snow_b, tc, 1.0))
    m0 = smob / smoc
    mrat = smob * m0 * m0 * m0
    slam1 = m0 * constants.LAM0
    slam2 = m0 * constants.LAM1
    ns = mrat * constants.KAP0 / slam1 + mrat * constants.KAP1 * working_power(m0, constants.MU_S) * _const_SCALAR_CSG_14 / working_power(slam2, float(_const_SCALAR_CSE_14))
    smoe = working_power(10.0, _snow_poly(snow_a, tc, _const_SCALAR_CSE_12)) * working_power(smo2, _snow_poly(snow_b, tc, _const_SCALAR_CSE_12))
    smof = working_power(10.0, _snow_poly(snow_a, tc, _const_SCALAR_CSE_15)) * working_power(smo2, _snow_poly(snow_b, tc, _const_SCALAR_CSE_15))
    smog = working_power(10.0, _snow_poly(snow_a, tc, _const_SCALAR_CSE_16)) * working_power(smo2, _snow_poly(snow_b, tc, _const_SCALAR_CSE_16))
    smoz = working_power(10.0, _snow_poly(snow_a, tc, _const_SCALAR_CSE_2)) * working_power(smo2, _snow_poly(snow_b, tc, _const_SCALAR_CSE_2))
    return (smo0, smo1, smo2, smob, smoc, smoe, smof, smog, smoz, ns)


def run_f(
    state: Mapping[str, torch.Tensor] | TorchSegmentEResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    nt_c_scale: torch.Tensor | None = None,
) -> TorchSegmentFResult:
    e_result = _segment_e_result(state, dt=dt, is_first_step=is_first_step)
    input_state = e_result.state
    result_state = dict(input_state)
    resolved_dt = e_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    shape = (e_result.ncol, e_result.nz)
    base = e_result.workspace.base.base
    tendencies = dict(e_result.workspace.tendencies)
    ncsave = _initial_cloud_number(rho=base.rho, shape=shape, nt_c_scale=nt_c_scale)
    cloud = cloud_check_and_update(
        rho=base.rho,
        qc1d=input_state["qc"],
        nc=ncsave,
        qcten=tendencies["qcten"],
        ncten=tendencies["ncten"],
        dt=resolved_dt,
        odt=odt,
        ncsave=ncsave,
    )
    result_state["qc"] = cloud["qc1d"]
    tendencies["qcten"] = cloud["qcten"]
    tendencies["ncten"] = cloud["ncten"]
    workspace = TorchSegmentFWorkspace(
        base=e_result.workspace,
        l_qc=cloud["l_qc"],
        rc=cloud["rc"],
        nc=cloud["nc"],
        ncsave=ncsave,
        ilamc=cloud["ilamc"],
        mvd_c=cloud["mvd_c"],
        tendencies=tendencies,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentFResult(result_state, workspace, e_result.ncol, e_result.nz)


def get_constant_cloud_number(*, shape: tuple[int, int], reference: torch.Tensor,
                              land: torch.Tensor | None = None) -> torch.Tensor:
    """The single-moment cloud number: ``Nt_c_l`` in every column without ``land`` (the microphysics), else
    ``Nt_c_l`` where the [ncol] ``land`` is 1 and ``Nt_c_o`` elsewhere (the radiation's effective radii)."""
    if land is None:
        return torch.full(shape, float(constants.NT_C_L), **_factory(reference))
    land_values = land.to(device=reference.device)
    column_values = torch.where(
        land_values[:, None] == 1,
        _scalar(constants.NT_C_L, reference),
        _scalar(constants.NT_C_O, reference),
    )
    return column_values.expand(shape)


def cloud_check_and_update(
    *,
    rho: torch.Tensor,
    qc1d: torch.Tensor,
    nc: torch.Tensor,
    qcten: torch.Tensor,
    ncten: torch.Tensor,
    dt: float,
    odt: float,
    ncsave: torch.Tensor,
) -> dict[str, torch.Tensor]:
    values = _cloud_check_and_update_base_kernel(rho, qc1d, ncsave, qcten, ncten, _static("CLOUD_CCG", rho)[1], _static("CLOUD_OCG1", rho), float(dt), float(odt))
    l_qc, qc1d_out, rc, nc_out, qcten_out, ncten_out, ilamc, mvd_c = values
    return {
        "l_qc": l_qc,
        "qc1d": qc1d_out,
        "rc": rc,
        "nc": nc_out,
        "qcten": qcten_out,
        "ncten": ncten_out,
        "ilamc": ilamc,
        "mvd_c": mvd_c,
    }


def _cloud_nuc_no_cache(nc: torch.Tensor) -> torch.Tensor:
    ratio = constants.NU_C_SCALE / nc
    return torch.where(ratio >= 12.5, 15, torch.clamp(torch.floor(ratio + 0.5).to(torch.int64) + 2, max=15))


def _cloud_lam_no_cache(nc_work: torch.Tensor, rc: torch.Tensor, nu_c: torch.Tensor, ccg1_table: torch.Tensor, ocg1_table: torch.Tensor) -> torch.Tensor:
    index = nu_c.to(torch.int64) - 1
    if nc_work.device.type == "mps":
        # Factor the power before division: its FP32 reverse pass must not form
        # the overflowing derivative of an intermediate nc/rc ratio.
        numerator = nc_work * constants.AM_R * ccg1_table[index] * ocg1_table[index]
        exponent = constants.OBMR
        return working_power(numerator, exponent) * working_power(rc, -exponent)
    # Evaluated in float64 and rounded once (the working_power policy): with rc near 1e-12 and nc at its
    # maximum, the division's backward factor (x/rc)/rc exceeds the float32 range although the derivative
    # of the result does not. The casts are no-ops in float64.
    ratio = (nc_work.to(wide_dtype(nc_work)) * constants.AM_R * ccg1_table[index].to(wide_dtype(nc_work)) * ocg1_table[index].to(wide_dtype(nc_work))
             / rc.to(wide_dtype(nc_work)))
    return working_power(ratio, constants.OBMR).to(nc_work.dtype)


def _cloud_lam_lanes(nc_work: torch.Tensor, rc: torch.Tensor, nu_c: torch.Tensor, ccg1_table: torch.Tensor,
                     ocg1_table: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """``_cloud_lam_no_cache`` on the cloud lanes (lane group "cloud"); 1 elsewhere, where every output of the
    cloud checks is masked by ``active``."""
    buffer = _lane_buffer(active, "cloud")
    if buffer is None:
        return _cloud_lam_no_cache(nc_work, rc, nu_c, ccg1_table, ocg1_table)
    lanes = _lane_gather(buffer, nc_work, rc, nu_c)
    return _lane_merge(buffer, (torch.ones_like(nc_work),),
                       (_cloud_lam_no_cache(*lanes, ccg1_table, ocg1_table),))[0]


def _cloud_check_common_merge(active: torch.Tensor, qc_old: torch.Tensor, qc_active: torch.Tensor, rc_active: torch.Tensor, nc_work_active: torch.Tensor, qcten: torch.Tensor, nct_current: torch.Tensor, nct_active: torch.Tensor, ilamc_active: torch.Tensor, mvd_active: torch.Tensor, odt: float) -> tuple[torch.Tensor, ...]:
    return (active, torch.where(active, qc_active, 0.0), torch.where(active, rc_active, constants.R1), torch.where(active, nc_work_active, constants.NT_C_MIN), torch.where(active, qcten, -qc_old * odt), torch.where(active, nct_active, nct_current), torch.where(active, ilamc_active, 0.0), torch.where(active, mvd_active, constants.D0C))


def _cloud_check_and_update_base_kernel(rho: torch.Tensor, qc_old: torch.Tensor, nc_base: torch.Tensor, qcten: torch.Tensor, ncten: torch.Tensor, ccg1_table: torch.Tensor, ocg1_table: torch.Tensor, dt: float, odt: float) -> tuple[torch.Tensor, ...]:
    active = qc_old + qcten * dt > constants.R1
    qc_active = qc_old + qcten * dt
    rc_active = qc_active * rho
    # Inactive lanes use 1, not R1: every output is masked by ``active``, and (x/R1)/R1 in the backward of
    # x/rc overflows float32 (0 * inf = NaN).
    rc_for_lam = torch.where(active, rc_active, 1.0)
    nu = _cloud_nuc_no_cache(nc_base)
    lam = _cloud_lam_lanes(nc_base, rc_for_lam, nu, ccg1_table, ocg1_table, active)
    ilamc_active = 1.0 / lam
    mvd_active = torch.clamp((3.0 + nu.to(dtype=rho.dtype) + 0.672) * ilamc_active, min=constants.D0C, max=constants.D0R)
    return _cloud_check_common_merge(active, qc_old, qc_active, rc_active, nc_base, qcten, ncten, ncten, ilamc_active, mvd_active, odt)


def run_g(
    state: Mapping[str, torch.Tensor] | TorchSegmentFResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
) -> TorchSegmentGResult:
    f_result = _segment_f_result(state, dt=dt, is_first_step=is_first_step)
    input_state = f_result.state
    result_state = dict(input_state)
    resolved_dt = f_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    c_base = f_result.workspace.base.base.base
    tendencies = dict(f_result.workspace.tendencies)
    graupel = graupel_check_and_update(
        rho=c_base.rho,
        qg1d=input_state["qg"],
        qgten=tendencies["qgten"],
        ngten=tendencies["ngten"],
        qbten=tendencies["qbten"],
        dt=resolved_dt,
        odt=odt,
    )
    result_state["qg"] = graupel["qg1d"]
    tendency_reset_names = ("qcten", "qiten", "qrten", "qsten", "qgten", "ngten", "qbten", "niten", "nrten", "ncten")
    # These tensors are immutable seeds: downstream stages replace mapping
    # entries and never mutate the shared storage.  One fill therefore has
    # the same value/gradient contract as ten independent fills.
    shared_zero = torch.zeros_like(tendencies[tendency_reset_names[0]])
    for name in tendency_reset_names:
        tendencies[name] = shared_zero
    thermo, supersaturated = thermo_vars(qv=c_base.qv, temp=c_base.temp, pres=c_base.pres, rho=c_base.rho)
    do_micro = (
        f_result.workspace.l_qc
        | f_result.workspace.base.l_qr
        | f_result.workspace.base.l_qi
        | f_result.workspace.base.l_qs
        | graupel["l_qg"]
    )
    workspace = TorchSegmentGWorkspace(
        base=f_result.workspace,
        l_qg=graupel["l_qg"],
        rg=graupel["rg"],
        ng=graupel["ng"],
        rb=graupel["rb"],
        idx_bg=graupel["idx"],
        ilamg=graupel["ilamg"],
        mvd_g=graupel["mvd_g"],
        tendencies=tendencies,
        thermo=thermo,
        do_micro=do_micro,
        supersaturated=supersaturated,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentGResult(result_state, workspace, f_result.ncol, f_result.nz)


def run_h(
    state: Mapping[str, torch.Tensor] | TorchSegmentGResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
) -> TorchSegmentHResult:
    g_result = _segment_g_result(state, dt=dt, is_first_step=is_first_step)
    input_state = g_result.state
    result_state = dict(input_state)
    resolved_dt = g_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    c_base = g_result.workspace.base.base.base.base
    tend = dict(c_base.tend)
    tendencies = dict(g_result.workspace.tendencies)
    resolved_tables = tables

    if not turn_off_micro:
        if resolved_tables is None:
            raise ValueError("Segment H requires prepared TEMPO coefficient tables")
        active_micro = g_result.workspace.do_micro | g_result.workspace.supersaturated
        rain_table_indices = _rain_table_indices(g_result.workspace.base.base.rr, g_result.workspace.base.base.ilamr)
        tend = warm_rain_tendencies(
            rhof=g_result.workspace.thermo["rhof"],
            l_qc=g_result.workspace.base.l_qc,
            rc=g_result.workspace.base.rc,
            nc=g_result.workspace.base.nc,
            ilamc=g_result.workspace.base.ilamc,
            mvd_c=g_result.workspace.base.mvd_c,
            l_qr=g_result.workspace.base.base.l_qr,
            rr=g_result.workspace.base.base.rr,
            nr=g_result.workspace.base.base.nr,
            mvd_r=g_result.workspace.base.base.mvd_r,
            tend=tend,
            odt=odt,
            active_micro=active_micro,
        )
        tend = rain_snow_rain_graupel_tendencies(
            temp=c_base.temp,
            l_qr=g_result.workspace.base.base.l_qr,
            rr=g_result.workspace.base.base.rr,
            nr=g_result.workspace.base.base.nr,
            ilamr=g_result.workspace.base.base.ilamr,
            l_qs=g_result.workspace.base.base.l_qs,
            rs=g_result.workspace.base.base.rs,
            l_qg=g_result.workspace.l_qg,
            rg=g_result.workspace.rg,
            ng=g_result.workspace.ng,
            ilamg=g_result.workspace.ilamg,
            idx=g_result.workspace.idx_bg,
            tend=tend,
            tables=resolved_tables,
            odt=odt,
            active_micro=active_micro,
            rain_table_indices=rain_table_indices,
        )

    workspace = TorchSegmentHWorkspace(
        base=g_result.workspace,
        tend=tend,
        tendencies=tendencies,
        tables=resolved_tables,
        dt=resolved_dt,
        odt=odt,
        rain_table_indices=None if turn_off_micro else rain_table_indices,
    )
    return TorchSegmentHResult(result_state, workspace, g_result.ncol, g_result.nz)


def warm_rain_tendencies(
    *,
    rhof: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    ilamc: torch.Tensor,
    mvd_c: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    mvd_r: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    odt: float,
    active_micro: torch.Tensor,
) -> dict[str, torch.Tensor]:
    names = _WARM_RAIN_TENDENCY_FIELDS
    updated = dict(tend)
    values = _warm_rain_tendencies_kernel(rhof, l_qc, rc, nc, ilamc, mvd_c, l_qr, rr, nr, mvd_r, active_micro, *tuple(updated[name] for name in names), _static("CLOUD_CCG", rc)[2], _static("CLOUD_OCG2", rc), _static("RAIN_DIAMETER_BINS", rc), _static("WARM_RAIN_EFFICIENCY", rc), float(odt))
    for name, value in zip(names, values, strict=True):
        updated[name] = value
    return updated


_WARM_RAIN_TENDENCY_FIELDS = (
    "pnr_rcr",
    "prr_wau",
    "pnr_wau",
    "pnc_wau",
    "prr_rcw",
    "pnc_rcw",
)


def _warm_rain_tendencies_kernel(
    rhof: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    ilamc: torch.Tensor,
    mvd_c: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    mvd_r: torch.Tensor,
    active_micro: torch.Tensor,
    pnr_rcr: torch.Tensor,
    prr_wau: torch.Tensor,
    pnr_wau: torch.Tensor,
    pnc_wau: torch.Tensor,
    prr_rcw: torch.Tensor,
    pnc_rcw: torch.Tensor,
    cloud_ccg2_table: torch.Tensor,
    cloud_ocg2_table: torch.Tensor,
    rain_diameter_bins: torch.Tensor,
    warm_rain_efficiency: torch.Tensor,
    odt: float,
    _const_SCALAR_CRE_8=_SCALAR_CRE[8],
) -> tuple[torch.Tensor, ...]:
    active = active_micro
    rain_collision = active & l_qr & (mvd_r > constants.D0R)
    ef_rr = torch.clamp_min(1.0 - torch.exp(2300.0 * (mvd_r - 0.00195)), -0.1)
    pnr_rcr = torch.where(rain_collision, ef_rr * 2.0 * nr * rr, pnr_rcr)
    cloud_auto = active & l_qc & (rc > 1e-05)
    rc_safe = torch.clamp_min(rc, constants.R1)
    nc_safe = torch.clamp_min(nc, constants.R2)
    ilamc_safe = torch.where(ilamc > 0.0, ilamc, 1.0)
    mvd_c_safe = torch.clamp_min(mvd_c, constants.D0C)
    nu_c = _cloud_nuc_no_cache(nc_safe)
    lamc = 1.0 / ilamc_safe
    # Lane group "cloud" (cloud_auto lies within l_qc): xdc reaches only outputs masked by cloud_auto.
    xdc = torch.clamp_min(_power_lanes(rc_safe / (constants.AM_R * nc_safe), constants.OBMR, cloud_auto, "cloud") * 1000000.0, float(constants.D0C * 1000000.0))
    table_index = nu_c - 1
    # The power reads only the nu_c tables: formed once per table entry (15), not per lane in FP64. Stored: Inductor
    # otherwise inlines the table power into the gather and evaluates it on every lane.
    dc_g = stored(working_power(cloud_ccg2_table * cloud_ocg2_table, constants.OBMR))[table_index] / lamc * 1000000.0
    # Preserve the source product order before the sixth-root cancellation.
    dc_b_argument = xdc * xdc * xdc * dc_g * dc_g * dc_g - xdc * xdc * xdc * xdc * xdc * xdc
    dc_b = working_power(torch.where(cloud_auto, dc_b_argument, 1.0), 1.0 / 6.0)
    zeta1_arg = 6.25e-06 * xdc * dc_b * dc_b * dc_b - 0.4
    zeta1 = 0.5 * (zeta1_arg + torch.abs(zeta1_arg))
    zeta = 0.027 * rc_safe * zeta1
    taud_arg = 0.5 * dc_b - 7.5
    taud = 0.5 * (taud_arg + torch.abs(taud_arg)) + constants.R1
    # Masked lanes divide by 1: their 3.72/(rc*taud)**2 backward factor overflows float32 (0 * inf = NaN).
    tau = torch.div(3.72, torch.where(cloud_auto, rc_safe * taud, 1.0))
    prr_wau_candidate = _min_first(rc_safe * odt, zeta / tau)
    pnr_wau_candidate = prr_wau_candidate / (float(constants.AM_R * constants.AUTOCON_NR_FACTOR * constants.D0R ** 3) * nu_c.to(dtype=rc.dtype))
    pnc_wau_candidate = _min_first(nc_safe * odt, prr_wau_candidate / (constants.AM_R * mvd_c_safe * mvd_c_safe * mvd_c_safe))
    prr_wau = torch.where(cloud_auto, prr_wau_candidate, prr_wau)
    pnr_wau = torch.where(cloud_auto, pnr_wau_candidate, pnr_wau)
    pnc_wau = torch.where(cloud_auto, pnc_wau_candidate, pnc_wau)
    rain_cloud = active & l_qr & l_qc & (mvd_r > constants.D0R) & (mvd_c > constants.D0C)
    rain_ratio = _clamp_tiny(mvd_r / rain_diameter_bins[0])
    rain_bin = (1 + torch.floor(float(constants.NBR) * torch.log(rain_ratio) / torch.log(rain_diameter_bins[-1] / rain_diameter_bins[0])).to(torch.int64)).clamp(1, constants.NBR)
    cloud_bin = (torch.trunc(mvd_c * 1000000.0).to(torch.int64) - 1).clamp(0, constants.NBC - 1)
    ef_rw = warm_rain_efficiency[rain_bin - 1, cloud_bin]
    lamr = torch.div(float(3.0 + constants.MU_R + 0.672), torch.clamp_min(mvd_r, constants.D0R))
    n0_r = nr * constants.ORG2 * lamr
    # The source multiplies cloud mass/number before the rain moment and power.
    collection_prefix = rhof * constants.T1_QR_QC * ef_rw
    collection_power = working_power(lamr + constants.FV_R, -float(_const_SCALAR_CRE_8))
    prr_rcw_candidate = _min_first(rc_safe * odt, collection_prefix * rc_safe * n0_r * collection_power)
    pnc_rcw_candidate = _min_first(nc_safe * odt, collection_prefix * nc_safe * n0_r * collection_power)
    prr_rcw = torch.where(rain_cloud, prr_rcw_candidate, prr_rcw)
    pnc_rcw = torch.where(rain_cloud, pnc_rcw_candidate, pnc_rcw)
    return (pnr_rcr, prr_wau, pnr_wau, pnc_wau, prr_rcw, pnc_rcw)


def rain_snow_rain_graupel_tendencies(
    *,
    temp: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    tables: Any,
    odt: float,
    active_micro: torch.Tensor,
    rain_table_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    return _rain_snow_rain_graupel_tendencies_eager(
        temp=temp,
        l_qr=l_qr,
        rr=rr,
        nr=nr,
        ilamr=ilamr,
        l_qs=l_qs,
        rs=rs,
        l_qg=l_qg,
        rg=rg,
        ng=ng,
        ilamg=ilamg,
        idx=idx,
        tend=tend,
        tables=tables,
        odt=odt,
        active_micro=active_micro,
        rain_table_indices=rain_table_indices,
    )


def _rain_snow_collection_ratio(rain, snow, rr, rs, odt):
    # Limit the collection event together; independently capped recipients create water.
    rain_loss, snow_loss = rain < 0., snow < 0.
    rain_ratio = torch.where(rain_loss, -rr * odt / torch.where(rain_loss, rain, 1.), 1.)
    snow_ratio = torch.where(snow_loss, -rs * odt / torch.where(snow_loss, snow, 1.), 1.)
    return torch.minimum(torch.minimum(rain_ratio, snow_ratio), torch.ones_like(rain))


def _rain_snow_rain_graupel_tendencies_eager(
    *,
    temp: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    tables: Any,
    odt: float,
    active_micro: torch.Tensor,
    rain_table_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    updated = dict(tend)
    arrays = tables.arrays
    rain_snow = active_micro & l_qr & l_qs & (rr >= _scalar(_SCALAR_RAIN_WATER_THRESHOLDS[0], rr)) & (rs >= _scalar(_SCALAR_SNOW_WATER_THRESHOLDS[0], rs))
    cold_rs = rain_snow & (temp < _scalar(constants.T0, temp))
    warm_rs = rain_snow & ~cold_rs
    idx_t = _temperature_table_index(temp)
    idx_r, idx_r1 = _rain_table_indices(rr, ilamr) if rain_table_indices is None else rain_table_indices
    idx_s = _mass_table_index(rs, exponent_offset=constants.NIS2, upper=constants.NTB_S)

    tmr_racs2 = _table_gather_array(arrays["tmr_racs2"], temp, idx_s, idx_t, idx_r1, idx_r)
    tcr_sacr2 = _table_gather_array(arrays["tcr_sacr2"], temp, idx_s, idx_t, idx_r1, idx_r)
    tmr_racs1 = _table_gather_array(arrays["tmr_racs1"], temp, idx_s, idx_t, idx_r1, idx_r)
    tcr_sacr1 = _table_gather_array(arrays["tcr_sacr1"], temp, idx_s, idx_t, idx_r1, idx_r)
    tcs_racs1 = _table_gather_array(arrays["tcs_racs1"], temp, idx_s, idx_t, idx_r1, idx_r)
    tms_sacr1 = _table_gather_array(arrays["tms_sacr1"], temp, idx_s, idx_t, idx_r1, idx_r)

    prr_rcs_cold = -(tmr_racs2 + tcr_sacr2 + tmr_racs1 + tcr_sacr1)
    prs_rcs_cold = tmr_racs2 + tcr_sacr2 - tcs_racs1 - tms_sacr1
    ratio = _rain_snow_collection_ratio(prr_rcs_cold, prs_rcs_cold, rr, rs, odt)
    prr_rcs_cold = prr_rcs_cold * ratio
    prs_rcs_cold = prs_rcs_cold * ratio
    prg_rcs_cold = (tmr_racs1 + tcr_sacr1 + tcs_racs1 + tms_sacr1) * ratio
    pnr_rcs_cold = _min_first(
        nr * _scalar(odt, nr),
        _table_gather_array(arrays["tnr_racs1"], temp, idx_s, idx_t, idx_r1, idx_r)
        + _table_gather_array(arrays["tnr_racs2"], temp, idx_s, idx_t, idx_r1, idx_r)
        + _table_gather_array(arrays["tnr_sacr1"], temp, idx_s, idx_t, idx_r1, idx_r)
        + _table_gather_array(arrays["tnr_sacr2"], temp, idx_s, idx_t, idx_r1, idx_r),
    ) * ratio
    prs_rcs_warm = _max_first(-rs * _scalar(odt, rs), -tcs_racs1 - tms_sacr1 + tmr_racs2 + tcr_sacr2)
    _masked_update_mapping(
        updated,
        cold_rs,
        {
            "prr_rcs": prr_rcs_cold,
            "prs_rcs": prs_rcs_cold,
            "prg_rcs": prg_rcs_cold,
            "pnr_rcs": pnr_rcs_cold,
            "png_rcs": pnr_rcs_cold,
            "pbg_rcs": _scalar(constants.METERS3_TO_LITERS / constants.RHO_I, prg_rcs_cold) * prg_rcs_cold,
        },
    )
    _masked_update_mapping(updated, warm_rs, {"prr_rcs": -prs_rcs_warm, "prs_rcs": prs_rcs_warm})

    rain_graupel = active_micro & l_qr & l_qg & (rr >= _scalar(_SCALAR_RAIN_WATER_THRESHOLDS[0], rr)) & (rg >= _scalar(_SCALAR_GRAUPEL_WATER_THRESHOLDS[0], rg))
    cold_rg = rain_graupel & (temp < _scalar(constants.T0, temp))
    warm_rg = rain_graupel & ~cold_rg
    density_idx = idx.to(torch.int64).clamp(1, constants.NRHG)
    idx_g, idx_g1 = _graupel_table_indices(rg, ilamg, density_idx)
    tmr_racg = _table_gather_array(arrays["tmr_racg"], temp, idx_g1, idx_g, density_idx, idx_r1, idx_r)
    tcr_gacr = _table_gather_array(arrays["tcr_gacr"], temp, idx_g1, idx_g, density_idx, idx_r1, idx_r)
    tnr_racg = _table_gather_array(arrays["tnr_racg"], temp, idx_g1, idx_g, density_idx, idx_r1, idx_r)
    tnr_gacr = _table_gather_array(arrays["tnr_gacr"], temp, idx_g1, idx_g, density_idx, idx_r1, idx_r)

    prg_rcg_cold = _min_first(rr * _scalar(odt, rr), tmr_racg + tcr_gacr)
    pnr_rcg_cold = _min_first(nr * _scalar(odt, nr), tnr_racg + tnr_gacr)
    prr_rcg_warm = _min_first(rg * _scalar(odt, rg), _table_gather_array(arrays["tcg_racg"], temp, idx_g1, idx_g, density_idx, idx_r1, idx_r))
    png_rcg_warm = _min_first(ng * _scalar(odt, ng), tnr_racg)
    prg_rcg_warm = -prr_rcg_warm
    rho_g = _take_static("GRAUPEL_RHO_G", density_idx, temp)

    _masked_update_mapping(
        updated,
        cold_rg,
        {
            "prg_rcg": prg_rcg_cold,
            "prr_rcg": -prg_rcg_cold,
            "pnr_rcg": pnr_rcg_cold,
            "pbg_rcg": _scalar(constants.METERS3_TO_LITERS / constants.RHO_I, prg_rcg_cold) * prg_rcg_cold,
        },
    )
    _masked_update_mapping(
        updated,
        warm_rg,
        {
            "prg_rcg": prg_rcg_warm,
            "prr_rcg": prr_rcg_warm,
            "pnr_rcg": -_scalar(1.5, temp) * tnr_gacr,
            "pbg_rcg": _scalar(constants.METERS3_TO_LITERS, prg_rcg_warm) * prg_rcg_warm / rho_g,
            "png_rcg": png_rcg_warm,
        },
    )
    return updated


def run_i(
    state: Mapping[str, torch.Tensor] | TorchSegmentHResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    demott_scale: torch.Tensor | None = None,
) -> TorchSegmentIResult:
    h_result = _segment_h_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = h_result.state
    result_state = dict(input_state)
    resolved_dt = h_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    resolved_tables = tables if tables is not None else h_result.workspace.tables
    g_workspace = h_result.workspace.base
    e_workspace = g_workspace.base.base
    c_base = g_workspace.base.base.base.base
    tend = dict(h_result.workspace.tend)
    tendencies = dict(h_result.workspace.tendencies)
    idx_in = _int_scalar(0, c_base.temp, dtype=torch.int32)
    idx_tc = _int_scalar(0, c_base.temp, dtype=torch.int32)

    if not turn_off_micro:
        if resolved_tables is None:
            raise ValueError("Segment I requires prepared TEMPO coefficient tables")
        active_micro = g_workspace.do_micro | g_workspace.supersaturated
        tend, idx_in, idx_tc = ice_nucleation_tendencies(
            temp=c_base.temp,
            rho=c_base.rho,
            w1d=input_state["w"],
            qv=c_base.qv,
            qvsi=g_workspace.thermo["qvsi"],
            ssati=g_workspace.thermo["ssati"],
            ssatw=g_workspace.thermo["ssatw"],
            ni=e_workspace.ni,
            rc=g_workspace.base.rc,
            nc=g_workspace.base.nc,
            rr=g_workspace.base.base.rr,
            nr=g_workspace.base.base.nr,
            ilamr=g_workspace.base.base.ilamr,
            tend=tend,
            tables=resolved_tables,
            dt=resolved_dt,
            odt=odt,
            active_micro=active_micro,
            rain_table_indices=h_result.workspace.rain_table_indices,
            demott_scale=demott_scale,
        )

    workspace = TorchSegmentIWorkspace(
        base=h_result.workspace,
        tend=tend,
        tendencies=tendencies,
        tables=resolved_tables,
        idx_in=idx_in,
        idx_tc=idx_tc,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentIResult(result_state, workspace, h_result.ncol, h_result.nz)


def ice_nucleation_tendencies(
    *,
    temp: torch.Tensor,
    rho: torch.Tensor,
    w1d: torch.Tensor,
    qv: torch.Tensor,
    qvsi: torch.Tensor,
    ssati: torch.Tensor,
    ssatw: torch.Tensor,
    ni: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    tables: Any,
    dt: float,
    odt: float,
    active_micro: torch.Tensor,
    rain_table_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    demott_scale: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Freezing and nucleation rates of segment I; ``demott_scale`` (0-d tensor, None: no op) multiplies
    the DeMott ice-supersaturation threshold ``demott_nuc_ssati``."""
    return _ice_nucleation_tendencies_eager(
        temp=temp,
        rho=rho,
        w1d=w1d,
        qv=qv,
        qvsi=qvsi,
        ssati=ssati,
        ssatw=ssatw,
        ni=ni,
        rc=rc,
        nc=nc,
        rr=rr,
        nr=nr,
        ilamr=ilamr,
        tend=tend,
        tables=tables,
        dt=dt,
        odt=odt,
        active_micro=active_micro,
        rain_table_indices=rain_table_indices,
        demott_scale=demott_scale,
    )


def _ice_nucleation_tendencies_eager(
    *,
    temp: torch.Tensor,
    rho: torch.Tensor,
    w1d: torch.Tensor,
    qv: torch.Tensor,
    qvsi: torch.Tensor,
    ssati: torch.Tensor,
    ssatw: torch.Tensor,
    ni: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    tables: Any,
    dt: float,
    odt: float,
    active_micro: torch.Tensor,
    rain_table_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    demott_scale: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    updated = dict(tend)
    arrays = tables.arrays
    cold = active_micro & (temp < _scalar(constants.T0, temp))
    tempc = temp - _scalar(constants.T0, temp)
    idx_tc = torch.where(
        cold,
        _freezing_temperature_index(temp).to(torch.int32),
        _int_scalar(0, temp, dtype=torch.int32),
    )
    idx_in = torch.where(cold, _in_table_index(_scalar(1000.0, temp)).to(torch.int32), _int_scalar(0, temp, dtype=torch.int32))
    idx_in_i64 = idx_in.to(torch.int64).clamp(1, constants.NTB_IN)
    idx_tc_i64 = idx_tc.to(torch.int64).clamp(1, constants.NTB_T1)
    rate_max = (qv - qvsi) * rho * odt * 0.999

    rain_table = cold & (rr > _scalar(_SCALAR_RAIN_WATER_THRESHOLDS[0], rr))
    idx_r, idx_r1 = _rain_table_indices(rr, ilamr) if rain_table_indices is None else rain_table_indices
    prg_rfz = _table_gather_array(arrays["tpg_qrfz"], temp, idx_r, idx_r1, idx_tc_i64, idx_in_i64) * _scalar(odt, temp)
    pri_rfz = _table_gather_array(arrays["tpi_qrfz"], temp, idx_r, idx_r1, idx_tc_i64, idx_in_i64) * _scalar(odt, temp)
    pni_rfz = _table_gather_array(arrays["tni_qrfz"], temp, idx_r, idx_r1, idx_tc_i64, idx_in_i64) * _scalar(odt, temp)
    pnr_rfz = _table_gather_array(arrays["tnr_qrfz"], temp, idx_r, idx_r1, idx_tc_i64, idx_in_i64) * _scalar(odt, temp)
    prg_rfz = _min_first(rr * _scalar(odt, rr), prg_rfz)
    pnr_rfz = _min_first(nr * _scalar(odt, nr), pnr_rfz)
    # The expression of png_rci_candidate (rain-ice collection), so Inductor forms this FP64 power once.
    png_rfz = pnr_rfz * torch.clamp(working_power(10.0, -0.1 * w1d) + 0.1, min=0.1, max=1.0)
    rain_bulk = cold & ~rain_table & (rr > _scalar(constants.R1, rr)) & (temp < _scalar(constants.HGFRZ, temp))
    updated["prg_rfz"] = torch.where(rain_table, prg_rfz, updated["prg_rfz"])
    updated["pri_rfz"] = torch.where(rain_table, pri_rfz, torch.where(rain_bulk, rr * _scalar(odt, rr), updated["pri_rfz"]))
    updated["pni_rfz"] = torch.where(rain_table, pni_rfz, torch.where(rain_bulk, nr * _scalar(odt, nr), updated["pni_rfz"]))
    updated["pnr_rfz"] = torch.where(rain_table, pnr_rfz, updated["pnr_rfz"])
    updated["png_rfz"] = torch.where(rain_table, png_rfz, updated["png_rfz"])
    updated["pbg_rfz"] = torch.where(
        cold,
        _scalar(constants.METERS3_TO_LITERS / constants.RHO_I, temp) * updated["prg_rfz"],
        updated["pbg_rfz"],
    )

    cloud_table = cold & (rc > _scalar(_SCALAR_CLOUD_WATER_THRESHOLDS[0], rc))
    idx_c, idx_n = _cloud_table_indices(rc, nc)
    pri_wfz = _table_gather_array(arrays["tpi_qcfz"], temp, idx_c, idx_n, idx_tc_i64, idx_in_i64) * _scalar(odt, temp)
    pri_wfz = _min_first(rc * _scalar(odt, rc), pri_wfz)
    pni_wfz = _table_gather_array(arrays["tni_qcfz"], temp, idx_c, idx_n, idx_tc_i64, idx_in_i64) * _scalar(odt, temp)
    pni_wfz = _min_first(
        _min_first(nc * _scalar(odt, nc), pri_wfz / _scalar(2.0 * constants.XM0I, pri_wfz)),
        pni_wfz,
    )
    cloud_bulk = cold & ~cloud_table & (rc > _scalar(constants.R1, rc)) & (temp < _scalar(constants.HGFRZ, temp))
    updated["pri_wfz"] = torch.where(cloud_table, pri_wfz, torch.where(cloud_bulk, rc * _scalar(odt, rc), updated["pri_wfz"]))
    updated["pni_wfz"] = torch.where(cloud_table, pni_wfz, torch.where(cloud_bulk, nc * _scalar(odt, nc), updated["pni_wfz"]))

    demott_mask = cold & (
        (ssati >= (_scalar(constants.DEMOTT_NUC_SSATI, ssati) if demott_scale is None
                   else _scalar(constants.DEMOTT_NUC_SSATI, ssati) * demott_scale))
        | ((ssatw > _scalar(constants.EPS, ssatw)) & (tempc < _scalar(constants.DEMOTT_NUC_TEMPC, tempc)))
    )
    xnc = torch.clamp_max(
        _scalar(constants.TNO, temp) * torch.exp(_scalar(constants.ATO, temp) * (_scalar(constants.T0, temp) - temp)),
        float(constants.ICENUC_MAX),
    )
    xni_after_freezing = ni + (updated["pni_rfz"] + updated["pni_wfz"]) * _scalar(dt, ni)
    pni_inu = _scalar(0.5, temp) * (xnc - xni_after_freezing + torch.abs(xnc - xni_after_freezing)) * _scalar(odt, temp)
    pri_inu = _min_first(rate_max, _scalar(constants.XM0I, temp) * pni_inu)
    pni_inu = pri_inu / _scalar(constants.XM0I, temp)
    updated["pri_inu"] = torch.where(demott_mask, pri_inu, updated["pri_inu"])
    updated["pni_inu"] = torch.where(demott_mask, pni_inu, updated["pni_inu"])

    return updated, idx_in, idx_tc


def _graupel_av_g_table(reference: torch.Tensor, av_g_scale: torch.Tensor | None) -> torch.Tensor:
    """The graupel fall-speed prefactors by density bin (``av_g``), times the ``av_g`` scale when given."""
    table = _static("GRAUPEL_AV_G", reference)
    return table if av_g_scale is None else table * av_g_scale


def run_j(
    state: Mapping[str, torch.Tensor] | TorchSegmentIResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    av_s_scale: torch.Tensor | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> TorchSegmentJResult:
    i_result = _segment_i_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = i_result.state
    result_state = dict(input_state)
    resolved_dt = i_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    h_workspace = i_result.workspace.base
    g_workspace = h_workspace.base
    f_workspace = g_workspace.base
    e_workspace = f_workspace.base
    c_base = e_workspace.base.base
    tend = dict(i_result.workspace.tend)
    tendencies = dict(i_result.workspace.tendencies)
    t1_subl = _scalar(0.0, c_base.temp)
    idx_i = _int_scalar(0, c_base.temp, dtype=torch.int32)
    idx_i1 = _int_scalar(0, c_base.temp, dtype=torch.int32)

    if not turn_off_micro:
        active_micro = g_workspace.do_micro | g_workspace.supersaturated
        t1_subl = sublimation_factor(
            rho=c_base.rho,
            temp=c_base.temp,
            qvsi=g_workspace.thermo["qvsi"],
            tcond=g_workspace.thermo["tcond"],
            diffu=g_workspace.thermo["diffu"],
            ssati=g_workspace.thermo["ssati"],
        )
        ice_result = ice_process_tendencies(
            rhof=g_workspace.thermo["rhof"],
            rhof2=g_workspace.thermo["rhof2"],
            rho=c_base.rho,
            w1d=input_state["w"],
            temp=c_base.temp,
            qv=c_base.qv,
            qvsi=g_workspace.thermo["qvsi"],
            diffu=g_workspace.thermo["diffu"],
            ssati=g_workspace.thermo["ssati"],
            vsc2=g_workspace.thermo["vsc2"],
            l_qi=e_workspace.l_qi,
            ri=e_workspace.ri,
            ni=e_workspace.ni,
            ilami=e_workspace.ilami,
            l_qs=e_workspace.l_qs,
            rs=e_workspace.rs,
            smoe=e_workspace.snow_moments["smoe"],
            smof=e_workspace.snow_moments["smof"],
            smo1=e_workspace.snow_moments["smo1"],
            rr=e_workspace.rr,
            nr=e_workspace.nr,
            ilamr=e_workspace.ilamr,
            mvd_r=e_workspace.mvd_r,
            l_qg=g_workspace.l_qg,
            rg=g_workspace.rg,
            ng=g_workspace.ng,
            ilamg=g_workspace.ilamg,
            idx=g_workspace.idx_bg,
            tend=tend,
            t1_subl=t1_subl,
            odt=odt,
            active_micro=active_micro,
            av_s_scale=av_s_scale,
            av_g_scale=av_g_scale,
        )
        tend, idx_i, idx_i1 = ice_result

    workspace = TorchSegmentJWorkspace(
        base=i_result.workspace,
        tend=tend,
        tendencies=tendencies,
        tables=i_result.workspace.tables,
        t1_subl=t1_subl,
        idx_i=idx_i,
        idx_i1=idx_i1,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentJResult(result_state, workspace, i_result.ncol, i_result.nz)


def sublimation_factor(
    *,
    rho: torch.Tensor,
    temp: torch.Tensor,
    qvsi: torch.Tensor,
    tcond: torch.Tensor,
    diffu: torch.Tensor,
    ssati: torch.Tensor,
) -> torch.Tensor:
    otemp = 1.0 / temp
    rvs = rho * qvsi
    lsub = _scalar(constants.LSUB, temp)
    rvs_p = rvs * otemp * (lsub * otemp * _scalar(constants.ORV, temp) - 1.0)
    rvs_pp = rvs * (
        otemp * (lsub * otemp * _scalar(constants.ORV, temp) - 1.0) * otemp * (lsub * otemp * _scalar(constants.ORV, temp) - 1.0)
        + (-2.0 * lsub * otemp * otemp * otemp * _scalar(constants.ORV, temp))
        + otemp * otemp
    )
    gamsc = lsub * diffu / tcond * rvs_p
    gamsc_ratio = gamsc / (1.0 + gamsc)
    alphsc = 0.5 * _square(gamsc_ratio) * rvs_pp / rvs_p * rvs / rvs_p
    alphsc = torch.clamp_min(alphsc, _scalar(1.0e-9, alphsc))
    xsat = torch.where(torch.abs(ssati) < _scalar(1.0e-9, ssati), 0.0, ssati)
    return (
        _scalar(4.0 * constants.PI, temp)
        * (1.0 - alphsc * xsat + 2.0 * alphsc * alphsc * xsat * xsat - 5.0 * alphsc * alphsc * alphsc * xsat * xsat * xsat)
        / (1.0 + gamsc)
    )


def _sublimation_factor_no_cache(rho: torch.Tensor, temp: torch.Tensor, qvsi: torch.Tensor, tcond: torch.Tensor, diffu: torch.Tensor, ssati: torch.Tensor) -> torch.Tensor:
    otemp = 1.0 / temp
    rvs = rho * qvsi
    lsub = constants.LSUB
    thermal_slope = lsub * otemp * constants.ORV - 1.0
    rvs_p = rvs * otemp * thermal_slope
    rvs_pp = rvs * (otemp * thermal_slope * otemp * thermal_slope + -2.0 * lsub * otemp * otemp * otemp * constants.ORV + otemp * otemp)
    gamsc = lsub * diffu / tcond * rvs_p
    gamsc_ratio = gamsc / (1.0 + gamsc)
    alphsc = 0.5 * _square(gamsc_ratio) * rvs_pp / rvs_p * rvs / rvs_p
    alphsc = torch.clamp_min(alphsc, 1e-09)
    xsat = torch.where(torch.abs(ssati) < 1e-09, 0.0, ssati)
    return float(4.0 * constants.PI) * (1.0 - alphsc * xsat + 2.0 * alphsc * alphsc * xsat * xsat - 5.0 * alphsc * alphsc * alphsc * xsat * xsat * xsat) / (1.0 + gamsc)


def ice_process_tendencies(
    *,
    rhof: torch.Tensor,
    rhof2: torch.Tensor,
    rho: torch.Tensor,
    w1d: torch.Tensor,
    temp: torch.Tensor,
    qv: torch.Tensor,
    qvsi: torch.Tensor,
    diffu: torch.Tensor,
    ssati: torch.Tensor,
    vsc2: torch.Tensor,
    l_qi: torch.Tensor,
    ri: torch.Tensor,
    ni: torch.Tensor,
    ilami: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    smoe: torch.Tensor,
    smof: torch.Tensor,
    smo1: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    mvd_r: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    t1_subl: torch.Tensor,
    odt: float,
    active_micro: torch.Tensor,
    av_s_scale: torch.Tensor | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    names = _ICE_PROCESS_TENDENCY_FIELDS
    updated = dict(tend)
    kernel_args = (
        rhof,
        rhof2,
        rho,
        w1d,
        temp,
        qv,
        qvsi,
        diffu,
        ssati,
        vsc2,
        l_qi,
        ri,
        ni,
        ilami,
        l_qs,
        rs,
        smoe,
        smof,
        smo1,
        rr,
        nr,
        ilamr,
        mvd_r,
        l_qg,
        rg,
        ng,
        ilamg,
        idx,
        t1_subl,
        active_micro,
        *tuple(updated[name] for name in names),
        *_ice_autoconversion_tensors(temp),
        _graupel_av_g_table(temp, av_g_scale),
        _static("GRAUPEL_CGG", temp)[10],
        _static("GRAUPEL_CGE", temp)[10],
        float(odt),
        *(() if av_s_scale is None else (av_s_scale,)),
    )
    values = _ice_process_tendencies_kernel(*kernel_args)
    field_values = values[: len(names)]
    idx_i = values[len(names)]
    idx_i1 = values[len(names) + 1]
    for name, value in zip(names, field_values, strict=True):
        updated[name] = value
    return updated, idx_i, idx_i1


_ICE_PROCESS_TENDENCY_FIELDS = (
    "pri_ide",
    "pni_ide",
    "prs_ide",
    "prs_iau",
    "pni_iau",
    "prs_sci",
    "pni_sci",
    "pri_rci",
    "pnr_rci",
    "png_rci",
    "pni_rci",
    "prr_rci",
    "prg_rci",
    "pbg_rci",
    "prs_sde",
    "prg_gde",
    "png_gde",
)


def _ice_process_tendencies_kernel(
    rhof: torch.Tensor,
    rhof2: torch.Tensor,
    rho: torch.Tensor,
    w1d: torch.Tensor,
    temp: torch.Tensor,
    qv: torch.Tensor,
    qvsi: torch.Tensor,
    diffu: torch.Tensor,
    ssati: torch.Tensor,
    vsc2: torch.Tensor,
    l_qi: torch.Tensor,
    ri: torch.Tensor,
    ni: torch.Tensor,
    ilami: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    smoe: torch.Tensor,
    smof: torch.Tensor,
    smo1: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    mvd_r: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    t1_subl: torch.Tensor,
    active_micro: torch.Tensor,
    pri_ide: torch.Tensor,
    pni_ide: torch.Tensor,
    prs_ide: torch.Tensor,
    prs_iau: torch.Tensor,
    pni_iau: torch.Tensor,
    prs_sci: torch.Tensor,
    pni_sci: torch.Tensor,
    pri_rci: torch.Tensor,
    pnr_rci: torch.Tensor,
    png_rci: torch.Tensor,
    pni_rci: torch.Tensor,
    prr_rci: torch.Tensor,
    prg_rci: torch.Tensor,
    pbg_rci: torch.Tensor,
    prs_sde: torch.Tensor,
    prg_gde: torch.Tensor,
    png_gde: torch.Tensor,
    tpi_ide_table: torch.Tensor,
    tps_iaus_table: torch.Tensor,
    tni_iaus_table: torch.Tensor,
    graupel_av_g_table: torch.Tensor,
    graupel_cgg10_table: torch.Tensor,
    graupel_cge10_table: torch.Tensor,
    odt: float,
    av_s_scale: torch.Tensor | None = None,
    _const_STATIC_D0I=_STATIC_D0I,
    _const_SCALAR_CIG_4=_SCALAR_CIG[4],
    _const_SCALAR_SNOW_WATER_THRESHOLDS_0=_SCALAR_SNOW_WATER_THRESHOLDS[0],
    _const_SCALAR_RAIN_WATER_THRESHOLDS_0=_SCALAR_RAIN_WATER_THRESHOLDS[0],
    _const_SCALAR_CRE_8=_SCALAR_CRE[8],
    _const_SCALAR_CRE_7=_SCALAR_CRE[7],
) -> tuple[torch.Tensor, ...]:
    cold = active_micro & (temp < constants.T0)
    rvs = rho * qvsi
    rate_max = (qv - qvsi) * rho * odt * 0.999
    idx_i_raw = torch.where(ri > 0.0, _mass_table_index_no_cache(ri, constants.NII2, constants.NTB_I), 1)
    idx_i1_raw = torch.where(ni > 0.0, _mass_table_index_no_cache(ni, constants.NII3, constants.NTB_I1), 1)
    ice = cold & l_qi
    idx_i = torch.where(ice, idx_i_raw.to(torch.int32), 0)
    idx_i1 = torch.where(ice, idx_i1_raw.to(torch.int32), 0)
    xdi = torch.clamp_min(float(constants.BM_I + constants.MU_I + 1.0) * ilami, float(_const_STATIC_D0I))
    # BM_I is real in the source; preserve its real-power operation.
    xmi = constants.AM_I * torch.pow(xdi, torch.full_like(xdi, constants.BM_I))
    oxmi = 1.0 / xmi
    tpi = tpi_ide_table[idx_i_raw - 1, idx_i1_raw - 1]
    tps = tps_iaus_table[idx_i_raw - 1, idx_i1_raw - 1]
    tni = tni_iaus_table[idx_i_raw - 1, idx_i1_raw - 1]
    pri_ide_raw = constants.C_CUBE * t1_subl * diffu * ssati * rvs * float(constants.OIG1 * _const_SCALAR_CIG_4) * ni * ilami
    pri_ide_neg = _max_first(_max_first(-ri * odt, pri_ide_raw), rate_max)
    pni_ide_neg = _max_first(-ni * odt, pri_ide_neg * oxmi)
    pri_ide_pos = _min_first(pri_ide_raw, rate_max)
    neg_ice = ice & (pri_ide_raw < 0.0)
    pos_ice = ice & ~neg_ice
    pri_ide = torch.where(neg_ice, pri_ide_neg, pri_ide)
    pni_ide = torch.where(neg_ice, pni_ide_neg, pni_ide)
    pri_ide = torch.where(pos_ice, tpi * pri_ide_pos, pri_ide)
    prs_ide = torch.where(pos_ice, (1.0 - tpi) * pri_ide_pos, prs_ide)
    large_ice = ice & ((idx_i_raw == constants.NTB_I) | (xdi > float(5.0 * constants.D0S)))
    small_ice = ice & ~large_ice & (xdi < float(0.1 * constants.D0S))
    mid_ice = ice & ~large_ice & ~small_ice
    prs_iau_large = ri * 0.99 * odt
    pni_iau_large = ni * 0.95 * odt
    large_or_mid = large_ice | mid_ice
    prs_iau_candidate = torch.where(large_ice, prs_iau_large, _min_first(prs_iau_large, tps * odt))
    pni_iau_candidate = torch.where(large_ice, pni_iau_large, _min_first(pni_iau_large, tni * odt))
    prs_iau = torch.where(large_or_mid, prs_iau_candidate, prs_iau)
    pni_iau = torch.where(large_or_mid, pni_iau_candidate, pni_iau)
    prs_iau = torch.where(small_ice, 0.0, prs_iau)
    pni_iau = torch.where(small_ice, 0.0, pni_iau)
    snow_collect = ice & (rs >= float(_const_SCALAR_SNOW_WATER_THRESHOLDS_0))
    # tempo.av_s: T1_QS_QI is linear in av_s, T2_QS_SD goes with its square root (parameters.py).
    t1_qs_qi = constants.T1_QS_QI if av_s_scale is None else constants.T1_QS_QI * av_s_scale
    t2_qs_sd = constants.T2_QS_SD if av_s_scale is None else constants.T2_QS_SD * torch.sqrt(av_s_scale)
    prs_sci_candidate = t1_qs_qi * rhof * constants.EF_SI * ri * smoe
    prs_sci = torch.where(snow_collect, prs_sci_candidate, prs_sci)
    pni_sci = torch.where(snow_collect, prs_sci_candidate * oxmi, pni_sci)
    rain_collect = ice & (rr >= float(_const_SCALAR_RAIN_WATER_THRESHOLDS_0)) & (mvd_r > 4.0 * xdi)
    ilamr_safe = torch.where(ilamr > 0.0, ilamr, 1.0)
    lamr = 1.0 / ilamr_safe
    n0_r = nr * constants.ORG2 * lamr
    # The source multiplies ice mass/number before n0_r and the real power.
    rain_power_8 = working_power(lamr + constants.FV_R, -float(_const_SCALAR_CRE_8))
    rain_power_7 = working_power(lamr + constants.FV_R, -float(_const_SCALAR_CRE_7))
    rain_factor_8 = rhof * constants.T1_QR_QI * constants.EF_RI
    rain_factor_7 = rhof * constants.T2_QR_QI * constants.EF_RI
    pri_rci_candidate = rain_factor_8 * ri * n0_r * rain_power_8
    pnr_rci_candidate = _min_first(nr * odt, rain_factor_8 * ni * n0_r * rain_power_8)
    png_rci_candidate = pnr_rci_candidate * torch.clamp(working_power(10.0, -0.1 * w1d) + 0.1, min=0.1, max=1.0)
    prr_rci_candidate = _min_first(rr * odt, rain_factor_7 * ni * n0_r * rain_power_7)
    prg_rci_candidate = pri_rci_candidate + prr_rci_candidate
    pri_rci = torch.where(rain_collect, pri_rci_candidate, pri_rci)
    pnr_rci = torch.where(rain_collect, pnr_rci_candidate, pnr_rci)
    png_rci = torch.where(rain_collect, png_rci_candidate, png_rci)
    pni_rci = torch.where(rain_collect, pri_rci_candidate * oxmi, pni_rci)
    prr_rci = torch.where(rain_collect, prr_rci_candidate, prr_rci)
    prg_rci = torch.where(rain_collect, prg_rci_candidate, prg_rci)
    pbg_rci = torch.where(rain_collect, prg_rci_candidate / constants.RHO_I, pbg_rci)
    snow = cold & l_qs
    c_snow = constants.C_SQRD + (temp - constants.T0 + 1.5) * float(constants.C_CUBE - constants.C_SQRD) / (-30.0 + 1.5)
    c_snow = torch.clamp(c_snow, min=constants.C_SQRD, max=constants.C_CUBE)
    prs_sde_raw = c_snow * t1_subl * diffu * ssati * rvs * (constants.T1_QS_SD * smo1 + t2_qs_sd * rhof2 * vsc2 * smof)
    prs_sde_neg = _max_first(_max_first(-rs * odt, prs_sde_raw), rate_max)
    prs_sde_pos = _min_first(prs_sde_raw, rate_max)
    prs_sde = torch.where(snow & (prs_sde_raw < 0.0), prs_sde_neg, torch.where(snow, prs_sde_pos, prs_sde))
    graupel = cold & l_qg & (ssati < -constants.EPS)
    graupel_idx = idx.to(torch.int64).clamp(1, constants.NRHG)
    ilamg_safe = torch.where(ilamg > 0.0, ilamg, 1.0)
    n0_g = ng * constants.OGG2 * (1.0 / ilamg_safe)
    table_index = graupel_idx - 1
    cge10 = graupel_cge10_table[table_index]
    t2_qg_sd = float(0.28 * constants.SC3) * torch.sqrt(graupel_av_g_table[table_index]) * graupel_cgg10_table[table_index]
    prg_gde_raw = constants.C_CUBE * t1_subl * diffu * ssati * rvs * n0_g * (constants.T1_QG_SD * _libm_square(ilamg_safe) + t2_qg_sd * vsc2 * rhof2 * ilamg_safe ** cge10)
    prg_gde_neg = _max_first(_max_first(-rg * odt, prg_gde_raw), rate_max)
    prg_gde_pos = _min_first(prg_gde_raw, rate_max)
    graupel_neg = graupel & (prg_gde_raw < 0.0)
    prg_gde = torch.where(graupel & ~graupel_neg, prg_gde_pos, prg_gde)
    prg_gde = torch.where(graupel_neg, prg_gde_neg, prg_gde)
    png_gde = torch.where(graupel_neg, prg_gde_neg * ng / rg, png_gde)
    return (pri_ide, pni_ide, prs_ide, prs_iau, pni_iau, prs_sci, pni_sci, pri_rci, pnr_rci, png_rci, pni_rci, prr_rci, prg_rci, pbg_rci, prs_sde, prg_gde, png_gde, idx_i, idx_i1)


def run_k(
    state: Mapping[str, torch.Tensor] | TorchSegmentJResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    av_s_scale: torch.Tensor | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> TorchSegmentKResult:
    j_result = _segment_j_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = j_result.state
    result_state = dict(input_state)
    resolved_dt = j_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    i_workspace = j_result.workspace.base
    h_workspace = i_workspace.base
    g_workspace = h_workspace.base
    f_workspace = g_workspace.base
    e_workspace = f_workspace.base
    c_base = e_workspace.base.base
    tend = dict(j_result.workspace.tend)
    tendencies = dict(j_result.workspace.tendencies)
    vtboost = torch.ones_like(c_base.vtboost)

    if not turn_off_micro:
        active_micro = g_workspace.do_micro | g_workspace.supersaturated
        riming_result = riming_tendencies(
            temp=c_base.temp,
            rhof=g_workspace.thermo["rhof"],
            visco=g_workspace.thermo["visco"],
            l_qc=f_workspace.l_qc,
            rc=f_workspace.rc,
            nc=f_workspace.nc,
            mvd_c=f_workspace.mvd_c,
            l_qs=e_workspace.l_qs,
            rs=e_workspace.rs,
            smo0=e_workspace.snow_moments["smo0"],
            smob=e_workspace.snow_moments["smob"],
            smoc=e_workspace.snow_moments["smoc"],
            smoe=e_workspace.snow_moments["smoe"],
            vtboost=vtboost,
            l_qg=g_workspace.l_qg,
            rg=g_workspace.rg,
            ng=g_workspace.ng,
            ilamg=g_workspace.ilamg,
            idx=g_workspace.idx_bg,
            tend=tend,
            odt=odt,
            active_micro=active_micro,
            av_s_scale=av_s_scale,
            av_g_scale=av_g_scale,
        )
        tend, vtboost = riming_result

    workspace = TorchSegmentKWorkspace(
        base=j_result.workspace,
        tend=tend,
        tendencies=tendencies,
        tables=j_result.workspace.tables,
        vtboost=vtboost,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentKResult(result_state, workspace, j_result.ncol, j_result.nz)


def riming_tendencies(
    *,
    temp: torch.Tensor,
    rhof: torch.Tensor,
    visco: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    mvd_c: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    smo0: torch.Tensor,
    smob: torch.Tensor,
    smoc: torch.Tensor,
    smoe: torch.Tensor,
    vtboost: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    odt: float,
    active_micro: torch.Tensor,
    av_s_scale: torch.Tensor | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    names = _RIMING_TENDENCY_FIELDS
    updated = dict(tend)
    kernel_args = (
        temp,
        rhof,
        visco,
        rc,
        nc,
        mvd_c,
        l_qc,
        rs,
        smo0,
        smob,
        smoc,
        smoe,
        l_qs,
        rg,
        ng,
        ilamg,
        idx,
        l_qg,
        vtboost,
        active_micro,
        *tuple(updated[name] for name in names),
        updated["prs_sde"],
        _static("SNOW_CLOUD_WATER_EFFICIENCY", temp),
        _static("SNOW_DIAMETER_BINS", temp),
        _graupel_av_g_table(temp, av_g_scale),
        _static("GRAUPEL_BV_G", temp),
        _static("GRAUPEL_CGG", temp)[5],
        _static("GRAUPEL_CGG", temp)[8],
        _static("GRAUPEL_CGE", temp)[8],
        float(odt),
        *(() if av_s_scale is None else (av_s_scale,)),
    )
    values = _riming_tendencies_kernel(*kernel_args)
    field_values = values[: len(names)]
    vtboost_out = values[len(names)]
    for name, value in zip(names, field_values, strict=True):
        updated[name] = value
    return updated, vtboost_out


_RIMING_TENDENCY_FIELDS = (
    "prs_scw",
    "pnc_scw",
    "prg_scw",
    "png_scw",
    "pbg_scw",
    "prg_gcw",
    "pnc_gcw",
    "pbg_gcw",
    "pni_ihm",
    "pri_ihm",
    "prs_ihm",
    "prg_ihm",
)


def _riming_tendencies_kernel(
    temp: torch.Tensor,
    rhof: torch.Tensor,
    visco: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    mvd_c: torch.Tensor,
    l_qc: torch.Tensor,
    rs: torch.Tensor,
    smo0: torch.Tensor,
    smob: torch.Tensor,
    smoc: torch.Tensor,
    smoe: torch.Tensor,
    l_qs: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    l_qg: torch.Tensor,
    vtboost: torch.Tensor,
    active_micro: torch.Tensor,
    prs_scw: torch.Tensor,
    pnc_scw: torch.Tensor,
    prg_scw: torch.Tensor,
    png_scw: torch.Tensor,
    pbg_scw: torch.Tensor,
    prg_gcw: torch.Tensor,
    pnc_gcw: torch.Tensor,
    pbg_gcw: torch.Tensor,
    pni_ihm: torch.Tensor,
    pri_ihm: torch.Tensor,
    prs_ihm: torch.Tensor,
    prg_ihm: torch.Tensor,
    prs_sde: torch.Tensor,
    snow_cloud_water_efficiency: torch.Tensor,
    snow_diameter_bins: torch.Tensor,
    graupel_av_g_table: torch.Tensor,
    graupel_bv_g_table: torch.Tensor,
    graupel_cgg5_table: torch.Tensor,
    graupel_cgg8_table: torch.Tensor,
    graupel_cge8_table: torch.Tensor,
    odt: float,
    av_s_scale: torch.Tensor | None = None,
    _const_segment_k_T1_QS_QC=constants.T1_QS_QC,
    _const_segment_k_AV_S=constants.AV_S,
    _const_SCALAR_GRAUPEL_WATER_THRESHOLDS_0=_SCALAR_GRAUPEL_WATER_THRESHOLDS[0],
) -> tuple[torch.Tensor, ...]:
    tempc = temp - constants.T0
    xds = smoc / _clamp_tiny(smob)
    snow_cloud = active_micro & l_qc & l_qs & (mvd_c > constants.D0C) & (xds > constants.D0S)
    snow_bin = (1 + torch.floor(float(constants.NBS) * torch.log(_clamp_tiny(xds / snow_diameter_bins[0])) / torch.log(snow_diameter_bins[-1] / snow_diameter_bins[0])).to(torch.int64)).clamp(1, constants.NBS)
    cloud_bin = (torch.trunc(mvd_c * 1000000.0).to(torch.int64) - 1).clamp(0, constants.NBC - 1)
    ef_sw = snow_cloud_water_efficiency[snow_bin - 1, cloud_bin]
    # tempo.av_s: T1_QS_QC and the riming snow fall speed are linear in av_s.
    t1_qs_qc = float(_const_segment_k_T1_QS_QC) if av_s_scale is None else float(_const_segment_k_T1_QS_QC) * av_s_scale
    av_s = float(_const_segment_k_AV_S) if av_s_scale is None else float(_const_segment_k_AV_S) * av_s_scale
    prs_scw_candidate = _min_first(rc * odt, rhof * t1_qs_qc * ef_sw * rc * smoe)
    pnc_scw_candidate = _min_first(nc * odt, rhof * t1_qs_qc * ef_sw * nc * smoe)
    pnc_scw = torch.where(snow_cloud, pnc_scw_candidate, pnc_scw)
    prs_scw = torch.where(snow_cloud, prs_scw_candidate, prs_scw)
    conversion = snow_cloud & (temp < constants.T0) & (prs_scw > constants.RIME_THRESHOLD * prs_sde) & (prs_sde > constants.EPS)
    # r_frac is read only where conversion holds (prs_sde > EPS); a benign divisor elsewhere keeps the
    # backward of the unselected division finite (forward unchanged where selected).
    r_frac = torch.clamp_max(prs_scw / torch.where(conversion, prs_sde, 1.0), 30.0)
    g_frac = torch.clamp_max(0.15 + (r_frac - 2.0) * 0.028, constants.RIME_CONVERSION)
    vtboost_candidate = torch.clamp_max(1.1 + (r_frac - 2.0) * 0.014, 1.5)
    prg_scw_candidate = g_frac * prs_scw
    png_scw_candidate = prg_scw_candidate * smo0 / _clamp_tiny(rs)
    xds_rime = torch.where(conversion, xds, 1.0)
    vts = av_s * working_power(xds_rime, constants.BV_S) * torch.exp(-constants.FV_S * xds_rime)
    const_ri = -1.0 * (mvd_c * 500000.0) * vts / torch.clamp_max(tempc, -0.1)
    const_ri = torch.clamp(const_ri, min=0.1, max=10.0)
    rime_dens = (0.051 + 0.114 * const_ri - 0.0055 * const_ri * const_ri) * 1000.0
    dense_enough = rime_dens >= 150.0
    final_g_frac = torch.where(dense_enough, g_frac, 0.0)
    final_prg_scw = torch.where(dense_enough, prg_scw_candidate, 0.0)
    final_png_scw = torch.where(dense_enough, png_scw_candidate, 0.0)
    snow_dens_frac = torch.clamp(rs * odt / _clamp_tiny(rs * odt + final_prg_scw), min=0.0, max=1.0)
    pbg_scw_candidate = constants.METERS3_TO_LITERS * final_prg_scw / (constants.RHO_S * snow_dens_frac + rime_dens * (1.0 - snow_dens_frac))
    prg_scw = torch.where(conversion, final_prg_scw, prg_scw)
    png_scw = torch.where(conversion, final_png_scw, png_scw)
    pbg_scw = torch.where(conversion, pbg_scw_candidate, pbg_scw)
    prs_scw = torch.where(conversion, (1.0 - final_g_frac) * prs_scw, prs_scw)
    vtboost = torch.where(conversion, vtboost_candidate, vtboost)
    graupel_cloud = active_micro & l_qc & l_qg & (rg >= float(_const_SCALAR_GRAUPEL_WATER_THRESHOLDS_0)) & (mvd_c > constants.D0C)
    graupel_idx = idx.to(torch.int64).clamp(1, constants.NRHG)
    table_index = graupel_idx - 1
    ilamg_safe = torch.where(ilamg > 0.0, ilamg, 1.0)
    xdg = float(constants.BM_G + constants.MU_G + 1.0) * ilamg_safe
    av_g = graupel_av_g_table[table_index]
    bv_g = graupel_bv_g_table[table_index]
    cgg5 = graupel_cgg5_table[table_index]
    cgg8 = graupel_cgg8_table[table_index]
    cge8 = graupel_cge8_table[table_index]
    vtg = rhof * av_g * cgg5 * constants.OGG3 * ilamg_safe ** bv_g
    stoke_g = mvd_c * mvd_c * vtg * constants.RHO_W / (9.0 * visco * xdg)
    const_ri_g = -1.0 * (mvd_c * 500000.0) * vtg / torch.clamp_max(tempc, -0.1)
    const_ri_g = torch.clamp(const_ri_g, min=0.1, max=10.0)
    rime_dens_g = (0.051 + 0.114 * const_ri_g - 0.0055 * const_ri_g * const_ri_g) * 1000.0
    graupel_large = graupel_cloud & (xdg > constants.D0G)
    stoke_log = (stoke_g >= 0.4) & (stoke_g <= 10.0)
    ef_gw = torch.where(stoke_log, 0.55 * torch.log10(torch.where(stoke_log, 2.51 * stoke_g, 1.0)),
                        torch.where(stoke_g < 0.4, stoke_g.new_zeros(()), stoke_g.new_full((), 0.77)))
    ef_gw = torch.where(temp > constants.T0, ef_gw * 0.1, ef_gw)
    t1_qg_qc = float(constants.PI * 0.25) * av_g * cgg8
    # Preserve the original reciprocal product before the collection products.
    n0_g = ng * constants.OGG2 * (1.0 / ilamg_safe)
    ilamg_cge8 = ilamg_safe ** cge8
    prg_gcw_candidate = rhof * t1_qg_qc * ef_gw * rc * n0_g * ilamg_cge8
    pnc_gcw_candidate = _min_first(nc * odt, rhof * t1_qg_qc * ef_gw * nc * n0_g * ilamg_cge8)
    prg_gcw = torch.where(graupel_large, prg_gcw_candidate, prg_gcw)
    pnc_gcw = torch.where(graupel_large, pnc_gcw_candidate, pnc_gcw)
    cold_graupel = graupel_large & (temp < constants.T0)
    pbg_gcw = torch.where(cold_graupel, constants.METERS3_TO_LITERS * prg_gcw_candidate / rime_dens_g, pbg_gcw)
    hallett = cold_graupel & (prg_gcw_candidate > constants.EPS) & (tempc > -8.0)
    tf = torch.clamp_min(torch.minimum(0.5 * (-3.0 - tempc), 0.33333333 * (8.0 + tempc)), 0.0)
    pni_ihm_candidate = 350000000.0 * tf * prg_gcw_candidate
    pri_ihm_candidate = constants.XM0I * pni_ihm_candidate
    ihm_denom = torch.where(hallett, prs_scw + prg_gcw_candidate, 1.0)  # >= EPS where selected
    pni_ihm = torch.where(hallett, pni_ihm_candidate, pni_ihm)
    pri_ihm = torch.where(hallett, pri_ihm_candidate, pri_ihm)
    prs_ihm = torch.where(hallett, prs_scw / ihm_denom * pri_ihm_candidate, prs_ihm)
    prg_ihm = torch.where(hallett, prg_gcw_candidate / ihm_denom * pri_ihm_candidate, prg_ihm)
    return (prs_scw, pnc_scw, prg_scw, png_scw, pbg_scw, prg_gcw, pnc_gcw, pbg_gcw, pni_ihm, pri_ihm, prs_ihm, prg_ihm, vtboost)


def run_l(
    state: Mapping[str, torch.Tensor] | TorchSegmentKResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    av_s_scale: torch.Tensor | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> TorchSegmentLResult:
    k_result = _segment_k_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = k_result.state
    result_state = dict(input_state)
    resolved_dt = k_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    j_workspace = k_result.workspace.base
    i_workspace = j_workspace.base
    h_workspace = i_workspace.base
    g_workspace = h_workspace.base
    f_workspace = g_workspace.base
    e_workspace = f_workspace.base
    c_base = e_workspace.base.base
    tend = dict(k_result.workspace.tend)
    tendencies = dict(k_result.workspace.tendencies)

    if not turn_off_micro:
        active_micro = g_workspace.do_micro | g_workspace.supersaturated
        melting_result = melting_tendencies(
            rhof2=g_workspace.thermo["rhof2"],
            rho=c_base.rho,
            temp=c_base.temp,
            qvsi=g_workspace.thermo["qvsi"],
            tcond=g_workspace.thermo["tcond"],
            diffu=g_workspace.thermo["diffu"],
            vsc2=g_workspace.thermo["vsc2"],
            ssati=g_workspace.thermo["ssati"],
            delqvs=g_workspace.thermo["delqvs"],
            l_qs=e_workspace.l_qs,
            rs=e_workspace.rs,
            smof=e_workspace.snow_moments["smof"],
            smo0=e_workspace.snow_moments["smo0"],
            smo1=e_workspace.snow_moments["smo1"],
            l_qg=g_workspace.l_qg,
            rg=g_workspace.rg,
            ng=g_workspace.ng,
            ilamg=g_workspace.ilamg,
            idx=g_workspace.idx_bg,
            tend=tend,
            dt=resolved_dt,
            odt=odt,
            active_micro=active_micro,
            av_s_scale=av_s_scale,
            av_g_scale=av_g_scale,
        )
        tend = melting_result

    workspace = TorchSegmentLWorkspace(
        base=k_result.workspace,
        tend=tend,
        tendencies=tendencies,
        tables=k_result.workspace.tables,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentLResult(result_state, workspace, k_result.ncol, k_result.nz)


def melting_tendencies(
    *,
    rhof2: torch.Tensor,
    rho: torch.Tensor,
    temp: torch.Tensor,
    qvsi: torch.Tensor,
    tcond: torch.Tensor,
    diffu: torch.Tensor,
    vsc2: torch.Tensor,
    ssati: torch.Tensor,
    delqvs: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    smof: torch.Tensor,
    smo0: torch.Tensor,
    smo1: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    dt: float,
    odt: float,
    active_micro: torch.Tensor,
    av_s_scale: torch.Tensor | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], torch.Tensor]:
    names = _MELTING_TENDENCY_FIELDS
    updated = dict(tend)
    kernel_args = (
        rhof2,
        rho,
        temp,
        qvsi,
        tcond,
        diffu,
        vsc2,
        ssati,
        delqvs,
        l_qs,
        rs,
        smof,
        smo0,
        smo1,
        l_qg,
        rg,
        ng,
        ilamg,
        idx,
        active_micro,
        *tuple(updated[name] for name in names),
        updated["prr_rcs"],
        _graupel_av_g_table(temp, av_g_scale),
        _static("GRAUPEL_CGG", temp)[10],
        _static("GRAUPEL_CGE", temp)[10],
        _static("GRAUPEL_RHO_G", temp),
        float(dt),
        float(odt),
        bool(dt > float(constants.TIMESTEP_CONVERSION_RIME_TO_RAIN)),
        *(() if av_s_scale is None else (av_s_scale,)),
    )
    values = _melting_tendencies_kernel(*kernel_args)
    for name, value in zip(names, values, strict=True):
        updated[name] = value
    return updated


_MELTING_TENDENCY_FIELDS = (
    "prr_sml",
    "pnr_sml",
    "prs_sde",
    "prr_gml",
    "pnr_gml",
    "pbg_gml",
    "prg_gde",
    "png_gde",
    "prr_rcw",
    "prs_scw",
    "prg_gcw",
)


def _melt_number_factor(tempc: torch.Tensor, snow_melt: torch.Tensor) -> torch.Tensor:
    """``working_power(10.0, -0.25 * tempc)`` of the snow-melt number rate on lane group "melt" (mask
    ``snow_melt``); 1 elsewhere, where the rate is not taken."""
    buffer = _lane_buffer(snow_melt, "melt")
    if buffer is None:
        return working_power(10.0, -0.25 * tempc)
    (lanes,) = _lane_gather(buffer, tempc)
    return _lane_merge(buffer, (torch.ones_like(tempc),), (working_power(10.0, -0.25 * lanes),))[0]


def _melting_tendencies_kernel(
    rhof2: torch.Tensor,
    rho: torch.Tensor,
    temp: torch.Tensor,
    qvsi: torch.Tensor,
    tcond: torch.Tensor,
    diffu: torch.Tensor,
    vsc2: torch.Tensor,
    ssati: torch.Tensor,
    delqvs: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    smof: torch.Tensor,
    smo0: torch.Tensor,
    smo1: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    ilamg: torch.Tensor,
    idx: torch.Tensor,
    active_micro: torch.Tensor,
    prr_sml: torch.Tensor,
    pnr_sml: torch.Tensor,
    prs_sde: torch.Tensor,
    prr_gml: torch.Tensor,
    pnr_gml: torch.Tensor,
    pbg_gml: torch.Tensor,
    prg_gde: torch.Tensor,
    png_gde: torch.Tensor,
    prr_rcw: torch.Tensor,
    prs_scw: torch.Tensor,
    prg_gcw: torch.Tensor,
    prr_rcs: torch.Tensor,
    graupel_av_g_table: torch.Tensor,
    graupel_cgg10_table: torch.Tensor,
    graupel_cge10_table: torch.Tensor,
    graupel_rho_g_table: torch.Tensor,
    dt: float,
    odt: float,
    convert_rime_to_rain: bool,
    av_s_scale: torch.Tensor | None = None,
    _const_segment_l_T2_QS_ME=constants.T2_QS_ME,
    _const_segment_j_T2_QS_SD=constants.T2_QS_SD,
) -> tuple[torch.Tensor, ...]:
    warm = active_micro & (temp > constants.T0)
    tempc = temp - constants.T0
    rvs = rho * qvsi
    t1_subl = _sublimation_factor_no_cache(rho, temp, qvsi, tcond, diffu, ssati)
    snow = warm & l_qs
    # tempo.av_s: T2_QS_ME and T2_QS_SD go with the square root of av_s (parameters.py).
    sqrt_av_s = None if av_s_scale is None else torch.sqrt(av_s_scale)
    t2_qs_me = float(_const_segment_l_T2_QS_ME) if sqrt_av_s is None else float(_const_segment_l_T2_QS_ME) * sqrt_av_s
    t2_qs_sd = float(_const_segment_j_T2_QS_SD) if sqrt_av_s is None else float(_const_segment_j_T2_QS_SD) * sqrt_av_s
    prr_sml_raw = (tempc * tcond - constants.LVAP0 * diffu * delqvs) * (constants.T1_QS_ME * smo1 + t2_qs_me * rhof2 * vsc2 * smof)
    snow_melt = snow & (prr_sml_raw > 0.0)
    prr_sml_candidate = prr_sml_raw + float(4218.0 * constants.OLFUS) * tempc * (prr_rcs + prs_scw)
    prr_sml_candidate = _min_first(rs * odt, torch.clamp_min(prr_sml_candidate, 0.0))
    pnr_sml_candidate = _min_first(smo0 * odt, smo0 / _clamp_tiny(rs) * prr_sml_candidate * _melt_number_factor(tempc, snow_melt))
    prr_sml = torch.where(snow, 0.0, prr_sml)
    pnr_sml = torch.where(snow, 0.0, pnr_sml)
    prr_sml = torch.where(snow_melt, prr_sml_candidate, prr_sml)
    pnr_sml = torch.where(snow_melt, pnr_sml_candidate, pnr_sml)
    snow_subl = snow & ~snow_melt & (ssati < 0.0)
    prs_sde_candidate = constants.C_CUBE * t1_subl * diffu * ssati * rvs * (constants.T1_QS_SD * smo1 + t2_qs_sd * rhof2 * vsc2 * smof)
    prs_sde = torch.where(snow_subl, _max_first(-rs * odt, prs_sde_candidate), prs_sde)
    graupel = warm & l_qg
    graupel_idx = idx.to(torch.int64).clamp(1, constants.NRHG)
    table_index = graupel_idx - 1
    ilamg_safe = torch.where(ilamg > 0.0, ilamg, 1.0)
    n0_g = ng * constants.OGG2 * (1.0 / ilamg_safe)
    n0_melt_default = n0_g
    lamg = 1.0 / ilamg_safe
    n0_melt_limited = torch.div(0.0001, _clamp_tiny(rg)) * constants.OGG2 * lamg
    n0_melt = torch.where(rg * ng < 0.0001, n0_melt_limited, n0_melt_default)
    cge10 = graupel_cge10_table[table_index]
    rho_g = graupel_rho_g_table[table_index]
    t2_qg_me = float(constants.PI * 4.0 * constants.C_CUBE * constants.OLFUS * 0.28 * constants.SC3) * torch.sqrt(graupel_av_g_table[table_index]) * graupel_cgg10_table[table_index]
    prr_gml_raw = (tempc * tcond - constants.LVAP0 * diffu * delqvs) * n0_melt * (constants.T1_QG_ME * _libm_square(ilamg_safe) + t2_qg_me * rhof2 * vsc2 * ilamg_safe ** cge10)
    prr_gml_candidate = _min_first(rg * odt, torch.clamp_min(prr_gml_raw, 0.0))
    graupel_melt = graupel & (prr_gml_candidate > 0.0)
    melt_f = torch.clamp(prr_gml_candidate * dt / _clamp_tiny(rg), min=0.05, max=1.0)
    melt_density = torch.clamp(melt_f * rho_g, min=50.0, max=constants.RHO_W)
    pbg_gml_candidate = constants.METERS3_TO_LITERS * prr_gml_candidate / melt_density
    pnr_gml_candidate = prr_gml_candidate * ng / _clamp_tiny(rg) * torch.pow(10.0, -0.33 * tempc)
    prr_gml = torch.where(graupel, 0.0, prr_gml)
    pnr_gml = torch.where(graupel, 0.0, pnr_gml)
    pbg_gml = torch.where(graupel, 0.0, pbg_gml)
    prr_gml = torch.where(graupel_melt, prr_gml_candidate, prr_gml)
    pnr_gml = torch.where(graupel_melt, pnr_gml_candidate, pnr_gml)
    pbg_gml = torch.where(graupel_melt, pbg_gml_candidate, pbg_gml)
    graupel_subl = graupel & ~graupel_melt & (ssati < 0.0)
    t2_qg_sd = float(0.28 * constants.SC3) * torch.sqrt(graupel_av_g_table[table_index]) * graupel_cgg10_table[table_index]
    prg_gde_raw = constants.C_CUBE * t1_subl * diffu * ssati * rvs * n0_g * (constants.T1_QG_SD * _libm_square(ilamg_safe) + t2_qg_sd * vsc2 * rhof2 * ilamg_safe ** cge10)
    prg_gde_candidate = _max_first(-rg * odt, prg_gde_raw)
    prg_gde = torch.where(graupel_subl, prg_gde_candidate, prg_gde)
    png_gde = torch.where(graupel_subl, prg_gde_candidate * ng / _clamp_tiny(rg), png_gde)
    if convert_rime_to_rain:
        prr_rcw = torch.where(warm, prr_rcw + prs_scw + prg_gcw, prr_rcw)
        prs_scw = torch.where(warm, 0.0, prs_scw)
        prg_gcw = torch.where(warm, 0.0, prg_gcw)
    return (prr_sml, pnr_sml, prs_sde, prr_gml, pnr_gml, pbg_gml, prg_gde, png_gde, prr_rcw, prs_scw, prg_gcw)


def run_m(
    state: Mapping[str, torch.Tensor] | TorchSegmentLResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
) -> TorchSegmentMResult:
    l_result = _segment_l_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = l_result.state
    result_state = dict(input_state)
    resolved_dt = l_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    tend = dict(l_result.workspace.tend)
    tendencies = dict(l_result.workspace.tendencies)
    workspace = TorchSegmentMWorkspace(
        base=l_result.workspace,
        tend=tend,
        tendencies=tendencies,
        tables=l_result.workspace.tables,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentMResult(result_state, workspace, l_result.ncol, l_result.nz)


def run_n(
    state: Mapping[str, torch.Tensor] | TorchSegmentMResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    production_sedimentation_moments: bool = False,
) -> TorchSegmentNResult:
    m_result = _segment_m_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = m_result.state
    result_state = dict(input_state)
    resolved_dt = m_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    l_workspace = m_result.workspace.base
    k_workspace = l_workspace.base
    j_workspace = k_workspace.base
    i_workspace = j_workspace.base
    h_workspace = i_workspace.base
    g_workspace = h_workspace.base
    f_workspace = g_workspace.base
    e_workspace = f_workspace.base
    d_workspace = e_workspace.base
    c_base = d_workspace.base
    tend = dict(m_result.workspace.tend)
    tendencies = dict(m_result.workspace.tendencies)
    phase_temperature = input_state["phase_heat_reference_temperature"]
    phase_mass = input_state["terminal_heat_mass_scale"]
    # Physics change: upstream TEMPO heats its phase changes with its own lvap(T) and 1/(cp*(1+qv)) of the current
    # state, which MPAS does not conserve. The coupled model uses MPAS's latent heat and the entry gas mass
    # (native_vapor_phase_heat_coefficients) for the bulk sums; the phase rates do not change. The Fortran TEMPO
    # used for comparison carries the same change.
    phase_lvap, phase_ocp = native_vapor_phase_heat_coefficients(phase_temperature, phase_mass)

    tend, tendencies = limit_and_sum_tendencies_tensor(
        rho=c_base.rho,
        temp=c_base.temp,
        idx=g_workspace.idx_bg,
        lvap=phase_lvap,
        ocp=phase_ocp,
        qvsi=g_workspace.thermo["qvsi"],
        qv=c_base.qv,
        l_qc=f_workspace.l_qc,
        rc=f_workspace.rc,
        l_qi=e_workspace.l_qi,
        ri=e_workspace.ri,
        l_qr=e_workspace.l_qr,
        rr=e_workspace.rr,
        l_qs=e_workspace.l_qs,
        rs=e_workspace.rs,
        l_qg=g_workspace.l_qg,
        rg=g_workspace.rg,
        tend=tend,
        tendencies=tendencies,
        odt=odt,
        phase_temperature=phase_temperature,
    )

    heat_temperature = input_state["t"] + tendencies["tten"] * resolved_dt
    qv = torch.clamp_min(input_state["qv"] + tendencies["qvten"] * resolved_dt, _scalar(constants.MIN_QV, heat_temperature))
    rho = c_base.rho
    liquid, ice = _current_condensate(input_state, tendencies, resolved_dt)
    temp, pres = _native_temperature_pressure(input_state, heat_temperature, qv, rho, liquid, ice)

    cloud, graupel = cloud_graupel_check_and_update(
        rho=rho,
        qc1d=input_state["qc"],
        nc=f_workspace.nc,
        qcten=tendencies["qcten"],
        ncten=tendencies["ncten"],
        ncsave=f_workspace.ncsave,
        qg1d=input_state["qg"],
        qgten=tendencies["qgten"],
        ngten=tendencies["ngten"],
        qbten=tendencies["qbten"],
        dt=resolved_dt,
        odt=odt,
    )
    for name in ("qcten", "ncten"):
        tendencies[name] = cloud[name]
    for name in ("qgten", "ngten", "qbten"):
        tendencies[name] = graupel[name]

    if production_sedimentation_moments:
        rain, ice, snow = _production_precipitation_checks_tensor(
            rho=rho,
            qr1d=input_state["qr"],
            nr1d=input_state["nr"],
            qrten=tendencies["qrten"],
            nrten=tendencies["nrten"],
            qi1d=input_state["qi"],
            ni1d=input_state["ni"],
            qiten=tendencies["qiten"],
            niten=tendencies["niten"],
            qs1d=input_state["qs"],
            qsten=tendencies["qsten"],
            dt=resolved_dt,
            odt=odt,
        )
    else:
        rain = rain_check_and_update(
            rho=rho,
            qr1d=input_state["qr"],
            nr1d=input_state["nr"],
            qrten=tendencies["qrten"],
            nrten=tendencies["nrten"],
            dt=resolved_dt,
            odt=odt,
        )
        ice = ice_check_and_update(
            rho=rho,
            qi1d=input_state["qi"],
            ni1d=input_state["ni"],
            qiten=tendencies["qiten"],
            niten=tendencies["niten"],
            dt=resolved_dt,
            odt=odt,
        )
        snow = snow_check_and_update(
            rho=rho,
            qs1d=input_state["qs"],
            qsten=tendencies["qsten"],
            dt=resolved_dt,
            odt=odt,
        )
    tendencies["qrten"] = rain["qrten"]
    tendencies["nrten"] = rain["nrten"]
    tendencies["qiten"] = ice["qiten"]
    tendencies["niten"] = ice["niten"]
    tendencies["qsten"] = snow["qsten"]
    snow_moment_function = _compute_sedimentation_snow_moments if production_sedimentation_moments else compute_snow_moments
    snow_moments = snow_moment_function(rs=snow["rs"], temp=temp, l_qs=snow["l_qs"], template=e_workspace.snow_moments)

    thermo, supersaturated = thermo_vars(qv=qv, temp=temp, pres=pres, rho=rho)
    tend_work, tend_views = _contiguous_tend_work_tensor(tend)

    workspace = TorchSegmentNWorkspace(
        base=m_result.workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        tables=m_result.workspace.tables,
        temp=temp,
        qv=qv,
        rho=rho,
        l_qc=cloud["l_qc"],
        rc=cloud["rc"],
        nc=cloud["nc"],
        ncsave=f_workspace.ncsave,
        ilamc=cloud["ilamc"],
        mvd_c=cloud["mvd_c"],
        l_qr=rain["l_qr"],
        rr=rain["rr"],
        nr=rain["nr"],
        nr1d=input_state["nr"],
        ilamr=rain["ilamr"],
        mvd_r=rain["mvd_r"],
        l_qi=ice["l_qi"],
        ri=ice["ri"],
        ni=ice["ni"],
        ni1d=input_state["ni"],
        ilami=ice["ilami"],
        l_qs=snow["l_qs"],
        rs=snow["rs"],
        snow_moments=snow_moments,
        l_qg=graupel["l_qg"],
        rg=graupel["rg"],
        ng=graupel["ng"],
        rb=graupel["rb"],
        idx_bg=graupel["idx"],
        ilamg=graupel["ilamg"],
        mvd_g=graupel["mvd_g"],
        thermo=thermo,
        do_micro=g_workspace.do_micro,
        supersaturated=supersaturated,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentNResult(result_state, workspace, m_result.ncol, m_result.nz)


def native_vapor_phase_heat_coefficients(
    temperature_entry: torch.Tensor, gas_mass_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Entry species-energy difference and inverse GFS heat-proxy capacity.

    The proxy stores heat per frozen entry gas mass. The receiving mixture
    uses all final water heat capacities in ``_native_temperature_pressure``.
    Evaluating species energies at the same entry temperature retains the exact
    finite composition/temperature cross term without a residual correction.
    """
    cp = _scalar(constants.CP, temperature_entry)
    rd = _scalar(constants.RDRY, temperature_entry)
    rv = _scalar(constants.RV, temperature_entry)
    tr = _scalar(273.16, temperature_entry)
    latent = phase_latent_heat(_scalar(constants.LVAP0, temperature_entry), temperature_entry, cp, rd, rv, tr)
    return latent, 1.0 / (cp * gas_mass_scale)


def _o_cloud_tendency_updates(
    prw_vcd: torch.Tensor,
    pnc_wcd: torch.Tensor,
    qvten: torch.Tensor,
    qcten: torch.Tensor,
    ncten: torch.Tensor,
    tten: torch.Tensor,
    lvap: torch.Tensor,
    ocp: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    return (
        qvten - prw_vcd,
        qcten + prw_vcd,
        ncten + pnc_wcd,
        tten + lvap * ocp * prw_vcd,
    )


def run_o(
    state: Mapping[str, torch.Tensor] | TorchSegmentNResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
) -> TorchSegmentOResult:
    n_result = _segment_n_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )
    input_state = n_result.state
    result_state = dict(input_state)
    resolved_dt = n_result.workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt
    m_workspace = n_result.workspace.base
    l_workspace = m_workspace.base
    k_workspace = l_workspace.base
    j_workspace = k_workspace.base
    i_workspace = j_workspace.base
    h_workspace = i_workspace.base
    g_workspace = h_workspace.base
    f_workspace = g_workspace.base
    e_workspace = f_workspace.base
    d_workspace = e_workspace.base
    c_base = d_workspace.base

    tend = dict(n_result.workspace.tend)
    tendencies = dict(n_result.workspace.tendencies)
    temp = n_result.workspace.temp
    qv = n_result.workspace.qv
    rho = n_result.workspace.rho
    thermo = dict(n_result.workspace.thermo)
    phase_heat_temperature = input_state["phase_heat_reference_temperature"]
    phase_heat_mass = input_state["terminal_heat_mass_scale"]
    # The proxy carries heat per entry gas mass; the rates use the committed native
    # temperature and pressure.
    phase_lvap, phase_ocp = native_vapor_phase_heat_coefficients(phase_heat_temperature, phase_heat_mass)
    idx_d = _int_scalar(0, temp)
    idx_c = _int_scalar(0, temp)
    idx_n = _int_scalar(0, temp)

    cloud = {
        "l_qc": n_result.workspace.l_qc,
        "rc": n_result.workspace.rc,
        "nc": n_result.workspace.nc,
        "ilamc": n_result.workspace.ilamc,
        "mvd_c": n_result.workspace.mvd_c,
    }
    if not turn_off_micro and cloud_condensation:
        tend, idx_d, idx_c, idx_n = cloud_condensation_step_tensor(
            rho=rho,
            temp=temp,
            ssatw=thermo["ssatw"],
            lvap=thermo["lvap"],
            tcond=thermo["tcond"],
            diffu=thermo["diffu"],
            lvt2=thermo["lvt2"],
            ncsave=n_result.workspace.ncsave,
            qv=qv,
            qvs=thermo["qvs"],
            l_qc=n_result.workspace.l_qc,
            rc=n_result.workspace.rc,
            nc=n_result.workspace.nc,
            tend=tend,
            heat_capacity=moist_heat_capacity(qv, *_current_condensate(input_state, tendencies, resolved_dt),
                cp=float(constants.CP), rd=float(constants.RDRY), rv=float(constants.RV)),
            dt=resolved_dt,
            odt=odt,
            idx_d=None,
            idx_c=None,
            idx_n=None,
        )
        names = ("qvten", "qcten", "ncten", "tten")
        values = _o_cloud_tendency_updates(tend["prw_vcd"], tend["pnc_wcd"],
            *(tendencies[name] for name in names), phase_lvap, phase_ocp)
        tendencies.update(zip(names, values, strict=True))

        cloud = cloud_check_and_update(
            rho=rho,
            qc1d=input_state["qc"],
            nc=n_result.workspace.nc,
            qcten=tendencies["qcten"],
            ncten=tendencies["ncten"],
            dt=resolved_dt,
            odt=odt,
            ncsave=n_result.workspace.ncsave,
        )
        tendencies["qcten"] = cloud["qcten"]
        tendencies["ncten"] = cloud["ncten"]

        qv, temp, rho, thermo = _refresh_thermo_tensor(
            input_state=input_state,
            tendencies=tendencies,
            pres=c_base.pres,
            dt=resolved_dt,
        )

    rain = {
        "l_qr": n_result.workspace.l_qr,
        "rr": n_result.workspace.rr,
        "nr": n_result.workspace.nr,
        "nr1d": n_result.workspace.nr1d,
        "ilamr": n_result.workspace.ilamr,
        "mvd_r": n_result.workspace.mvd_r,
    }
    if not turn_off_micro:
        tend = rain_evaporation_tensor(
            rho=rho,
            temp=temp,
            ssatw=thermo["ssatw"],
            lvap=thermo["lvap"],
            tcond=thermo["tcond"],
            diffu=thermo["diffu"],
            vsc2=thermo["vsc2"],
            rhof2=thermo["rhof2"],
            qv=qv,
            qvs=thermo["qvs"],
            l_qr=rain["l_qr"],
            rr=rain["rr"],
            nr=rain["nr"],
            ilamr=rain["ilamr"],
            tend=tend,
            odt=odt,
        )
        tendencies["qrten"] = tendencies["qrten"] - tend["prv_rev"]
        tendencies["qvten"] = tendencies["qvten"] + tend["prv_rev"]
        tendencies["nrten"] = tendencies["nrten"] - tend["pnr_rev"]
        tendencies["tten"] = tendencies["tten"] - phase_lvap * phase_ocp * tend["prv_rev"]

        rain = rain_check_and_update(
            rho=rho,
            qr1d=input_state["qr"],
            nr1d=input_state["nr"],
            qrten=tendencies["qrten"],
            nrten=tendencies["nrten"],
            dt=resolved_dt,
            odt=odt,
        )
        tendencies["qrten"] = rain["qrten"]
        tendencies["nrten"] = rain["nrten"]

        qv, temp, rho, thermo = _refresh_thermo_tensor(
            input_state=input_state,
            tendencies=tendencies,
            pres=c_base.pres,
            dt=resolved_dt,
        )

    tend_work, tend_views = _contiguous_tend_work_tensor(tend)
    workspace = TorchSegmentOWorkspace(
        base=n_result.workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=c_base.diagnostics,
        fallspeeds=c_base.fallspeeds,
        tables=n_result.workspace.tables,
        vtboost=k_workspace.vtboost,
        temp=temp,
        qv=qv,
        rho=rho,
        l_qc=cloud["l_qc"],
        rc=cloud["rc"],
        nc=cloud["nc"],
        ncsave=n_result.workspace.ncsave,
        ilamc=cloud["ilamc"],
        mvd_c=cloud["mvd_c"],
        l_qr=rain["l_qr"],
        rr=rain["rr"],
        nr=rain["nr"],
        nr1d=n_result.workspace.nr1d,
        ilamr=rain["ilamr"],
        mvd_r=rain["mvd_r"],
        l_qi=n_result.workspace.l_qi,
        ri=n_result.workspace.ri,
        ni=n_result.workspace.ni,
        ni1d=n_result.workspace.ni1d,
        ilami=n_result.workspace.ilami,
        l_qs=n_result.workspace.l_qs,
        rs=n_result.workspace.rs,
        snow_moments=n_result.workspace.snow_moments,
        l_qg=n_result.workspace.l_qg,
        rg=n_result.workspace.rg,
        ng=n_result.workspace.ng,
        rb=n_result.workspace.rb,
        idx_bg=n_result.workspace.idx_bg,
        ilamg=n_result.workspace.ilamg,
        mvd_g=n_result.workspace.mvd_g,
        thermo=thermo,
        idx_d=idx_d,
        idx_c=idx_c,
        idx_n=idx_n,
        active_columns=_active_columns_from_g_workspace(g_workspace),
        do_micro=n_result.workspace.do_micro,
        supersaturated=n_result.workspace.supersaturated,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentOResult(result_state, workspace, n_result.ncol, n_result.nz)


def run_p1(
    state: Mapping[str, torch.Tensor] | TorchSegmentOResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = False,
    max_sedimentation_substeps: int | None = None,
) -> TorchSegmentP1Result:
    if max_sedimentation_substeps is not None and max_sedimentation_substeps < 1:
        raise ValueError("Segment P1 max_sedimentation_substeps must be positive")
    o_result = _segment_o_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
    )
    input_state = o_result.state
    result_state = dict(input_state)
    resolved_dt = o_result.workspace.dt if dt is None else float(dt)
    if resolved_dt == 0.0:
        raise ZeroDivisionError("Segment P1 dt must be nonzero")
    sedimentation_substeps = _default_sedimentation_substeps(
        dt=resolved_dt,
        semi_sedi_flag=semi_sedi_flag,
        override=max_sedimentation_substeps,
    )
    odt = 1.0 / resolved_dt

    tend = dict(o_result.workspace.tend)
    tendencies = dict(o_result.workspace.tendencies)
    diagnostics = dict(o_result.workspace.diagnostics)
    fallspeeds = dict(o_result.workspace.fallspeeds)
    rr = o_result.workspace.rr
    nr = o_result.workspace.nr
    vtrr = fallspeeds["vtrr"]
    vtnr = fallspeeds["vtnr"]
    substeps_sedi = torch.ones((o_result.ncol,), dtype=torch.int64, device=rr.device)
    ktop_sedi = torch.ones((o_result.ncol,), dtype=torch.int64, device=rr.device)
    branch_active = _column_activity(o_result.workspace.l_qr)

    if not semi_sedi_flag:
        vtrr, vtnr, substeps_sedi, ktop_sedi = rain_fallspeed_tensor(
            rhof=o_result.workspace.thermo["rhof"],
            rr=rr,
            ilamr=o_result.workspace.ilamr,
            dz1d=input_state["dz"],
            vt=vtrr,
            vtn=vtnr,
            dt=resolved_dt,
        )
        rain_xr = _species_tensor(rr, nr)
        rain_vt = _species_tensor(vtrr[:, : rr.shape[1]], vtnr[:, : nr.shape[1]])
        rain_xten = _species_tensor(tendencies["qrten"], tendencies["nrten"])
        rain_precip = diagnostics["rain_precip"]
        rain_xr, rain_xten, rain_precip = _eulerian_sedimentation_species_recurrence(rain_xr, rain_vt, input_state["dz"], o_result.workspace.rho, rain_xten, _species_limit_tensor((constants.R1, constants.R2), reference=rain_xr), _sedimentation_steps_tensor(substeps_sedi, rain_xr), _sedimentation_steps_tensor(ktop_sedi, rain_xr), rain_precip, sedimentation_substeps, resolved_dt, 0)
        rr, nr = rain_xr.unbind(dim=0)
        tendencies["qrten"], tendencies["nrten"] = rain_xten.unbind(dim=0)
        diagnostics["rain_precip"] = rain_precip
        _record_sedimentation_substep_overflow(diagnostics, substeps_sedi, sedimentation_substeps, branch_active,
                                               region=SEDIMENTATION_BOUND_RAIN_GRAUPEL)

    fallspeeds = {**fallspeeds, "vtrr": vtrr, "vtnr": vtnr}
    tend_work, tend_views = _contiguous_tend_work_tensor(tend)
    workspace = TorchSegmentP1Workspace(
        base=o_result.workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=diagnostics,
        fallspeeds=fallspeeds,
        rr=rr,
        nr=nr,
        vtrr=vtrr,
        vtnr=vtnr,
        substeps_sedi=substeps_sedi,
        ktop_sedi=ktop_sedi,
        rain_precip=diagnostics["rain_precip"],
        semi_sedi_flag=bool(semi_sedi_flag),
        branch_active=branch_active,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentP1Result(result_state, workspace, o_result.ncol, o_result.nz)


def _eulerian_sedimentation_species_recurrence_step_kernel(
    xr: torch.Tensor,
    vt: torch.Tensor,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    xten: torch.Tensor,
    limit_tensor: torch.Tensor,
    steps_tensor: torch.Tensor,
    ktop_tensor: torch.Tensor,
    active_step: torch.Tensor,
    precip: torch.Tensor,
    dt: float,
    precip_species_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xr, xten, precip_next = _sedimentation_species_tensor_active_step(
        xr,
        vt,
        dz1d,
        rho,
        xten,
        limit_tensor,
        steps_tensor,
        ktop_tensor,
        active_step,
        precip,
        dt,
        precip_species_index,
    )
    return xr, xten, precip_next if precip_next is not None else precip


@torch.compiler.nested_compile_region
def _eulerian_species_substep_region(carry, fixed, step, dt, precip_species_index):
    """One Eulerian substep (``_eulerian_sedimentation_species_recurrence_step_kernel``) as a nested compile region."""
    xr, xten, precip = carry
    vt, dz1d, rho, limit, steps, ktop = fixed
    return _eulerian_sedimentation_species_recurrence_step_kernel(xr, vt, dz1d, rho, xten, limit, steps, ktop,
                                                                  steps > step, precip, dt, precip_species_index)


def _eulerian_sedimentation_species_recurrence(
    xr: torch.Tensor,
    vt: torch.Tensor,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    xten: torch.Tensor,
    limit_tensor: torch.Tensor,
    steps_tensor: torch.Tensor,
    ktop_tensor: torch.Tensor,
    precip: torch.Tensor,
    sedimentation_substeps: int,
    dt: float,
    precip_species_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    carry, fixed = (xr, xten, precip), (vt, dz1d, rho, limit_tensor, steps_tensor, ktop_tensor)
    if _substep_region_applies(carry, fixed):
        return _substeps_in_region(_eulerian_species_substep_region, carry, fixed, 0, sedimentation_substeps, dt=dt,
                                   precip_species_index=precip_species_index)
    for step_index in range(sedimentation_substeps):
        active_step = steps_tensor > step_index
        step_args = (
            xr, vt, dz1d, rho, xten, limit_tensor, steps_tensor, ktop_tensor,
            active_step, precip, dt, precip_species_index,
        )
        xr, xten, precip = _eulerian_sedimentation_species_recurrence_step_kernel(*step_args)
    return xr, xten, precip


def _rain_semilagrangian_recurrence_update_step_kernel(
    dz1d: torch.Tensor,
    qr1d: torch.Tensor,
    nr1d_initial: torch.Tensor,
    rho: torch.Tensor,
    rhof: torch.Tensor,
    l_qr: torch.Tensor,
    rain_xr: torch.Tensor,
    nr1d: torch.Tensor,
    ilamr: torch.Tensor,
    mvd_r: torch.Tensor,
    rain_xten: torch.Tensor,
    rain_precip: torch.Tensor,
    rain_vt: torch.Tensor,
    sedimented: torch.Tensor,
    sedimented_tendencies: torch.Tensor,
    sedimented_precip: torch.Tensor,
    rain_zero_based_levels: torch.Tensor,
    rain_one_based_levels: torch.Tensor,
    step_active: torch.Tensor,
    branch_active_1d: torch.Tensor,
    dt: float,
    odt: float,
    rain_power: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rr, nr = rain_xr.unbind(dim=0)
    qrten, nrten = rain_xten.unbind(dim=0)
    vtrr, vtnr = rain_vt.unbind(dim=0)
    step_active_1d = step_active[:, 0] & branch_active_1d
    rr_next, nr_next = sedimented.unbind(dim=0)
    qrten_next, nrten_next = sedimented_tendencies.unbind(dim=0)
    rain_precip_next = sedimented_precip
    rr, nr = _masked_merge_components(step_active, (rr, nr), (rr_next, nr_next))
    qrten, nrten = _masked_merge_components(step_active, (qrten, nrten), (qrten_next, nrten_next))
    rain_precip = torch.where(step_active_1d, rain_precip_next, rain_precip)
    # The substep columns are rain columns (compacted tiers), where the rain lanes are no small share: no lane buffer.
    l_qr_next, _, nr1d_next, rr_check, nr_check, qrten_check, nrten_check, ilamr_check, mvd_r_check = _rain_check_and_update_kernel(
        rho,
        qr1d,
        nr1d_initial,
        qrten,
        nrten,
        dt,
        odt,
        rain_power,
        None,
        transported=(rr, nr),
    )
    l_qr = torch.where(step_active, l_qr_next, l_qr)
    # Moment bounds must not remove rain or restore a density floor into transport.
    rr_check = rr
    qrten_check = qrten
    rr, nr, nr1d, ilamr, mvd_r, qrten, nrten = _masked_merge_components(step_active, (rr, nr, nr1d, ilamr, mvd_r, qrten, nrten), (rr_check, nr_check, nr1d_next, ilamr_check, mvd_r_check, qrten_check, nrten_check))
    vtrr_next, vtnr_next, _, _ = _rain_fallspeed_zero_tail_kernel(
        rhof,
        rr,
        ilamr,
        dz1d,
        rain_zero_based_levels,
        rain_one_based_levels,
        dt,
        False,
    )
    vtrr, vtnr = _masked_merge_components(step_active, (vtrr, vtnr), (vtrr_next, vtnr_next))
    return (l_qr, _species_tensor(rr, nr), nr1d, ilamr, mvd_r, _species_tensor(qrten, nrten), rain_precip, _species_tensor(vtrr, vtnr))


_RAIN_SEMILAGRANGIAN_OUTPUTS = ("l_qr", "rr", "nr", "nr1d", "ilamr", "mvd_r", "qrten", "nrten", "rain_precip",
                                "vtrr", "vtnr")
_GRAUPEL_SEMILAGRANGIAN_OUTPUTS = ("l_qg", "rg", "ng", "rb", "idx_bg", "ilamg", "mvd_g", "qgten",
                                   "ngten", "qbten", "graupel_precip", "vtrg", "vtng")


def _rain_semilagrangian_member(
    qr1d: torch.Tensor,
    nr1d_initial: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    nr1d: torch.Tensor,
    ilamr: torch.Tensor,
    mvd_r: torch.Tensor,
    qrten: torch.Tensor,
    nrten: torch.Tensor,
    rain_precip: torch.Tensor,
    vtrr: torch.Tensor,
    vtnr: torch.Tensor,
    rain_limit_tensor: torch.Tensor,
    rain_zero_based_levels: torch.Tensor,
    rain_one_based_levels: torch.Tensor,
    substeps_sedi: torch.Tensor,
    branch_active: torch.Tensor,
    rain_power: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...]]:
    """Rain's per-column fields and its static operands for ``_semilagrangian_rain_graupel_recurrence``."""
    columns = dict(qr1d=qr1d, nr1d_initial=nr1d_initial, l_qr=l_qr, rr=rr, nr=nr, nr1d=nr1d, ilamr=ilamr,
                   mvd_r=mvd_r, qrten=qrten, nrten=nrten, rain_precip=rain_precip, vtrr=vtrr, vtnr=vtnr,
                   rain_limit=rain_limit_tensor, rain_steps=substeps_sedi, rain_active=branch_active)
    return columns, (rain_zero_based_levels, rain_one_based_levels, rain_power)


def _graupel_semilagrangian_member(
    qg1d: torch.Tensor,
    visco: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    rb: torch.Tensor,
    idx_bg: torch.Tensor,
    ilamg: torch.Tensor,
    mvd_g: torch.Tensor,
    qgten: torch.Tensor,
    ngten: torch.Tensor,
    qbten: torch.Tensor,
    graupel_precip: torch.Tensor,
    vtrg: torch.Tensor,
    vtng: torch.Tensor,
    graupel_limit_tensor: torch.Tensor,
    graupel_am_g_table: torch.Tensor,
    graupel_cgg_table: torch.Tensor,
    graupel_zero_based_levels: torch.Tensor,
    graupel_one_based_levels: torch.Tensor,
    substeps_sedi: torch.Tensor,
    branch_active: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...]]:
    """Graupel's per-column fields and its static operands for ``_semilagrangian_rain_graupel_recurrence``."""
    columns = dict(qg1d=qg1d, visco=visco, l_qg=l_qg, rg=rg, ng=ng, rb=rb, idx_bg=idx_bg, ilamg=ilamg,
                   mvd_g=mvd_g, qgten=qgten, ngten=ngten, qbten=qbten, graupel_precip=graupel_precip,
                   vtrg=vtrg, vtng=vtng, graupel_limit=graupel_limit_tensor, graupel_steps=substeps_sedi,
                   graupel_active=branch_active)
    return columns, (graupel_am_g_table, graupel_cgg_table, graupel_zero_based_levels, graupel_one_based_levels)


def _pack_species(*packed: torch.Tensor) -> torch.Tensor:
    """Species tensors of several kinds as one [species, ...] tensor (one kind: itself)."""
    if len(packed) == 1:
        return packed[0]
    return _species_tensor(*(component for kind in packed for component in kind.unbind(dim=0)))


def _semilagrangian_rain_graupel_recurrence(
    rain: tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...]] | None,
    graupel: tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...]] | None,
    *,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    rhof: torch.Tensor,
    bound: int,
    dt: float,
    odt: float,
    graupel_av_g_scale: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Rain and graupel semi-Lagrangian sedimentation (main.F90:592-690) in one substep loop.

    The source runs rain's substeps, then graupel's; the two loops share no state, so substep
    ``s`` of both runs here together. In the Fortran-ordered mode one
    ``semilagrangian_sedimentation`` evaluation per substep covers rain's two and graupel's three
    species, each with its own kind's substep count: every element sees the arithmetic of its
    own kind's call. ``zi`` (sequential sums of ``dz``) is formed once per call. Substeps run on
    one set of nested compaction tiers (kind ``rain_graupel``, or ``rain``/``graupel`` for one
    of them alone); a column needs substep ``s`` if either kind does, and a kind's own masks leave
    a column it does not need unchanged.

    Traced by ``torch.compile`` with ``SEDIMENTATION_SUBSTEP_REGION`` on (Fortran-ordered mode), each substep
    of a tier is one call of the nested compile region ``_semilagrangian_substep_region``, traced once per
    input shape and reused by every substep of that shape, unless a substep input carries reverse-mode AD
    (``_carries_reverse_ad``: then the substeps stay inline). The substep's arithmetic is the same in both forms.
    ``graupel_av_g_scale`` (a 0-d tensor; None: no op) multiplies graupel's fall-speed prefactor in each substep;
    it is a fixed operand of the substep.
    """
    kinds = tuple(name for name, member in (("rain", rain), ("graupel", graupel)) if member is not None)
    if not kinds:
        raise ValueError("semi-Lagrangian recurrence needs rain or graupel")
    columns = dict(dz1d=dz1d, rho=rho, rhof=rhof, zi=_semilagrangian_ordered_zi(dz1d))
    for member in (rain, graupel):
        if member is not None:
            columns.update(member[0])
    # Static operands, the same on every tier and substep.
    operands = {}
    if rain is not None:
        operands["rain_levels0"], operands["rain_levels1"], operands["rain_power"] = rain[1]
    if graupel is not None:
        (operands["graupel_am_g_table"], operands["graupel_cgg_table"], operands["graupel_levels0"],
         operands["graupel_levels1"]) = graupel[1]
        if graupel_av_g_scale is not None:
            operands["graupel_av_g_scale"] = graupel_av_g_scale
    return _semilagrangian_rain_graupel_tiers(columns, operands, kinds=kinds, bound=bound, dt=dt, odt=odt)


def _semilagrangian_rain_graupel_tiers(
    columns: dict[str, torch.Tensor],
    operands: dict[str, torch.Tensor],
    *,
    kinds: tuple[str, ...],
    bound: int,
    dt: float,
    odt: float,
) -> dict[str, torch.Tensor]:
    """The substeps of ``_semilagrangian_rain_graupel_recurrence`` on its compaction tiers."""
    species_counts = tuple(2 if name == "rain" else 3 for name in kinds)

    def need(c: dict[str, torch.Tensor], first: int) -> torch.Tensor:
        needed = None
        for name in kinds:
            kind_needs = c[f"{name}_active"][:, 0] & (c[f"{name}_steps"] > first)
            needed = kind_needs if needed is None else needed | kind_needs
        return needed

    def run(c: dict[str, torch.Tensor], first: int, stop: int) -> dict[str, torch.Tensor]:
        # carry: what a substep updates; fixed: what it reads only (per tier).
        carry = {}
        fixed = dict(operands, dz1d=c["dz1d"], rho=c["rho"], rhof=c["rhof"])
        if "rain" in kinds:
            carry.update(rain_xr=_species_tensor(c["rr"], c["nr"]), rain_xten=_species_tensor(c["qrten"], c["nrten"]),
                         rain_vt=_species_tensor(c["vtrr"], c["vtnr"]), rain_precip=c["rain_precip"],
                         **{n: c[n] for n in ("l_qr", "nr1d", "ilamr", "mvd_r")})
            fixed.update(qr1d=c["qr1d"], nr1d_initial=c["nr1d_initial"], rain_steps=c["rain_steps"],
                         rain_active_1d=c["rain_active"][:, 0])
        if "graupel" in kinds:
            carry.update(graupel_xr=_species_tensor(c["rg"], c["ng"], c["rb"]),
                         graupel_xten=_species_tensor(c["qgten"], c["ngten"], c["qbten"]),
                         graupel_vt=_species_tensor(c["vtrg"], c["vtng"], c["vtrg"]),
                         graupel_precip=c["graupel_precip"],
                         **{n: c[n] for n in ("l_qg", "idx_bg", "ilamg", "mvd_g")})
            fixed.update(qg1d=c["qg1d"], visco=c["visco"], graupel_steps=c["graupel_steps"],
                         graupel_active_1d=c["graupel_active"][:, 0])
        # Per-species substep counts and limits, fixed over the call.
        fixed["zi"] = c["zi"]
        fixed["steps_all"] = (c[f"{kinds[0]}_steps"] if len(kinds) == 1 else
                              _species_tensor(*(c[f"{name}_steps"] for name, count in zip(kinds, species_counts)
                                                for _ in range(count))))
        fixed["limit_all"] = _pack_species(*(c[f"{name}_limit"] for name in kinds))
        if SEDIMENTATION_SUBSTEP_REGION and torch.compiler.is_compiling() and not _carries_reverse_ad(carry, fixed):
            carry = _semilagrangian_rain_graupel_substeps_in_region(carry, fixed, first, stop, kinds=kinds, dt=dt,
                                                                    odt=odt)
        else:
            for step_index in range(first, stop):
                carry = _semilagrangian_rain_graupel_substep(carry, fixed, step_index, kinds=kinds,
                                                             dt=dt, odt=odt,
                                                             window_sources=SEMI_LAGRANGIAN_ORDERED_WINDOW_SOURCES)
        updated = {}
        if "rain" in kinds:
            rr, nr = carry["rain_xr"].unbind(dim=0)
            qrten, nrten = carry["rain_xten"].unbind(dim=0)
            vtrr, vtnr = carry["rain_vt"].unbind(dim=0)
            updated.update(l_qr=carry["l_qr"], rr=rr, nr=nr, nr1d=carry["nr1d"], ilamr=carry["ilamr"],
                           mvd_r=carry["mvd_r"], qrten=qrten, nrten=nrten, rain_precip=carry["rain_precip"],
                           vtrr=vtrr, vtnr=vtnr)
        if "graupel" in kinds:
            rg, ng, rb = carry["graupel_xr"].unbind(dim=0)
            qgten, ngten, qbten = carry["graupel_xten"].unbind(dim=0)
            vtrg, vtng, _ = carry["graupel_vt"].unbind(dim=0)
            updated.update(l_qg=carry["l_qg"], rg=rg, ng=ng, rb=rb, idx_bg=carry["idx_bg"], ilamg=carry["ilamg"],
                           mvd_g=carry["mvd_g"], qgten=qgten, ngten=ngten, qbten=qbten,
                           graupel_precip=carry["graupel_precip"], vtrg=vtrg, vtng=vtng)
        return updated

    return _sedimentation_substep_tiers(run, columns, kind="_".join(kinds), need=need, bound=bound,
                                        axes={"rain_limit": 1, "graupel_limit": 1})


def _semilagrangian_rain_graupel_substep(
    carry: dict[str, torch.Tensor],
    fixed: dict[str, Any],
    step_index: int | torch.Tensor,
    *,
    kinds: tuple[str, ...],
    dt: float,
    odt: float,
    window_sources: int | None,
    scalars: tuple[str, ...] = (),
    note_window_overflow: Callable[[torch.Tensor], Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Substep ``step_index`` of rain's and graupel's semi-Lagrangian loops (main.F90:592-690).

    ``window_sources`` is the static source window of the Fortran-ordered sums (``None``: unbounded), passed
    explicitly: a compiled region and the substep operator see the caller's value, never a module global read
    at run time (a global set by a context manager inside a traced caller is replayed around its graph).

    ``carry`` holds the fields a substep updates, ``fixed`` those it only reads (see
    ``_semilagrangian_rain_graupel_tiers``). ``step_index`` enters only through comparisons with
    the substep counts, so a 0-d integer tensor gives the same masks as the int. ``scalars`` names
    0-d entries of ``fixed`` passed with shape [1] (a compiled region guards a 0-d float input by
    reading its value); they are viewed back to 0-d here.
    """
    if scalars:
        fixed = {name: value.reshape(()) if name in scalars else value for name, value in fixed.items()}
    species_counts = tuple(2 if name == "rain" else 3 for name in kinds)
    dz1d, rho, rhof = fixed["dz1d"], fixed["rho"], fixed["rhof"]
    offsets = tuple(sum(species_counts[:index]) for index in range(len(kinds)))
    xr_all = _pack_species(*(carry[f"{name}_xr"] for name in kinds))
    xr_new, xten_new, precip_new = _semilagrangian_fortran_ordered_species_tensor(
        dz1d=dz1d,
        rho=rho,
        xr=xr_all,
        xten=_pack_species(*(carry[f"{name}_xten"] for name in kinds)),
        vt=_pack_species(*(carry[f"{name}_vt"] for name in kinds)),
        limit_tensor=_species_limit_tensor(fixed["limit_all"], reference=xr_all),
        precip=tuple(carry[f"{name}_precip"] for name in kinds),
        precip_species_index=offsets,
        steps_tensor=fixed["steps_all"],
        dt=float(dt),
        odt=float(odt),
        step_index=step_index,
        zi=fixed["zi"],
        window_sources=window_sources,
        note_window_overflow=note_window_overflow,
    )
    sedimented = {name: (xr_new[offset:offset + count], xten_new[offset:offset + count], precip)
                  for name, offset, count, precip in zip(kinds, offsets, species_counts, precip_new)}
    carry = dict(carry)
    if "rain" in kinds:
        rain_xr, rain_xten, rain_vt, rain_precip = (carry[f"rain_{n}"] for n in ("xr", "xten", "vt", "precip"))
        rain_sedimented, rain_sedimented_tendencies, rain_sedimented_precip = sedimented["rain"]
        rain_active_1d = fixed["rain_active_1d"]
        step_active = (rain_active_1d & (fixed["rain_steps"] > step_index))[:, None]
        l_qr, rain_xr, nr1d, ilamr, mvd_r, rain_xten, rain_precip, rain_vt = (
            _rain_semilagrangian_recurrence_update_step_kernel(
                dz1d,
                fixed["qr1d"],
                fixed["nr1d_initial"],
                rho,
                rhof,
                carry["l_qr"],
                rain_xr,
                carry["nr1d"],
                carry["ilamr"],
                carry["mvd_r"],
                rain_xten,
                rain_precip,
                rain_vt,
                rain_sedimented,
                rain_sedimented_tendencies,
                rain_sedimented_precip if rain_sedimented_precip is not None else rain_precip,
                fixed["rain_levels0"],
                fixed["rain_levels1"],
                step_active,
                rain_active_1d,
                dt,
                odt,
                fixed["rain_power"],
            )
        )
        carry.update(rain_xr=rain_xr, rain_xten=rain_xten, rain_vt=rain_vt, rain_precip=rain_precip, l_qr=l_qr,
                     nr1d=nr1d, ilamr=ilamr, mvd_r=mvd_r)
    if "graupel" in kinds:
        graupel_xr, graupel_xten, graupel_vt, graupel_precip = (
            carry[f"graupel_{n}"] for n in ("xr", "xten", "vt", "precip"))
        step_active, graupel_xr, graupel_xten, graupel_precip, _ = _graupel_semilagrangian_sediment_step(
            graupel_xr,
            graupel_xten,
            graupel_precip,
            *sedimented["graupel"],
            fixed["graupel_steps"],
            fixed["graupel_active_1d"],
            step_index,
        )
        l_qg, graupel_xr, idx_bg, ilamg, mvd_g, graupel_xten, graupel_precip, graupel_vt = (
            _graupel_semilagrangian_recurrence_step_single_kernel(dz1d, fixed["qg1d"], rho, rhof, carry["l_qg"], graupel_xr, carry["idx_bg"], carry["ilamg"], carry["mvd_g"], graupel_xten, graupel_precip, graupel_vt, fixed["graupel_cgg_table"], fixed["graupel_levels0"], fixed["graupel_levels1"], step_active, dt, odt, *((fixed["graupel_av_g_scale"],) if "graupel_av_g_scale" in fixed else ()))
        )
        carry.update(graupel_xr=graupel_xr, graupel_xten=graupel_xten, graupel_vt=graupel_vt,
                     graupel_precip=graupel_precip, l_qg=l_qg, idx_bg=idx_bg, ilamg=ilamg, mvd_g=mvd_g)
    return carry


def _carries_reverse_ad(*groups: dict[str, Any]) -> bool:
    """Whether a substep input carries reverse-mode AD: grad mode on and a tensor input requiring grad.

    Then the substeps stay inline in the traced graph instead of calling ``_semilagrangian_substep_region``. Under
    Inductor the reused region's compiled backward, inside the compiled TEMPO graph, gives NaN from finite inputs and
    bit-equal forward outputs (torch 2.15; x1.10242 cycle-2 columns: 5251 non-finite input gradients, none eager or
    with the region inline; ``aot_eager`` and the region compiled alone are finite). Inline, the compiled gradients
    equal eager's to 1.1e-16 of each field's maximum.
    """
    return torch.is_grad_enabled() and any(
        isinstance(value, torch.Tensor) and value.requires_grad for group in groups for value in group.values())


def _substep_region_applies(carry: tuple, fixed: tuple) -> bool:
    """Whether a flux-form recurrence's substeps run as calls of one nested compile region: while a graph is traced
    with ``SEDIMENTATION_SUBSTEP_REGION`` on, unless an input carries reverse-mode AD (``_carries_reverse_ad``)."""
    return (SEDIMENTATION_SUBSTEP_REGION and torch.compiler.is_compiling()
            and not _carries_reverse_ad(dict(enumerate(carry)), dict(enumerate(fixed))))


def _substeps_in_region(region: Callable, carry: tuple, fixed: tuple, first: int, stop: int, **static) -> tuple:
    """Substeps [first, stop) of a flux-form recurrence (snow, cloud), each one call of ``region``, whose body the
    graph holds once per input shape. The index is an element of one tensor and each fixed operand enters as its own
    copy, for the reasons ``_semilagrangian_rain_graupel_substeps_in_region`` gives."""
    index = torch.arange(first, stop, dtype=torch.int64, device=carry[0].device)
    fixed = tuple(value.clone() for value in fixed)
    for position in range(stop - first):
        carry = tuple(region(carry, fixed, index[position], **static))
    return carry


def _note_window_overflow(overflow: torch.Tensor) -> None:
    """Note the semi-Lagrangian source-window overflow condition in region ``tempo.window``."""
    note_overflow("tempo.window", overflow)


# Rain/graupel substeps as one nested compile region (``set_sedimentation_substep_region``).
# Off by default; apply_tempo turns it on when it compiles TEMPO.
SEDIMENTATION_SUBSTEP_REGION = False


def set_sedimentation_substep_region(enabled: bool) -> bool:
    """Run each traced rain/graupel semi-Lagrangian substep as one reused nested compile region; return the previous.

    While ``torch.compile`` traces the Fortran-ordered rain/graupel recurrence, each substep is one call of
    ``_semilagrangian_substep_region`` (``torch.compiler.nested_compile_region``): the enclosing graph stays one
    graph and holds the substep body once per input shape instead of once per substep. Eager calls, calls traced while
    it is off, and traced calls that carry reverse-mode AD (``_carries_reverse_ad``) keep the substeps in line.
    """
    global SEDIMENTATION_SUBSTEP_REGION
    if type(enabled) is not bool:
        raise TypeError("sedimentation substep region switch requires a bool")
    previous, SEDIMENTATION_SUBSTEP_REGION = SEDIMENTATION_SUBSTEP_REGION, enabled
    return previous


@torch.compiler.nested_compile_region
def _semilagrangian_substep_region(carry, fixed, step, kinds, dt, odt, window_sources):
    """One substep (``_semilagrangian_rain_graupel_substep``) as a nested compile region; returns the new carry's
    values in the order of ``carry``'s keys (the substep keeps them), then the window-overflow condition when the
    window is bounded. Dynamo reuses a region's trace for a later call with the same input metadata only when the
    region returns tensors in a tuple or list: a dict output is traced again at every call, and each single-use
    trace is inlined into the caller (torch 2.15). A reused region may not write its inputs in training, and the
    device overflow flag enters as one, so the caller notes the overflow. A region's outputs may not alias its
    inputs, so a carried field the substep leaves unchanged leaves as a copy (same values)."""
    noted = []
    out = _semilagrangian_rain_graupel_substep(carry, fixed, step, kinds=kinds, dt=dt, odt=odt,
                                               window_sources=window_sources, note_window_overflow=noted.append)
    inputs = {id(value) for value in (*carry.values(), *fixed.values())}
    return (*(out[name].clone() if id(out[name]) in inputs else out[name] for name in carry), *noted)


def _semilagrangian_rain_graupel_substeps_in_region(
    carry: dict[str, torch.Tensor],
    fixed: dict[str, Any],
    first: int,
    stop: int,
    *,
    kinds: tuple[str, ...],
    dt: float,
    odt: float,
) -> dict[str, torch.Tensor]:
    """Substeps [first, stop) of a tier, each one call of ``_semilagrangian_substep_region``.

    The window is read here, while the caller is traced (a global read inside the region would be replayed).
    The substep index is an element of one index tensor: a constant made per call (``torch.full``) is reused by
    the region's backward with the first call's value (torch 2.15). A region's inputs may not alias each other,
    and the tier's fixed operands share storage (rain's and graupel's level tables), so each enters as one copy
    per tier (same values).
    """
    window = SEMI_LAGRANGIAN_ORDERED_WINDOW_SOURCES
    steps = fixed["steps_all"]
    index = torch.arange(first, stop, dtype=steps.dtype, device=steps.device)
    fixed = {name: value.clone() for name, value in fixed.items()}
    for position in range(stop - first):
        values = _semilagrangian_substep_region(carry, fixed, index[position], kinds, dt, odt, window)
        for overflow in values[len(carry):]:
            _note_window_overflow(overflow)
        carry = dict(zip(carry, values, strict=False))  # the overflow conditions follow the carry's values
    return carry


def _graupel_semilagrangian_sediment_step(
    graupel_xr: torch.Tensor,
    graupel_xten: torch.Tensor,
    graupel_precip: torch.Tensor,
    sedimented: torch.Tensor,
    sedimented_tendencies: torch.Tensor,
    sedimented_precip: torch.Tensor | None,
    substeps_sedi: torch.Tensor,
    branch_active_1d: torch.Tensor,
    step_index: int | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Graupel's sedimented species where this substep is active (the semi-Lagrangian call is shared)."""
    step_active_1d = branch_active_1d & (substeps_sedi > step_index)
    step_active = step_active_1d[:, None]
    rg, ng, rb = graupel_xr.unbind(dim=0)
    qgten, ngten, qbten = graupel_xten.unbind(dim=0)
    rg_next, ng_next, rb_next = sedimented.unbind(dim=0)
    qgten_next, ngten_next, qbten_next = sedimented_tendencies.unbind(dim=0)
    graupel_precip_next = sedimented_precip if sedimented_precip is not None else graupel_precip
    rg, ng, rb = _masked_merge_components(step_active, (rg, ng, rb), (rg_next, ng_next, rb_next))
    qgten, ngten, qbten = _masked_merge_components(step_active, (qgten, ngten, qbten), (qgten_next, ngten_next, qbten_next))
    graupel_precip = torch.where(step_active_1d, graupel_precip_next, graupel_precip)
    return step_active, _species_tensor(rg, ng, rb), _species_tensor(qgten, ngten, qbten), graupel_precip, step_active_1d


def _graupel_semilagrangian_recurrence_step_single_kernel(
    dz1d: torch.Tensor,
    qg1d: torch.Tensor,
    rho: torch.Tensor,
    rhof: torch.Tensor,
    l_qg: torch.Tensor,
    graupel_xr: torch.Tensor,
    idx_bg: torch.Tensor,
    ilamg: torch.Tensor,
    mvd_g: torch.Tensor,
    graupel_xten: torch.Tensor,
    graupel_precip: torch.Tensor,
    graupel_vt: torch.Tensor,
    graupel_cgg_table: torch.Tensor,
    graupel_zero_based_levels: torch.Tensor,
    graupel_one_based_levels: torch.Tensor,
    step_active: torch.Tensor,
    dt: float,
    odt: float,
    av_g_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vtrg, vtng, _ = graupel_vt.unbind(dim=0)
    rg, ng, rb = graupel_xr.unbind(dim=0)
    qgten, ngten, qbten = graupel_xten.unbind(dim=0)
    graupel_values = _graupel_check_and_update_single_kernel(
        rho,
        qg1d,
        qgten,
        ngten,
        qbten,
        dt,
        odt,
    )
    (
        l_qg_next,
        _,
        rg_check,
        ng_check,
        rb_check,
        idx_check,
        qgten_check,
        ngten_check,
        qbten_check,
        ilamg_check,
        mvd_g_check,
    ) = graupel_values
    l_qg = torch.where(step_active, l_qg_next, l_qg)
    idx_bg = torch.where(step_active, idx_check, idx_bg)
    rg_check, qgten_check = rg, qgten
    rg, ng, rb, ilamg, mvd_g, qgten, ngten, qbten = _masked_merge_components(step_active, (rg, ng, rb, ilamg, mvd_g, qgten, ngten, qbten), (rg_check, ng_check, rb_check, ilamg_check, mvd_g_check, qgten_check, ngten_check, qbten_check))
    vtrg_next, vtng_next, _, _ = _graupel_fallspeed_single_zero_tail_kernel(
        rhof,
        rg,
        rb,
        idx_bg,
        ilamg,
        dz1d,
        graupel_cgg_table,
        graupel_zero_based_levels,
        graupel_one_based_levels,
        dt,
        False,
        av_g_scale,
    )
    vtrg, vtng = _masked_merge_components(step_active, (vtrg, vtng), (vtrg_next, vtng_next))
    return (l_qg, _species_tensor(rg, ng, rb), idx_bg, ilamg, mvd_g, _species_tensor(qgten, ngten, qbten), graupel_precip, _species_tensor(vtrg, vtng, vtrg))


def _snow_sedimentation_recurrence_step_kernel(rs: torch.Tensor, vtrs: torch.Tensor, dz1d: torch.Tensor, rho: torch.Tensor, qsten: torch.Tensor, snow_liquid_equiv_precip: torch.Tensor, snow_limit_tensor: torch.Tensor, snow_steps: torch.Tensor, snow_ktop: torch.Tensor, active_step: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rs, qsten, precip_next = _sedimentation_tensor_active_step(rs, vtrs, dz1d, rho, qsten, snow_limit_tensor, snow_steps, snow_ktop, active_step, snow_liquid_equiv_precip, dt, None)
    return rs, qsten, precip_next if precip_next is not None else snow_liquid_equiv_precip


@torch.compiler.nested_compile_region
def _snow_substep_region(carry, fixed, step, dt):
    """One snow substep (``_snow_sedimentation_recurrence_step_kernel``) as a nested compile region."""
    rs, qsten, precip = carry
    vtrs, dz1d, rho, limit, steps, ktop = fixed
    return _snow_sedimentation_recurrence_step_kernel(rs, vtrs, dz1d, rho, qsten, precip, limit, steps, ktop,
                                                      steps > step, dt)


def _snow_sedimentation_recurrence(rs: torch.Tensor, vtrs: torch.Tensor, dz1d: torch.Tensor, rho: torch.Tensor, qsten: torch.Tensor, snow_liquid_equiv_precip: torch.Tensor, snow_limit_tensor: torch.Tensor, snow_steps: torch.Tensor, snow_ktop: torch.Tensor, snow_sedimentation_substeps: int, dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    columns = dict(rs=rs, vtrs=vtrs, dz1d=dz1d, rho=rho, qsten=qsten, precip=snow_liquid_equiv_precip,
                   steps=snow_steps, ktop=snow_ktop)

    def run(c: dict[str, torch.Tensor], first: int, stop: int) -> dict[str, torch.Tensor]:
        rs, qsten, snow_liquid_equiv_precip = c["rs"], c["qsten"], c["precip"]
        snow_steps = c["steps"]
        carry, fixed = (rs, qsten, snow_liquid_equiv_precip), (c["vtrs"], c["dz1d"], c["rho"], snow_limit_tensor,
                                                               snow_steps, c["ktop"])
        if _substep_region_applies(carry, fixed):
            return dict(zip(("rs", "qsten", "precip"), _substeps_in_region(
                _snow_substep_region, carry, fixed, first, stop, dt=dt), strict=True))
        for step_index in range(first, stop):
            active_step = snow_steps > step_index
            step_args = (
                rs, c["vtrs"], c["dz1d"], c["rho"], qsten, snow_liquid_equiv_precip,
                snow_limit_tensor, snow_steps, c["ktop"], active_step, dt,
            )
            rs, qsten, snow_liquid_equiv_precip = _snow_sedimentation_recurrence_step_kernel(*step_args)
        return dict(rs=rs, qsten=qsten, precip=snow_liquid_equiv_precip)

    out = _sedimentation_substep_tiers(run, columns, kind="snow", need=lambda c, first: c["steps"] > first,
                                       bound=snow_sedimentation_substeps)
    return (out["rs"], out["qsten"], out["precip"])


def _p2_rain_setup(
    o_result: TorchSegmentOResult,
    input_state: Mapping[str, torch.Tensor],
    *,
    semi_sedi_flag: bool,
    dt: float,
) -> dict[str, Any]:
    """Segment P2 before its recurrence: rain fall speeds, substep counts and recurrence inputs."""
    tend = dict(o_result.workspace.tend)
    tendencies = dict(o_result.workspace.tendencies)
    diagnostics = dict(o_result.workspace.diagnostics)
    fallspeeds = dict(o_result.workspace.fallspeeds)
    l_qr = o_result.workspace.l_qr
    rr = torch.where(l_qr, o_result.workspace.rr, 0.0) if semi_sedi_flag else o_result.workspace.rr
    nr = o_result.workspace.nr
    nr1d = o_result.workspace.nr1d
    ilamr = o_result.workspace.ilamr
    mvd_r = o_result.workspace.mvd_r
    vtrr = fallspeeds["vtrr"]
    vtnr = fallspeeds["vtnr"]
    substeps_sedi = torch.ones((o_result.ncol,), dtype=torch.int64, device=rr.device)
    ktop_sedi = torch.ones((o_result.ncol,), dtype=torch.int64, device=rr.device)
    branch_active = _column_activity(l_qr)
    member = None

    if semi_sedi_flag:
        vtrr, vtnr, substeps_initial, ktop_sedi = rain_fallspeed_tensor(
            rhof=o_result.workspace.thermo["rhof"],
            rr=rr,
            ilamr=ilamr,
            dz1d=input_state["dz"],
            vt=vtrr,
            vtn=vtnr,
            dt=dt,
        )
        substeps_sedi = torch.clamp_min(
            torch.trunc(substeps_initial.to(dtype=rr.dtype) / _scalar(constants.SEMI_SEDI_FACTOR, rr)).to(torch.int64)
            + 1,
            1,
        )
        rain_xr_reference = _species_tensor(rr, nr)
        member = _rain_semilagrangian_member(
            input_state["qr"],
            input_state["nr"],
            l_qr,
            rr,
            nr,
            nr1d,
            ilamr,
            mvd_r,
            tendencies["qrten"],
            tendencies["nrten"],
            diagnostics["rain_precip"],
            vtrr,
            vtnr,
            _species_limit_tensor((0.0, constants.R2), reference=rain_xr_reference),
            _int_arange(0, rr.shape[1], rr)[None, :],
            _int_arange(1, rr.shape[1] + 1, rr)[None, :],
            substeps_sedi,
            branch_active,
            _tensor(constants.BM_R, rr),
        )
    return dict(tend=tend, tendencies=tendencies, diagnostics=diagnostics, fallspeeds=fallspeeds, l_qr=l_qr, rr=rr,
                nr=nr, nr1d=nr1d, ilamr=ilamr, mvd_r=mvd_r, vtrr=vtrr, vtnr=vtnr, substeps_sedi=substeps_sedi,
                ktop_sedi=ktop_sedi, branch_active=branch_active, member=member)


def _p2_rain_finish(
    o_result: TorchSegmentOResult,
    result_state: dict[str, torch.Tensor],
    p2: dict[str, Any],
    out: Mapping[str, torch.Tensor] | None,
    *,
    sedimentation_substeps: int,
    semi_sedi_flag: bool,
    dt: float,
    odt: float,
) -> TorchSegmentP2Result:
    """Segment P2 after its recurrence (``out``: the recurrence's rain outputs, None without it)."""
    tendencies, diagnostics = p2["tendencies"], p2["diagnostics"]
    l_qr, rr, nr, nr1d, ilamr, mvd_r, vtrr, vtnr = (
        p2[n] for n in ("l_qr", "rr", "nr", "nr1d", "ilamr", "mvd_r", "vtrr", "vtnr"))
    if out is not None:
        (l_qr, rr, nr, nr1d, ilamr, mvd_r, tendencies["qrten"], tendencies["nrten"], diagnostics["rain_precip"],
         vtrr, vtnr) = (out[n] for n in _RAIN_SEMILAGRANGIAN_OUTPUTS)
        _record_sedimentation_substep_overflow(diagnostics, p2["substeps_sedi"], sedimentation_substeps,
                                               p2["branch_active"], region=SEDIMENTATION_BOUND_RAIN_GRAUPEL)

    fallspeeds = {**p2["fallspeeds"], "vtrr": vtrr, "vtnr": vtnr}
    tend_work, tend_views = _contiguous_tend_work_tensor(p2["tend"])
    workspace = TorchSegmentP2Workspace(
        base=o_result.workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=diagnostics,
        fallspeeds=fallspeeds,
        l_qr=l_qr,
        rr=rr,
        nr=nr,
        nr1d=nr1d,
        ilamr=ilamr,
        mvd_r=mvd_r,
        vtrr=vtrr,
        vtnr=vtnr,
        substeps_sedi=p2["substeps_sedi"],
        ktop_sedi=p2["ktop_sedi"],
        rain_precip=diagnostics["rain_precip"],
        semi_sedi_flag=bool(semi_sedi_flag),
        branch_active=p2["branch_active"],
        dt=dt,
        odt=odt,
    )
    return TorchSegmentP2Result(result_state, workspace, o_result.ncol, o_result.nz)


def run_p3(
    state: Mapping[str, torch.Tensor] | TorchSegmentP1Result,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = False,
    max_sedimentation_substeps: int | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> TorchSegmentP3Result:
    if max_sedimentation_substeps is not None and max_sedimentation_substeps < 1:
        raise ValueError("Segment P3 max_sedimentation_substeps must be positive")
    p1_result = _segment_p1_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )
    input_state = p1_result.state
    result_state = dict(input_state)
    resolved_dt = p1_result.workspace.dt if dt is None else float(dt)
    if resolved_dt == 0.0:
        raise ZeroDivisionError("Segment P3 dt must be nonzero")
    sedimentation_substeps = _default_sedimentation_substeps(
        dt=resolved_dt,
        semi_sedi_flag=semi_sedi_flag,
        override=max_sedimentation_substeps,
    )
    odt = 1.0 / resolved_dt

    o_workspace = p1_result.workspace.base
    tend = dict(p1_result.workspace.tend)
    tendencies = dict(p1_result.workspace.tendencies)
    diagnostics = dict(p1_result.workspace.diagnostics)
    fallspeeds = dict(p1_result.workspace.fallspeeds)
    rg = o_workspace.rg
    ng = o_workspace.ng
    rb = o_workspace.rb
    vtrg = fallspeeds["vtrg"]
    vtng = fallspeeds["vtng"]
    substeps_sedi = torch.ones((p1_result.ncol,), dtype=torch.int64, device=rg.device)
    ktop_sedi = torch.ones((p1_result.ncol,), dtype=torch.int64, device=rg.device)
    branch_active = _column_activity(o_workspace.l_qg)

    if not semi_sedi_flag:
        vtrg, vtng, substeps_sedi, ktop_sedi = graupel_fallspeed_tensor(
            rhof=o_workspace.thermo["rhof"],
            rg=rg,
            rb=rb,
            idx=o_workspace.idx_bg,
            ilamg=o_workspace.ilamg,
            dz1d=input_state["dz"],
            vt=vtrg,
            vtn=vtng,
            dt=resolved_dt,
            av_g_scale=av_g_scale,
        )
        volume_limit = constants.METERS3_TO_LITERS * constants.R1 / constants.RHO_G[constants.NRHG - 1]
        graupel_xr = _species_tensor(rg, ng, rb)
        graupel_vt = _species_tensor(vtrg[:, : rg.shape[1]], vtng[:, : ng.shape[1]], vtrg[:, : rb.shape[1]])
        graupel_xten = _species_tensor(tendencies["qgten"], tendencies["ngten"], tendencies["qbten"])
        graupel_precip = diagnostics["graupel_liquid_equiv_precip"]
        graupel_xr, graupel_xten, graupel_precip = _eulerian_sedimentation_species_recurrence(graupel_xr, graupel_vt, input_state["dz"], o_workspace.rho, graupel_xten, _species_limit_tensor((constants.R1, constants.R2, volume_limit), reference=graupel_xr), _sedimentation_steps_tensor(substeps_sedi, graupel_xr), _sedimentation_steps_tensor(ktop_sedi, graupel_xr), graupel_precip, sedimentation_substeps, resolved_dt, 0)
        rg, ng, rb = graupel_xr.unbind(dim=0)
        tendencies["qgten"], tendencies["ngten"], tendencies["qbten"] = graupel_xten.unbind(dim=0)
        diagnostics["graupel_liquid_equiv_precip"] = graupel_precip
        _record_sedimentation_substep_overflow(diagnostics, substeps_sedi, sedimentation_substeps, branch_active,
                                               region=SEDIMENTATION_BOUND_RAIN_GRAUPEL)

    fallspeeds = {**fallspeeds, "vtrg": vtrg, "vtng": vtng}
    tend_work, tend_views = _contiguous_tend_work_tensor(tend)
    workspace = TorchSegmentP3Workspace(
        base=p1_result.workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=diagnostics,
        fallspeeds=fallspeeds,
        rg=rg,
        ng=ng,
        rb=rb,
        vtrg=vtrg,
        vtng=vtng,
        substeps_sedi=substeps_sedi,
        ktop_sedi=ktop_sedi,
        graupel_liquid_equiv_precip=diagnostics["graupel_liquid_equiv_precip"],
        semi_sedi_flag=bool(semi_sedi_flag),
        branch_active=branch_active,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentP3Result(result_state, workspace, p1_result.ncol, p1_result.nz)


def run_p2_p4(
    state: Mapping[str, torch.Tensor] | TorchSegmentOResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    max_sedimentation_substeps: int | None = None,
    av_g_scale: torch.Tensor | None = None,
) -> TorchSegmentP4Result:
    """Segments P2 and P4 (semi-Lagrangian rain, then graupel) with one shared substep loop.

    Rain and graupel sediment in one ``_semilagrangian_rain_graupel_recurrence`` (the source's two
    loops share no state, main.F90:592-690).
    """
    if max_sedimentation_substeps is not None and max_sedimentation_substeps < 1:
        raise ValueError("Segment P2/P4 max_sedimentation_substeps must be positive")
    o_result = _segment_o_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
    )
    input_state = o_result.state
    p2_state = dict(input_state)
    resolved_dt = o_result.workspace.dt if dt is None else float(dt)
    if resolved_dt == 0.0:
        raise ZeroDivisionError("Segment P2/P4 dt must be nonzero")
    sedimentation_substeps = _default_sedimentation_substeps(
        dt=resolved_dt,
        semi_sedi_flag=True,
        override=max_sedimentation_substeps,
    )
    odt = 1.0 / resolved_dt
    p2 = _p2_rain_setup(o_result, input_state, semi_sedi_flag=True, dt=resolved_dt)
    # Graupel reads none of P2's rain updates: its setup reads the P2 mappings before them.
    p4 = _p4_graupel_setup(o_result.workspace, {name: p2[name] for name in _P_MAPPINGS}, input_state,
                           semi_sedi_flag=True, dt=resolved_dt, ncol=o_result.ncol, av_g_scale=av_g_scale)
    out = _semilagrangian_rain_graupel_recurrence(
        p2["member"], p4["member"], dz1d=input_state["dz"], rho=o_result.workspace.rho,
        rhof=o_result.workspace.thermo["rhof"], bound=sedimentation_substeps, dt=resolved_dt, odt=odt,
        graupel_av_g_scale=av_g_scale)
    p2_result = _p2_rain_finish(o_result, p2_state, p2, out, sedimentation_substeps=sedimentation_substeps,
                                semi_sedi_flag=True, dt=resolved_dt, odt=odt)
    # P4's mappings start from P2's (with its rain updates), as the source's graupel loop follows the rain loop;
    # rain updated none of the graupel entries its setup read.
    p4 = {**p4, **{name: dict(value)
                   for name, value in _p_mappings(p2_result.workspace).items()}}
    p4_state = dict(p2_result.state)
    return _p4_graupel_finish(p2_result, p4_state, p4, out, sedimentation_substeps=sedimentation_substeps,
                              semi_sedi_flag=True, dt=resolved_dt, odt=odt)


_P_MAPPINGS = ("tend", "tendencies", "diagnostics", "fallspeeds")


def _p_mappings(workspace: Any) -> dict[str, Mapping[str, torch.Tensor]]:
    return {name: getattr(workspace, name) for name in _P_MAPPINGS}


def _p4_graupel_setup(
    o_workspace: TorchSegmentOWorkspace,
    p2_mappings: Mapping[str, Mapping[str, torch.Tensor]],
    input_state: Mapping[str, torch.Tensor],
    *,
    semi_sedi_flag: bool,
    dt: float,
    ncol: int,
    av_g_scale: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Segment P4 before its recurrence: graupel fall speeds, substep counts and recurrence inputs."""
    tend = dict(p2_mappings["tend"])
    tendencies = dict(p2_mappings["tendencies"])
    diagnostics = dict(p2_mappings["diagnostics"])
    fallspeeds = dict(p2_mappings["fallspeeds"])
    l_qg = o_workspace.l_qg
    rg = torch.where(l_qg, o_workspace.rg, 0.0) if semi_sedi_flag else o_workspace.rg
    ng = o_workspace.ng
    rb = o_workspace.rb
    idx_bg = o_workspace.idx_bg
    ilamg = o_workspace.ilamg
    mvd_g = o_workspace.mvd_g
    vtrg = fallspeeds["vtrg"]
    vtng = fallspeeds["vtng"]
    substeps_sedi = torch.ones((ncol,), dtype=torch.int64, device=rg.device)
    ktop_sedi = torch.ones((ncol,), dtype=torch.int64, device=rg.device)
    branch_active = _column_activity(l_qg)
    member = None

    if semi_sedi_flag:
        vtrg, vtng, substeps_initial, ktop_sedi = graupel_fallspeed_tensor(
            rhof=o_workspace.thermo["rhof"],
            rg=rg,
            rb=rb,
            idx=idx_bg,
            ilamg=ilamg,
            dz1d=input_state["dz"],
            vt=vtrg,
            vtn=vtng,
            dt=dt,
            av_g_scale=av_g_scale,
        )
        substeps_sedi = torch.clamp_min(
            torch.trunc(substeps_initial.to(dtype=rg.dtype) / _scalar(constants.SEMI_SEDI_FACTOR, rg)).to(torch.int64)
            + 1,
            1,
        )
        volume_limit = constants.METERS3_TO_LITERS * constants.R1 / constants.RHO_G[constants.NRHG - 1]
        graupel_xr_reference = _species_tensor(rg, ng, rb)
        member = _graupel_semilagrangian_member(
            input_state["qg"],
            o_workspace.thermo["visco"],
            l_qg,
            rg,
            ng,
            rb,
            idx_bg,
            ilamg,
            mvd_g,
            tendencies["qgten"],
            tendencies["ngten"],
            tendencies["qbten"],
            diagnostics["graupel_liquid_equiv_precip"],
            vtrg,
            vtng,
            _species_limit_tensor((0.0, constants.R2, volume_limit), reference=graupel_xr_reference),
            _static("GRAUPEL_AM_G", rg),
            _static("GRAUPEL_CGG", rg),
            _int_arange(0, rg.shape[1], rg)[None, :],
            _int_arange(1, rg.shape[1] + 1, rg)[None, :],
            substeps_sedi,
            branch_active,
        )
    return dict(tend=tend, tendencies=tendencies, diagnostics=diagnostics, fallspeeds=fallspeeds, l_qg=l_qg, rg=rg,
                ng=ng, rb=rb, idx_bg=idx_bg, ilamg=ilamg, mvd_g=mvd_g, vtrg=vtrg, vtng=vtng,
                substeps_sedi=substeps_sedi, ktop_sedi=ktop_sedi, branch_active=branch_active, member=member)


def _p4_graupel_finish(
    p2_result: TorchSegmentP2Result,
    result_state: dict[str, torch.Tensor],
    p4: dict[str, Any],
    out: Mapping[str, torch.Tensor] | None,
    *,
    sedimentation_substeps: int,
    semi_sedi_flag: bool,
    dt: float,
    odt: float,
) -> TorchSegmentP4Result:
    """Segment P4 after its recurrence (``out``: the recurrence's graupel outputs, None without it)."""
    tendencies, diagnostics = p4["tendencies"], p4["diagnostics"]
    l_qg, rg, ng, rb, idx_bg, ilamg, mvd_g, vtrg, vtng = (
        p4[n] for n in ("l_qg", "rg", "ng", "rb", "idx_bg", "ilamg", "mvd_g", "vtrg", "vtng"))
    if out is not None:
        (l_qg, rg, ng, rb, idx_bg, ilamg, mvd_g, tendencies["qgten"], tendencies["ngten"],
         tendencies["qbten"], diagnostics["graupel_liquid_equiv_precip"], vtrg, vtng) = (
            out[n] for n in _GRAUPEL_SEMILAGRANGIAN_OUTPUTS)
        _record_sedimentation_substep_overflow(diagnostics, p4["substeps_sedi"], sedimentation_substeps,
                                               p4["branch_active"], region=SEDIMENTATION_BOUND_RAIN_GRAUPEL)

    fallspeeds = {**p4["fallspeeds"], "vtrg": vtrg, "vtng": vtng}
    tend_work, tend_views = _contiguous_tend_work_tensor(p4["tend"])
    workspace = TorchSegmentP4Workspace(
        base=p2_result.workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=diagnostics,
        fallspeeds=fallspeeds,
        l_qg=l_qg,
        rg=rg,
        ng=ng,
        rb=rb,
        idx_bg=idx_bg,
        ilamg=ilamg,
        mvd_g=mvd_g,
        vtrg=vtrg,
        vtng=vtng,
        substeps_sedi=p4["substeps_sedi"],
        ktop_sedi=p4["ktop_sedi"],
        graupel_liquid_equiv_precip=diagnostics["graupel_liquid_equiv_precip"],
        semi_sedi_flag=bool(semi_sedi_flag),
        branch_active=p4["branch_active"],
        dt=dt,
        odt=odt,
    )
    return TorchSegmentP4Result(result_state, workspace, p2_result.ncol, p2_result.nz)


def run_p5(
    state: Mapping[str, torch.Tensor] | TorchSegmentP3Result | TorchSegmentP4Result,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = False,
    max_sedimentation_substeps: int | None = None,
    max_snow_sedimentation_substeps: int | None = None,
    max_cloud_sedimentation_substeps: int = DEFAULT_CLOUD_SEDIMENTATION_SUBSTEPS,
    compact_base: bool = False,
    av_s_scale: torch.Tensor | None = None,
) -> TorchSegmentP5Result:
    if max_sedimentation_substeps is not None and max_sedimentation_substeps < 1:
        raise ValueError("Segment P5 max_sedimentation_substeps must be positive")
    if max_snow_sedimentation_substeps is not None and max_snow_sedimentation_substeps < 1:
        raise ValueError("Segment P5 max_snow_sedimentation_substeps must be positive")
    if max_cloud_sedimentation_substeps < 1:
        raise ValueError("Segment P5 max_cloud_sedimentation_substeps must be positive")
    upstream_result = (
        _segment_p4_result(
            state,
            dt=dt,
            is_first_step=is_first_step,
            tables=tables,
            turn_off_micro=turn_off_micro,
            cloud_condensation=cloud_condensation,
            max_sedimentation_substeps=max_sedimentation_substeps,
        )
        if semi_sedi_flag
        else _segment_p3_result(
            state,
            dt=dt,
            is_first_step=is_first_step,
            tables=tables,
            turn_off_micro=turn_off_micro,
            cloud_condensation=cloud_condensation,
            semi_sedi_flag=False,
            max_sedimentation_substeps=max_sedimentation_substeps,
        )
    )
    input_state = upstream_result.state
    ncol = upstream_result.ncol
    nz = upstream_result.nz
    upstream_workspace = upstream_result.workspace
    result_state = dict(input_state)
    resolved_dt = upstream_workspace.dt if dt is None else float(dt)
    if resolved_dt == 0.0:
        raise ZeroDivisionError("Segment P5 dt must be nonzero")
    sedimentation_substeps = _default_sedimentation_substeps(
        dt=resolved_dt,
        semi_sedi_flag=semi_sedi_flag,
        override=max_sedimentation_substeps,
    )
    snow_sedimentation_substeps = _default_snow_sedimentation_substeps(
        semi_sedi_flag=semi_sedi_flag,
        branch_cap=sedimentation_substeps,
        override=max_sedimentation_substeps,
        snow_cap=max_snow_sedimentation_substeps,
    )
    odt = 1.0 / resolved_dt

    if semi_sedi_flag:
        rain_workspace = upstream_workspace.base
        o_workspace = rain_workspace.base
    else:
        rain_workspace = upstream_workspace.base
        o_workspace = rain_workspace.base
    q_active_columns = None
    if compact_base:
        q_active_columns = _active_columns_from_o_workspace(o_workspace)

    tend = dict(upstream_workspace.tend)
    tendencies = dict(upstream_workspace.tendencies)
    diagnostics = dict(upstream_workspace.diagnostics)
    fallspeeds = dict(upstream_workspace.fallspeeds)

    l_qs = o_workspace.l_qs
    rs = o_workspace.rs
    l_qi = o_workspace.l_qi
    ri = o_workspace.ri
    ni = o_workspace.ni
    ilami = o_workspace.ilami
    l_qc = o_workspace.l_qc
    rc = o_workspace.rc
    nc = o_workspace.nc
    ilamc = o_workspace.ilamc
    o_temp = o_workspace.temp
    o_qv = o_workspace.qv
    o_rho = o_workspace.rho
    o_thermo = o_workspace.thermo
    o_snow_moments = o_workspace.snow_moments
    o_ncsave = o_workspace.ncsave
    # Keep the workspace local: a generator capture makes its later deletion
    # DELETE_DEREF bytecode, which the shared Torch compiler cannot trace.
    sedimentation_names = ("qcten", "qrten", "qiten", "qsten", "qgten")
    sedimentation_entry = (o_workspace.tendencies["qcten"], o_workspace.tendencies["qrten"],
        o_workspace.tendencies["qiten"], o_workspace.tendencies["qsten"], o_workspace.tendencies["qgten"])
    rain_rr = rain_workspace.rr
    rain_vtrr = rain_workspace.vtrr
    vtboost = o_workspace.vtboost
    base_workspace = None if compact_base else upstream_workspace
    if compact_base:
        del upstream_result, upstream_workspace, rain_workspace, o_workspace
    vtrs = fallspeeds["vtrs"]
    vtri = fallspeeds["vtri"]
    vtni = fallspeeds["vtni"]
    vtrc = fallspeeds["vtrc"]
    vtnc = fallspeeds["vtnc"]

    vtrs, snow_steps, snow_ktop = snow_fallspeed_tensor(
        rhof=o_thermo["rhof"],
        rs=rs,
        prr_sml=tend["prr_sml"],
        smob=o_snow_moments["smob"],
        smoc=o_snow_moments["smoc"],
        rr=rain_rr,
        vtrr=rain_vtrr,
        dz1d=input_state["dz"],
        vt=vtrs,
        vtboost=vtboost,
        dt=resolved_dt,
        av_s_scale=av_s_scale,
    )
    rs, tendencies["qsten"], diagnostics["snow_liquid_equiv_precip"] = _snow_sedimentation_recurrence(rs, vtrs, input_state["dz"], o_rho, tendencies["qsten"], diagnostics["snow_liquid_equiv_precip"], _limit_like(constants.R1, rs), snow_steps, snow_ktop, snow_sedimentation_substeps, resolved_dt)
    _record_sedimentation_substep_overflow(diagnostics, snow_steps, snow_sedimentation_substeps, _column_activity(l_qs),
                                           region=SEDIMENTATION_BOUND_SNOW)

    vtri, vtni, ice_steps, ice_ktop = ice_fallspeed_tensor(
        rhof=o_thermo["rhof"],
        ri=ri,
        ilami=ilami,
        dz1d=input_state["dz"],
        vt=vtri,
        vtn=vtni,
        dt=resolved_dt,
    )
    vtrc, vtnc, cloud_ktop = cloud_fallspeed_tensor(
        rhof=o_thermo["rhof"],
        w1d=input_state["w"],
        rc=rc,
        nc=nc,
        ilamc=ilamc,
        dz1d=input_state["dz"],
        vt=vtrc,
        vtn=vtnc,
    )
    ri, ni, tendencies["qiten"], tendencies["niten"], diagnostics["ice_liquid_equiv_precip"] = (
        _sedimentation_pair_components_active_step(
            ri, ni, vtri, vtni, input_state["dz"], o_rho,
            tendencies["qiten"], tendencies["niten"], ice_steps, ice_ktop,
            diagnostics["ice_liquid_equiv_precip"], resolved_dt, constants.R1, constants.R2))
    # Coefficient floors are not falling cloud mass. The same explicit recurrence
    # needs CFL substeps at long physics timesteps, even for slow fog settling.
    rc = torch.where(l_qc, rc, 0.0)
    cloud_steps = _cloud_sedimentation_steps(vtrc, vtnc, input_state["dz"], resolved_dt)
    rc, nc, tendencies["qcten"], tendencies["ncten"], diagnostics["cloud_precip"] = (
        _cloud_sedimentation_recurrence(
            rc, nc, vtrc, vtnc, input_state["dz"], o_rho,
            tendencies["qcten"], tendencies["ncten"], cloud_steps, cloud_ktop,
            diagnostics["cloud_precip"], max_cloud_sedimentation_substeps, resolved_dt))
    _record_sedimentation_substep_overflow(diagnostics, cloud_steps, max_cloud_sedimentation_substeps,
                                           _column_activity(l_qc), region=SEDIMENTATION_BOUND_CLOUD)

    sedimentation_tendency = tendencies[sedimentation_names[0]] - sedimentation_entry[0]
    for name, before in zip(sedimentation_names[1:], sedimentation_entry[1:], strict=True):
        sedimentation_tendency = sedimentation_tendency + (tendencies[name] - before)
    heat_mass_scale = (input_state["terminal_heat_mass_scale"] if "terminal_heat_mass_scale" in input_state
                       else 1.0 + input_state["qv"])
    inverse = 1.0 / (_scalar(constants.CP, o_temp) * heat_mass_scale)
    tendencies["tten"] = tendencies["tten"] + sedimentation_gravity_heating(
        sedimentation_tendency, o_rho, input_state["dz"], inverse)
    # Constant-kappa condensates carry no sensible heat: only frozen mass carries its reference energy.
    diagnostics["precipitation_enthalpy"] = -FUSION_HEAT * (
        diagnostics["ice_liquid_equiv_precip"] + diagnostics["snow_liquid_equiv_precip"]
        + diagnostics["graupel_liquid_equiv_precip"])

    fallspeeds = {**fallspeeds, "vtrs": vtrs, "vtri": vtri, "vtni": vtni, "vtrc": vtrc, "vtnc": vtnc}
    tend_work, tend_views = _contiguous_tend_work_tensor(tend)
    workspace = TorchSegmentP5Workspace(
        base=base_workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=diagnostics,
        fallspeeds=fallspeeds,
        l_qs=l_qs,
        rs=rs,
        l_qi=l_qi,
        ri=ri,
        ni=ni,
        ilami=ilami,
        l_qc=l_qc,
        rc=rc,
        nc=nc,
        ilamc=ilamc,
        vtrs=vtrs,
        vtri=vtri,
        vtni=vtni,
        vtrc=vtrc,
        vtnc=vtnc,
        snow_liquid_equiv_precip=diagnostics["snow_liquid_equiv_precip"],
        ice_liquid_equiv_precip=diagnostics["ice_liquid_equiv_precip"],
        cloud_precip=diagnostics["cloud_precip"],
        path_id="semi_lagrangian_sedimentation" if semi_sedi_flag else "eulerian_sedimentation",
        semi_sedi_flag=bool(semi_sedi_flag),
        dt=resolved_dt,
        odt=odt,
        q_temp=o_temp if compact_base else None,
        q_qv=o_qv if compact_base else None,
        q_rho=o_rho if compact_base else None,
        q_ncsave=o_ncsave if compact_base else None,
        q_snow_moments=o_snow_moments if compact_base else None,
        q_active_columns=q_active_columns,
    )
    return TorchSegmentP5Result(result_state, workspace, ncol, nz)


def run_q(
    state: Mapping[str, torch.Tensor] | TorchSegmentP5Result,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = True,
    max_sedimentation_substeps: int | None = None,
    compact_base: bool = False,
) -> TorchSegmentQResult:
    p5_result = _segment_p5_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )
    input_state = p5_result.state
    result_state = dict(input_state)
    ncol = p5_result.ncol
    nz = p5_result.nz
    p5_workspace = p5_result.workspace
    active_columns = _active_columns_from_p5_workspace(p5_workspace)
    resolved_dt = p5_workspace.dt if dt is None else float(dt)
    odt = 1.0 / resolved_dt

    p5_tend = p5_workspace.tend
    p5_tendencies = p5_workspace.tendencies
    p5_diagnostics = p5_workspace.diagnostics
    p5_fallspeeds = p5_workspace.fallspeeds
    p5_nc = p5_workspace.nc
    path_id = p5_workspace.path_id
    p5_semi_sedi_flag = p5_workspace.semi_sedi_flag
    if p5_workspace.base is None:
        if (
            p5_workspace.q_temp is None
            or p5_workspace.q_qv is None
            or p5_workspace.q_rho is None
            or p5_workspace.q_snow_moments is None
        ):
            raise ValueError("Compact Segment P5 workspace is missing Q dependencies")
        temp = p5_workspace.q_temp
        qv = p5_workspace.q_qv
        o_rho = p5_workspace.q_rho
        o_ncsave = p5_workspace.q_ncsave
        o_snow_moments = p5_workspace.q_snow_moments
    else:
        o_workspace = _segment_o_workspace_from_p5(p5_workspace)
        temp = o_workspace.temp
        qv = o_workspace.qv
        o_rho = o_workspace.rho
        o_ncsave = o_workspace.ncsave
        o_snow_moments = o_workspace.snow_moments
    base_workspace = None if compact_base or p5_workspace.base is None else p5_workspace
    if base_workspace is None:
        p5_result = None
        p5_workspace = None

    tend = dict(p5_tend)
    tendencies = dict(p5_tendencies)
    diagnostics = dict(p5_diagnostics)
    fallspeeds = dict(p5_fallspeeds)
    liquid, ice = _current_condensate(input_state, tendencies, resolved_dt)
    temp, _ = _native_temperature_pressure(input_state,
        input_state["t"] + tendencies["tten"] * resolved_dt, qv, o_rho, liquid, ice)
    if not turn_off_micro:
        tendencies = {
            **tendencies,
            **freeze_cloud_melt_ice_tensor(
            temp=temp,
            rho=o_rho,
            # Physics change: upstream TEMPO uses 1/(cp*(1+qv)) of the current state; the entry gas mass, as in the
            # other phase heat, keeps the terminal freezing and melting heat conserved by MPAS (MPAS applies its own
            # Cv when it commits the tendency).
            ocp=1.0 / (_scalar(constants.CP, temp) * input_state["terminal_heat_mass_scale"]),
            qi1d=input_state["qi"],
            ni1d=input_state["ni"],
            qiten=tendencies["qiten"],
            niten=tendencies["niten"],
            qc1d=input_state["qc"],
            qcten=tendencies["qcten"],
            ncten=tendencies["ncten"],
            tten=tendencies["tten"],
            dt=resolved_dt,
            odt=odt,
            ncsave=o_ncsave,
            phase_temperature=input_state["phase_heat_reference_temperature"],
            ),
        }

    t1d = input_state["t"] + tendencies["tten"] * _scalar(resolved_dt, temp)
    qv1d = torch.clamp_min(input_state["qv"] + tendencies["qvten"] * _scalar(resolved_dt, temp), _scalar(constants.MIN_QV, temp))
    rho = _dry_air_density(input_state)
    liquid, ice = _current_condensate(input_state, tendencies, resolved_dt)
    temp, _ = _native_temperature_pressure(input_state, t1d, qv1d, rho, liquid, ice)
    cloud, graupel = cloud_graupel_check_and_update(
        rho=rho,
        qc1d=input_state["qc"],
        nc=p5_nc,
        qcten=tendencies["qcten"],
        ncten=tendencies["ncten"],
        ncsave=o_ncsave,
        qg1d=input_state["qg"],
        qgten=tendencies["qgten"],
        ngten=tendencies["ngten"],
        qbten=tendencies["qbten"],
        dt=resolved_dt,
        odt=odt,
    )
    for name in ("qcten", "ncten"):
        tendencies[name] = cloud[name]
    for name in ("qgten", "ngten", "qbten"):
        tendencies[name] = graupel[name]

    rain = rain_check_and_update(
        rho=rho,
        qr1d=input_state["qr"],
        nr1d=input_state["nr"],
        qrten=tendencies["qrten"],
        nrten=tendencies["nrten"],
        dt=resolved_dt,
        odt=odt,
    )
    ice = ice_check_and_update(
        rho=rho,
        qi1d=input_state["qi"],
        ni1d=input_state["ni"],
        qiten=tendencies["qiten"],
        niten=tendencies["niten"],
        dt=resolved_dt,
        odt=odt,
    )
    snow = snow_check_and_update(
        rho=rho,
        qs1d=input_state["qs"],
        qsten=tendencies["qsten"],
        dt=resolved_dt,
        odt=odt,
    )
    tendencies["qrten"] = rain["qrten"]
    tendencies["nrten"] = rain["nrten"]
    tendencies["qiten"] = ice["qiten"]
    tendencies["niten"] = ice["niten"]
    tendencies["qsten"] = snow["qsten"]
    snow_moments = _final_snow_moments_tensor(
        rs=snow["rs"],
        temp=temp,
        l_qs=snow["l_qs"],
        template=o_snow_moments,
    )

    frozen_numerator = (
        diagnostics["ice_liquid_equiv_precip"]
        + diagnostics["snow_liquid_equiv_precip"]
        + diagnostics["graupel_liquid_equiv_precip"]
    )
    # The cloud water deposited at the ground counts as liquid precipitation.
    frozen_fraction = frozen_numerator / (
        frozen_numerator + diagnostics["rain_precip"] + diagnostics["cloud_precip"] + _scalar(constants.R1, temp)
    )
    diagnostics["frozen_fraction"] = frozen_fraction

    tend_work, tend_views = _contiguous_tend_work_tensor(tend)
    workspace = TorchSegmentQWorkspace(
        base=base_workspace,
        tend_work=tend_work,
        tend=tend_views,
        tendencies=tendencies,
        diagnostics=diagnostics,
        fallspeeds=fallspeeds,
        temp=temp,
        qv=qv,
        rho=rho,
        t1d=t1d,
        qv1d=qv1d,
        l_qc=cloud["l_qc"],
        qc1d=cloud["qc1d"],
        rc=cloud["rc"],
        nc=cloud["nc"],
        ncsave=o_ncsave,
        ilamc=cloud["ilamc"],
        mvd_c=cloud["mvd_c"],
        l_qr=rain["l_qr"],
        qr1d=rain["qr1d"],
        rr=rain["rr"],
        nr=rain["nr"],
        nr1d=rain["nr1d"],
        ilamr=rain["ilamr"],
        mvd_r=rain["mvd_r"],
        l_qi=ice["l_qi"],
        qi1d=ice["qi1d"],
        ni=ice["ni"],
        ni1d=ice["ni1d"],
        ri=ice["ri"],
        ilami=ice["ilami"],
        l_qs=snow["l_qs"],
        qs1d=snow["qs1d"],
        rs=snow["rs"],
        snow_moments=snow_moments,
        l_qg=graupel["l_qg"],
        qg1d=graupel["qg1d"],
        rg=graupel["rg"],
        ng=graupel["ng"],
        rb=graupel["rb"],
        idx_bg=graupel["idx"],
        ilamg=graupel["ilamg"],
        mvd_g=graupel["mvd_g"],
        frozen_fraction=frozen_fraction,
        active_columns=active_columns,
        path_id=path_id,
        semi_sedi_flag=p5_semi_sedi_flag,
        dt=resolved_dt,
        odt=odt,
    )
    return TorchSegmentQResult(result_state, workspace, ncol, nz)


def run_r1(
    state: Mapping[str, torch.Tensor] | TorchSegmentQResult,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = True,
    max_sedimentation_substeps: int | None = None,
    defer_reflectivity_to_r2: bool = False,
) -> TorchSegmentR1Result:
    q_result = _segment_q_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )
    input_state = q_result.state
    result_state = dict(input_state)
    q_workspace = q_result.workspace
    copyback_fields = {
        "t": q_workspace.t1d,
        "qv": q_workspace.qv1d,
        "qc": q_workspace.qc1d,
        "qr": q_workspace.qr1d,
        "qi": q_workspace.qi1d,
        "qs": q_workspace.qs1d,
        "qg": q_workspace.qg1d,
        "ni": q_workspace.ni1d,
        "nr": q_workspace.nr1d,
    }
    active_columns = _active_columns_from_q(q_workspace)[:, None]
    for name, values in copyback_fields.items():
        result_state[name] = torch.where(active_columns, values, input_state[name])

    diagnostics = dict(q_workspace.diagnostics)
    diagnostics["frozen_fraction"] = q_workspace.frozen_fraction
    diagnostics["frz_rain_precip"] = freezing_rain_tensor(
        temp=q_workspace.temp[:, 0],
        rain_precip=diagnostics["rain_precip"],
        cloud_precip=diagnostics["cloud_precip"],
    )
    # These main diagnostics are allocated only after the Fortran early-return
    # guard. The driver initializes their public buffers to zero on each call.
    cloud_number_mixing_ratio = torch.where(active_columns, q_workspace.nc * q_workspace.rho, 0.0)
    rain_med_vol_diam = torch.where(active_columns, q_workspace.mvd_r, 0.0)
    graupel_med_vol_diam = torch.where(active_columns, q_workspace.mvd_g, 0.0)
    if defer_reflectivity_to_r2:
        # R2 computes the reflectivity. The compact B-S path has no R1 observer,
        # so do not execute the same diagnostic twice there.
        refl10cm = q_workspace.rho.new_empty((0,))
    else:
        refl10cm = reflectivity_10cm_tensor(
            l_qr=q_workspace.l_qr,
            rr=q_workspace.rr,
            nr=q_workspace.nr,
            ilamr=q_workspace.ilamr,
            l_qs=q_workspace.l_qs,
            smoz=q_workspace.snow_moments["smoz"],
            l_qg=q_workspace.l_qg,
            rg=q_workspace.rg,
            ng=q_workspace.ng,
            idx=q_workspace.idx_bg,
            ilamg=q_workspace.ilamg,
        )
    workspace = TorchSegmentR1Workspace(
        base=q_workspace,
        diagnostics=diagnostics,
        rain_precip=diagnostics["rain_precip"],
        cloud_precip=diagnostics["cloud_precip"],
        ice_liquid_equiv_precip=diagnostics["ice_liquid_equiv_precip"],
        snow_liquid_equiv_precip=diagnostics["snow_liquid_equiv_precip"],
        graupel_liquid_equiv_precip=diagnostics["graupel_liquid_equiv_precip"],
        frozen_fraction=diagnostics["frozen_fraction"],
        frz_rain_precip=diagnostics["frz_rain_precip"],
        cloud_number_mixing_ratio=cloud_number_mixing_ratio,
        rain_med_vol_diam=rain_med_vol_diam,
        graupel_med_vol_diam=graupel_med_vol_diam,
        refl10cm=refl10cm,
        path_id=q_workspace.path_id,
        semi_sedi_flag=q_workspace.semi_sedi_flag,
        dt=q_workspace.dt,
        odt=q_workspace.odt,
    )
    return TorchSegmentR1Result(result_state, workspace, q_result.ncol, q_result.nz)


def run_r2(
    state: Mapping[str, torch.Tensor] | TorchSegmentR1Result,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = True,
    max_sedimentation_substeps: int | None = None,
    compute_reflectivity: bool = True,
) -> TorchSegmentR2Result:
    r1_result = _segment_r1_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )
    result_state = dict(r1_result.state)
    q_workspace = r1_result.workspace.base
    diagnostics = dict(r1_result.workspace.diagnostics)
    if not compute_reflectivity:
        # A caller that reads no reflectivity skips it (a static choice; the S boundary keeps it).
        workspace = TorchSegmentR2Workspace(
            base=r1_result.workspace,
            diagnostics=diagnostics,
            refl10cm=None,
            path_id=r1_result.workspace.path_id,
            semi_sedi_flag=r1_result.workspace.semi_sedi_flag,
            dt=r1_result.workspace.dt,
            odt=r1_result.workspace.odt,
        )
        return TorchSegmentR2Result(result_state, workspace, r1_result.ncol, r1_result.nz)
    refl10cm = reflectivity_10cm_tensor(
        l_qr=q_workspace.l_qr,
        rr=q_workspace.rr,
        nr=q_workspace.nr,
        ilamr=q_workspace.ilamr,
        l_qs=q_workspace.l_qs,
        smoz=q_workspace.snow_moments["smoz"],
        l_qg=q_workspace.l_qg,
        rg=q_workspace.rg,
        ng=q_workspace.ng,
        idx=q_workspace.idx_bg,
        ilamg=q_workspace.ilamg,
    )
    diagnostics["refl10cm"] = refl10cm
    workspace = TorchSegmentR2Workspace(
        base=r1_result.workspace,
        diagnostics=diagnostics,
        refl10cm=refl10cm,
        path_id=r1_result.workspace.path_id,
        semi_sedi_flag=r1_result.workspace.semi_sedi_flag,
        dt=r1_result.workspace.dt,
        odt=r1_result.workspace.odt,
    )
    return TorchSegmentR2Result(result_state, workspace, r1_result.ncol, r1_result.nz)


def run_s(
    state: Mapping[str, torch.Tensor] | TorchSegmentR2Result,
    *,
    dt: float | None = None,
    is_first_step: bool | None = None,
    tables: Any | None = None,
    turn_off_micro: bool = False,
    cloud_condensation: bool = True,
    semi_sedi_flag: bool = True,
    max_sedimentation_substeps: int | None = None,
    compute_effective_radii: bool = True,
) -> TorchSegmentSResult:
    r2_result = _segment_r2_result(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )
    result_state = dict(r2_result.state)
    q_workspace = r2_result.workspace.base.base
    diagnostics = dict(r2_result.workspace.diagnostics)
    re_cloud = re_ice = re_snow = None
    if compute_effective_radii:
        re_cloud, re_ice, re_snow = effective_radius_tensor(
            temp=q_workspace.temp,
            l_qc=q_workspace.l_qc,
            nc=q_workspace.nc,
            ilamc=q_workspace.ilamc,
            l_qi=q_workspace.l_qi,
            ilami=q_workspace.ilami,
            l_qs=q_workspace.l_qs,
            rs=q_workspace.rs,
            snow_moments=q_workspace.snow_moments,
        )
        diagnostics["re_cloud"] = re_cloud
        diagnostics["re_ice"] = re_ice
        diagnostics["re_snow"] = re_snow
    tempo_diags = _driver_diagnostic_copyback_tensor(r2_result.workspace, re_cloud, re_ice, re_snow)
    workspace = TorchSegmentSWorkspace(
        base=r2_result.workspace,
        diagnostics=diagnostics,
        tempo_diags=tempo_diags,
        re_cloud=re_cloud,
        re_ice=re_ice,
        re_snow=re_snow,
        path_id=r2_result.workspace.path_id,
        semi_sedi_flag=r2_result.workspace.semi_sedi_flag,
        dt=r2_result.workspace.dt,
        odt=r2_result.workspace.odt,
    )
    return TorchSegmentSResult(result_state, workspace, r2_result.ncol, r2_result.nz)


def _ice_limited_rates(a, b, c, d, limit, mask):
    denominator = torch.where(mask, a - b - c - d, torch.ones_like(a))
    ratio = torch.where(mask, limit / denominator, torch.ones_like(a))
    return a * ratio, b * ratio, c * ratio, d * ratio


class _IceMassSum(torch.autograd.Function):
    """Keep the source's sum bits, but combine its constrained rate coefficients before AD.

    For an active limiter, (a-b-c-d)*limit/(a-b-c-d) is limit. Differentiating
    four rounded rates separately loses this cancellation before ice number responds.
    ``_DualIceMassSum`` adds the forward-mode rule in a subclass, used only under forward AD: Dynamo cannot trace a
    custom ``jvp``, so the compiled reverse-mode graph keeps this class.
    """
    generate_vmap_rule = True

    @staticmethod
    def forward(prefix, a, b, c, d, limit, mask):
        a, b, c, d = _ice_limited_rates(a, b, c, d, limit, mask)
        return prefix + a - b - c - d

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.dtype = inputs[0].dtype
        ctx.save_for_backward(inputs[-1])
        ctx.save_for_forward(inputs[-1])

    @staticmethod
    def backward(ctx, weight):
        mask, = ctx.saved_tensors
        ordinary = torch.where(mask, 0., weight)
        return weight, ordinary, -ordinary, -ordinary, -ordinary, torch.where(mask, weight, 0.), None


class _DualIceMassSum(_IceMassSum):
    @staticmethod
    def jvp(ctx, *directions):
        mask, = ctx.saved_tensors
        zero = torch.zeros_like(mask, dtype=ctx.dtype)
        prefix, a, b, c, d, limit = (zero if value is None else value for value in directions[:6])
        return prefix + torch.where(mask, limit, a - b - c - d)


def _ice_mass_sum(prefix, a, b, c, d, ice_limiter=None):
    if ice_limiter is None:
        return prefix + a - b - c - d
    function = _DualIceMassSum if torch_compat.forward_ad_active() else _IceMassSum
    return function.apply(prefix, *ice_limiter)


def check_over_depletion_tendencies(
    *,
    rho: torch.Tensor,
    temp: torch.Tensor,
    qvsi: torch.Tensor,
    qv: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    l_qi: torch.Tensor,
    ri: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    odt: float,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, ...]]:
    updated = dict(tend)
    sump = updated["pri_inu"] + updated["pri_ide"] + updated["prs_ide"] + updated["prs_sde"] + updated["prg_gde"] + updated["pri_iha"]
    rate_max = (qv - qvsi) * rho * odt * 0.999
    mask = ((sump > _scalar(constants.EPS, sump)) & (sump > rate_max)) | ((sump < -_scalar(constants.EPS, sump)) & (sump < rate_max))
    ratio_denominator = torch.where(mask, sump, torch.ones_like(sump))
    ratio = torch.where(mask, rate_max / ratio_denominator, torch.ones_like(sump))
    for name in ("pri_inu", "pri_ide", "pni_ide", "prs_ide", "prs_sde", "prg_gde", "pri_iha"):
        updated[name] = updated[name] * ratio

    cloud_sump = -updated["prr_wau"] - updated["pri_wfz"] - updated["prr_rcw"] - updated["prs_scw"] - updated["prg_scw"] - updated["prg_gcw"]
    cloud_mask = l_qc & (cloud_sump < -rc * _scalar(odt, rc))
    cloud_denominator = torch.where(cloud_mask, cloud_sump, torch.ones_like(cloud_sump))
    updated = _scale_tendencies_if(updated, ("prr_wau", "pri_wfz", "prr_rcw", "prs_scw", "prg_scw", "prg_gcw"), cloud_mask, (-rc * _scalar(odt, rc)) / cloud_denominator)

    ice_sump = updated["pri_ide"] - updated["prs_iau"] - updated["prs_sci"] - updated["pri_rci"]
    ice_mask = l_qi & (ice_sump < -ri * _scalar(odt, ri))
    ice_names = ("pri_ide", "prs_iau", "prs_sci", "pri_rci")
    ice_limiter = (*(updated[name] for name in ice_names), -ri * _scalar(odt, ri), ice_mask)
    updated.update(zip(ice_names, _ice_limited_rates(*ice_limiter), strict=True))

    rain_sump = -updated["prg_rfz"] - updated["pri_rfz"] - updated["prr_rci"] + updated["prr_rcs"] + updated["prr_rcg"]
    rain_mask = l_qr & (rain_sump < -rr * _scalar(odt, rr))
    rain_denominator = torch.where(rain_mask, rain_sump, torch.ones_like(rain_sump))
    rain_ratio = (-rr * _scalar(odt, rr)) / rain_denominator
    updated = _scale_tendencies_if(updated, ("prg_rfz", "pbg_rfz", "pri_rfz", "prr_rci", "prr_rcs", "prr_rcg"), rain_mask, rain_ratio)
    cold = temp < _scalar(constants.T0, temp)
    updated = _scale_tendencies_if(updated, ("prs_rcs", "prg_rcs", "pnr_rcs", "png_rcs", "pbg_rcs"), rain_mask & cold, rain_ratio)

    snow_sump = updated["prs_sde"] - updated["prs_ihm"] - updated["prr_sml"] + updated["prs_rcs"]
    snow_mask = l_qs & (snow_sump < -rs * _scalar(odt, rs))
    snow_denominator = torch.where(snow_mask, snow_sump, torch.ones_like(snow_sump))
    snow_ratio = (-rs * _scalar(odt, rs)) / snow_denominator
    updated = _scale_tendencies_if(updated, ("prs_sde", "prs_ihm", "prr_sml", "prs_rcs"), snow_mask, snow_ratio)
    updated = _scale_tendencies_if(updated, ("prr_rcs", "prg_rcs", "pnr_rcs", "png_rcs", "pbg_rcs"), snow_mask & cold, snow_ratio)

    graupel_sump = updated["prg_gde"] - updated["prg_ihm"] - updated["prr_gml"] + updated["prg_rcg"]
    graupel_mask = l_qg & (graupel_sump < -rg * _scalar(odt, rg))
    graupel_denominator = torch.where(graupel_mask, graupel_sump, torch.ones_like(graupel_sump))
    updated = _scale_tendencies_if(updated, ("prg_gde", "prg_ihm", "prr_gml", "prg_rcg", "pbg_rcg"), graupel_mask, (-rg * _scalar(odt, rg)) / graupel_denominator)

    updated["pri_ihm"] = updated["prs_ihm"] + updated["prg_ihm"]
    rcg_abs = torch.minimum(torch.abs(updated["prr_rcg"]), torch.abs(updated["prg_rcg"]))
    updated["prr_rcg"] = rcg_abs * _sign_one(updated["prr_rcg"])
    updated["prg_rcg"] = -updated["prr_rcg"]
    updated["pbg_rcg"] = _scalar(constants.METERS3_TO_LITERS / constants.RHO_I, temp) * updated["prg_rcg"]

    warm = temp > _scalar(constants.T0, temp)
    rcs_abs = torch.minimum(torch.abs(updated["prr_rcs"]), torch.abs(updated["prs_rcs"]))
    prr_rcs = rcs_abs * _sign_one(updated["prr_rcs"])
    updated["prr_rcs"] = torch.where(warm, prr_rcs, updated["prr_rcs"])
    updated["prs_rcs"] = torch.where(warm, -prr_rcs, updated["prs_rcs"])
    return updated, ice_limiter


def sum_tendencies_tensor(
    *,
    rho: torch.Tensor,
    temp: torch.Tensor,
    idx: torch.Tensor,
    lvap: torch.Tensor,
    ocp: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    tendencies: Mapping[str, torch.Tensor],
    ice_limiter: tuple[torch.Tensor, ...] | None = None,
    phase_temperature: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    updated = dict(tendencies)
    orho = 1.0 / rho
    lfus2 = FUSION_HEAT  # constant-kappa: liquid and ice heat capacities are zero
    lsub = lvap + lfus2
    updated["qvten"] = updated["qvten"] + (
        -tend["pri_inu"] - tend["pri_iha"] - tend["pri_ide"] - tend["prs_ide"] - tend["prs_sde"] - tend["prg_gde"]
    ) * orho
    updated["qcten"] = updated["qcten"] + (
        -tend["prr_wau"] - tend["pri_wfz"] - tend["prr_rcw"] - tend["prs_scw"] - tend["prg_scw"] - tend["prg_gcw"]
    ) * orho
    updated["ncten"] = updated["ncten"] + (
        -tend["pnc_wau"] - tend["pnc_rcw"] - tend["pni_wfz"] - tend["pnc_scw"] - tend["pnc_gcw"]
    ) * orho
    updated["qiten"] = updated["qiten"] + _ice_mass_sum(
        tend["pri_inu"] + tend["pri_iha"] + tend["pri_ihm"] + tend["pri_wfz"] + tend["pri_rfz"],
        tend["pri_ide"], tend["prs_iau"], tend["prs_sci"], tend["pri_rci"], ice_limiter,
    ) * orho
    updated["niten"] = updated["niten"] + (
        tend["pni_inu"] + tend["pni_iha"] + tend["pni_ihm"] + tend["pni_wfz"] + tend["pni_rfz"] + tend["pni_ide"]
        - tend["pni_iau"] - tend["pni_sci"] - tend["pni_rci"]
    ) * orho
    updated["qrten"] = updated["qrten"] + (
        tend["prr_wau"] + tend["prr_rcw"] + tend["prr_sml"] + tend["prr_gml"] + tend["prr_rcs"] + tend["prr_rcg"]
        - tend["prg_rfz"] - tend["pri_rfz"] - tend["prr_rci"]
    ) * orho
    updated["nrten"] = updated["nrten"] + (
        tend["pnr_wau"] + tend["pnr_sml"] + tend["pnr_gml"]
        - (tend["pnr_rfz"] + tend["pnr_rcr"] + tend["pnr_rcg"] + tend["pnr_rcs"] + tend["pnr_rci"] + tend["pni_rfz"])
    ) * orho
    updated["qsten"] = updated["qsten"] + (
        tend["prs_iau"] + tend["prs_sde"] + tend["prs_sci"] + tend["prs_scw"] + tend["prs_rcs"] + tend["prs_ide"]
        - tend["prs_ihm"] - tend["prr_sml"]
    ) * orho
    updated["qgten"] = updated["qgten"] + (
        tend["prg_scw"] + tend["prg_rfz"] + tend["prg_gde"] + tend["prg_rcg"] + tend["prg_gcw"] + tend["prg_rci"] + tend["prg_rcs"]
        - tend["prg_ihm"] - tend["prr_gml"]
    ) * orho
    updated["ngten"] = updated["ngten"] + (
        tend["png_scw"] + tend["png_rfz"] - tend["png_rcg"] + tend["png_rci"] + tend["png_rcs"] + tend["png_gde"] - tend["pnr_gml"]
    ) * orho
    graupel_idx = idx.to(torch.int64).clamp(1, constants.NRHG)
    updated["qbten"] = updated["qbten"] + (
        tend["pbg_scw"] + tend["pbg_rfz"] + tend["pbg_gcw"] + tend["pbg_rci"] + tend["pbg_rcs"] + tend["pbg_rcg"] + tend["pbg_sml"] - tend["pbg_gml"]
        + _scalar(constants.METERS3_TO_LITERS, temp) * (tend["prg_gde"] - tend["prg_ihm"]) / _take_static("GRAUPEL_RHO_G", graupel_idx, temp)
    ) * orho
    cold_tten = (
        lsub * ocp * (tend["pri_inu"] + tend["pri_ide"] + tend["prs_ide"] + tend["prs_sde"] + tend["prg_gde"] + tend["pri_iha"])
        + lfus2 * ocp * (
            tend["pri_wfz"] + tend["pri_rfz"] + tend["prg_rfz"] + tend["prs_scw"] + tend["prg_scw"] + tend["prg_gcw"]
            + tend["prg_rcs"] + tend["prs_rcs"] + tend["prr_rci"] + tend["prg_rcg"]
        )
    ) * orho
    warm_tten = (
        lfus2 * ocp * (-tend["prr_sml"] - tend["prr_gml"] - tend["prr_rcg"] - tend["prr_rcs"])
        + lsub * ocp * (tend["prs_sde"] + tend["prg_gde"])
    ) * orho
    updated["tten"] = updated["tten"] + torch.where(temp < _scalar(constants.T0, temp), cold_tten, warm_tten)
    return updated


def limit_and_sum_tendencies_tensor(
    *,
    rho: torch.Tensor,
    temp: torch.Tensor,
    idx: torch.Tensor,
    lvap: torch.Tensor,
    ocp: torch.Tensor,
    qvsi: torch.Tensor,
    qv: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    l_qi: torch.Tensor,
    ri: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    tendencies: Mapping[str, torch.Tensor],
    odt: float,
    phase_temperature: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    limited, ice_limiter = check_over_depletion_tendencies(
        rho=rho,
        temp=temp,
        qvsi=qvsi,
        qv=qv,
        l_qc=l_qc,
        rc=rc,
        l_qi=l_qi,
        ri=ri,
        l_qr=l_qr,
        rr=rr,
        l_qs=l_qs,
        rs=rs,
        l_qg=l_qg,
        rg=rg,
        tend=tend,
        odt=odt,
    )
    return limited, sum_tendencies_tensor(
        rho=rho,
        temp=temp,
        idx=idx,
        lvap=lvap,
        ocp=ocp,
        tend=limited,
        tendencies=tendencies,
        ice_limiter=ice_limiter,
        phase_temperature=phase_temperature,
    )


def graupel_check_and_update(*, rho: torch.Tensor, qg1d: torch.Tensor, qgten: torch.Tensor, ngten: torch.Tensor, qbten: torch.Tensor, dt: float, odt: float) -> dict[str, torch.Tensor]:
    values = _graupel_check_and_update_single_kernel(rho, qg1d, qgten, ngten, qbten, float(dt), float(odt))
    l_qg, qg1d_out, rg, ng, rb, idx, qgten_out, ngten_out, qbten_out, ilamg, mvd_g = values
    return {'l_qg': l_qg, 'qg1d': qg1d_out, 'rg': rg, 'ng': ng, 'rb': rb, 'idx': idx, 'qgten': qgten_out, 'ngten': ngten_out, 'qbten': qbten_out, 'ilamg': ilamg, 'mvd_g': mvd_g}


def _graupel_check_common_merge(
    active: torch.Tensor,
    qg_old: torch.Tensor,
    qg_active: torch.Tensor,
    rg_active: torch.Tensor,
    ng_active: torch.Tensor,
    rb_active: torch.Tensor,
    idx: torch.Tensor,
    qgten: torch.Tensor,
    ilamg_active: torch.Tensor,
    mvd_g_active: torch.Tensor,
    odt: float,
    _const_SCALAR_GRAUPEL_RHO_G_segment_g_IDX_BG1_1=_SCALAR_GRAUPEL_RHO_G[constants.IDX_BG1 - 1],
) -> tuple[torch.Tensor, ...]:
    return (
        active,
        torch.where(active, qg_active, 0.0),
        torch.where(active, rg_active, constants.R1),
        torch.where(active, ng_active, constants.R2),
        torch.where(
            active,
            rb_active,
            float(
                constants.METERS3_TO_LITERS
                * constants.R1
                / _const_SCALAR_GRAUPEL_RHO_G_segment_g_IDX_BG1_1
            ),
        ),
        torch.where(active, idx, constants.IDX_BG1),
        torch.where(active, qgten, -qg_old * odt),
        torch.where(active, ilamg_active, 0.0),
        torch.where(active, mvd_g_active, constants.D0G),
    )


def _graupel_check_and_update_single_kernel(
    rho: torch.Tensor,
    qg_old: torch.Tensor,
    qgten: torch.Tensor,
    ngten: torch.Tensor,
    qbten: torch.Tensor,
    dt: float,
    odt: float,
    _const_SCALAR_GRAUPEL_AM_G_segment_g_IDX_BG1_1=_SCALAR_GRAUPEL_AM_G[constants.IDX_BG1 - 1],
    _const_SCALAR_GRAUPEL_CGG_0_0=_SCALAR_GRAUPEL_CGG[0][0],
    _const_SCALAR_GRAUPEL_SINGLE_MOMENT_LAMG_SCALE=_SCALAR_GRAUPEL_SINGLE_MOMENT_LAMG_SCALE,
    _const_SCALAR_GRAUPEL_CGG_1_0=_SCALAR_GRAUPEL_CGG[1][0],
    _const_SCALAR_GRAUPEL_RHO_G_segment_g_IDX_BG1_1=_SCALAR_GRAUPEL_RHO_G[constants.IDX_BG1 - 1],
) -> tuple[torch.Tensor, ...]:
    active = qg_old + qgten * dt > constants.R1
    qg_active = qg_old + qgten * dt
    rg_active = qg_active * rho
    rg_safe = torch.where(active, rg_active, 1.0)
    idx = torch.full(qg_old.shape, constants.IDX_BG1, dtype=torch.int64, device=qg_old.device)
    ygra1 = torch.log10(torch.clamp_min(rg_active, 1e-09))
    zans1 = 3.4 + 2.0 / 7.0 * (ygra1 + 8.0)
    n0_exp = torch.clamp(torch.pow(10.0, zans1), min=constants.GONV_MIN, max=constants.GONV_MAX)
    am = float(_const_SCALAR_GRAUPEL_AM_G_segment_g_IDX_BG1_1)
    lam_exp = working_power(n0_exp * am * float(_const_SCALAR_GRAUPEL_CGG_0_0) / rg_safe, constants.OGE1)
    lamg = lam_exp * float(_const_SCALAR_GRAUPEL_SINGLE_MOMENT_LAMG_SCALE)
    # BM_G is a real source exponent; an integer cube changes the number moment.
    ng_active = float(_const_SCALAR_GRAUPEL_CGG_1_0 * constants.OGG3) * rg_active * torch.pow(lamg, torch.full_like(lamg, 3.0)) / am
    rb_active = float(constants.METERS3_TO_LITERS / _const_SCALAR_GRAUPEL_RHO_G_segment_g_IDX_BG1_1) * rg_active
    ilamg_active = 1.0 / lamg
    mvd_g_active = float(3.0 + constants.MU_G + 0.672) * ilamg_active
    l_qg, qg1d_out, rg, ng, rb, idx_out, qgten_out, ilamg, mvd_g = _graupel_check_common_merge(active, qg_old, qg_active, rg_active, ng_active, rb_active, idx, qgten, ilamg_active, mvd_g_active, odt)
    return (l_qg, qg1d_out, rg, ng, rb, idx_out, qgten_out, ngten, qbten, ilamg, mvd_g)


def cloud_graupel_check_and_update(
    *,
    rho: torch.Tensor,
    qc1d: torch.Tensor,
    nc: torch.Tensor,
    qcten: torch.Tensor,
    ncten: torch.Tensor,
    ncsave: torch.Tensor,
    qg1d: torch.Tensor,
    qgten: torch.Tensor,
    ngten: torch.Tensor,
    qbten: torch.Tensor,
    dt: float,
    odt: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return (
        cloud_check_and_update(
            rho=rho,
            qc1d=qc1d,
            nc=nc,
            qcten=qcten,
            ncten=ncten,
            ncsave=ncsave,
            dt=dt,
            odt=odt,
        ),
        graupel_check_and_update(
            rho=rho,
            qg1d=qg1d,
            qgten=qgten,
            ngten=ngten,
            qbten=qbten,
            dt=dt,
            odt=odt,
        ),
    )


def _native_cloud_condensation_amount(
    rho: torch.Tensor, temp: torch.Tensor, qv: torch.Tensor, liquid: torch.Tensor,
    qvs: torch.Tensor, lvt2: torch.Tensor, heat_capacity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve finite constant-volume phase equilibrium within the actual water inventory.

    Positive transfer condenses vapor. The caloric equation and EOS use the same
    constant-kappa state as the final MPAS commit; the Cp expression only
    initializes Newton. Every iterate stays inside the funded liquid/vapor interval.
    """
    rd, rv = float(constants.RDRY), float(constants.RV)
    capacity_before = (moist_heat_capacity(qv, liquid, 0., cp=float(constants.CP), rd=rd, rv=rv)
                       if heat_capacity is None else heat_capacity)
    capacity_change = -water_heat_capacities(cp=float(constants.CP), rd=rd, rv=rv)[0]
    latent = float(constants.LVAP0) - rv * 273.16 - capacity_change * (temp - 273.16)
    condensing = qv > qvs
    lower = torch.where(condensing, 0., -liquid)
    upper = torch.where(condensing, torch.clamp_min(qv - float(constants.MIN_QV), 0.), 0.)
    funded_lower = lower
    amount = torch.minimum(torch.maximum((qv - qvs) / (1. + lvt2 * qvs), lower), upper)
    for _ in range(8):
        vapor = qv - amount
        capacity = capacity_before + capacity_change * amount
        temperature = temp + latent * amount / capacity
        gas_constant = rd + rv * vapor
        pressure = rho * gas_constant * temperature
        es, des = _liquid_saturation_pressure(temperature)
        capped = es >= .15 * pressure
        es = torch.minimum(es, .15 * pressure)
        saturation = .622 * es / (pressure - es)
        dtemp = (float(constants.LVAP0) - rv * 273.16 - capacity_change * (temperature - 273.16)) / capacity
        dpressure = rho * (gas_constant * dtemp - rv * temperature)
        dsaturation = torch.where(capped, 0.,
            .622 * (des * dtemp * pressure - es * dpressure) / ((pressure - es) * (pressure - es)))
        residual = saturation - vapor
        lower = torch.where(residual < 0., amount, lower)
        upper = torch.where(residual > 0., amount, upper)
        candidate = amount - residual / (1. + dsaturation)
        amount = torch.where((candidate < lower) | (candidate > upper), .5 * (lower + upper), candidate)
    vapor = qv - funded_lower
    capacity = capacity_before + capacity_change * funded_lower
    temperature = temp + latent * funded_lower / capacity
    pressure = rho * (rd + rv * vapor) * temperature
    es, _ = _liquid_saturation_pressure(temperature)
    es = torch.minimum(es, .15 * pressure)
    saturation = .622 * es / (pressure - es)
    return torch.where(saturation >= vapor, funded_lower, amount)


def cloud_condensation_step_tensor(
    *,
    rho: torch.Tensor,
    temp: torch.Tensor,
    ssatw: torch.Tensor,
    lvap: torch.Tensor,
    tcond: torch.Tensor,
    diffu: torch.Tensor,
    lvt2: torch.Tensor,
    ncsave: torch.Tensor,
    qv: torch.Tensor,
    qvs: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    dt: float,
    odt: float,
    heat_capacity: torch.Tensor | None = None,
    idx_d: torch.Tensor | None = None,
    idx_c: torch.Tensor | None = None,
    idx_n: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    updated = dict(tend)
    idx_d_values = _int_scalar(0, temp) if idx_d is None else idx_d
    idx_c_values = _int_scalar(0, temp) if idx_c is None else idx_c
    idx_n_values = _int_scalar(0, temp) if idx_n is None else idx_n
    # Singleton buffers avoid Dynamo's value-reading CPU scalar guards.
    idx_d_values = idx_d_values.reshape(1) if idx_d_values.ndim == 0 else idx_d_values
    idx_c_values = idx_c_values.reshape(1) if idx_c_values.ndim == 0 else idx_c_values
    idx_n_values = idx_n_values.reshape(1) if idx_n_values.ndim == 0 else idx_n_values
    leading_args = (
        rho,
        temp,
        ssatw,
        lvap,
        tcond,
        diffu,
        lvt2,
        qv,
        qvs,
        l_qc,
        rc,
        nc,
        updated["prw_vcd"],
        updated["pnc_wcd"],
    )
    trailing_args = (
        idx_d_values,
        idx_c_values,
        idx_n_values,
        _static("DROP_EVAP_NUMBER_TABLE", temp),
        _static("CLOUD_NUMBER_BINS", temp),
        float(dt),
        float(odt),
    )
    capacity = (moist_heat_capacity(qv, torch.where(l_qc, rc / rho, 0.), 0.,
        cp=float(constants.CP), rd=float(constants.RDRY), rv=float(constants.RV))
        if heat_capacity is None else heat_capacity)
    values = _cloud_condensation_step_kernel(*leading_args, ncsave, *trailing_args, heat_capacity=capacity)
    prw_vcd, pnc_wcd, idx_d_values, idx_c_values, idx_n_values = values
    updated["prw_vcd"] = prw_vcd
    updated["pnc_wcd"] = pnc_wcd
    return updated, idx_d_values, idx_c_values, idx_n_values


def _mass_table_index_no_cache(mass: torch.Tensor, exponent_offset: int, upper: int) -> torch.Tensor:
    safe = _clamp_tiny(mass)
    exponent = torch.floor(torch.log10(safe))
    exponent_i = exponent.to(torch.int64)
    mantissa = safe / torch.pow(10.0, exponent)
    digit = torch.floor(mantissa).to(torch.int64)
    index = digit + 9 * (exponent_i - int(exponent_offset))
    return torch.clamp(index, 1, int(upper))


def _cloud_table_indices_no_cache(rc: torch.Tensor, nc: torch.Tensor, cloud_number_bins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    idx_c = _mass_table_index_no_cache(rc, constants.NIC2, constants.NTB_C)
    nc_safe = torch.clamp_min(nc, cloud_number_bins[0])
    n_scaled = 1.0 + float(constants.NBC) * torch.log(nc_safe / cloud_number_bins[0]) / torch.log(cloud_number_bins[-1] / cloud_number_bins[0])
    idx_n = torch.where(n_scaled >= 0.0, torch.floor(n_scaled + 0.5), torch.ceil(n_scaled - 0.5)).to(torch.int64)
    return (idx_c, torch.clamp(idx_n, 1, constants.NBC))


def _cloud_condensation_step_kernel(
    rho: torch.Tensor,
    temp: torch.Tensor,
    ssatw: torch.Tensor,
    lvap: torch.Tensor,
    tcond: torch.Tensor,
    diffu: torch.Tensor,
    lvt2: torch.Tensor,
    qv: torch.Tensor,
    qvs: torch.Tensor,
    l_qc: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    prw_vcd: torch.Tensor,
    pnc_wcd: torch.Tensor,
    xnc: torch.Tensor,
    idx_d_values: torch.Tensor,
    idx_c_values: torch.Tensor,
    idx_n_values: torch.Tensor,
    drop_table: torch.Tensor,
    cloud_number_bins: torch.Tensor,
    dt: float,
    odt: float,
    *,
    heat_capacity=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orho = 1.0 / rho
    active = torch.abs(ssatw) >= constants.EPS
    # Inactive cloud coefficients contain R1, not physical condensate.
    physical_rc = torch.where(l_qc, rc, 0.0)
    clap = _native_cloud_condensation_amount(rho, temp, qv, physical_rc / rho, qvs, lvt2, heat_capacity)
    xrc = physical_rc + clap * rho
    has_cloud_mass = active & (xrc > constants.R1)
    lost_cloud_mass = active & ~has_cloud_mass
    prw_vcd = torch.where(has_cloud_mass, clap * odt, prw_vcd)
    activating = has_cloud_mass & (clap > constants.EPS)
    pnc_activation = 0.5 * (xnc - nc + torch.abs(xnc - nc)) * odt * orho
    pnc_wcd = torch.where(activating, pnc_activation, pnc_wcd)
    evaporating = has_cloud_mass & ~activating & l_qc & (ssatw < -1e-06) & (clap < -constants.EPS)
    otemp = 1.0 / temp
    rvs = rho * qvs
    thermal_slope = lvap * otemp * constants.ORV - 1.0
    rvs_p = rvs * otemp * thermal_slope
    rvs_pp = rvs * (otemp * thermal_slope * otemp * thermal_slope + -(2.0 * constants.ORV) * lvap * otemp * otemp * otemp + otemp * otemp)
    gamsc = lvap * diffu / tcond * rvs_p
    alphsc = 0.5 * (gamsc / (1.0 + gamsc)) * (gamsc / (1.0 + gamsc)) * rvs_pp / rvs_p * rvs / rvs_p
    alphsc = torch.clamp_min(alphsc, 1e-09)
    xsat = torch.where(torch.abs(ssatw) < 1e-09, 0.0, ssatw)
    t1_evap = float(2.0 * constants.PI) * (1.0 - alphsc * xsat + 2.0 * alphsc * alphsc * xsat * xsat - 5.0 * alphsc * alphsc * alphsc * xsat * xsat * xsat) / (1.0 + gamsc)
    dc_star_arg = -2.0 * dt * t1_evap / float(2.0 * constants.PI) * 4.0 * diffu * ssatw * rvs / constants.RHO_W
    dc_star = torch.sqrt(torch.clamp_min(dc_star_arg, 0.0))
    idx_d_evap = torch.clamp(torch.floor(dc_star * 1000000.0).to(torch.int64), 1, constants.NBC)
    idx_c_evap, idx_n_evap = _cloud_table_indices_no_cache(rc, nc, cloud_number_bins)
    idx_d_values = torch.where(evaporating, idx_d_evap, idx_d_values)
    idx_c_values = torch.where(evaporating, idx_c_evap, idx_c_values)
    idx_n_values = torch.where(evaporating, idx_n_evap, idx_n_values)
    tnc_wev = drop_table[idx_d_evap - 1, idx_c_evap - 1, idx_n_evap - 1]
    prw_evap = torch.maximum(-rc * 0.99 * orho * odt, prw_vcd)
    pnc_evap = torch.maximum(-nc * 0.99 * orho * odt, -tnc_wev * odt * orho)
    prw_vcd = torch.where(evaporating, prw_evap, prw_vcd)
    pnc_wcd = torch.where(evaporating, pnc_evap, pnc_wcd)
    prw_vcd = torch.where(lost_cloud_mass, -physical_rc * orho * odt, prw_vcd)
    pnc_wcd = torch.where(lost_cloud_mass, -torch.where(l_qc, nc, 0.0) * orho * odt, pnc_wcd)
    return (prw_vcd, pnc_wcd, idx_d_values, idx_c_values, idx_n_values)


def rain_evaporation_tensor(
    *,
    rho: torch.Tensor,
    temp: torch.Tensor,
    ssatw: torch.Tensor,
    lvap: torch.Tensor,
    tcond: torch.Tensor,
    diffu: torch.Tensor,
    vsc2: torch.Tensor,
    rhof2: torch.Tensor,
    qv: torch.Tensor,
    qvs: torch.Tensor,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    tend: Mapping[str, torch.Tensor],
    odt: float,
) -> dict[str, torch.Tensor]:
    updated = dict(tend)
    active = l_qr & (ssatw < _scalar(-constants.EPS, ssatw)) & (updated["prw_vcd"] <= 0.0)
    orho = 1.0 / rho
    tempc = temp - _scalar(constants.T0, temp)
    otemp = 1.0 / temp
    rvs = rho * qvs
    thermal_slope = lvap * otemp * _scalar(constants.ORV, temp) - 1.0
    rvs_p = rvs * otemp * thermal_slope
    rvs_pp = rvs * (
        otemp * thermal_slope * otemp * thermal_slope
        + (-2.0 * lvap * otemp * otemp * otemp * _scalar(constants.ORV, temp))
        + otemp * otemp
    )
    gamsc = lvap * diffu / tcond * rvs_p
    alphsc = 0.5 * (gamsc / (1.0 + gamsc)) * (gamsc / (1.0 + gamsc)) * rvs_pp / rvs_p * rvs / rvs_p
    alphsc = torch.clamp_min(alphsc, _scalar(1.0e-9, alphsc))
    xsat = _min_first(_scalar(-1.0e-9, ssatw), ssatw)
    t1_evap = (
        _scalar(2.0 * constants.PI, temp)
        * (
            1.0
            - alphsc * xsat
            + _scalar(2.0, temp) * alphsc * alphsc * xsat * xsat
            - _scalar(5.0, temp) * alphsc * alphsc * alphsc * xsat * xsat * xsat
        )
        / (1.0 + gamsc)
    )

    low_humidity = (qv / qvs < _scalar(0.95, qv)) & (rr * orho <= _scalar(1.0e-8, rr))
    prv_low = rr * orho * _scalar(odt, rr)
    ilamr_safe = torch.where(ilamr > 0.0, ilamr, _scalar(1.0, ilamr))
    lamr = 1.0 / ilamr_safe
    n0_r = nr * _scalar(constants.ORG2, nr) * lamr
    prv_general = (
        _scalar(constants.T1_QR_EV, temp)
        * torch.pow(ilamr_safe, torch.full_like(ilamr_safe, float(_SCALAR_CRE[9])))
        + _scalar(constants.T2_QR_EV, temp)
        * vsc2
        * rhof2
        * ((lamr + _scalar(0.5 * constants.FV_R, temp)) ** _scalar(-_SCALAR_CRE[10], temp))
    )
    prv_general = t1_evap * diffu * (-ssatw) * n0_r * rvs * prv_general
    rate_max = torch.minimum(rr * orho * _scalar(odt, rr), (qvs - qv) * _scalar(odt, qv))
    prv_general = torch.minimum(rate_max, prv_general * orho)
    eva_factor = _min_first(
        _scalar(1.0, temp),
        _scalar(0.01, temp) + _scalar(0.99 - 0.01, temp) * (tempc / _scalar(20.0, temp)),
    )
    prv_general = torch.where(updated["prr_gml"] > 0.0, prv_general * eva_factor, prv_general)
    prv_rev = torch.where(low_humidity, prv_low, prv_general)
    prv_rev = torch.where(active, prv_rev, updated["prv_rev"])
    rr_safe = _clamp_tiny(rr)
    pnr_rev = torch.minimum(nr * 0.99 * orho * odt, prv_rev * nr / rr_safe)
    updated["prv_rev"] = prv_rev
    updated["pnr_rev"] = torch.where(active, pnr_rev, updated["pnr_rev"])
    return updated


def _append_column_no_check(body: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    tail_column = tail[:, None] if tail.ndim == 1 else tail
    result = body.new_empty((body.shape[0], body.shape[1] + 1))
    result[:, :-1] = body
    result[:, -1:] = tail_column
    return result


def _append_zero_column_no_check(body: torch.Tensor) -> torch.Tensor:
    result = body.new_empty((body.shape[0], body.shape[1] + 1))
    result[:, :-1] = body
    result[:, -1] = 0.0
    return result


def _prepend_zero_column_no_check(body: torch.Tensor) -> torch.Tensor:
    result = body.new_empty((body.shape[0], body.shape[1] + 1))
    result[:, 0] = 0.0
    result[:, 1:] = body
    return result


def _suffix_fill_from_active_no_cache(
    formula: torch.Tensor,
    tail: torch.Tensor,
    active: torch.Tensor,
    zero_based_levels: torch.Tensor,
) -> torch.Tensor:
    ncol, nz = formula.shape
    levels = zero_based_levels.expand(ncol, nz)
    source_index = torch.where(active, levels, int(nz))
    fill_index = torch.flip(torch.cummin(torch.flip(source_index, dims=(1,)), dim=1).values, dims=(1,))
    extended = _append_column_no_check(formula, tail)
    return torch.gather(extended, 1, fill_index)


def _suffix_fill_from_active_zero_tail_no_cache(
    formula: torch.Tensor,
    active: torch.Tensor,
    zero_based_levels: torch.Tensor,
) -> torch.Tensor:
    ncol, nz = formula.shape
    levels = zero_based_levels.expand(ncol, nz)
    source_index = torch.where(active, levels, int(nz))
    fill_index = torch.flip(torch.cummin(torch.flip(source_index, dims=(1,)), dim=1).values, dims=(1,))
    extended = _append_zero_column_no_check(formula)
    return torch.gather(extended, 1, fill_index)


def _sedimentation_motion_bounds_no_cache(
    *,
    moving: torch.Tensor,
    speed: torch.Tensor,
    dz1d: torch.Tensor,
    dt: float,
    one_based_levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ncol, nz = speed.shape
    moving_i64 = moving.to(torch.int64)
    ktop = torch.clamp_min(torch.max(one_based_levels.expand(ncol, nz) * moving_i64, dim=1).values, torch.ones((ncol,), dtype=torch.int64, device=speed.device))
    speed_safe = _clamp_tiny(speed)
    substep_candidates = torch.trunc(dt / (dz1d / speed_safe) + 1.0).to(torch.int64)
    substeps = torch.clamp_min(torch.max(substep_candidates * moving_i64, dim=1).values, torch.ones((ncol,), dtype=torch.int64, device=speed.device))
    ktop = torch.clamp_max(ktop, max(nz - 1, 0))
    return substeps, ktop


def rain_fallspeed_tensor(
    *,
    rhof: torch.Tensor,
    rr: torch.Tensor,
    ilamr: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    dt: float,
    compute_substeps: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = rr.shape[1]
    return _rain_fallspeed_kernel(rhof, rr, ilamr, dz1d, vt, vtn, _int_arange(0, nz, rr)[None, :], _int_arange(1, nz + 1, rr)[None, :], float(dt), bool(compute_substeps))


def _rain_fallspeed_kernel(
    rhof: torch.Tensor,
    rr: torch.Tensor,
    ilamr: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    zero_based_levels: torch.Tensor,
    one_based_levels: torch.Tensor,
    dt: float,
    compute_substeps: bool,
    _const_SCALAR_CRG_5=_SCALAR_CRG[5],
    _const_SCALAR_CRE_2=_SCALAR_CRE[2],
    _const_SCALAR_CRE_5=_SCALAR_CRE[5],
    _const_SCALAR_CRG_6=_SCALAR_CRG[6],
    _const_SCALAR_CRG_11=_SCALAR_CRG[11],
    _const_SCALAR_CRE_11=_SCALAR_CRE[11],
    _const_SCALAR_CRE_6=_SCALAR_CRE[6],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ncol, nz = rr.shape
    vt_tail = vt[:, nz]
    vtn_tail = vtn[:, nz]
    active = (rr > constants.R1) & (ilamr > 0.0)
    lamr = 1.0 / torch.where(ilamr > 0.0, ilamr, 1.0)
    vt_formula = rhof * constants.AV_R * _const_SCALAR_CRG_5 * constants.ORG3 * working_power(lamr, _const_SCALAR_CRE_2) * working_power(lamr + constants.FV_R, -_const_SCALAR_CRE_5)
    vtn_formula = rhof * constants.AV_R * _const_SCALAR_CRG_6 / _const_SCALAR_CRG_11 * working_power(lamr, _const_SCALAR_CRE_11) * working_power(lamr + constants.FV_R, -_const_SCALAR_CRE_6)
    vt_body = _suffix_fill_from_active_no_cache(vt_formula, vt_tail, active, zero_based_levels)
    vtn_body = _suffix_fill_from_active_no_cache(vtn_formula, vtn_tail, active, zero_based_levels)
    vt_updated = _append_column_no_check(vt_body, vt_tail)
    vtn_updated = _append_column_no_check(vtn_body, vtn_tail)
    if not compute_substeps:
        empty = torch.empty((0,), dtype=torch.int64, device=rr.device)
        return (vt_updated, vtn_updated, empty, empty)
    max_vt = torch.maximum(vt_body, vtn_body)
    moving = max_vt > 0.001
    substeps, ktop = _sedimentation_motion_bounds_no_cache(moving=moving, speed=max_vt, dz1d=dz1d, dt=dt, one_based_levels=one_based_levels)
    return (vt_updated, vtn_updated, substeps, ktop)


def _rain_fallspeed_zero_tail_kernel(
    rhof: torch.Tensor,
    rr: torch.Tensor,
    ilamr: torch.Tensor,
    dz1d: torch.Tensor,
    zero_based_levels: torch.Tensor,
    one_based_levels: torch.Tensor,
    dt: float,
    compute_substeps: bool,
    _const_SCALAR_CRG_5=_SCALAR_CRG[5],
    _const_SCALAR_CRE_2=_SCALAR_CRE[2],
    _const_SCALAR_CRE_5=_SCALAR_CRE[5],
    _const_SCALAR_CRG_6=_SCALAR_CRG[6],
    _const_SCALAR_CRG_11=_SCALAR_CRG[11],
    _const_SCALAR_CRE_11=_SCALAR_CRE[11],
    _const_SCALAR_CRE_6=_SCALAR_CRE[6],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    active = (rr > constants.R1) & (ilamr > 0.0)
    lamr = 1.0 / torch.where(ilamr > 0.0, ilamr, 1.0)
    vt_formula = rhof * constants.AV_R * _const_SCALAR_CRG_5 * constants.ORG3 * working_power(lamr, _const_SCALAR_CRE_2) * working_power(lamr + constants.FV_R, -_const_SCALAR_CRE_5)
    vtn_formula = rhof * constants.AV_R * _const_SCALAR_CRG_6 / _const_SCALAR_CRG_11 * working_power(lamr, _const_SCALAR_CRE_11) * working_power(lamr + constants.FV_R, -_const_SCALAR_CRE_6)
    vt_body = _suffix_fill_from_active_zero_tail_no_cache(vt_formula, active, zero_based_levels)
    vtn_body = _suffix_fill_from_active_zero_tail_no_cache(vtn_formula, active, zero_based_levels)
    vt_updated = _append_zero_column_no_check(vt_body)
    vtn_updated = _append_zero_column_no_check(vtn_body)
    if not compute_substeps:
        empty = torch.empty((0,), dtype=torch.int64, device=rr.device)
        return (vt_updated, vtn_updated, empty, empty)
    max_vt = torch.maximum(vt_body, vtn_body)
    moving = max_vt > 0.001
    substeps, ktop = _sedimentation_motion_bounds_no_cache(moving=moving, speed=max_vt, dz1d=dz1d, dt=dt, one_based_levels=one_based_levels)
    return (vt_updated, vtn_updated, substeps, ktop)


def graupel_fallspeed_tensor(*, rhof: torch.Tensor, rg: torch.Tensor, rb: torch.Tensor, idx: torch.Tensor, ilamg: torch.Tensor, dz1d: torch.Tensor, vt: torch.Tensor, vtn: torch.Tensor, dt: float, compute_substeps: bool=True, av_g_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = rg.shape[1]
    common_args = (rhof, rg, rb, idx, ilamg, dz1d, vt, vtn, _static("GRAUPEL_CGG", rg), _int_arange(0, nz, rg)[None, :], _int_arange(1, nz + 1, rg)[None, :], float(dt), bool(compute_substeps))
    return _graupel_fallspeed_single_kernel(*common_args, *(() if av_g_scale is None else (av_g_scale,)))


def _graupel_fallspeed_finish(
    rhof: torch.Tensor,
    rg: torch.Tensor,
    ilamg: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    cgg: torch.Tensor,
    idx: torch.Tensor,
    afall: torch.Tensor | float,
    bfall: torch.Tensor | float,
    zero_based_levels: torch.Tensor,
    one_based_levels: torch.Tensor,
    dt: float,
    compute_substeps: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ncol, nz = rg.shape
    vt_tail = vt[:, nz]
    vtn_tail = vtn[:, nz]
    active = (rg > constants.R1) & (ilamg > 0.0)
    idx0 = torch.clamp(idx.to(torch.int64), 1, constants.NRHG) - 1
    ilamg_safe = torch.where(ilamg > 0.0, ilamg, 1.0)
    # A Python exponent: an FP32 power with one rounding at every buffer length (``working_power``).
    ilamg_bfall = working_power(ilamg_safe, bfall) if type(bfall) is float else ilamg_safe ** bfall
    vt_formula = rhof * afall * cgg[5, idx0] * constants.OGG3 * ilamg_bfall
    if constants.MU_G == 0.0:
        vtn_formula = rhof * afall * cgg[6, idx0] / cgg[11, idx0] * ilamg_bfall
    else:
        vtn_formula = rhof * afall * cgg[7, idx0] * constants.OGG2 * ilamg_bfall
    vt_body = _suffix_fill_from_active_no_cache(vt_formula, vt_tail, active, zero_based_levels)
    vtn_body = _suffix_fill_from_active_no_cache(vtn_formula, vtn_tail, active, zero_based_levels)
    vt_updated = _append_column_no_check(vt_body, vt_tail)
    vtn_updated = _append_column_no_check(vtn_body, vtn_tail)
    if not compute_substeps:
        empty = torch.empty((0,), dtype=torch.int64, device=rg.device)
        return (vt_updated, vtn_updated, empty, empty)
    moving = vt_body > 0.001
    substeps, ktop = _sedimentation_motion_bounds_no_cache(moving=moving, speed=vt_body, dz1d=dz1d, dt=dt, one_based_levels=one_based_levels)
    return (vt_updated, vtn_updated, substeps, ktop)


def _graupel_fallspeed_finish_zero_tail(
    rhof: torch.Tensor,
    rg: torch.Tensor,
    ilamg: torch.Tensor,
    dz1d: torch.Tensor,
    cgg: torch.Tensor,
    idx: torch.Tensor,
    afall: torch.Tensor | float,
    bfall: torch.Tensor | float,
    zero_based_levels: torch.Tensor,
    one_based_levels: torch.Tensor,
    dt: float,
    compute_substeps: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    active = (rg > constants.R1) & (ilamg > 0.0)
    idx0 = torch.clamp(idx.to(torch.int64), 1, constants.NRHG) - 1
    ilamg_safe = torch.where(ilamg > 0.0, ilamg, 1.0)
    # A Python exponent: an FP32 power with one rounding at every buffer length (``working_power``).
    ilamg_bfall = working_power(ilamg_safe, bfall) if type(bfall) is float else ilamg_safe ** bfall
    vt_formula = rhof * afall * cgg[5, idx0] * constants.OGG3 * ilamg_bfall
    if constants.MU_G == 0.0:
        vtn_formula = rhof * afall * cgg[6, idx0] / cgg[11, idx0] * ilamg_bfall
    else:
        vtn_formula = rhof * afall * cgg[7, idx0] * constants.OGG2 * ilamg_bfall
    vt_body = _suffix_fill_from_active_zero_tail_no_cache(vt_formula, active, zero_based_levels)
    vtn_body = _suffix_fill_from_active_zero_tail_no_cache(vtn_formula, active, zero_based_levels)
    vt_updated = _append_zero_column_no_check(vt_body)
    vtn_updated = _append_zero_column_no_check(vtn_body)
    if not compute_substeps:
        empty = torch.empty((0,), dtype=torch.int64, device=rg.device)
        return (vt_updated, vtn_updated, empty, empty)
    moving = vt_body > 0.001
    substeps, ktop = _sedimentation_motion_bounds_no_cache(moving=moving, speed=vt_body, dz1d=dz1d, dt=dt, one_based_levels=one_based_levels)
    return (vt_updated, vtn_updated, substeps, ktop)


def _graupel_fallspeed_single_kernel(
    rhof: torch.Tensor,
    rg: torch.Tensor,
    rb: torch.Tensor,
    idx: torch.Tensor,
    ilamg: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    cgg: torch.Tensor,
    zero_based_levels: torch.Tensor,
    one_based_levels: torch.Tensor,
    dt: float,
    compute_substeps: bool,
    av_g_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del rb
    afall = constants.AV_G_OLD if av_g_scale is None else constants.AV_G_OLD * av_g_scale
    return _graupel_fallspeed_finish(rhof, rg, ilamg, dz1d, vt, vtn, cgg, idx, afall, constants.BV_G_OLD, zero_based_levels, one_based_levels, dt, compute_substeps)


def _graupel_fallspeed_single_zero_tail_kernel(rhof: torch.Tensor, rg: torch.Tensor, rb: torch.Tensor, idx: torch.Tensor, ilamg: torch.Tensor, dz1d: torch.Tensor, cgg: torch.Tensor, zero_based_levels: torch.Tensor, one_based_levels: torch.Tensor, dt: float, compute_substeps: bool, av_g_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del rb
    afall = constants.AV_G_OLD if av_g_scale is None else constants.AV_G_OLD * av_g_scale
    return _graupel_fallspeed_finish_zero_tail(rhof, rg, ilamg, dz1d, cgg, idx, afall, constants.BV_G_OLD, zero_based_levels, one_based_levels, dt, compute_substeps)


def snow_fallspeed_tensor(
    *,
    rhof: torch.Tensor,
    rs: torch.Tensor,
    prr_sml: torch.Tensor,
    smob: torch.Tensor,
    smoc: torch.Tensor,
    rr: torch.Tensor,
    vtrr: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtboost: torch.Tensor,
    dt: float,
    av_s_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Snow fall speeds, substep counts and top levels; ``av_s_scale`` (0-d tensor, None: no op) multiplies av_s."""
    nz = rs.shape[1]
    csg, cse = _static("SNOW_CSG", rs), _static("SNOW_CSE", rs)
    scale = () if av_s_scale is None else (av_s_scale,)
    levels = (_int_arange(0, nz, rs)[None, :], _int_arange(1, nz + 1, rs)[None, :])
    buffer = _lane_buffer(rs > float(constants.R1), "snow")
    if buffer is None:
        return _snow_fallspeed_kernel(rhof, rs, prr_sml, smob, smoc, rr, vtrr, dz1d, vt, vtboost, csg, cse, *levels, float(dt), *scale)
    # Lanes without snow (rs <= R1) never reach the result (the suffix fill reads active lanes only): their
    # speeds stay zero instead of the dense code's placeholder evaluation.
    lanes = _lane_gather(buffer, rhof, smob, smoc, rs > float(constants.R1))
    part = _snow_fall_speed_values(*lanes, csg, cse, *scale)
    (vts,) = _lane_merge(buffer, (torch.zeros_like(smob),), (part,))
    return _snow_fallspeed_finish(rs, prr_sml, vts, rr, vtrr, dz1d, vt, vtboost, *levels, float(dt))


def _snow_fallspeed_kernel(rhof: torch.Tensor, rs: torch.Tensor, prr_sml: torch.Tensor, smob: torch.Tensor, smoc: torch.Tensor, rr: torch.Tensor, vtrr: torch.Tensor, dz1d: torch.Tensor, vt: torch.Tensor, vtboost: torch.Tensor, csg: torch.Tensor, cse: torch.Tensor, zero_based_levels: torch.Tensor, one_based_levels: torch.Tensor, dt: float, av_s_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vts = _snow_fall_speed_values(rhof, smob, smoc, rs > constants.R1, csg, cse, av_s_scale)
    return _snow_fallspeed_finish(rs, prr_sml, vts, rr, vtrr, dz1d, vt, vtboost, zero_based_levels, one_based_levels, dt)


def _snow_fall_speed_values(rhof: torch.Tensor, smob: torch.Tensor, smoc: torch.Tensor, active: torch.Tensor, csg: torch.Tensor, cse: torch.Tensor, av_s_scale: torch.Tensor | None = None) -> torch.Tensor:
    # The source skips the formula below its snow-mass threshold. Safe unused
    # operands prevent overflowing powers from poisoning the masked VJP.
    smob_safe = torch.where(active, smob, 1.0)
    smoc_safe = torch.where(active, smoc, 1.0)
    if smob.device.type == "mps":
        # Both denominator terms contain mrat**(-BM_S-1). Cancel it before
        # powers, leaving the inverse moment ratio to the small BV_S exponent.
        inverse_moment = smoc_safe / smob_safe
        shift = inverse_moment * constants.FV_S
        t1 = constants.KAP0 * csg[3] * working_power(
            1.0 / (constants.LAM0 + shift), cse[3])
        t2 = constants.KAP1 * csg[9] * working_power(
            1.0 / (constants.LAM1 + shift), cse[9])
        t3 = constants.KAP0 * csg[0] * working_power(
            smob.new_full((), 1.0 / constants.LAM0), cse[0])
        t4 = constants.KAP1 * csg[6] * working_power(
            smob.new_full((), 1.0 / constants.LAM1), cse[6])
        av_s = smob.new_full((), constants.AV_S)
        if av_s_scale is not None:
            av_s = av_s * av_s_scale
        return rhof * av_s * working_power(inverse_moment, constants.BV_S) * (t1 + t2) / (t3 + t4)
    # Float32 runs evaluate the fall-speed moments in the wide dtype (float64; MPS takes the branch above) and round
    # vts once (float64 runs: unchanged). With
    # little snow mrat is large: mrat ** MU_S is huge and ils ** cse tiny, and the float32 backward of their product
    # overflows (NaN in a 24 h float32 window adjoint). This changes float32 vts at round-off level.
    work = wide_dtype(smob) if smob.dtype == torch.float32 else smob.dtype
    csg_w, cse_w = csg.to(work), cse.to(work)
    mrat = 1.0 / (smoc_safe.to(work) / smob_safe.to(work))
    ils1 = 1.0 / (mrat * constants.LAM0 + constants.FV_S)
    ils2 = 1.0 / (mrat * constants.LAM1 + constants.FV_S)
    t1_vts = constants.KAP0 * csg_w[3] * ils1 ** cse_w[3]
    t2_vts = constants.KAP1 * mrat ** constants.MU_S * csg_w[9] * ils2 ** cse_w[9]
    ils1 = 1.0 / (mrat * constants.LAM0)
    ils2 = 1.0 / (mrat * constants.LAM1)
    t3_vts = constants.KAP0 * csg_w[0] * ils1 ** cse_w[0]
    t4_vts = constants.KAP1 * mrat ** constants.MU_S * csg_w[6] * ils2 ** cse_w[6]
    av_s = constants.AV_S if av_s_scale is None else constants.AV_S * av_s_scale.to(work)
    return (rhof.to(work) * av_s * (t1_vts + t2_vts) / _clamp_tiny(t3_vts + t4_vts)).to(smob.dtype)


def _snow_fallspeed_finish(rs: torch.Tensor, prr_sml: torch.Tensor, vts: torch.Tensor, rr: torch.Tensor, vtrr: torch.Tensor, dz1d: torch.Tensor, vt: torch.Tensor, vtboost: torch.Tensor, zero_based_levels: torch.Tensor, one_based_levels: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ncol, nz = rs.shape
    vt_tail = vt[:, nz]
    active = rs > constants.R1
    sr = rs / _clamp_tiny(rs + rr)
    vt_melting = vts * sr + (1.0 - sr) * vtrr[:, :nz]
    vt_formula = torch.where(prr_sml > 0.0, vt_melting, vts * vtboost)
    vt_body = _suffix_fill_from_active_no_cache(vt_formula, vt_tail, active, zero_based_levels)
    moving = vt_body > 0.001
    substeps, ktop = _sedimentation_motion_bounds_no_cache(moving=moving, speed=vt_body, dz1d=dz1d, dt=dt, one_based_levels=one_based_levels)
    vt_updated = _append_column_no_check(vt_body, vt_tail)
    return (vt_updated, substeps, ktop)


def ice_fallspeed_tensor(
    *,
    rhof: torch.Tensor,
    ri: torch.Tensor,
    ilami: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = ri.shape[1]
    return _ice_fallspeed_kernel(rhof, ri, ilami, dz1d, vt, vtn, _int_arange(0, nz, ri)[None, :], _int_arange(1, nz + 1, ri)[None, :], float(dt))


def _ice_fallspeed_kernel(
    rhof: torch.Tensor,
    ri: torch.Tensor,
    ilami: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    zero_based_levels: torch.Tensor,
    one_based_levels: torch.Tensor,
    dt: float,
    _const_SCALAR_CIG_2=_SCALAR_CIG[2],
    _const_SCALAR_CIG_5=_SCALAR_CIG[5],
    _const_SCALAR_CIG_6=_SCALAR_CIG[6],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ncol, nz = ri.shape
    vt_tail = vt[:, nz]
    vtn_tail = vtn[:, nz]
    active = ri > constants.R1
    ilami_safe = torch.where(ilami > 0.0, ilami, 0.0)
    # Keep the source's coefficient operations separate before sedimentation.
    vt_formula = rhof * constants.AV_I * float(_const_SCALAR_CIG_2) * constants.OIG2 * ilami_safe
    vtn_formula = rhof * constants.AV_I * float(_const_SCALAR_CIG_5) / float(_const_SCALAR_CIG_6) * ilami_safe
    vt_body = _suffix_fill_from_active_no_cache(vt_formula, vt_tail, active, zero_based_levels)
    vtn_body = _suffix_fill_from_active_no_cache(vtn_formula, vtn_tail, active, zero_based_levels)
    moving = vt_body > 0.001
    substeps, ktop = _sedimentation_motion_bounds_no_cache(moving=moving, speed=vt_body, dz1d=dz1d, dt=dt, one_based_levels=one_based_levels)
    vt_updated = _append_column_no_check(vt_body, vt_tail)
    vtn_updated = _append_column_no_check(vtn_body, vtn_tail)
    return (vt_updated, vtn_updated, substeps, ktop)


def cloud_fallspeed_tensor(
    *,
    rhof: torch.Tensor,
    w1d: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    ilamc: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nz = rc.shape[1]
    return _cloud_fallspeed_kernel(rhof, w1d, rc, nc, ilamc, dz1d, vt, vtn, _static("CLOUD_CCG", rc)[4], _static("CLOUD_OCG2", rc), _static("CLOUD_CCG", rc)[3], _static("CLOUD_OCG1", rc), _int_arange(1, nz, rc)[None, :], _int_arange(1, nz + 1, rc)[None, :])


def _cloud_fallspeed_kernel(
    rhof: torch.Tensor,
    w1d: torch.Tensor,
    rc: torch.Tensor,
    nc: torch.Tensor,
    ilamc: torch.Tensor,
    dz1d: torch.Tensor,
    vt: torch.Tensor,
    vtn: torch.Tensor,
    ccg4_table: torch.Tensor,
    ocg2_table: torch.Tensor,
    ccg3_table: torch.Tensor,
    ocg1_table: torch.Tensor,
    scan_levels: torch.Tensor,
    body_levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ncol, nz = rc.shape
    hgt_before = _prepend_zero_column_no_check(level_prefix(dz1d[:, :nz - 2], 1))
    scan_active = hgt_before <= 500.0
    cloud_candidates = scan_levels.expand(ncol, nz - 1) * (scan_active & (rc[:, :nz - 1] > constants.R2)).to(torch.int64)
    ktop = torch.max(cloud_candidates, dim=1).values
    ktop = torch.clamp_min(ktop, torch.ones((ncol,), dtype=torch.int64, device=rc.device))
    nu_c = _cloud_nuc_no_cache(torch.clamp_min(nc, constants.NT_C_MIN))
    table_index = nu_c.to(torch.int64) - 1
    ccg4 = ccg4_table[table_index]
    ocg2 = ocg2_table[table_index]
    ccg3 = ccg3_table[table_index]
    ocg1 = ocg1_table[table_index]
    av_c = constants.AV_C
    ilamc2 = _square(ilamc)
    vt_formula = rhof * av_c * ccg4 * ocg2 * ilamc2
    vtn_formula = rhof * av_c * ccg3 * ocg1 * ilamc2
    level_active = (body_levels <= ktop[:, None]) & (rc > constants.R1) & (w1d < 0.1)
    vt_body = torch.where(level_active, vt_formula, vt[:, :nz])
    vtn_body = torch.where(level_active, vtn_formula, vtn[:, :nz])
    vt_updated = _append_column_no_check(vt_body, vt[:, nz])
    vtn_updated = _append_column_no_check(vtn_body, vtn[:, nz])
    return (vt_updated, vtn_updated, ktop)


def _species_tensor(*components: torch.Tensor) -> torch.Tensor:
    return torch.stack(components, dim=0)


def _masked_merge_components(
    mask: torch.Tensor,
    current: tuple[torch.Tensor, ...],
    replacement: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.where(mask, replacement_component, current_component)
        for current_component, replacement_component in zip(current, replacement, strict=True)
    )


def _masked_update_mapping(
    updated: dict[str, torch.Tensor],
    mask: torch.Tensor,
    replacements: Mapping[str, torch.Tensor],
) -> None:
    names = tuple(replacements)
    merged = _masked_merge_components(
        mask,
        tuple(updated[name] for name in names),
        tuple(replacements[name] for name in names),
    )
    for name, values in zip(names, merged, strict=True):
        updated[name] = values


def _sedimentation_steps_tensor(steps: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """A per-column substep count or top level as int64 on the device of ``reference``."""
    return steps.to(dtype=torch.int64, device=reference.device)


def _species_limit_tensor(limits: torch.Tensor | tuple[float, ...], *, reference: torch.Tensor) -> torch.Tensor:
    """The lower limit of each species of ``reference`` ([species, ncol, nz]): a packed [species, ncol, 1] tensor of
    limits (the joint rain-graupel recurrence) or one number per species."""
    if isinstance(limits, torch.Tensor):
        return limits.to(dtype=reference.dtype, device=reference.device).expand_as(reference)
    species_count, ncol, _ = reference.shape
    packed = torch.empty((species_count, ncol, 1), **_factory(reference))
    for index, limit in enumerate(limits):
        packed[index] = float(limit)
    return packed


def _sedimentation_species_tensor_active_step(
    xr: torch.Tensor,
    vt: torch.Tensor,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    xten: torch.Tensor,
    limit_tensor: torch.Tensor,
    steps_tensor: torch.Tensor,
    ktop_tensor: torch.Tensor,
    active_step: torch.Tensor,
    precip: torch.Tensor | None,
    dt: float,
    precip_species_index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    species_count, ncol, nz = xr.shape
    inv_steps = 1.0 / steps_tensor.to(dtype=xr.dtype)
    sed_r = vt[:, :, :nz] * xr
    flux = torch.empty_like(xr)
    flux[:, :, :-1] = sed_r[:, :, 1:] - sed_r[:, :, :-1]
    flux[:, :, -1] = -sed_r[:, :, -1]
    levels = torch.arange(1, nz + 1, dtype=torch.int64, device=xr.device)[None, None, :]
    level_active = active_step[None, :, None] & ((levels == nz) | (ktop_tensor[None, :, None] >= levels))
    odz = 1.0 / dz1d
    orho = 1.0 / rho
    inv_steps_3d = inv_steps[None, :, None]
    xten_candidate = xten + flux * odz[None, :, :] * inv_steps_3d * orho[None, :, :]
    xr_candidate = torch.maximum(limit_tensor, xr + flux * odz[None, :, :] * dt * inv_steps_3d)
    xten_updated = torch.where(level_active, xten_candidate, xten)
    xr_updated = torch.where(level_active, xr_candidate, xr)
    precip_updated = precip
    if precip is not None:
        precip_candidate = precip + sed_r[precip_species_index, :, 0] * dt * inv_steps
        # The same boundary flux leaves the column, even when the donor drains completely.
        precip_active = active_step
        precip_updated = torch.where(precip_active, precip_candidate, precip)
    return xr_updated, xten_updated, precip_updated


def _sedimentation_pair_components_active_step(
    xr0: torch.Tensor,
    xr1: torch.Tensor,
    vt0: torch.Tensor,
    vt1: torch.Tensor,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    xten0: torch.Tensor,
    xten1: torch.Tensor,
    steps_tensor: torch.Tensor,
    ktop_tensor: torch.Tensor,
    precip: torch.Tensor,
    dt: float,
    limit0: float,
    limit1: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ncol, nz = xr0.shape
    inv_steps = 1.0 / steps_tensor.to(dtype=xr0.dtype)
    sed0 = vt0[:, :nz] * xr0
    sed1 = vt1[:, :nz] * xr1
    flux0 = torch.empty_like(xr0)
    flux1 = torch.empty_like(xr1)
    flux0[:, :-1] = sed0[:, 1:] - sed0[:, :-1]
    flux1[:, :-1] = sed1[:, 1:] - sed1[:, :-1]
    flux0[:, -1] = -sed0[:, -1]
    flux1[:, -1] = -sed1[:, -1]
    levels = torch.arange(1, nz + 1, dtype=torch.int64, device=xr0.device)[None, :]
    active_step = steps_tensor > 0
    level_active = active_step[:, None] & ((levels == nz) | (ktop_tensor[:, None] >= levels))
    odz = 1.0 / dz1d
    orho = 1.0 / rho
    inv_steps_2d = inv_steps[:, None]
    xten0_candidate = xten0 + flux0 * odz * inv_steps_2d * orho
    xten1_candidate = xten1 + flux1 * odz * inv_steps_2d * orho
    xr0_candidate = torch.clamp_min(xr0 + flux0 * odz * dt * inv_steps_2d, limit0)
    xr1_candidate = torch.clamp_min(xr1 + flux1 * odz * dt * inv_steps_2d, limit1)
    xr0_updated = torch.where(level_active, xr0_candidate, xr0)
    xr1_updated = torch.where(level_active, xr1_candidate, xr1)
    xten0_updated = torch.where(level_active, xten0_candidate, xten0)
    xten1_updated = torch.where(level_active, xten1_candidate, xten1)
    precip_candidate = precip + sed0[:, 0] * dt * inv_steps
    precip_active = active_step
    precip_updated = torch.where(precip_active, precip_candidate, precip)
    return xr0_updated, xr1_updated, xten0_updated, xten1_updated, precip_updated


def _cloud_sedimentation_steps(
    vt: torch.Tensor, vtn: torch.Tensor, dz: torch.Tensor, dt: float,
) -> torch.Tensor:
    """CFL < 1 for both cloud moments, without a host read."""
    courant = dt * torch.maximum(vt[:, :dz.shape[1]], vtn[:, :dz.shape[1]]) / dz
    return torch.trunc(courant.amax(dim=1)).to(torch.int64) + 1


def _cloud_sedimentation_recurrence(
    rc: torch.Tensor,
    nc: torch.Tensor,
    vtrc: torch.Tensor,
    vtnc: torch.Tensor,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    qcten: torch.Tensor,
    ncten: torch.Tensor,
    cloud_steps: torch.Tensor,
    cloud_ktop: torch.Tensor,
    cloud_precip: torch.Tensor,
    loop_count: int,
    dt: float,
) -> tuple[torch.Tensor, ...]:
    """Use the existing flux-form Eulerian recurrence for both cloud moments."""
    xr = _species_tensor(rc, nc)
    out, tendency, ground = _eulerian_sedimentation_species_recurrence(
        xr, _species_tensor(vtrc, vtnc), dz1d, rho,
        _species_tensor(qcten, ncten), _species_limit_tensor((0.0, constants.R2), reference=xr),
        cloud_steps, cloud_ktop, cloud_precip, loop_count, dt, 0)
    return out[0], out[1], tendency[0], tendency[1], ground


def sedimentation_gravity_heating(
    tendency: torch.Tensor,
    rho: torch.Tensor,
    dz: torch.Tensor,
    inverse_heat_capacity: torch.Tensor,
) -> torch.Tensor:
    """Return terminal-fall dissipation on the native cell-centre gravity stencil.

    The conservative sedimentation increment determines each downward face flux
    uniquely, with zero inflow at the lid. Averaging adjacent face fluxes gives
    local gravitational work, g*F. This is a flux reconstruction, not an energy
    residual or temperature adjustment. Independent ground-flux checks remain
    necessary: the reconstruction cannot establish water conservation.
    """
    change = tendency * rho * dz
    lower = torch.flip(level_prefix(torch.flip(-change, dims=(1,)), 1), dims=(1,))
    upper = torch.nn.functional.pad(lower[:, 1:], (0, 1))
    return (9.80665 * 0.5) * (upper + lower) * inverse_heat_capacity / rho


def _sedimentation_tensor_active_step(
    xr: torch.Tensor,
    vt: torch.Tensor,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    xten: torch.Tensor,
    limit_tensor: torch.Tensor,
    steps_tensor: torch.Tensor,
    ktop_tensor: torch.Tensor,
    active_step: torch.Tensor,
    precip: torch.Tensor | None,
    dt: float,
    precip_count: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    ncol, nz = xr.shape
    inv_steps = 1.0 / steps_tensor.to(dtype=xr.dtype)
    sed_r = vt[:, :nz] * xr
    flux = torch.empty_like(xr)
    flux[:, :-1] = sed_r[:, 1:] - sed_r[:, :-1]
    flux[:, -1:] = -sed_r[:, -1:]
    levels = torch.arange(1, nz + 1, dtype=torch.int64, device=xr.device)[None, :]
    level_active = active_step[:, None] & ((levels == nz) | (ktop_tensor[:, None] >= levels))
    odz = 1.0 / dz1d
    orho = 1.0 / rho
    xten_candidate = xten + flux * odz * inv_steps[:, None] * orho
    xr_candidate = torch.maximum(limit_tensor, xr + flux * odz * dt * inv_steps[:, None])
    xten_updated = torch.where(level_active, xten_candidate, xten)
    xr_updated = torch.where(level_active, xr_candidate, xr)
    precip_updated = precip
    if precip is not None:
        precip_rows = ncol if precip_count is None else int(precip_count)
        precip_candidate = precip + sed_r[:precip_rows, 0] * dt * inv_steps[:precip_rows]
        precip_active = active_step[:precip_rows]
        precip_updated = torch.where(precip_active, precip_candidate, precip)
    return xr_updated, xten_updated, precip_updated


def _gather_lastdim_valid(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return torch.gather(values, -1, torch.clamp(index, 0, values.shape[-1] - 1).to(torch.int64))


def _ppm_face_values(
    qa: torch.Tensor, dip: torch.Tensor, dim: torch.Tensor, dza: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upper and lower face values (``qpi``, ``qmi``) of levels 1..nz-1 of the parabolic reconstruction in
    ``semilagrangian_sedimentation`` (module_mp_tempo_main.F90); a level whose faces fail the test takes its
    cell mean ``qa`` on both faces."""
    nz = qa.shape[-1] - 1
    qpi_formula = qa[..., 1:nz] + 0.5 * (dip + dim) * dza[..., 1:nz]
    qmi_formula = 2.0 * qa[..., 1:nz] - qpi_formula
    # Upstream TEMPO resets on qpi > 0, which keeps a negative upper face: the remapped cell then goes negative, the
    # limit clips it to zero and water appears. This resets on qpi < 0, as for qmi, so the scheme conserves the
    # falling mass; the Fortran TEMPO used for comparison carries the same change.
    reset = (dip * dim <= 0.0) | (qpi_formula < 0.0) | (qmi_formula < 0.0)
    return torch.where(reset, qa[..., 1:nz], qpi_formula), torch.where(reset, qa[..., 1:nz], qmi_formula)


def _semilagrangian_fortran_ordered_species_tensor(
    *,
    dz1d: torch.Tensor,
    rho: torch.Tensor,
    xr: torch.Tensor,
    xten: torch.Tensor,
    vt: torch.Tensor,
    limit_tensor: torch.Tensor,
    precip: torch.Tensor | tuple[torch.Tensor, ...] | None,
    precip_species_index: int | tuple[int, ...],
    steps_tensor: torch.Tensor,
    dt: float,
    odt: float,
    step_index: int | torch.Tensor,
    zi: torch.Tensor | None = None,
    window_sources: int | None,
    note_window_overflow: Callable[[torch.Tensor], Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | tuple[torch.Tensor, ...] | None]:
    """One ``semilagrangian_sedimentation`` call per species in the Fortran operation order.

    ``note_window_overflow`` receives the window-overflow condition (default: region ``tempo.window`` of the
    device flag); the substep region collects it instead, as it may not write the flag (an input of the region).

    ``module_mp_tempo_main.F90:1562-1749``: ``zi`` by sequential sums, the ``wi``
    diffusivity limiter as the top-down recurrence on ``decfl``, arrival points
    ``zi - wi*dt*(1/steps)``, the same-cell quadratic formula, source sums in
    increasing source order (masked adds of exact zeros keep that order), and
    ``max(xr, limit)`` with the tendency update on every processed level. Discrete
    choices are masks; loops run over static level counts, never tensor values.
    Only the ordered accumulations and the ``decfl`` recurrence loop over levels;
    level-independent operands are formed once with the same per-element arithmetic.

    Species of several calls share one evaluation: ``steps_tensor`` is [ncol] (one count for
    every species) or [species, ncol] (each species its own call's count), and ``precip`` with
    ``precip_species_index`` may be tuples (one accumulator per call, read from that call's
    species). ``zi`` may be passed in from ``_semilagrangian_ordered_zi(dz1d)``.
    """
    species_count, ncol, nz = xr.shape
    if nz < 4:
        raise ValueError("Fortran-ordered semi-Lagrangian sedimentation requires at least four levels")
    active_step = steps_tensor > step_index
    steps_float = torch.clamp_min(steps_tensor.to(dtype=xr.dtype), 1.0)
    inv_steps = 1.0 / steps_float
    con1 = 0.05
    dz_columns = dz1d.unbind(dim=1)
    if zi is None:
        zi = _semilagrangian_ordered_zi(dz1d)
    v = vt[..., : nz + 1]
    mid = (9.0 / 16.0) * (v[..., 2 : nz - 1] + v[..., 1 : nz - 2]) - (1.0 / 16.0) * (v[..., 3:nz] + v[..., : nz - 3])
    interior = torch.cat((0.5 * (v[..., 1:2] + v[..., 0:1]), mid,
                          0.5 * (v[..., nz - 1:nz] + v[..., nz - 2:nz - 1])), dim=-1)
    # The v==0 fix-up reads v[j-1], never the updated wi, so it is elementwise.
    interior = torch.where(v[..., 1:nz] == 0.0, v[..., 0 : nz - 1], interior)
    wi_columns = [v[..., 0], *interior.unbind(dim=-1), v[..., nz]]
    # Limiter term ((con1*dz)*odt)*steps does not depend on the recurrence.
    limiter = (con1 * dz1d * odt * steps_float[..., None]).unbind(dim=-1)
    for j in range(nz - 1, -1, -1):
        decfl = (wi_columns[j + 1] - wi_columns[j]) * dt * inv_steps / dz_columns[j]
        limited = wi_columns[j + 1] - limiter[j]
        wi_columns[j] = torch.where(decfl > con1, limited, wi_columns[j])
    # Level-major assembly keeps the recurrence rows contiguous. Stacking on
    # the last axis makes generated per-level copy kernels write with stride nz.
    wi = torch.stack(wi_columns, dim=0).movedim(0, -1)
    za = torch.cat((zi - wi * dt * inv_steps[..., None],
                    zi[None, :, nz:nz + 1].expand(species_count, -1, -1)), dim=-1)
    dza = za[..., 1:] - za[..., :-1]
    qa = torch.cat((xr * dz1d / _safe_denominator_no_cache(dza[..., :nz]),
                    torch.zeros_like(xr[..., :1])), dim=-1)
    dip = (qa[..., 2 : nz + 1] - qa[..., 1:nz]) / _safe_denominator_no_cache(dza[..., 2 : nz + 1] + dza[..., 1:nz])
    dim = (qa[..., 1:nz] - qa[..., : nz - 1]) / _safe_denominator_no_cache(dza[..., : nz - 1] + dza[..., 1:nz])
    qpi_inner, qmi_inner = _ppm_face_values(qa, dip, dim, dza)
    qpi = torch.cat((qa[..., :1], qpi_inner, qa[..., nz:]), dim=-1)
    qmi = torch.cat((qa[..., :1], qmi_inner, qa[..., nz:]), dim=-1)

    zi_low = zi[:, :nz].expand(species_count, ncol, nz)
    zi_high = zi[:, 1:].expand(species_count, ncol, nz)
    step_mask = active_step.expand(species_count, ncol)
    process = step_mask[..., None] & (zi_low < za[..., nz : nz + 1])
    # Neighboring destinations share interfaces; retain the same left-insertion rule.
    interfaces = zi.expand(species_count, ncol, nz + 1)
    interface_indices = torch.searchsorted(za.contiguous(), interfaces.contiguous(), right=False)
    kb_index = interface_indices[..., :-1]
    kt = interface_indices[..., 1:]
    kb = torch.clamp(kb_index, 1, nz)
    same = process & (kt == kb)
    greater = process & (kt > kb)
    kb0 = kb - 1
    kt0 = kt - 1
    za_kb = _gather_lastdim_valid(za, kb0)
    dza_kb = _gather_lastdim_valid(dza, kb0)
    qa_kb = _gather_lastdim_valid(qa, kb0)
    qpi_kb = _gather_lastdim_valid(qpi, kb0)
    qmi_kb = _gather_lastdim_valid(qmi, kb0)
    either = same | greater
    tl = (zi_low - za_kb) / torch.where(either, dza_kb, 1.0)
    th_same = (zi_high - za_kb) / torch.where(same, dza_kb, 1.0)
    qqd_kb = 0.5 * (qpi_kb - qmi_kb)
    qqh_same = qqd_kb * (th_same * th_same) + qmi_kb * th_same
    qql = qqd_kb * (tl * tl) + qmi_kb * tl
    xr_same = (qqh_same - qql) / torch.where(same, th_same - tl, 1.0)
    zsum = (1.0 - tl) * dza_kb
    qsum = (qa_kb - qql) * dza_kb
    # Inner arrival cells m (kb0 < m < kt0) of destination k join its sums in increasing order, as the
    # Fortran loop does (base, then cells kb+1..kt-1). Each destination reads them from its own column row,
    # one source offset per step of a static window: ``window_sources`` bounds the
    # sources of a destination (kt - kb + 1; None: every level). A destination with more inner cells sets
    # overflow region tempo.window and the driver reruns the step with a wider window.
    max_sources = nz + 1 if window_sources is None else min(nz + 1, window_sources)
    inner_count = torch.where(greater, kt0 - kb0 - 1, 0)
    if max_sources < nz + 1:
        (note_window_overflow or _note_window_overflow)((greater & (inner_count > max_sources - 2)).any())
    z_terms = dza[..., :nz]
    zsum, qsum = _ordered_inner_sums(zsum, qsum, z_terms, qa[..., :nz] * z_terms, kb0 + 1, inner_count,
                                     max_sources - 2)
    za_kt = _gather_lastdim_valid(za, kt0)
    dza_kt = _gather_lastdim_valid(dza, kt0)
    qpi_kt = _gather_lastdim_valid(qpi, kt0)
    qmi_kt = _gather_lastdim_valid(qmi, kt0)
    th = (zi_high - za_kt) / torch.where(greater, dza_kt, 1.0)
    qqd_kt = 0.5 * (qpi_kt - qmi_kt)
    dqh = qqd_kt * (th * th) + qmi_kt * th
    zsum = zsum + th * dza_kt
    qsum = qsum + dqh * dza_kt
    xr_greater = qsum / torch.where(greater, zsum, 1.0)
    candidate = torch.where(same, xr_same, torch.where(greater, xr_greater, xr))
    candidate = torch.maximum(candidate, limit_tensor)
    xten_candidate = xten + (candidate - xr) * (1.0 / rho[None, :, :]) * odt
    xr_updated = torch.where(process, candidate, xr)
    xten_updated = torch.where(process, xten_candidate, xten)

    if precip is None:
        return xr_updated, xten_updated, None
    if isinstance(precip, torch.Tensor):
        return xr_updated, xten_updated, _semilagrangian_ordered_precip(
            precip, int(precip_species_index), step_mask, za, dza, qa, qpi, qmi)
    return xr_updated, xten_updated, tuple(
        _semilagrangian_ordered_precip(value, int(index), step_mask, za, dza, qa, qpi, qmi)
        for value, index in zip(precip, precip_species_index, strict=True))


def _ordered_inner_sums(
    zsum: torch.Tensor,
    qsum: torch.Tensor,
    z_terms: torch.Tensor,
    q_terms: torch.Tensor,
    first: torch.Tensor,
    count: torch.Tensor,
    offsets: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``zsum + z_terms[first] + ... + z_terms[first + count - 1]`` along the last axis, added in increasing
    order, and the same for ``qsum`` and ``q_terms``. ``offsets`` is the static loop bound: at most that many
    terms join; an entry with ``count <= 0`` is returned unchanged. ``first + count <= z_terms.shape[-1]``."""
    nz = z_terms.shape[-1]
    for offset in range(offsets):
        source = torch.clamp(first + offset, max=nz - 1)
        inner = count > offset
        zsum = torch.where(inner, zsum + torch.gather(z_terms, -1, source), zsum)
        qsum = torch.where(inner, qsum + torch.gather(q_terms, -1, source), qsum)
    return zsum, qsum


def _semilagrangian_ordered_zi(dz1d: torch.Tensor) -> torch.Tensor:
    """Interface heights ``zi`` of ``semilagrangian_sedimentation`` by sequential sums of ``dz``."""
    ncol, nz = dz1d.shape
    dz_columns = dz1d.unbind(dim=1)
    zi_columns = [torch.zeros_like(dz_columns[0])]
    for k in range(nz):
        zi_columns.append(zi_columns[-1] + dz_columns[k])
    return torch.stack(zi_columns, dim=1)


def _semilagrangian_ordered_precip(
    precip: torch.Tensor,
    precip_species_index: int,
    step_mask: torch.Tensor,
    za: torch.Tensor,
    dza: torch.Tensor,
    qa: torch.Tensor,
    qpi: torch.Tensor,
    qmi: torch.Tensor,
) -> torch.Tensor:
    """The surface accumulator of one call, from its precipitating species (Fortran level order)."""
    nz = qa.shape[-1] - 1
    precip_updated = precip
    rows = precip.shape[0]
    za_low = za[precip_species_index, :rows, :nz]
    za_high = za[precip_species_index, :rows, 1 : nz + 1]
    dza_p = dza[precip_species_index, :rows, :nz]
    qa_p = qa[precip_species_index, :rows, :nz]
    qpi_p = qpi[precip_species_index, :rows, :nz]
    qmi_p = qmi[precip_species_index, :rows, :nz]
    below = za_low < 0.0
    raw_fully = below & (za_high <= 0.0)
    raw_partial = (~raw_fully) & below & (za_high > 0.0)
    # A column stays open until its first partial level: exclusive count of
    # earlier partial levels is zero (integer arithmetic, exact).
    earlier = torch.cumsum(raw_partial.to(torch.int32), dim=-1) - raw_partial.to(torch.int32)
    open_column = step_mask[precip_species_index, :rows, None] & (earlier == 0)
    fully = open_column & raw_fully
    partial = open_column & raw_partial
    th_p = (0.0 - za_low) / torch.where(partial, dza_p, 1.0)
    qqd_p = 0.5 * (qpi_p - qmi_p)
    qqh_p = qqd_p * (th_p * th_p) + qmi_p * th_p
    # Level-major copies make each ordered precip term a contiguous slice.
    contribution = torch.where(fully, qa_p * dza_p, qqh_p * dza_p).t().contiguous().unbind(dim=0)
    selected = (fully | partial).t().contiguous().unbind(dim=0)
    for k in range(nz):
        precip_updated = torch.where(selected[k], precip_updated + contribution[k], precip_updated)
    return precip_updated


def freeze_cloud_melt_ice_tensor(
    *,
    temp: torch.Tensor,
    rho: torch.Tensor,
    ocp: torch.Tensor,
    qi1d: torch.Tensor,
    ni1d: torch.Tensor,
    qiten: torch.Tensor,
    niten: torch.Tensor,
    qc1d: torch.Tensor,
    qcten: torch.Tensor,
    ncten: torch.Tensor,
    tten: torch.Tensor,
    dt: float,
    odt: float,
    ncsave: torch.Tensor,
    phase_temperature: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    qiten_work = qiten
    niten_work = niten
    qcten_work = qcten
    ncten_work = ncten
    tten_work = tten
    dt_value = _scalar(dt, temp)
    odt_value = _scalar(odt, temp)

    xri = torch.clamp_min(qi1d + qiten_work * dt_value, _scalar(0.0, temp))
    # Physics change: upstream TEMPO melts any ice and freezes any cloud water above zero. This uses the R1 presence
    # cutoff of the cloud and ice checks, so round-off remnants below R1 do not move number or heat.
    # The kernel below makes the same test.
    melt = (temp > _scalar(constants.T0, temp)) & (xri > _scalar(constants.R1, temp))
    qcten_work = torch.where(melt, qcten_work + xri * odt_value, qcten_work)
    ncten_work = torch.where(melt, ncten_work + ni1d * odt_value, ncten_work)
    qiten_work = torch.where(melt, qiten_work - xri * odt_value, qiten_work)
    niten_work = torch.where(melt, -ni1d * odt_value, niten_work)
    lfus2 = FUSION_HEAT  # constant-kappa: liquid and ice heat capacities are zero
    tten_work = torch.where(melt, tten_work - lfus2 * ocp * xri * odt_value, tten_work)

    xrc = torch.clamp_min(qc1d + qcten_work * dt_value, _scalar(0.0, temp))
    freeze = (temp < _scalar(_HOMOGENEOUS_FREEZING_TEMPERATURE, temp)) & (xrc > _scalar(constants.R1, temp))
    xnc = ncsave / rho + ncten_work * dt_value
    qiten_work = torch.where(freeze, qiten_work + xrc * odt_value, qiten_work)
    niten_work = torch.where(freeze, niten_work + xnc * odt_value, niten_work)
    qcten_work = torch.where(freeze, qcten_work - xrc * odt_value, qcten_work)
    ncten_work = torch.where(freeze, ncten_work - xnc * odt_value, ncten_work)
    tten_work = torch.where(freeze, tten_work + lfus2 * ocp * xrc * odt_value, tten_work)
    return {
        "qiten": qiten_work,
        "niten": niten_work,
        "qcten": qcten_work,
        "ncten": ncten_work,
        "tten": tten_work,
    }


def freezing_rain_tensor(
    *,
    temp: torch.Tensor,
    rain_precip: torch.Tensor,
    cloud_precip: torch.Tensor | None = None,
) -> torch.Tensor:
    surface_temp = temp[:, 0] if temp.ndim == 2 else temp
    mask = surface_temp - _scalar(constants.T0, surface_temp) < _scalar(-0.5, surface_temp)
    values = rain_precip
    if cloud_precip is not None:
        values = values + cloud_precip
    return torch.where(mask, values, 0.0)


def reflectivity_10cm_tensor(
    *,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    l_qs: torch.Tensor,
    smoz: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    idx: torch.Tensor,
    ilamg: torch.Tensor,
) -> torch.Tensor:
    """The 10 cm radar reflectivity (dBZ, at least -35) of rain, snow and graupel."""
    ze_rain, ze_snow, ze_graupel = reflectivity_10cm_ordinary_components_tensor(
        l_qr=l_qr,
        rr=rr,
        nr=nr,
        ilamr=ilamr,
        l_qs=l_qs,
        smoz=smoz,
        l_qg=l_qg,
        rg=rg,
        ng=ng,
        idx=idx,
        ilamg=ilamg,
    )
    dbz = _scalar(10.0, rr) * torch.log10((ze_rain + ze_snow + ze_graupel) * _scalar(1.0e18, rr))
    return torch.clamp_min(dbz, _scalar(-35.0, rr))


def reflectivity_10cm_ordinary_components_tensor(
    *,
    l_qr: torch.Tensor,
    rr: torch.Tensor,
    nr: torch.Tensor,
    ilamr: torch.Tensor,
    l_qs: torch.Tensor,
    smoz: torch.Tensor,
    l_qg: torch.Tensor,
    rg: torch.Tensor,
    ng: torch.Tensor,
    idx: torch.Tensor,
    ilamg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lamr = 1.0 / torch.where(ilamr > 0.0, ilamr, _scalar(1.0, ilamr))
    n0_r = nr * _scalar(constants.ORG2, rr) * lamr
    ze_rain_value = n0_r * _scalar(_SCALAR_CRG[3], rr) * ilamr ** _scalar(_SCALAR_CRE[3], rr)
    ze_rain = torch.where(l_qr, ze_rain_value, _scalar(1.0e-22, rr))

    ze_snow_value = (
        _scalar(0.176 / 0.93, rr)
        * _scalar(6.0 / constants.PI, rr)
        * _scalar(6.0 / constants.PI, rr)
        * _scalar(constants.AM_S / 900.0, rr)
        * _scalar(constants.AM_S / 900.0, rr)
        * smoz
    )
    ze_snow = torch.where(l_qs, ze_snow_value, _scalar(1.0e-22, rr))

    idx_safe = torch.clamp(idx.to(torch.int64), 1, constants.NRHG)
    am_g = _take_static("GRAUPEL_AM_G", idx_safe, rr)
    lamg = 1.0 / torch.where(ilamg > 0.0, ilamg, _scalar(1.0, ilamg))
    n0_g = ng * _scalar(constants.OGG2, rr) * lamg
    ze_graupel_value = (
        _scalar(0.176 / 0.93, rr)
        * _scalar(6.0 / constants.PI, rr)
        * _scalar(6.0 / constants.PI, rr)
        * (am_g / _scalar(900.0, rr))
        * (am_g / _scalar(900.0, rr))
        * n0_g
        * _scalar(_SCALAR_GRAUPEL_CGG[3][0], rr)
        * ilamg ** _scalar(_SCALAR_GRAUPEL_CGE[3][0], rr)
    )
    ze_graupel = torch.where(l_qg, ze_graupel_value, _scalar(1.0e-22, rr))
    return ze_rain, ze_snow, ze_graupel


def effective_radius_tensor(
    *,
    temp: torch.Tensor,
    l_qc: torch.Tensor,
    nc: torch.Tensor,
    ilamc: torch.Tensor,
    l_qi: torch.Tensor,
    ilami: torch.Tensor,
    l_qs: torch.Tensor,
    rs: torch.Tensor,
    snow_moments: Mapping[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if snow_moments is None:
        zero_template = {name: torch.zeros_like(rs) for name in constants.SNOW_MOMENT_FIELDS}
        snow_moments = compute_snow_moments(rs=rs, temp=temp, l_qs=l_qs, template=zero_template)
    return _effective_radius_kernel(l_qc, nc, ilamc, l_qi, ilami, l_qs, snow_moments["smob"], snow_moments["smoc"])


def _effective_radius_kernel(
    l_qc: torch.Tensor,
    nc: torch.Tensor,
    ilamc: torch.Tensor,
    l_qi: torch.Tensor,
    ilami: torch.Tensor,
    l_qs: torch.Tensor,
    smob: torch.Tensor,
    smoc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nc_safe = torch.clamp_min(nc, constants.NT_C_MIN)
    ratio = constants.NU_C_SCALE / nc_safe
    nu_c_int = torch.where(
        ratio >= 12.5,
        15,
        torch.clamp(torch.floor(ratio + 0.5).to(torch.int64) + 2, max=15),
    )
    nu_c = nu_c_int.to(dtype=nc.dtype)
    re_qc_value = torch.clamp(
        0.5 * (3.0 + nu_c) * ilamc,
        min=2.51e-6,
        max=50.0e-6,
    )
    re_qi_value = torch.clamp(
        float(0.5 * (3.0 + constants.MU_I)) * ilami,
        min=2.51e-6,
        max=125.0e-6,
    )
    re_qs_value = torch.clamp(
        0.5 * smoc / _clamp_tiny(smob),
        min=5.01e-6,
        max=999.0e-6,
    )
    return (
        torch.where(l_qc, re_qc_value, 0.0),
        torch.where(l_qi, re_qi_value, 0.0),
        torch.where(l_qs, re_qs_value, 0.0),
    )


def _dry_air_density(input_state):
    """Dry air stays in the host's fixed mass/volume during this physics call."""
    if "dry_density" in input_state:
        return input_state["dry_density"]
    temp, pres = input_state["t"], input_state["p"]
    qv = torch.clamp_min(input_state["qv"], _scalar(constants.MIN_QV, temp))
    return _scalar(constants.ROVERRV, temp) * pres / (
        _scalar(constants.RDRY, temp) * temp * (qv + _scalar(constants.ROVERRV, temp)))


def _refresh_thermo_tensor(
    *,
    input_state: Mapping[str, torch.Tensor],
    tendencies: Mapping[str, torch.Tensor],
    pres: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Mapping[str, torch.Tensor]]:
    qv = torch.clamp_min(input_state["qv"] + tendencies["qvten"] * _scalar(dt, pres), _scalar(constants.MIN_QV, pres))
    heat_temperature = input_state["t"] + tendencies["tten"] * _scalar(dt, pres)
    rho = _dry_air_density(input_state)
    liquid, ice = _current_condensate(input_state, tendencies, dt)
    temp, pres = _native_temperature_pressure(input_state, heat_temperature, qv, rho, liquid, ice)
    thermo, _ = thermo_vars(qv=qv, temp=temp, pres=pres, rho=rho)
    return qv, temp, rho, thermo


def _current_condensate(state, tendencies, dt):
    liquid = state["qc"] + state["qr"] + dt * (tendencies["qcten"] + tendencies["qrten"])
    ice = state["qi"] + state["qs"] + state["qg"] + dt * (
        tendencies["qiten"] + tendencies["qsten"] + tendencies["qgten"])
    return liquid, ice


def _native_temperature_pressure(
    state: Mapping[str, torch.Tensor], heat_temperature: torch.Tensor,
    vapor: torch.Tensor, rho: torch.Tensor, liquid=None, ice=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    anchor = state["phase_heat_reference_temperature"]
    mass = state["terminal_heat_mass_scale"]
    cp = float(constants.CP)
    rd = float(constants.RDRY)
    rv = float(constants.RV)
    liquid = state["qc"] + state["qr"] if liquid is None else liquid
    ice = state["qi"] + state["qs"] + state["qg"] if ice is None else ice
    capacity = moist_heat_capacity(vapor, liquid, ice, cp=cp, rd=rd, rv=rv)
    temperature = anchor + cp * mass / capacity * (heat_temperature - anchor)
    a = rv / rd
    pressure = rho * rd * temperature * (1. + a * vapor)
    return temperature, pressure


def thermo_vars(
    *,
    qv: torch.Tensor,
    temp: torch.Tensor,
    pres: torch.Tensor,
    rho: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    return _thermo_vars_eager(qv=qv, temp=temp, pres=pres, rho=rho)


def _thermo_vars_eager(
    *,
    qv: torch.Tensor,
    temp: torch.Tensor,
    pres: torch.Tensor,
    rho: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    tempc = temp - _scalar(constants.T0, temp)
    rhof = torch.sqrt(_scalar(constants.RHO_NOT, temp) / rho)
    rhof2 = torch.sqrt(rhof)
    qvs = calc_rslf(pres, temp)
    delqvs = torch.clamp_min(calc_rslf(pres, _scalar(float(constants.T0), temp)) - qv, 0.0)
    qvsi = torch.where(tempc <= 0.0, calc_rsif(pres, temp), qvs)
    satw = qv / qvs
    sati = qv / qvsi
    ssatw = satw - 1.0
    ssati = sati - 1.0
    ssatw = torch.where(torch.abs(ssatw) < _scalar(constants.EPS, temp), 0.0, ssatw)
    ssati = torch.where(torch.abs(ssati) < _scalar(constants.EPS, temp), 0.0, ssati)
    diffu = _scalar(2.11e-5, temp) * (temp / _scalar(constants.T0, temp)) ** _scalar(1.94, temp) * (_scalar(101325.0, temp) / pres)
    visco = torch.where(
        tempc >= 0.0,
        (_scalar(1.718, temp) + _scalar(0.0049, temp) * tempc) * _scalar(1.0e-5, temp),
        (_scalar(1.718, temp) + _scalar(0.0049, temp) * tempc - _scalar(1.2e-5, temp) * tempc * tempc) * _scalar(1.0e-5, temp),
    )
    ocp = 1.0 / (_scalar(constants.CP, temp) * (1.0 + _scalar(0.887, temp) * qv))
    vsc2 = torch.sqrt(rho / visco)
    lvap = _scalar(constants.LVAP0, temp) + _scalar(2106.0 - 4218.0, temp) * tempc
    # Conductivity roundoff propagates through near-total ice depletion.
    tcond = (_scalar(5.69, temp) + _scalar(0.0168, temp) * tempc) * _scalar(1.0e-5, temp) * _scalar(418.936, temp)
    otemp = 1.0 / temp
    lvt2 = lvap * lvap * ocp * _scalar(constants.ORV, temp) * otemp * otemp
    return (
        {
            "rhof": rhof,
            "rhof2": rhof2,
            "qvs": qvs,
            "delqvs": delqvs,
            "qvsi": qvsi,
            "satw": satw,
            "sati": sati,
            "ssatw": ssatw,
            "ssati": ssati,
            "diffu": diffu,
            "visco": visco,
            "vsc2": vsc2,
            "ocp": ocp,
            "lvap": lvap,
            "tcond": tcond,
            "lvt2": lvt2,
        },
        ssati > 0.0,
    )


def _liquid_saturation_pressure(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Exact decimal shift of the source polynomial to -80 C. Its original
    # 611-Pa terms cancel to 0.12 Pa there and lose FP32 phase equilibrium.
    x = torch.clamp_min((t - 273.16) + 80., 0.)
    esl = .11910192902912 + x * (.018457596018688 + x * (.0013621353146624
        + x * (.00006166969110144 + x * (9.7357100704e-7 + x * (9.10976194496e-8
        + x * (-8.6194163856e-10 + x * (2.4376616252e-11 + x * -3.21582393e-14)))))))
    derivative = (.018457596018688 + x * (2. * .0013621353146624
        + x * (3. * .00006166969110144 + x * (4. * 9.7357100704e-7
        + x * (5. * 9.10976194496e-8 + x * (6. * -8.6194163856e-10
        + x * (7. * 2.4376616252e-11 + x * (8. * -3.21582393e-14))))))))
    derivative = torch.where((t - 273.16) > -80., derivative, 0.)
    return esl, derivative


def calc_rslf(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    esl, _ = _liquid_saturation_pressure(t)
    esl = torch.minimum(esl, p * _scalar(0.15, t))
    return _scalar(0.622, t) * esl / (p - esl)


def calc_rsif(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    x = _max_first(_scalar(-80.0, t), t - _scalar(273.16, t))
    esi = _scalar(0.609868993e03, t) + x * (
        _scalar(0.499320233e02, t)
        + x
        * (
            _scalar(0.184672631e01, t)
            + x
            * (
                _scalar(0.402737184e-1, t)
                + x
                * (
                    _scalar(0.565392987e-3, t)
                    + x
                    * (_scalar(0.521693933e-5, t) + x * (_scalar(0.307839583e-7, t) + x * (_scalar(0.105785160e-9, t) + x * _scalar(0.161444444e-12, t))))
                )
            )
        )
    )
    esi = torch.minimum(esi, p * _scalar(0.15, t))
    return _scalar(0.622, t) * esi / _max_first(_scalar(1.0e-4, t), p - esi)


def _temperature_table_index(temp: torch.Tensor) -> torch.Tensor:
    tempc = temp - _scalar(constants.T0, temp)
    idx_t = torch.trunc((tempc - _scalar(2.5, temp)) / _scalar(5.0, temp)).to(torch.int64) - 1
    return torch.clamp(-idx_t, 1, constants.NTB_T)


def _mass_table_index(mass: torch.Tensor, *, exponent_offset: int, upper: int) -> torch.Tensor:
    safe = _clamp_tiny(mass)
    exponent = torch.floor(torch.log10(safe))
    exponent_i = exponent.to(torch.int64)
    mantissa = safe / torch.pow(_scalar(10.0, mass), exponent)
    digit = torch.floor(mantissa).to(torch.int64)
    index = digit + 9 * (exponent_i - int(exponent_offset))
    return torch.clamp(index, 1, int(upper))


def _rain_table_indices(rr: torch.Tensor, ilamr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    idx_r = _mass_table_index(rr, exponent_offset=constants.NIR2, upper=constants.NTB_R)
    ilamr_safe = torch.where(ilamr > 0.0, ilamr, _scalar(1.0, ilamr))
    lamr = 1.0 / ilamr_safe
    lam_exp = lamr * _scalar(
        (constants.CRG[2] * constants.ORG2 * (1.0 / constants.CRG[0])) ** constants.BM_R,
        rr,
    )
    n0_exp = _scalar(1.0 / _SCALAR_CRG[0] / constants.AM_R, rr) * rr * lam_exp ** _scalar(_SCALAR_CRE[0], rr)
    idx_r1 = _mass_table_index(n0_exp, exponent_offset=constants.NIR3, upper=constants.NTB_R1)
    return idx_r, idx_r1


def _graupel_table_indices(
    rg: torch.Tensor,
    ilamg: torch.Tensor,
    density_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx_g = _mass_table_index(rg, exponent_offset=constants.NIG2, upper=constants.NTB_G)
    ilamg_safe = torch.where(ilamg > 0.0, ilamg, _scalar(1.0, ilamg))
    lamg = 1.0 / ilamg_safe
    lam_exp = lamg * _scalar(
        (constants.CGG[2][0] * constants.OGG2 * constants.OGG1) ** constants.BM_G,
        rg,
    )
    am_g = _take_static("GRAUPEL_AM_G", density_idx, rg)
    n0_exp = _scalar(constants.OGG1, rg) * rg / am_g * lam_exp ** _scalar(_SCALAR_GRAUPEL_CGE[0][0], rg)
    idx_g1 = _mass_table_index(n0_exp, exponent_offset=constants.NIG3, upper=constants.NTB_G1)
    return idx_g, idx_g1


def _table_gather_array(
    array: Any,
    reference: torch.Tensor,
    *indices_1based: torch.Tensor,
) -> torch.Tensor:
    indices_0based = tuple(_table_index_0based(index, reference) for index in indices_1based)
    torch_gather = getattr(array, "torch_gather", None)
    if torch_gather is not None:
        return torch_gather(indices_0based, reference)
    table = _table_tensor(array, reference)
    return table[indices_0based]


def _table_index_0based(index_1based: torch.Tensor | int | np.integer, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(index_1based, (int, np.integer)):
        return torch.full(reference.shape, int(index_1based) - 1, dtype=torch.int64, device=reference.device)
    index = index_1based.to(torch.int64) - 1
    if index.ndim == 0 and reference.ndim > 0:
        return index.expand(reference.shape)
    return index


def prepare_torch_tables(tables: Any, reference: torch.Tensor | Mapping[str, torch.Tensor]) -> Any:
    """Materialize TEMPO lookup tables as torch tensors before compiled/timed runs."""
    arrays = getattr(tables, "arrays", None)
    if not isinstance(arrays, Mapping):
        return tables
    if isinstance(reference, Mapping):
        try:
            reference_tensor = next(iter(reference.values()))
        except StopIteration as exc:
            raise ValueError("reference state for table preparation is empty") from exc
    else:
        reference_tensor = reference
    torch_arrays = {
        name: array if getattr(array, "torch_gather", None) is not None else _table_tensor(array, reference_tensor)
        for name, array in arrays.items()
    }
    file_records = tuple(getattr(tables, "file_records", ()))
    return TorchFrozenTables(arrays=torch_arrays, file_records=file_records, mmap_enabled=False)


def _table_tensor(array: Any, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(array, torch.Tensor):
        return _static_tensor(array, reference)
    if torch.compiler.is_compiling():
        # Traced as a graph constant. Dynamo cannot read dtype.byteorder; a
        # non-native table fails loudly in from_numpy instead of converting.
        # Cast before transfer: MPS cannot hold even a temporary FP64 table.
        return torch.as_tensor(array, dtype=reference.dtype).to(device=reference.device)
    if _is_fake_or_meta_tensor(reference):
        native_array = array
        dtype = getattr(array, "dtype", None)
        if dtype is not None and getattr(dtype, "byteorder", "=") not in ("=", "|"):
            native_array = array.astype(dtype.newbyteorder("="))
        return torch.as_tensor(native_array, dtype=reference.dtype, device=reference.device)
    key = _table_tensor_cache_key(array, reference)
    cached = _TORCH_TABLE_CACHE.get(key)
    if cached is None:
        native_array = array
        dtype = getattr(array, "dtype", None)
        if dtype is not None and getattr(dtype, "byteorder", "=") not in ("=", "|"):
            native_array = array.astype(dtype.newbyteorder("="))
        cached = torch.as_tensor(native_array, dtype=reference.dtype, device=reference.device)
        _TORCH_TABLE_CACHE[key] = cached
    return cached


def _static_tensor(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == reference.dtype and tensor.device == reference.device:
        return tensor
    if _is_fake_or_meta_tensor(reference):
        return tensor.to(dtype=reference.dtype, device=reference.device)
    try:
        source_identity: tuple[Any, ...] = (
            "data",
            int(tensor.data_ptr()),
            int(tensor.storage_offset()),
        )
    except RuntimeError:
        source_identity = ("object", id(tensor))
    key = (
        source_identity,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
        reference.dtype,
        str(reference.device),
    )
    cached = _TORCH_STATIC_TENSOR_CACHE.get(key)
    if cached is None:
        cached = tensor.to(dtype=reference.dtype, device=reference.device)
        _TORCH_STATIC_TENSOR_CACHE[key] = cached
    return cached


def _table_tensor_cache_key(array: Any, reference: torch.Tensor) -> tuple[Any, ...]:
    return (
        _array_cache_identity(array),
        tuple(getattr(array, "shape", ())),
        tuple(getattr(array, "strides", ())),
        str(getattr(array, "dtype", "")),
        str(reference.device),
        reference.dtype,
        torch.is_inference_mode_enabled(),
    )


def _array_cache_identity(array: Any) -> tuple[str, int] | tuple[str, int, int]:
    interface = getattr(array, "__array_interface__", None)
    if isinstance(interface, Mapping):
        data = interface.get("data")
        if isinstance(data, tuple) and data:
            base = getattr(array, "base", None)
            owner_id = id(base) if base is not None else id(array)
            return ("data", int(data[0]), owner_id)
    return ("object", id(array))


def _libm_power(values: torch.Tensor, exponent: float) -> torch.Tensor:
    """The source's real power: a tensor exponent reaches libm pow; a Python 2.0 or 3.0 takes torch's multiplication."""
    return working_power(values, values.new_full((), exponent))  # a device fill: no host copy (CUDA Graph capture)


def _libm_square(values: torch.Tensor) -> torch.Tensor:
    """The correctly rounded FP32 square, the bits of ``_libm_power(values, 2.0)``, with one FP64 multiply in
    place of an FP64 pow. A 24-bit significand squared has at most 48 bits, so the FP64 product is exact and its one
    rounding to FP32 is the correctly rounded square; a correctly rounded FP64 pow returns the same exact value.
    The equality with the pow form holds on CPU, eager and compiled. FP64 keeps
    the libm power: there the product itself is rounded."""
    if values.device.type == "mps":
        return _libm_power(values, 2.0)
    if values.dtype == torch.float32:
        wide = values.to(wide_dtype(values))
        return (wide * wide).to(torch.float32)
    return _libm_power(values, 2.0)


def _square(values: torch.Tensor) -> torch.Tensor:
    return values * values


def _pow4(values: torch.Tensor) -> torch.Tensor:
    squared = values * values
    return squared * squared


def _min_first(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    # Preserve Fortran first-operand tie behavior and prevent rejected-branch
    # tangents from leaking through torch.minimum's forward-AD rule.
    return torch.where(first <= second, first, second)


def _max_first(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return torch.where(first >= second, first, second)


def _in_table_index(xni: torch.Tensor) -> torch.Tensor:
    return torch.where(
        xni > _scalar(1.0, xni),
        _mass_table_index(xni, exponent_offset=constants.NIIN2, upper=constants.NTB_IN),
        _int_scalar(1, xni),
    )


def _freezing_temperature_index(temp: torch.Tensor) -> torch.Tensor:
    tempc = temp - _scalar(constants.T0, temp)
    return torch.clamp(_fortran_nint_tensor(-tempc), 1, constants.NTB_T1)


def _cloud_table_indices(rc: torch.Tensor, nc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    idx_c = _mass_table_index(rc, exponent_offset=constants.NIC2, upper=constants.NTB_C)
    t_nc = _static("CLOUD_NUMBER_BINS", nc)
    nc_safe = torch.clamp_min(nc, t_nc[0])
    idx_n = _fortran_nint_tensor(
        _scalar(1.0, nc)
        + _scalar(constants.NBC, nc)
        * torch.log(nc_safe / t_nc[0])
        / torch.log(t_nc[-1] / t_nc[0])
    )
    return idx_c, torch.clamp(idx_n, 1, constants.NBC)


def _fortran_nint_tensor(value: torch.Tensor) -> torch.Tensor:
    return torch.where(
        value >= 0.0,
        torch.floor(value + _scalar(0.5, value)),
        torch.ceil(value - _scalar(0.5, value)),
    ).to(torch.int64)


def _ice_autoconversion_tensors(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (_static("ICE_AUTOCONVERSION_TPI_IDE", reference), _static("ICE_AUTOCONVERSION_TPS_IAUS", reference),
            _static("ICE_AUTOCONVERSION_TNI_IAUS", reference))


def _scale_tendencies_if(
    tend: dict[str, torch.Tensor],
    names: tuple[str, ...],
    mask: torch.Tensor,
    ratio: torch.Tensor,
) -> dict[str, torch.Tensor]:
    safe_ratio = torch.where(mask, ratio, _scalar(1.0, ratio))
    for name in names:
        tend[name] = tend[name] * safe_ratio
    return tend


def _tiny_value(reference: torch.Tensor) -> float:
    """The divide/log guard: 1e-300 in float64 (unchanged), the smallest normal number otherwise.

    1e-300 rounds to 0 in float32, so the guard vanished and masked lanes computed 0/0, whose backward
    turned every parameter gradient into NaN.
    """
    return 1.0e-300 if reference.dtype == torch.float64 else float(torch.finfo(reference.dtype).tiny)


def _clamp_tiny(values: torch.Tensor) -> torch.Tensor:
    return torch.clamp_min(values, _tiny_value(values))

def _sign_one(values: torch.Tensor) -> torch.Tensor:
    return torch.where(values < 0.0, _scalar(-1.0, values), _scalar(1.0, values))


def _safe_denominator_no_cache(values: torch.Tensor) -> torch.Tensor:
    tiny = values.new_full((), _tiny_value(values))
    tiny_with_sign = torch.where(values < 0.0, -tiny, tiny)
    return torch.where(torch.abs(values) > tiny, values, tiny_with_sign)


def _column_activity(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 0:
        return mask.expand(1, 1)
    if mask.ndim == 1:
        return mask[:, None]
    return torch.any(mask, dim=1, keepdim=True)


def _contiguous_tend_work_tensor(tend: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    reference = next(iter(tend.values()))
    tend_work = torch.empty((0,), **_factory(reference))
    return tend_work, dict(tend)


def _zero_tensor_mapping(
    shape: tuple[int, int],
    reference: torch.Tensor,
    names: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    zero = torch.zeros((1, 1), **_factory(reference)).expand(shape)
    return {name: zero for name in names}


def get_nuc(nc: torch.Tensor) -> torch.Tensor:
    ratio = _scalar(constants.NU_C_SCALE, nc) / nc
    return torch.where(
        ratio >= _scalar(12.5, nc),
        _int_scalar(15, nc),
        torch.clamp(torch.floor(ratio + 0.5).to(torch.int64) + 2, max=15),
    )


def _initial_cloud_number(
    *,
    rho: torch.Tensor,
    shape: tuple[int, int],
    nt_c_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """The single-moment constant cloud number (``ncsave``), times ``nt_c_scale`` when given."""
    nc = get_constant_cloud_number(shape=shape, reference=rho)
    if nt_c_scale is not None:
        nc = nc * nt_c_scale
    return nc


def _segment_c_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentCResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
) -> TorchSegmentCResult:
    if isinstance(state, TorchSegmentCResult):
        return state
    return run_c(state, dt=1.0 if dt is None else dt, is_first_step=is_first_step)


def _segment_d_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentDResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
) -> TorchSegmentDResult:
    if isinstance(state, TorchSegmentDResult):
        return state
    return run_d(state, dt=dt, is_first_step=is_first_step)


def _segment_e_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentEResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
) -> TorchSegmentEResult:
    if isinstance(state, TorchSegmentEResult):
        return state
    return run_e(state, dt=dt, is_first_step=is_first_step)


def _segment_f_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentFResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
) -> TorchSegmentFResult:
    if isinstance(state, TorchSegmentFResult):
        return state
    return run_f(state, dt=dt, is_first_step=is_first_step)


def _segment_g_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentGResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
) -> TorchSegmentGResult:
    if isinstance(state, TorchSegmentGResult):
        return state
    return run_g(state, dt=dt, is_first_step=is_first_step)


def _segment_h_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentHResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentHResult:
    if isinstance(state, TorchSegmentHResult):
        return state
    return run_h(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_i_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentIResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentIResult:
    if isinstance(state, TorchSegmentIResult):
        return state
    return run_i(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_j_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentJResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentJResult:
    if isinstance(state, TorchSegmentJResult):
        return state
    return run_j(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_k_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentKResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentKResult:
    if isinstance(state, TorchSegmentKResult):
        return state
    return run_k(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_l_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentLResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentLResult:
    if isinstance(state, TorchSegmentLResult):
        return state
    return run_l(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_m_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentMResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentMResult:
    if isinstance(state, TorchSegmentMResult):
        return state
    return run_m(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_n_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentNResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
) -> TorchSegmentNResult:
    if isinstance(state, TorchSegmentNResult):
        return state
    return run_n(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
    )


def _segment_o_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentOResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
) -> TorchSegmentOResult:
    if isinstance(state, TorchSegmentOResult):
        return state
    return run_o(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
    )


def _segment_p1_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentP1Result,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    max_sedimentation_substeps: int | None,
) -> TorchSegmentP1Result:
    if isinstance(state, TorchSegmentP1Result):
        return state
    return run_p1(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )


def _segment_p3_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentP3Result,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    max_sedimentation_substeps: int | None,
) -> TorchSegmentP3Result:
    if isinstance(state, TorchSegmentP3Result):
        return state
    return run_p3(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )


def _segment_p4_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentP4Result,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    max_sedimentation_substeps: int | None,
) -> TorchSegmentP4Result:
    if isinstance(state, TorchSegmentP4Result):
        return state
    return run_p2_p4(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )


def _segment_p5_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentP5Result,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    max_sedimentation_substeps: int | None,
) -> TorchSegmentP5Result:
    if isinstance(state, TorchSegmentP5Result):
        return state
    return run_p5(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )


def _segment_q_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentQResult,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    max_sedimentation_substeps: int | None,
    compact_base: bool = False,
) -> TorchSegmentQResult:
    if isinstance(state, TorchSegmentQResult):
        return state
    return run_q(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
        compact_base=compact_base,
    )


def _segment_r1_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentR1Result,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    max_sedimentation_substeps: int | None,
) -> TorchSegmentR1Result:
    if isinstance(state, TorchSegmentR1Result):
        return state
    return run_r1(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )


def _segment_r2_result(
    state: Mapping[str, torch.Tensor] | TorchSegmentR2Result,
    *,
    dt: float | None,
    is_first_step: bool | None,
    tables: Any | None,
    turn_off_micro: bool,
    cloud_condensation: bool,
    semi_sedi_flag: bool,
    max_sedimentation_substeps: int | None,
) -> TorchSegmentR2Result:
    if isinstance(state, TorchSegmentR2Result):
        return state
    return run_r2(
        state,
        dt=dt,
        is_first_step=is_first_step,
        tables=tables,
        turn_off_micro=turn_off_micro,
        cloud_condensation=cloud_condensation,
        semi_sedi_flag=semi_sedi_flag,
        max_sedimentation_substeps=max_sedimentation_substeps,
    )


def _segment_o_workspace_from_p5(workspace: TorchSegmentP5Workspace) -> TorchSegmentOWorkspace:
    if workspace.base is None:
        raise ValueError("Segment P5 upstream workspace chain has been compacted")
    if isinstance(workspace.base, TorchSegmentP4Workspace):
        return workspace.base.base.base
    return workspace.base.base.base


def _segment_g_workspace_from_p5_workspace(workspace: TorchSegmentP5Workspace) -> TorchSegmentGWorkspace:
    o_workspace = _segment_o_workspace_from_p5(workspace)
    return _segment_g_workspace_from_o_workspace(o_workspace)


def _segment_g_workspace_from_o_workspace(workspace: TorchSegmentOWorkspace) -> TorchSegmentGWorkspace:
    n_workspace = workspace.base
    if n_workspace is None:
        raise ValueError("Segment O upstream workspace chain has been compacted")
    m_workspace = n_workspace.base
    l_workspace = m_workspace.base
    k_workspace = l_workspace.base
    j_workspace = k_workspace.base
    i_workspace = j_workspace.base
    h_workspace = i_workspace.base
    return h_workspace.base


def _active_columns_from_p5_workspace(workspace: TorchSegmentP5Workspace) -> torch.Tensor:
    if workspace.base is None:
        if workspace.q_active_columns is None:
            raise ValueError("Compact Segment P5 workspace is missing q_active_columns")
        return workspace.q_active_columns
    g_workspace = _segment_g_workspace_from_p5_workspace(workspace)
    return _active_columns_from_g_workspace(g_workspace)


def _active_columns_from_g_workspace(g_workspace: TorchSegmentGWorkspace) -> torch.Tensor:
    f_workspace = g_workspace.base
    e_workspace = f_workspace.base
    hydrometeor_active = (
        f_workspace.l_qc
        | e_workspace.l_qr
        | e_workspace.l_qi
        | e_workspace.l_qs
        | g_workspace.l_qg
    )
    supersaturated = g_workspace.thermo["ssati"] > 0.0
    return torch.any(hydrometeor_active, dim=1) | torch.any(supersaturated, dim=1)


def _active_columns_from_o_workspace(workspace: TorchSegmentOWorkspace) -> torch.Tensor:
    return workspace.active_columns


def _active_columns_from_q(workspace: TorchSegmentQWorkspace) -> torch.Tensor:
    return workspace.active_columns


def _state_mapping(state: Mapping[str, torch.Tensor] | Any) -> Mapping[str, torch.Tensor]:
    if isinstance(state, Mapping):
        return state
    result_state = getattr(state, "state", None)
    if isinstance(result_state, Mapping):
        return result_state
    raise TypeError("Torch-native TEMPO segment requires a state mapping or prior result")


def _require_checkpoint_fields(state: Mapping[str, torch.Tensor], segment_id: str) -> None:
    missing = [name for name in CHECKPOINT_FIELDS if name not in state]
    if missing:
        raise KeyError(f"Segment {segment_id} missing required fields: {missing}")


def _validate_state(state: Mapping[str, torch.Tensor], fields: tuple[str, ...], segment_id: str) -> tuple[int, int]:
    shape: tuple[int, int] | None = None
    dtype: torch.dtype | None = None
    for name in fields:
        values = state[name]
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"Segment {segment_id} field {name} must be a torch.Tensor")
        if values.ndim != 2:
            raise ValueError(f"Segment {segment_id} field {name} must have shape [ncol,nz]")
        dtype = values.dtype if dtype is None else dtype
        if values.dtype not in WORKING_DTYPES or values.dtype != dtype:
            raise TypeError(f"Segment {segment_id} field {name} must be {dtype} (float32 or float64), got {values.dtype}")
        current_shape = (values.shape[0], values.shape[1])
        if shape is None:
            shape = current_shape
        elif current_shape != shape:
            raise ValueError(f"Segment {segment_id} field {name} shape {current_shape} differs from {shape}")
    if shape is None:
        raise ValueError(f"Segment {segment_id} requires at least one field")
    return int(shape[0]), int(shape[1])


def _final_snow_moments_tensor(
    *,
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    template: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    _ = template
    smo2, smob, smoc, smoz = _compute_final_snow_moments_kernel(rs, temp, l_qs, _static("SNOW_A", rs), _static("SNOW_B", rs))
    zero = torch.zeros_like(rs)
    return {
        "smo0": zero,
        "smo1": zero,
        "smo2": smo2,
        "smob": smob,
        "smoc": smoc,
        "smoe": zero,
        "smof": zero,
        "smog": zero,
        "smoz": smoz,
        "ns": zero,
    }


def _compute_final_snow_moments_kernel(
    rs: torch.Tensor,
    temp: torch.Tensor,
    l_qs: torch.Tensor,
    snow_a: torch.Tensor,
    snow_b: torch.Tensor,
    _t0: float = float(constants.T0),
    _oams: float = float(constants.OAMS),
    _bm_s: float = float(constants.BM_S),
    _cse0: float = float(_SCALAR_CSE[0]),
    _cse2: float = float(_SCALAR_CSE[2]),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Masked columns (no snow) compute on a placeholder mixing ratio: their results are discarded by the final where,
    # but 0 ** b there would send 0 * inf = NaN into the reverse pass. Kept columns are unchanged bitwise.
    rs = torch.where(l_qs, rs, torch.ones_like(rs))
    tc = torch.minimum(temp.new_full((), -0.1), temp - _t0)
    smob = rs * _oams
    # bm_s is 2 (a TEMPO parameter): Fortran's snow_moments takes this branch.
    a_value = working_power(10.0, _snow_poly(snow_a, tc, _bm_s))
    b_value = _snow_poly(snow_b, tc, _bm_s)
    smo2 = working_power(smob / a_value, 1.0 / b_value)
    smoc = working_power(10.0, _snow_poly(snow_a, tc, _cse0)) * working_power(
        smo2, _snow_poly(snow_b, tc, _cse0)
    )
    smoz = working_power(10.0, _snow_poly(snow_a, tc, _cse2)) * working_power(
        smo2, _snow_poly(snow_b, tc, _cse2)
    )
    zero = torch.zeros_like(rs)
    return (
        torch.where(l_qs, smo2, zero),
        torch.where(l_qs, smob, zero),
        torch.where(l_qs, smoc, zero),
        torch.where(l_qs, smoz, zero),
    )


def _snow_poly(coefficients: torch.Tensor, tc: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    return (
        coefficients[0]
        + coefficients[1] * tc
        + coefficients[2] * shape
        + coefficients[3] * tc * shape
        + coefficients[4] * tc * tc
        + coefficients[5] * shape * shape
        + coefficients[6] * tc * tc * shape
        + coefficients[7] * tc * shape * shape
        + coefficients[8] * tc * tc * tc
        + coefficients[9] * shape * shape * shape
    )


def _snow_poly_no_shape(coefficients: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
    return coefficients[0] + coefficients[1] * tc + coefficients[4] * tc * tc + coefficients[8] * tc * tc * tc


def _take(values: np.ndarray, index_1based: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    table = _table_tensor(values, reference)
    return table[index_1based.to(torch.int64) - 1]


# The static NumPy tables, by name, and their device copies: one per (name, device, dtype, grad mode). A compiled
# region reads a table from this registry, as a device tensor; it never lifts the NumPy array, which a stored region
# (``torch._dynamo.aot_compile``) would copy from the host on every call and could not run in a CUDA Graph.
# ``prepare_static_tables`` fills it; eager calls fill it on first use; a compile store fills it before the first call
# (a missing entry fails loudly).
_STATIC_TABLES: dict[str, np.ndarray] = {
    "CLOUD_CCG": _STATIC_CLOUD_CCG,
    "CLOUD_NUMBER_BINS": _STATIC_CLOUD_NUMBER_BINS,
    "CLOUD_OCG1": _STATIC_CLOUD_OCG1,
    "CLOUD_OCG2": _STATIC_CLOUD_OCG2,
    "DROP_EVAP_NUMBER_TABLE": _STATIC_DROP_EVAP_NUMBER_TABLE,
    "GRAUPEL_AM_G": _STATIC_GRAUPEL_AM_G,
    "GRAUPEL_AV_G": _STATIC_GRAUPEL_AV_G,
    "GRAUPEL_BV_G": _STATIC_GRAUPEL_BV_G,
    "GRAUPEL_CGE": _STATIC_GRAUPEL_CGE,
    "GRAUPEL_CGG": _STATIC_GRAUPEL_CGG,
    "GRAUPEL_RHO_G": _STATIC_GRAUPEL_RHO_G,
    "RAIN_DIAMETER_BINS": _STATIC_RAIN_DIAMETER_BINS,
    "SNOW_A": _STATIC_SNOW_A,
    "SNOW_B": _STATIC_SNOW_B,
    "SNOW_CLOUD_WATER_EFFICIENCY": _STATIC_SNOW_CLOUD_WATER_EFFICIENCY,
    "SNOW_CSE": _STATIC_SNOW_CSE,
    "SNOW_CSG": _STATIC_SNOW_CSG,
    "SNOW_DIAMETER_BINS": _STATIC_SNOW_DIAMETER_BINS,
    "WARM_RAIN_EFFICIENCY": _STATIC_WARM_RAIN_EFFICIENCY,
    "ICE_AUTOCONVERSION_TPI_IDE": _STATIC_ICE_AUTOCONVERSION_TABLES[0],
    "ICE_AUTOCONVERSION_TPS_IAUS": _STATIC_ICE_AUTOCONVERSION_TABLES[1],
    "ICE_AUTOCONVERSION_TNI_IAUS": _STATIC_ICE_AUTOCONVERSION_TABLES[2],
}
_STATIC_DEVICE_TABLES: dict[tuple[str, torch.device, torch.dtype, bool], torch.Tensor] = {}


def prepare_static_tables(device: torch.device | str, dtype: torch.dtype) -> None:
    """Make the device copy of every static table for ``device``, ``dtype`` and the current grad mode. A copy made
    with grad off may be an inference tensor, which a derivative pass cannot record; with grad on, no copy is one
    (inference mode turns grad off). Dynamo traces the grad mode, not the inference mode."""
    from mpas_pytorch import devices

    device = devices.indexed(torch.device(device))
    grad = torch.is_grad_enabled()
    for name, array in _STATIC_TABLES.items():
        key = (name, device, dtype, grad)
        if key not in _STATIC_DEVICE_TABLES:
            native = array.astype(array.dtype.newbyteorder("=")) if array.dtype.byteorder not in ("=", "|") else array
            _STATIC_DEVICE_TABLES[key] = torch.as_tensor(native, dtype=dtype, device=device)


def _static(name: str, reference: torch.Tensor) -> torch.Tensor:
    """The static table ``name`` on ``reference``'s device and dtype."""
    key = (name, reference.device, reference.dtype, torch.is_grad_enabled())
    if not torch.compiler.is_compiling() and key not in _STATIC_DEVICE_TABLES:
        prepare_static_tables(reference.device, reference.dtype)
    return _STATIC_DEVICE_TABLES[key]


def _take_static(name: str, index_1based: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return _static(name, reference)[index_1based.to(torch.int64) - 1]


def _driver_diagnostic_copyback_tensor(
    workspace: TorchSegmentR2Workspace,
    re_cloud: torch.Tensor | None,
    re_ice: torch.Tensor | None,
    re_snow: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    r1_workspace = workspace.base
    return {
        # Physics change: upstream TEMPO leaves the cloud water that sediments to the ground out of the surface
        # precipitation, so it leaves the water budget. It joins the liquid precipitation here and the frozen-fraction
        # denominator in ``run_q``.
        "rain_precip": r1_workspace.rain_precip + r1_workspace.cloud_precip,
        "ice_liquid_equiv_precip": r1_workspace.ice_liquid_equiv_precip,
        "snow_liquid_equiv_precip": r1_workspace.snow_liquid_equiv_precip,
        "graupel_liquid_equiv_precip": r1_workspace.graupel_liquid_equiv_precip,
        "frozen_fraction": r1_workspace.frozen_fraction,
        "frz_rain_precip": r1_workspace.frz_rain_precip,
        "cloud_number_mixing_ratio": r1_workspace.cloud_number_mixing_ratio,
        "rain_med_vol_diam": r1_workspace.rain_med_vol_diam,
        "graupel_med_vol_diam": r1_workspace.graupel_med_vol_diam,
        **({} if re_cloud is None else {"re_cloud": re_cloud, "re_ice": re_ice, "re_snow": re_snow}),
        **({} if workspace.refl10cm is None else {"refl10cm": workspace.refl10cm}),
    }


def _factory(reference: torch.Tensor) -> dict[str, Any]:
    return {"dtype": reference.dtype, "device": reference.device}


def _is_fake_or_meta_tensor(reference: torch.Tensor) -> bool:
    return reference.device.type == "meta" or type(reference).__name__ == "FakeTensor"


def _int_arange(start: int, stop: int, reference: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling() or _is_fake_or_meta_tensor(reference):
        return torch.arange(start, stop, dtype=torch.int64, device=reference.device)
    key = (
        int(start),
        int(stop),
        str(reference.device),
        torch.is_inference_mode_enabled(),
    )
    cached = _TORCH_INT_ARANGE_CACHE.get(key)
    if cached is None:
        cached = torch.arange(start, stop, dtype=torch.int64, device=reference.device)
        _TORCH_INT_ARANGE_CACHE[key] = cached
    return cached


def _scalar(value: Any, reference: torch.Tensor) -> torch.Tensor | float:
    scalar_value = float(value)
    if torch.compiler.is_compiling() or _is_fake_or_meta_tensor(reference):
        return torch.scalar_tensor(scalar_value, dtype=reference.dtype, device=reference.device)
    key = (
        scalar_value,
        str(reference.device),
        reference.dtype,
        torch.is_inference_mode_enabled(),
    )
    cached = _TORCH_SCALAR_CACHE.get(key)
    if cached is None:
        cached = torch.as_tensor(scalar_value, **_factory(reference))
        _TORCH_SCALAR_CACHE[key] = cached
    return cached


def _int_scalar(value: int, reference: torch.Tensor, *, dtype: torch.dtype = torch.int64) -> torch.Tensor | int:
    scalar_value = int(value)
    if torch.compiler.is_compiling() or _is_fake_or_meta_tensor(reference):
        return torch.scalar_tensor(scalar_value, dtype=dtype, device=reference.device)
    key = (
        scalar_value,
        str(reference.device),
        dtype,
        torch.is_inference_mode_enabled(),
    )
    cached = _TORCH_INT_SCALAR_CACHE.get(key)
    if cached is None:
        cached = torch.as_tensor(scalar_value, dtype=dtype, device=reference.device)
        _TORCH_INT_SCALAR_CACHE[key] = cached
    return cached


def _limit_like(value: Any, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value.to(dtype=reference.dtype, device=reference.device)
        if tensor.ndim == 1:
            return tensor[:, None]
        return tensor
    return _scalar(value, reference)


def _tensor(values: Any, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        return _static_tensor(values, reference)
    if isinstance(values, np.ndarray):
        # Dynamo cannot trace id() of an untracked array; a traced table is a graph constant.
        if torch.compiler.is_compiling():
            return _table_tensor(values, reference)
        if id(values) in _STATIC_NDARRAY_IDS and not _is_fake_or_meta_tensor(reference):
            fast_key = (
                id(values),
                str(reference.device),
                reference.dtype,
                torch.is_inference_mode_enabled(),
            )
            cached = _TORCH_STATIC_NDARRAY_FAST_CACHE.get(fast_key)
            if cached is None:
                cached = _table_tensor(values, reference)
                _TORCH_STATIC_NDARRAY_FAST_CACHE[fast_key] = cached
            return cached
        return _table_tensor(values, reference)
    if isinstance(values, (float, np.floating)):
        # Scalar constants reuse the cached 0-dim tensor: no per-call host copy.
        return _scalar(values, reference)
    return torch.as_tensor(values, **_factory(reference))


def _normalize_compile_literal_defaults(value: Any) -> Any:
    scalar = value
    if isinstance(value, np.ndarray) and value.shape == ():
        scalar = value[()]
    if isinstance(scalar, np.bool_):
        return bool(scalar)
    if isinstance(scalar, np.integer):
        return int(scalar)
    if isinstance(scalar, np.floating):
        return float(scalar)
    if isinstance(scalar, np.complexfloating):
        return complex(scalar)
    if isinstance(value, np.generic):
        return scalar
    if isinstance(value, tuple):
        return tuple(_normalize_compile_literal_defaults(item) for item in value)
    return value


def _normalize_numpy_scalar_function_defaults() -> None:
    for value in tuple(globals().values()):
        if getattr(value, "__module__", None) != __name__:
            continue
        defaults = getattr(value, "__defaults__", None)
        if defaults:
            value.__defaults__ = tuple(_normalize_compile_literal_defaults(item) for item in defaults)
        kwdefaults = getattr(value, "__kwdefaults__", None)
        if kwdefaults:
            value.__kwdefaults__ = {
                key: _normalize_compile_literal_defaults(item)
                for key, item in kwdefaults.items()
            }


_normalize_numpy_scalar_function_defaults()


__all__ = [
    "TorchSegmentBResult",
    "TorchSegmentCResult",
    "TorchSegmentCWorkspace",
    "TorchSegmentDResult",
    "TorchSegmentDWorkspace",
    "TorchSegmentEResult",
    "TorchSegmentEWorkspace",
    "TorchSegmentFResult",
    "TorchSegmentFWorkspace",
    "TorchSegmentGResult",
    "TorchSegmentGWorkspace",
    "TorchSegmentHResult",
    "TorchSegmentHWorkspace",
    "TorchSegmentIResult",
    "TorchSegmentIWorkspace",
    "TorchSegmentJResult",
    "TorchSegmentJWorkspace",
    "TorchSegmentKResult",
    "TorchSegmentKWorkspace",
    "TorchSegmentLResult",
    "TorchSegmentLWorkspace",
    "TorchSegmentMResult",
    "TorchSegmentMWorkspace",
    "TorchSegmentNResult",
    "TorchSegmentNWorkspace",
    "TorchSegmentOResult",
    "TorchSegmentOWorkspace",
    "TorchSegmentP1Result",
    "TorchSegmentP1Workspace",
    "TorchSegmentP2Result",
    "TorchSegmentP2Workspace",
    "TorchSegmentP3Result",
    "TorchSegmentP3Workspace",
    "TorchSegmentP4Result",
    "TorchSegmentP4Workspace",
    "TorchSegmentP5Result",
    "TorchSegmentP5Workspace",
    "TorchSegmentQResult",
    "TorchSegmentQWorkspace",
    "TorchSegmentR1Result",
    "TorchSegmentR1Workspace",
    "TorchSegmentR2Result",
    "TorchSegmentR2Workspace",
    "TorchSegmentSResult",
    "TorchSegmentSWorkspace",
    "DEFAULT_PRODUCTION_SEMI_SEDIMENTATION_SUBSTEPS",
    "calc_rsif",
    "calc_rslf",
    "compact_s_result",
    "run_b",
    "run_c",
    "run_d",
    "run_e",
    "run_f",
    "run_g",
    "run_h",
    "run_i",
    "run_j",
    "run_k",
    "run_l",
    "run_m",
    "run_n",
    "run_o",
    "run_p1",
    "run_p3",
    "run_p5",
    "run_q",
    "run_r1",
    "run_r2",
    "run_s",
    "run_tempo_native",
    "thermo_vars",
]
