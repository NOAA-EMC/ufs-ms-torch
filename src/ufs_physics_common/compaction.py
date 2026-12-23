# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exact column compaction with a recoverable overflow.

A compacted region runs part of a scheme only on the columns that need it: a stable ``argsort``
gathers them into a buffer of static capacity, the region runs there, and the results are copied
back. Results equal the dense code bit for bit as long as the buffer holds every column that
needs it. When it does not, the region does not stop the run: it sets its bit in one device-side
overflow flag. The driver reads the flag once per step; on overflow it moves that region up the
capacity ladder and reruns the step from its unchanged input, so the kept result is again exact.

Capacities are fractions of the column count, at least ``MIN_COLUMNS``. A region starts at a
validated fraction and steps up to the next ``LADDER`` value above it, so a region compiles at
most a few distinct shapes.
"""

from __future__ import annotations

import math

import torch
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices
from mpas_pytorch.region_compile import graph_node

LADDER = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
MIN_COLUMNS = 512

_flags: dict[torch.device, torch.Tensor] = {}
_bits: dict[str, int] = {}


def capacity(ncol: int, fraction: float, multiple: int = 1) -> int:
    """Static buffer size for ``fraction`` of ``ncol`` columns, rounded up to a multiple of ``multiple``."""
    return -(-max(math.ceil(fraction * ncol), MIN_COLUMNS) // multiple) * multiple


def rung_up(fraction: float) -> float:
    """The next ladder fraction above ``fraction`` (1.0 stays 1.0)."""
    return next((rung for rung in LADDER if rung > fraction), 1.0)


def region_bit(name: str) -> int:
    """Stable bit of a named compacted region (at most 63 regions)."""
    if name not in _bits:
        if len(_bits) >= 63:
            raise RuntimeError("too many compacted regions for one overflow flag")
        _bits[name] = len(_bits)
    return _bits[name]


def overflow_flag(device: torch.device | str) -> torch.Tensor:
    """The persistent int64 overflow flag of ``device`` (one bit per region)."""
    device = torch.device(device)
    device = devices.indexed(device)
    if device.type == "mps" and device.index is None:
        device = torch.device("mps", 0)
    flag = _flags.get(device)
    if flag is None:
        flag = _flags[device] = torch.zeros((), dtype=torch.int64, device=device)
    return flag


@graph_node  # allow_in_graph whose graphs the AOTAutograd cache keeps: every compacted region calls it
def _record_overflow(flag: torch.Tensor, overflow: torch.Tensor, bit: int) -> torch.Tensor:
    """Trace the device diagnostic in AOT with both tensor operands explicit."""
    if torch_compat.functorch_level() is not None:
        while torch_compat.is_functorch_wrapped(overflow):
            overflow = torch_compat.functorch_unwrap(overflow)
        with torch_compat.temporarily_clear_interpreter_stack():
            flag.bitwise_or_(overflow.any().to(torch.int64) * bit)
    else:
        flag.bitwise_or_(overflow.to(torch.int64) * bit)
    return flag


def note_overflow(name: str, overflow: torch.Tensor) -> None:
    """OR ``overflow`` into the persistent device flag without differentiating diagnostics.

    Function transforms cannot mutate a captured tensor. The AOT-traced helper
    receives the flag explicitly and records the unwrapped boolean outside the
    transform stack. Under vmap, any overflowing member sets the region bit.
    """
    _record_overflow(overflow_flag(overflow.device), overflow, 1 << region_bit(name))


def reset_overflow(device: torch.device | str) -> None:
    overflow_flag(device).zero_()


def overflowed_regions(device: torch.device | str) -> tuple[str, ...]:
    """Regions whose buffer overflowed since the last reset (one host read; drivers only)."""
    value = int(overflow_flag(device))
    return tuple(name for name, bit in _bits.items() if value >> bit & 1)


def _compact_select(values, axes, order):
    return tuple(value.index_select(axis, order) for value, axis in zip(values, axes))


def buffer_positions(need: torch.Tensor) -> torch.Tensor:
    """Each column's row in the buffer order ``argsort(need, descending=True, stable=True)``: the
    needed columns first, then the others, each group in column order (exact integer sums)."""
    needed = need.to(torch.int64)
    return torch.where(need, torch.cumsum(needed, 0) - 1, needed.sum() + torch.cumsum(1 - needed, 0) - 1)


def merge_by_gather(original: torch.Tensor, update: torch.Tensor, axis: int, position: torch.Tensor,
                    take: torch.Tensor) -> torch.Tensor:
    """``original`` with the columns where ``take`` holds replaced by their buffer rows of ``update``.

    A gather and a select rather than a scatter: Inductor (torch 2.8) fused a later reader of an ``index_copy``
    result with the pre-scatter values (TEMPO's rain-number tendency in the compiled sedimentation tiers).
    ``position`` is ``buffer_positions(need)``; the values are copied unchanged. A column past the buffer discards
    its row, so any row is right: it reads its position modulo the size, not the last row. In backward every read
    adds into its row, and columns that share one row serialize there on a GPU.
    """
    shape = [1] * original.ndim
    shape[axis] = position.shape[0]
    rows = update.index_select(axis, position % update.shape[axis])
    return torch.where(take.view(shape), rows, original)


def _compact_merge(originals, updates, axes, need, size):
    position = buffer_positions(need)
    take = need & (position < size)
    return tuple(merge_by_gather(original, update, axis, position, take)
                 for original, update, axis in zip(originals, updates, axes))


def run_compacted(run, columns: dict[str, torch.Tensor], need: torch.Tensor, *, region: str,
                  fraction: float, axes: dict[str, int] | None = None,
                  tensor_call=None, inputs: tuple[str, ...] | None = None, multiple: int = 1,
                  release_inputs: bool = False) -> dict[str, torch.Tensor]:
    """Run ``run(columns)`` only on the columns where ``need`` is true; return the merged columns.

    ``columns`` maps names to tensors with a column axis (``axes[name]``, default 0); ``run``
    returns a subset of them, updated. Columns outside ``need`` keep their inputs. The buffer
    holds ``capacity(ncol, fraction, multiple)`` columns: the needed ones first (stable order), then filler
    columns whose results are discarded. With ``fraction`` 1.0 (or a buffer as large as the
    columns) ``run`` sees every column, as the dense code. ``tensor_call(fn, *args)`` optionally
    dispatches the read-only gather and merge through the caller's existing tensor regions.
    ``inputs`` narrows the gathered contract; other columns remain available only as merge bases.
    ``release_inputs``: the gathered inputs are not merge bases and the caller holds no other reference to them,
    so they leave ``columns`` (and the result) once gathered: their full-size originals are not live beside the
    buffer during ``run``. A gathered name that ``run`` returns is then a ``KeyError``.
    """
    axes = {name: (axes[name] if axes is not None and name in axes else 0) for name in columns}
    ncol = need.shape[0]
    size = capacity(ncol, fraction, multiple)
    names = tuple(columns) if inputs is None else inputs
    if size >= ncol:
        return {**columns, **run({name: columns[name] for name in names})}
    note_overflow(region, need.sum() > size)
    order = torch.argsort(need.to(torch.int8), descending=True, stable=True)[:size]
    call = tensor_call if tensor_call is not None else lambda fn, *args: fn(*args)
    selected = call(_compact_select, tuple(columns[name] for name in names),
                    tuple(axes[name] for name in names), order)
    if release_inputs:
        for name in names:
            del columns[name]
    part = run(dict(zip(names, selected)))
    del selected
    merged = dict(columns)
    # Keep originals separate from the gathered buffers: a scheme can mutate those buffers.
    replacements = call(_compact_merge, tuple(columns[name] for name in part),
                        tuple(part.values()), tuple(axes[name] for name in part), need, size)
    merged.update(zip(part, replacements))
    return merged
