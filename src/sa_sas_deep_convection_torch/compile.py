# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Scoped ``torch.compile`` controls for SA-SAS pure tensor islands."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import Any, TypeVar

import torch
from ufs_physics_common.compile_policy import dispatcher, island, orchestrating

TensorResult = TypeVar("TensorResult")

COMPILE_CATEGORIES = frozenset(
    {
        "a_entry_init",
        "b_workspace_seed",
        "c_geometry_thermo",
        "d_source_lfc",
        "e_trigger_filters",
        "f_entrainment_rates",
        "f_ordered_chunks",
        "g_entrainment_formula",
        "g_mass_flux_recurrence",
        "i_ordered_chunks",
        "j_ordered_chunks",
        "g_ordered_chunks",
        "h_lfc_cloudtop",
        "i_updraft_precip",
        "j_diagnostics",
        "k_shear_downdraft_seed",
        "k_ordered_chunks",
        "l_downdraft",
        "l_ordered_chunks",
        "m_feedback",
        "n_tvd_limiter",
        "n_tensor_backward",
        "o_asqec_updraft",
        "p_asqec_downdraft",
        "q_progsigma_inputs",
        "r_mass_flux_scale",
        "s_feedback",
        "t_ordered_chunks",
        "t_evap_wetdep",
        "u_outputs",
    }
)
DEFAULT_COMPILE_CATEGORIES = frozenset(
    {
        "d_source_lfc",
        "e_trigger_filters",
        "f_entrainment_rates",
        "g_entrainment_formula",
        "g_mass_flux_recurrence",
        "i_updraft_precip",
        "j_diagnostics",
        "k_shear_downdraft_seed",
        "l_downdraft",
        "m_feedback",
        "n_tvd_limiter",
        "o_asqec_updraft",
        "p_asqec_downdraft",
        "s_feedback",
        "t_evap_wetdep",
    }
)

_enabled_categories: frozenset[str] = frozenset()
_recurrence_chunk_size = 8
_regional = False


@contextmanager
def regional_compile():
    """Bounded recurrence graphs under the coupled exact-numerics policy."""
    global _regional
    previous, _regional = _regional, True
    try:
        with compile_categories(COMPILE_CATEGORIES, recurrence_chunk_size=32):
            yield
    finally:
        _regional = previous


def normalize_compile_categories(categories: Iterable[str] | str | None) -> frozenset[str]:
    if categories is None:
        return frozenset()
    if isinstance(categories, str):
        value = categories.strip().lower()
        if value == "default":
            return DEFAULT_COMPILE_CATEGORIES
        if value in {"all", "on", "true"}:
            return COMPILE_CATEGORIES
        if value in {"", "none", "off", "false"}:
            return frozenset()
        raw = [item.strip() for item in categories.split(",")]
    else:
        raw = [str(item).strip() for item in categories]
    normalized = frozenset(item for item in raw if item)
    unknown = normalized - COMPILE_CATEGORIES
    if unknown:
        raise ValueError(f"unknown SA-SAS compile categories: {sorted(unknown)}")
    return normalized


def set_compile_categories(categories: Iterable[str] | str | None) -> frozenset[str]:
    """Enable ``categories`` (the segments then take their ordered-chunk forms); returns the previous set."""
    global _enabled_categories
    previous = _enabled_categories
    _enabled_categories = normalize_compile_categories(categories)
    return previous


def restore_compile_categories(previous: Iterable[str] | str | None) -> None:
    set_compile_categories(previous)


@contextmanager
def compile_categories(categories: Iterable[str] | str | None, *, recurrence_chunk_size: int):
    global _recurrence_chunk_size
    if type(recurrence_chunk_size) is not int or recurrence_chunk_size not in (4, 8, 16, 32):
        raise ValueError("deep recurrence chunk size must be 4, 8, 16 or 32")
    previous_size = _recurrence_chunk_size
    previous = set_compile_categories(categories)
    _recurrence_chunk_size = recurrence_chunk_size
    try:
        yield
    finally:
        restore_compile_categories(previous)
        _recurrence_chunk_size = previous_size


@dispatcher
def run_compile_island(
    category: str,
    name: str,
    fn: Callable[..., TensorResult],
    *args: Any,
    **kwargs: Any,
) -> TensorResult:
    if category not in COMPILE_CATEGORIES:
        raise ValueError(f"unknown SA-SAS compile category {category!r}")
    if _regional and (orchestrating() or not torch.compiler.is_compiling()):
        return island(fn, args, kwargs,
                      normalize_layouts=name not in {"join_levels", "pack_profiles", "_compact_select", "_compact_merge"})
    return fn(*args, **kwargs)


def recurrence_chunk_size() -> int:
    return _recurrence_chunk_size


def ordered_chunks_enabled(category: str) -> bool:
    return category in _enabled_categories


@dispatcher
def run_recurrence_chunk(category: str, name: str, fn, *args):
    if _regional and (orchestrating() or not torch.compiler.is_compiling()):
        # Float scalar inputs are value-specialized by Dynamo 2.8. Keep the
        # varying first level as a one-element device tensor, not a host value.
        parameters = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        args = tuple(value.reshape(1) if parameter == "first" else value
                     for parameter, value in zip(parameters[:len(args)], args, strict=True))
        if category != "n_tensor_backward" and not torch.is_grad_enabled():
            # A chunk writes no input (the TVD blocks of n_tensor_backward update dellaq/dellae in place), so without
            # gradients it reads its packet slices in place instead of copying each non-contiguous slice at the
            # region entry; values are unchanged.
            return island(fn, args, {}, normalize_layouts=False)
        return run_compile_island(category, name, fn, *args)
    return fn(*args)
