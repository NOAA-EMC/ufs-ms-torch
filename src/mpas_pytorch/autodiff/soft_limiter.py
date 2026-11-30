# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Hard FCT primitives, differentiated by autograd as written.

The ``tau``/``eps`` arguments are accepted and ignored. Away from an operator's
switching surface (a tie or a zero) the derivative is that of the hard operator.
"""

from __future__ import annotations

import torch

from mpas_pytorch.autodiff.quotient import scaled_quotient

_USE_MODULE_DEFAULT = object()


def _ordered_neighbor_bounds(
    field: torch.Tensor,
    indices: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical low-scratch hard-extrema schedule."""
    n_rows, n_slots = indices.shape
    tail = (1,) * (field.ndim - 1)
    large = torch.finfo(field.dtype).max
    shape = (n_rows, *field.shape[1:])
    if n_slots == 0:
        return field.new_full(shape, -large), field.new_full(shape, large)

    first_valid = valid[:, 0]
    first_mask = first_valid.view(n_rows, *tail)
    first_value = field[indices[:, 0]]
    maximum = first_value.masked_fill(~first_mask, -large)
    minimum = first_value.masked_fill(~first_mask, large)
    seen = first_valid
    for slot in range(1, n_slots):
        slot_valid = valid[:, slot]
        combine = (slot_valid & seen).view(n_rows, *tail)
        replace = (slot_valid & ~seen).view(n_rows, *tail)
        slot_value = field[indices[:, slot]]
        maximum = torch.where(
            combine,
            torch.maximum(maximum, slot_value),
            torch.where(replace, slot_value, maximum),
        )
        minimum = torch.where(
            combine,
            torch.minimum(minimum, slot_value),
            torch.where(replace, slot_value, minimum),
        )
        seen = seen | slot_valid
    return maximum, minimum


def fct_neighbor_bounds(
    field: torch.Tensor,
    indices: torch.Tensor,
    valid: torch.Tensor,
    slot_tile_width: int = 0,
    eps: float | torch.Tensor | object = _USE_MODULE_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce neighbor extrema with the hard primal and its exact derivative.

    Exact ties are switching surfaces of the hard operator. The ordered schedule uses one slot of scratch,
    so ``slot_tile_width`` no longer selects a second numerical path.
    """
    if field.ndim < 2 or indices.ndim != 2 or valid.shape != indices.shape:
        raise ValueError(
            "neighbor bounds require field (source_rows, ...), indices (rows, slots), "
            "and valid (rows, slots)"
        )
    del eps, slot_tile_width
    return _ordered_neighbor_bounds(field, indices, valid)


def fct_clamp_01(x: torch.Tensor, tau: float | torch.Tensor = 0.01) -> torch.Tensor:
    """Return ``clamp(x, 0, 1)`` with the hard operator's derivative."""
    del tau
    return torch.clamp(x, min=0.0, max=1.0)


def fct_max_zero(x: torch.Tensor, tau: float | torch.Tensor = 0.01) -> torch.Tensor:
    """Return ``max(x, 0)`` with the hard operator's derivative."""
    del tau
    return torch.clamp_min(x, 0.0)


def fct_abs(
    x: torch.Tensor,
    eps: float | torch.Tensor | object = _USE_MODULE_DEFAULT,
) -> torch.Tensor:
    """Return ``abs(x)`` with the hard operator's derivative."""
    del eps
    return torch.abs(x)


def fct_sign_pm(
    x: torch.Tensor,
    eps: float | torch.Tensor | object = _USE_MODULE_DEFAULT,
) -> torch.Tensor:
    """Return the hard sign selector in ``{-1, +1}``.

    Away from zero its derivative is exactly zero. Zero is a switching surface.
    """
    del eps
    # One fused elementwise op: a 0-d ``ones`` and its negation cost two
    # single-element GPU kernels per call. Exactly +1/-1; NaN selects -1.
    return (x >= 0.0).to(x.dtype) * 2.0 - 1.0


def fct_sqrt_pos(
    x: torch.Tensor,
    eps: float | torch.Tensor | object = _USE_MODULE_DEFAULT,
) -> torch.Tensor:
    """Return ``sqrt(x)`` with the hard operator's derivative."""
    del eps
    return torch.sqrt(x)


def fct_min(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float | torch.Tensor | object = _USE_MODULE_DEFAULT,
) -> torch.Tensor:
    """Return ``minimum(x, y)`` with the hard operator's derivative."""
    del eps
    return torch.minimum(x, y)


def fct_max(
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float | torch.Tensor | object = _USE_MODULE_DEFAULT,
) -> torch.Tensor:
    """Return ``maximum(x, y)`` with the hard operator's derivative."""
    del eps
    return torch.maximum(x, y)


def fct_quotient(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """FCT limiter ratio ``numerator / denominator`` with range-safe autograd derivatives.

    Division's own reverse rule squares the denominator: near the FCT ``eps`` that square underflows in float32,
    and where the limiter clamp has zeroed the cotangent the result was 0/0. ``scaled_quotient`` divides by a
    power-of-two-scaled denominator (same bits for every normal quotient).
    """
    return scaled_quotient(numerator, denominator)

__all__ = [
    "fct_quotient",
    "fct_abs",
    "fct_clamp_01",
    "fct_max",
    "fct_max_zero",
    "fct_min",
    "fct_neighbor_bounds",
    "fct_sign_pm",
    "fct_sqrt_pos",
]
