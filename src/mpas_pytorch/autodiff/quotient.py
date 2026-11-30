# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""``n / d`` whose autograd derivatives stay in range: numerator and denominator are scaled by one power of two.

PyTorch's division backward forms ``-g * ((n / d) / d)``. For a tiny denominator (a sum of tracer round-off near
1e-316 in float64, a limiter denominator near ``eps`` in float32) the intermediate ``(n / d) / d`` overflows
although the product with a cotangent as small as the operands is O(1), and the derivative becomes inf or NaN.
``scaled_quotient`` divides ``n * s`` by ``d * s``, where for ``|d| < 1`` ``s`` is the power of two that brings
``|d * s|`` into [1, 2) (``s = 1`` otherwise): every intermediate of autograd's rules is then as large as the
quotient itself. ``s`` is read from the exponent bits of ``d`` with integer operations (no ``frexp``, which MPS
lacks), so it carries no derivative and needs no custom rule. Scaling up by a power of two is exact, so the quotient
has the bits of ``n / d`` for every finite quotient below half the largest value, subnormal ones included
(``checks/test_derivatives.py``).
"""

from __future__ import annotations

import torch

# (integer view, mantissa bits, exponent bias, exponent mask, pre-scale exponent for subnormal denominators)
_LAYOUT = {
    torch.float64: (torch.int64, 52, 1023, 0x7FF, 64),
    torch.float32: (torch.int32, 23, 127, 0xFF, 32),
}


def _binary_scales(denominator: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Powers of two ``(pre, scale)`` >= 1 with ``|denominator * pre * scale|`` in [1, 2) where ``|denominator| < 1``.

    ``pre`` lifts a subnormal denominator into the normal range first (its exact scale is not representable);
    other denominators (at least one, zero, NaN) get ``pre = scale = 1``: scaling never rounds.
    """
    layout = _LAYOUT.get(denominator.dtype)
    if layout is None:
        one = torch.ones_like(denominator)
        return one, one
    integer, mantissa_bits, bias, mask, lift = layout
    magnitude = denominator.abs()
    subnormal = (magnitude < torch.finfo(denominator.dtype).tiny) & (magnitude > 0)
    pre = torch.where(subnormal, torch.full_like(magnitude, 2.0**lift), torch.ones_like(magnitude))
    exponent = ((magnitude * pre).view(integer) >> mantissa_bits) & mask
    scale = ((2 * bias - exponent).clamp(1, 2 * bias) << mantissa_bits).view(denominator.dtype)
    regular = (magnitude > 0) & (magnitude < 1)
    return pre, torch.where(regular, scale, 1.0)


def scaled_quotient(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """``numerator / denominator`` with range-safe autograd derivatives (module docstring)."""
    pre, scale = _binary_scales(denominator)
    return ((numerator * pre) * scale) / ((denominator * pre) * scale)


__all__ = ["scaled_quotient"]
