# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""``n / d`` for quotients of possibly subnormal operands, with range-safe autograd derivatives.

PyTorch's division backward forms ``(n / d) / d``: for ``d`` near 1e-316, as with sums of tracer round-off, that
intermediate overflows and the derivative becomes inf or NaN, although the chain-rule product is O(1) when the
upstream gradient is as small as the operands. ``mpas_pytorch.autodiff.quotient.scaled_quotient`` divides
power-of-two-scaled operands (the same bits as ``n / d``), so autograd's own rules stay in range in both modes.
"""
from __future__ import annotations

import torch
from mpas_pytorch.autodiff.quotient import scaled_quotient


def quotient(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """``numerator / denominator`` (same forward bits) with range-safe reverse and forward derivatives."""
    return scaled_quotient(numerator, denominator)
