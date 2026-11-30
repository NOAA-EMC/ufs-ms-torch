# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Sentinel entries of 1-based MPAS connectivity: 0 (no neighbour) and max_valid + 1 (padding)."""

import torch


def is_sentinel_batch(tensor: torch.Tensor, max_valid: int) -> torch.Tensor:
    """Vectorized sentinel check for 0-based index tensors.

    Returns a boolean mask on the same device as ``tensor`` where ``True``
    marks sentinel/out-of-range entries. This is intended for batched kernels
    that already converted MPAS 1-based connectivity indices to 0-based.

    A value is treated as sentinel if it is outside [0, max_valid].
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"tensor must be torch.Tensor, got {type(tensor)!r}")
    return (tensor < 0) | (tensor > max_valid)
