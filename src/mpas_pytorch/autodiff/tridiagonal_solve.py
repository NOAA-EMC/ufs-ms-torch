# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Acoustic-step tridiagonal solve: the sequential Thomas sweeps, differentiated by autograd."""

from __future__ import annotations

import torch


def _tridiag_solve_forward(
    a_tri: torch.Tensor,
    alpha_tri: torch.Tensor,
    gamma_tri: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Sequential Thomas sweeps with column-owned intermediate values.

    Keep the original association at every level. Building the final tensor
    once avoids whole-array slice-scatter temporaries when Inductor functionalizes
    an in-place sweep; no parallel scan or alternative numerical equation is used.
    The sweeps run on level-major copies, so the threads of one level read adjacent
    columns (coalesced on a GPU, contiguous on a CPU); only the layout changes.
    """
    n_levels = a_tri.shape[1]
    if n_levels == 0:
        return rhs.clone()
    a_tri, alpha_tri, gamma_tri = (x.t().contiguous() for x in (a_tri, alpha_tri, gamma_tri))
    columns = list(rhs.t().contiguous().unbind(dim=0))
    for k in range(1, n_levels):
        columns[k] = (columns[k] - a_tri[k] * columns[k - 1]) * alpha_tri[k]
    for k in range(n_levels - 1, -1, -1):
        columns[k] = columns[k] - gamma_tri[k] * columns[k + 1]
    return torch.stack(columns, dim=0).t().contiguous()


def _validate_solve_inputs(
    a_tri: torch.Tensor,
    alpha_tri: torch.Tensor,
    gamma_tri: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    if a_tri.shape != alpha_tri.shape or a_tri.shape != gamma_tri.shape:
        raise ValueError("a_tri, alpha_tri, gamma_tri must have identical shapes")
    if a_tri.ndim != 2:
        raise ValueError(
            "expected tridiagonal tensors with shape (nCells, nVertLevels)"
        )
    if (
        rhs.ndim != 2
        or rhs.shape[0] != a_tri.shape[0]
        or rhs.shape[1] != a_tri.shape[1] + 1
    ):
        raise ValueError("rhs must have shape (nCells, nVertLevels + 1)")


def tridiagonal_solve(
    a_tri: torch.Tensor,
    alpha_tri: torch.Tensor,
    gamma_tri: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve the acoustic-step tridiagonal system with the sequential Thomas sweeps.

    Both derivative modes are autograd's, of these same sweeps (eager and compiled).
    """
    _validate_solve_inputs(a_tri, alpha_tri, gamma_tri, rhs)
    return _tridiag_solve_forward(a_tri, alpha_tri, gamma_tri, rhs)


__all__ = ["tridiagonal_solve"]
