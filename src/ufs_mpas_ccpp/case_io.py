# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Forecast inputs: native NetCDF runtime directories or existing prepared cases."""

from pathlib import Path
import tempfile

import torch


def load_cpu_case(path, *, physics_overrides=None, boundary_marker=True, rank_rows=None):
    """Bootstrap native inputs on CPU before the existing precision/partition path.

    Setup temporaries are not forecast products.
    ``boundary_marker=False``: a runtime folder's case without its complete-step marker (``build_native_case``).
    ``rank_rows``: only this rank's shard of a runtime folder's case (``native_case.RankRows``).
    """
    path = Path(path)
    if path.is_dir():
        from ufs_mpas_ccpp.native_case import build_native_case

        with tempfile.TemporaryDirectory(prefix="coupled-bootstrap-") as scratch:
            return build_native_case(path, Path(scratch), physics_overrides=physics_overrides,
                                     boundary_marker=boundary_marker, rank_rows=rank_rows)
    if rank_rows is not None:
        raise ValueError("a prepared case file is whole; only a runtime folder is read rank by rank")
    return torch.load(path, map_location="cpu", weights_only=False)
