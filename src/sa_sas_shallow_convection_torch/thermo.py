# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Thermodynamic helpers for SA-SAS shallow convection."""

from __future__ import annotations

import torch

from ufs_physics_common.thermo import fpvs_table_values

NXPVS = 7501
PVS_XMIN = 180.0
PVS_XMAX = 330.0
_FPVS_TABLES: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _fpvs_table_for_device(device: str, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Prebuilt ``fpvs`` table in the working dtype; a compiled region reads it as a tensor input.

    Built in float64 on the host (funcphys::gpvs) at import, held per device and dtype. A plain
    dict, not ``lru_cache``: Dynamo traces through ``lru_cache``, so the cached builder re-ran its
    7,501-point Python loop at each call site of every compile and baked the values into the graph.
    """
    key = (device, dtype)
    table = _FPVS_TABLES.get(key)
    if table is None:
        table = _FPVS_TABLES[key] = _FPVS_TABLE_CPU.to(device=torch.device(device), dtype=dtype)
    return table


def _fpvs_table_cpu() -> torch.Tensor:
    with torch.inference_mode(False):
        return torch.tensor(fpvs_table_values(), dtype=torch.float64)


_FPVS_TABLE_CPU = _fpvs_table_cpu()


def fpvs(temperature: torch.Tensor) -> torch.Tensor:
    """Match ``funcphys.fpvs`` table lookup in the working dtype (float64 parity, or float32)."""

    if temperature.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"temperature must be torch.float32 or torch.float64, got {temperature.dtype}")
    table = _fpvs_table_for_device(str(temperature.device), temperature.dtype)
    return _fpvs_lookup(temperature, table)


def _fpvs_lookup(temperature: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Pure lookup for regions whose caller prepares the device table."""
    xinc = (PVS_XMAX - PVS_XMIN) / (NXPVS - 1)
    c2 = 1.0 / xinc
    c1 = 1.0 - PVS_XMIN * c2
    xj = torch.clamp(c1 + c2 * temperature, 1.0, float(NXPVS))
    jx = torch.minimum(xj.to(torch.int64), torch.full_like(xj, NXPVS - 1, dtype=torch.int64))
    return table[jx - 1] + (xj - jx.to(xj.dtype)) * (table[jx] - table[jx - 1])
