# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Mesh partition and halo exchange for dycore runs in several processes.

Each rank steps its owned cells and exchanges halos at the points mpas_atm_halos.F names, over Gloo on CPU or NCCL
on CUDA. The coupled forecast (``ufs_mpas_ccpp.forecast`` under torchrun) uses it.
"""
