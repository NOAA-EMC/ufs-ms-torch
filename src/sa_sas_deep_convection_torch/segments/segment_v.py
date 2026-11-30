# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Segment V: GFS deep-convection generic post (GFS_DCNV_generic_post); the coupler applies it."""

# GFS_DCNV_generic_post: tracers left out of the tracer dtend under cscnv/satmedmf/trans_trac/ras.
DTEND_EXCLUDED = (
    "ntcw", "ntiw", "ntclamt", "ntrw", "ntsw", "ntrnc", "ntsnc", "ntgl", "ntgnc", "nthl",
    "nthnc", "nthv", "ntrz", "ntgz", "nthz", "ntgv", "ntsigma", "ntomega",
)
