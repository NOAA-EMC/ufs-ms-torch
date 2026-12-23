# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Triton's kernel cache in a run with a compile store: a kernel the store holds is put into the cache when Triton first
asks for it. Triton reads the class's name from ``TRITON_CACHE_MANAGER``, here and in the compile workers."""
from __future__ import annotations

import os
from pathlib import Path

from .kernels import STORE_PARTS, install_triton_kernel

try:
    from triton.runtime.cache import FileCacheManager
except ImportError:  # PyTorch for the CPU has no Triton, and nothing there makes a StoreCache
    FileCacheManager = object


class StoreCache(FileCacheManager):
    def __init__(self, key, override=False, dump=False):
        super().__init__(key, override=override, dump=dump)
        self._kernels = not (override or dump)  # the kernel cache itself, not Triton's dump or override folders

    def get_group(self, filename: str):
        if self._kernels and not self.has_file(f"__grp__{filename}") and os.environ.get(STORE_PARTS):
            for part in os.environ[STORE_PARTS].split(os.pathsep):
                if install_triton_kernel(Path(part), Path(self.cache_dir).parent, self.key):
                    break
        return super().get_group(filename)
