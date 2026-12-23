# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tuned launch configurations of GPU kernels, kept between processes."""
from __future__ import annotations

import importlib.metadata
import os
import sys


def toolchain_key(device) -> dict:
    """What compiled kernels depend on beyond the model's code and shapes."""
    import torch
    from mpas_pytorch import devices
    from ufs_physics_common import compile_policy

    device = torch.device(device)
    name = devices.device_name(device) or f"cpu:{os.uname().machine}"
    hip = getattr(torch.version, "hip", None)
    if device.type == "cuda":
        name += ":sm{}{}".format(*torch.cuda.get_device_capability(device))
        if hip:  # ROCm reports a CUDA device; its capability alone does not name the AMD architecture
            name += ":" + str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "unknown"))
    triton_version = None
    for distribution in ("triton", "pytorch-triton-rocm", "triton-rocm"):  # the ROCm builds ship Triton by these names
        try:
            triton_version = importlib.metadata.version(distribution)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    runtime = {"cuda": f"hip{hip}" if hip else torch.version.cuda,
               "xpu": getattr(torch.version, "xpu", None)}.get(device.type)
    return {"device": name, "torch": torch.__version__, "triton": triton_version, "runtime": runtime,
            "python": "{}.{}".format(*sys.version_info[:2]), "policy": compile_policy.POLICY_KEY}


def merge(artifacts) -> bytes:
    """Autotuning entries as one stream of torch's cache format."""
    from torch.compiler._cache import _serialize_single_cache
    from torch.utils._appending_byte_serializer import AppendingByteSerializer

    writer = AppendingByteSerializer(serialize_fn=_serialize_single_cache)
    writer.extend([("autotune", list(artifacts))])
    return writer.to_bytes()


def entries(data: bytes) -> list:
    """The autotuning entries of ``merge``'s stream."""
    from torch.compiler._cache import CacheArtifactManager, _deserialize_single_cache
    from torch.utils._appending_byte_serializer import AppendingByteSerializer

    CacheArtifactManager._ensure_cache_artifacts_registered()
    return [artifact for kind, found in AppendingByteSerializer.to_list(data, deserialize_fn=_deserialize_single_cache)
            if kind == "autotune" for artifact in found]


def give(artifacts: list) -> None:
    """Put another process's autotuning entries into this process's cache."""
    from torch.compiler._cache import CacheArtifactManager

    CacheArtifactManager.populate_caches({"autotune": artifacts})


def rebased_kernel_file(filename: str | None, cache: str) -> str | None:
    """A kernel file's path under this process's cache folder: ``cache/<parent folder>/<file>``, as torch
    keys an autotuning entry (the last two path parts)."""
    if not filename or os.path.dirname(os.path.dirname(filename)) == os.path.normpath(cache):
        return filename
    return os.path.join(cache, os.path.basename(os.path.dirname(filename)), os.path.basename(filename))


def rebase_autotuner(autotuner, cache: str) -> None:
    """Point a cached kernel's two autotune paths at this process's cache folder: its file (where it looks for its
    tuned configuration) and its save hook's local entry (where coordinate descent writes one). torch 2.15 keeps both
    as the compiling process's absolute paths."""
    autotuner.filename = rebased_kernel_file(autotuner.filename, cache)
    saver = getattr(getattr(autotuner, "save_cache_hook", None), "__self__", None)
    if getattr(saver, "local_cache", None) is not None:
        backend, key = saver.local_cache
        saver.local_cache = (backend, rebased_kernel_file(key, cache))


_rebased = False
_rechecking = [0]


def keep_coordesc_mark() -> None:
    """Keep ``found_by_coordesc`` on a Triton ``Config`` through pickling (``rebase_static_autotuners``)."""
    from torch._inductor.runtime import triton_compat
    if not triton_compat.HAS_TRITON:
        return
    Config = triton_compat.Config
    original = Config.__setstate__
    if getattr(original, "keeps_coordesc_mark", False):
        return

    def __setstate__(self, state):
        original(self, state)
        if "found_by_coordesc" in state:
            self.found_by_coordesc = state["found_by_coordesc"]

    __setstate__.keeps_coordesc_mark = True
    Config.__setstate__ = __setstate__


def stored_choice_usable(best_config: dict, configs) -> bool:
    """Whether torch can use the stored tuned configuration with these compiled configurations: one found by
    coordinate descent (torch rebuilds it from the entry, as on any hit), or one of them (launch keywords, warps and
    stages, as torch matches them)."""
    return bool(best_config.get("found_by_coordesc")) or any(all(best_config.get(key) == value for key, value in cfg.kwargs.items())
               and cfg.num_warps == best_config.get("num_warps") and cfg.num_stages == best_config.get("num_stages")
               for cfg in configs)


def rebase_static_autotuners() -> None:
    """Reuse a stored kernel's tuned launch configuration. torch 2.15 tunes such a kernel again for three reasons:

    - The kernel looks for its configuration under the compiling process's cache folder (``rebase_autotuner``).
    - The lookup hashes the compiled configurations, of which a kernel that was already tuned holds only the winner. A
      stored configuration is accepted under its stored hash if torch can use it (``stored_choice_usable``).
    - The mark ``found_by_coordesc``, without which torch tunes a kernel at its first launch, is lost when Triton's
      ``Config`` is pickled (``keep_coordesc_mark``) and when a lookup hits a stored winner (``_stored_winner``).
    """
    global _rebased
    if _rebased:
        return
    keep_coordesc_mark()
    from torch._inductor.runtime import autotune_cache
    from torch._inductor.runtime.runtime_utils import cache_dir
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    original_recheck, original_load = CachingAutotuner.recheck_autotune_cache, autotune_cache._load_cached_autotuning

    def recheck_autotune_cache(self, *args, **kwargs):
        rebase_autotuner(self, cache_dir())
        _rechecking[0] += 1
        try:
            return original_recheck(self, *args, **kwargs)
        finally:
            _rechecking[0] -= 1

    def load_cached_autotuning(best_config, configs_hash, configs, inductor_meta):
        if (_rechecking[0] and best_config is not None and best_config.get("configs_hash") != configs_hash
                and stored_choice_usable(best_config, configs)):
            configs_hash = best_config["configs_hash"]
        return original_load(best_config, configs_hash, configs, inductor_meta)

    original_coordesc = CachingAutotuner.coordinate_descent_tuning

    def coordinate_descent_tuning(self, launcher, *args, **kwargs):
        if _stored_winner(self, launcher):
            launcher.config.found_by_coordesc = True
            return launcher
        return original_coordesc(self, launcher, *args, **kwargs)

    CachingAutotuner.recheck_autotune_cache = recheck_autotune_cache
    autotune_cache._load_cached_autotuning = load_cached_autotuning
    CachingAutotuner.coordinate_descent_tuning = coordinate_descent_tuning
    _rebased = True


def _stored_winner(autotuner, launcher) -> bool:
    """Whether ``launcher`` runs the stored coordinate-descent winner its kernel's autotune lookup hit."""
    import json

    from torch._inductor.runtime.autotune_cache import AutotuneCache
    from torch._inductor.runtime.triton_heuristics import triton_config_to_hashable

    info = getattr(autotuner, "autotune_cache_info", None) or {}
    if info.get("autotune_cache_state") != "hit" or info.get("best_config") != triton_config_to_hashable(launcher.config):
        return False
    cache = AutotuneCache.create(autotuner.inductor_meta, autotuner.filename, "")
    if cache is None or cache.local_cache is None:
        return False
    try:
        with open(cache.local_cache[1]) as f:
            return bool(json.load(f).get("found_by_coordesc"))
    except (OSError, ValueError):
        return False
