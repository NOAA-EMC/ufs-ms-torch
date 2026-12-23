# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Cheaper Inductor compilation with the same generated code (``compile_policy.install_exact_numerics`` installs it).

TEMPO's graph asks ``Scheduler.can_fuse`` more than 500,000 times (torch 2.15), and half of that time scores pairs,
mostly hashing the sympy expressions of their memory dependencies again.

Each saving replaces functions of torch, and is made only where their source is the one it was written for
(``WRITTEN_FOR``). Under another torch those functions stay as torch has them: compiling takes longer, and the kernels
are torch's own."""
from __future__ import annotations

import functools
import hashlib
import inspect
import math
import sys

# Kernels faster than this at their first launch shape (ms) keep it: the few slower ones hold nearly all of
# what tuning saves.
TUNED_KERNEL_MS = 0.02


# The digest of the torch source each saving was written for (torch 2.15). For a new torch: read what changed, adapt the
# saving, and take the new digest from the message.
WRITTEN_FOR = {
    "dependency hashes": "c06a99de2b54235b",
    "fusion scores": "1589eee1897f18b1",
    "GEMM question": "f222b743bcd841d2",
    "set intersections": "a103ebe27c8b19be",
    "candidate tilings": "1c58949482ab8218",
    "slow kernels only": "6ded1d94556a9e6b",
    "candidates ahead": "4a72a671bf6b3883",
}


def _written_for(saving: str, *replaced: tuple[type, str]) -> bool:
    """Whether torch's ``(class, attribute)`` functions, or whole classes (``None``), are those ``saving`` replaces."""
    source = []
    for owner, name in replaced:
        found = owner if name is None else inspect.getattr_static(owner, name, None)
        found = getattr(found, "__func__", found)
        source.append("absent" if found is None else inspect.getsource(found))
    digest = hashlib.sha256("\n".join(source).encode()).hexdigest()[:16]
    if digest != WRITTEN_FOR[saving]:
        print(f"compile cost: torch's code for {saving!r} has changed ({digest}): torch's own is used, and compiling "
              "takes longer", file=sys.stderr, flush=True)
    return digest == WRITTEN_FOR[saving]


def cheap_fusion_search() -> None:
    """The scheduler's fusion search does each calculation once. Its decisions, and so the kernels, are unchanged.

    A dependency keeps its hash. A pair's shared-data score is kept while both nodes keep their reads and writes (the
    search asks again in each of up to ten rounds). The two tests that hold for pairs of reductions only ask that
    first. Whether a graph has an NVIDIA universal GEMM is asked once, not for each pair. Set intersections keep their
    order without a Python call per element, and a node's candidate tilings outlive the next 32 nodes."""
    from torch._inductor import dependencies

    kinds = dependencies.MemoryDep, dependencies.StarDep, dependencies.WeakDep
    if _written_for("dependency hashes", *((cls, None) for cls in kinds)):
        for cls in kinds:
            _keep_hash(cls)
    _keep_fusion_scores()
    _ask_for_gemm_once()
    _fast_intersections()
    _keep_candidate_tilings()


def _keep_fusion_scores() -> None:
    from torch._inductor import config
    from torch._inductor.scheduler import MixOrderReduction, NestedReduction, Scheduler

    if not _written_for("fusion scores", (Scheduler, "score_fusion_memory"), (MixOrderReduction, "can_fuse"),
                        (NestedReduction, "is_candidate")):
        return
    score = Scheduler.score_fusion_memory

    @functools.wraps(score)
    def score_fusion_memory(self, node1, node2, count_bytes=True, return_is_mix_order_reduction=False,
                            allow_mix_order_reduction=True):
        reductions = node1.is_reduction(), node2.is_reduction()
        if (all(reductions) or node1.is_template() or node2.is_template() or node1.is_extern() or node2.is_extern()
                or config.max_autotune or config.max_autotune_gemm):  # these read more than the two nodes' accesses
            return score(self, node1, node2, count_bytes, return_is_mix_order_reduction, allow_mix_order_reduction)
        kept = self.__dict__.setdefault("_ufs_fusion_scores", {})
        accesses = node1.read_writes, node2.read_writes
        key = id(accesses[0]), id(accesses[1]), any(reductions), count_bytes
        found = kept.get(key)
        if found is None:  # without two reductions the order mix is False, whether allowed or not
            found = kept[key] = score(self, node1, node2, count_bytes, True, False), accesses  # held: ids stay unique
        parts = found[0]
        return parts if return_is_mix_order_reduction else parts[0] + parts[1]

    Scheduler.score_fusion_memory = score_fusion_memory
    MixOrderReduction.can_fuse = _for_reductions(MixOrderReduction.can_fuse)
    NestedReduction.is_candidate = _for_reductions(NestedReduction.is_candidate)


def _keep_hash(cls) -> None:
    compute = cls.__hash__

    def __hash__(self):
        kept = self.__dict__.get("_ufs_hash")
        if kept is None:
            kept = compute(self)
            object.__setattr__(self, "_ufs_hash", kept)
        return kept

    def __getstate__(self):  # a string's hash differs between processes
        return {name: value for name, value in self.__dict__.items() if name != "_ufs_hash"}

    cls.__hash__, cls.__getstate__ = __hash__, __getstate__


def _for_reductions(test):
    real = test.__func__

    @functools.wraps(real)
    def reductions_first(cls, node1, node2):
        return node1.is_reduction() and node2.is_reduction() and real(cls, node1, node2)

    return classmethod(reductions_first)


def _ask_for_gemm_once() -> None:
    """A pair conflicts over a GEMM's epilogue only in a graph with a GEMM choice; fusion adds none."""
    from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_scheduling import NVUniversalGemmScheduling
    from torch._inductor.virtualized import V

    if not _written_for("GEMM question", (NVUniversalGemmScheduling, "has_conflicting_epilogue_reductions"),
                        (NVUniversalGemmScheduling, "_has_nvgemm_choice")):
        return
    conflicting = NVUniversalGemmScheduling.has_conflicting_epilogue_reductions

    @functools.wraps(conflicting)
    def has_conflicting_epilogue_reductions(self, node1, node2):
        graph = V.graph
        if hasattr(graph, "parent"):  # a subgraph also reads its parent's buffers
            return conflicting(self, node1, node2)
        asked = graph.__dict__.get("_ufs_has_gemm")
        if asked is None or asked[0] != len(graph.buffers):
            asked = graph._ufs_has_gemm = len(graph.buffers), any(map(self._has_nvgemm_choice, graph.buffers))
        return asked[1] and conflicting(self, node1, node2)

    NVUniversalGemmScheduling.has_conflicting_epilogue_reductions = has_conflicting_epilogue_reductions


def _fast_intersections() -> None:
    """``OrderedSet``'s intersections as dictionary comprehensions, in the order torch's own give."""
    from torch.utils._ordered_set import OrderedSet

    if not _written_for("set intersections", (OrderedSet, None)):
        return
    both, keep = OrderedSet.__and__, OrderedSet.__iand__

    @functools.wraps(both)
    def __and__(self, other):
        if not isinstance(other, OrderedSet):
            return both(self, other)
        if len(self) < len(other):
            self, other = other, self
        members = self._dict
        return OrderedSet._from_dict({value: None for value in other._dict if value in members})

    @functools.wraps(keep)
    def __iand__(self, other):
        if not isinstance(other, OrderedSet):
            return keep(self, other)
        members = other._dict
        self._dict = {value: None for value in self._dict if value in members}
        return self

    OrderedSet.__and__, OrderedSet.__iand__ = __and__, __iand__


def _keep_candidate_tilings() -> None:
    """A fused group holds hundreds of nodes; torch keeps the tilings of the last 32, and each trial computed them all
    again. Torch empties the cache when a node's loops change; each new scheduler empties it too."""
    from torch._inductor.codegen.simd import SIMDScheduling
    from torch._inductor.scheduler import Scheduler

    if not _written_for("candidate tilings", (SIMDScheduling, "candidate_tilings")):
        return
    compute = SIMDScheduling.__dict__["candidate_tilings"].__func__.__wrapped__
    SIMDScheduling.candidate_tilings = classmethod(functools.lru_cache(maxsize=None)(compute))
    init = Scheduler.__init__

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        SIMDScheduling.candidate_tilings.cache_clear()
        init(self, *args, **kwargs)

    Scheduler.__init__ = __init__


def tune_slow_kernels() -> None:
    """Coordinate descent runs for a kernel that takes at least ``TUNED_KERNEL_MS`` at its first launch shape, or whose
    first shape failed. The others keep that shape, recorded as tuned, so that a later process does not tune them."""
    from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner

    compile_candidates_ahead()  # called here: an edit of compile_policy.py would make every store unusable
    if not _written_for("slow kernels only", (CoordescTuner, "autotune")):
        return
    tune = CoordescTuner.autotune

    @functools.wraps(tune)
    def autotune(self, func, baseline_config, baseline_timing=None):
        if baseline_timing is None:
            baseline_timing = self.call_func(func, baseline_config)
        if math.isfinite(baseline_timing) and baseline_timing < TUNED_KERNEL_MS:
            return baseline_config
        return tune(self, func, baseline_config, baseline_timing)

    CoordescTuner.autotune = autotune


CANDIDATE_THREADS = 8  # at most; Inductor's compile_threads is the other limit


def compile_candidates_ahead() -> None:
    """Coordinate descent compiles the shapes it is about to time at the same time, and times them as before: one by
    one, in torch's order. Torch compiles each shape only when its turn comes.

    When the search asks for the neighbours of a shape along one field, those along the later fields start compiling
    too. If the search moves, shapes that have not started are dropped. A shape's compile error reaches the search
    when it asks for that shape, as in torch."""
    from concurrent.futures import ThreadPoolExecutor

    from torch._inductor import config
    from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner, get_field
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner, triton_config_to_hashable

    if not _written_for("candidates ahead", (CachingAutotuner, "_coordinate_descent_tuning"),
                        (CachingAutotuner, "_precompile_config"), (CoordescTuner, "autotune"),
                        (CoordescTuner, "get_neighbour_configs"), (CoordescTuner, "check_all_tuning_directions")):
        return
    descend = CachingAutotuner._coordinate_descent_tuning
    pool: list = []

    @functools.wraps(descend)
    def _coordinate_descent_tuning(self, launcher, *args, **kwargs):
        threads = min(CANDIDATE_THREADS, config.compile_threads or 1)
        if threads < 2:
            return descend(self, launcher, *args, **kwargs)
        if not pool:
            pool.append(ThreadPoolExecutor(threads, thread_name_prefix="tuning-candidates"))
        tuner, compile_one, neighbours = self.coordesc_tuner, self._precompile_config, self.coordesc_tuner.get_neighbour_configs
        ahead: dict = {}

        def drop(keep=()):
            for key in [key for key, future in ahead.items() if key not in keep and future.cancel()]:
                del ahead[key]

        def get_neighbour_configs(shape, field):
            asked, fields = neighbours(shape, field), tuner.tunable_fields
            later = [c for f in fields[fields.index(field) + 1:] if get_field(shape, f) is not None
                     for c in neighbours(shape, f)]
            wanted = {triton_config_to_hashable(c): c for c in (*asked, *later) if tuner.lookup_in_cache(c) is None}
            drop(wanted)
            for key, candidate in wanted.items():
                if key not in ahead:
                    ahead[key] = pool[0].submit(compile_one, candidate)
            return asked

        def precompile(shape, **options):
            future = None if options else ahead.get(triton_config_to_hashable(shape))
            if future is None:
                return compile_one(shape, **options)
            result = future.result()
            result.config = shape  # the search marks its own object as the winner
            return result

        tuner.get_neighbour_configs, self._precompile_config = get_neighbour_configs, precompile
        try:
            return descend(self, launcher, *args, **kwargs)
        finally:
            drop()
            del tuner.get_neighbour_configs, self._precompile_config

    CachingAutotuner._coordinate_descent_tuning = _coordinate_descent_tuning
