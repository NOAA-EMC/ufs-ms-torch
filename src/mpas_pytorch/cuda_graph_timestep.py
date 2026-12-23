# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Replay a steady forward timestep as one device graph (CUDA or XPU).

This is an execution policy around the ordinary timestep program, not a second
numerical path. The recorded work is exactly one call of the same timestep and
interstep projection, including any NCCL halo messages issued inside it. Each
replay launches the recorded kernels with no Python dispatch, which removes the
host cost that otherwise bounds strong scaling.

``TimestepGraph`` replays a forward step. The recorded step must be steady: the same keys, the same
non-tensor values and the same aliasing on entry and exit. The boundary values
are copied back into the recorded inputs at the end of the graph, so every
replay returns the same set of tensors. Non-tensor boundary values must be
plain host values: a container that holds tensors would pass the steady check
by identity while its tensors go stale.

On XPU (``torch.xpu.XPUGraph``) a captured process-group transfer does not move new data on replay
(torch 2.15, oneCCL 2022.1.2): the capture raises no error, and each replay leaves the receive buffer as recorded. An
XPU capture therefore refuses every ``torch.distributed`` communication (``_no_process_group_in_xpu_capture``): the
capture fails with its call site and the caller runs the step ordinarily. Same-node symmetric-memory copies and their
device barriers replay correctly and stay allowed. A halo exchange's transfers to other hosts instead cut the
recording (``graph_cut``): an XPU step records as several graphs, and each replay runs the transfers eagerly between
them, so the packing and unpacking around each transfer still replay without Python dispatch.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import gc
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from mpas_pytorch import _torch_compat as torch_compat

StepFn = Callable[[dict[str, Any]], dict[str, Any]]
# Host values compared and restored by name, e.g. storage/version receipts.
HostView = Callable[[Mapping[str, Any]], Mapping[str, Any]]
Rebind = Callable[[dict[str, Any], Mapping[str, Any]], None]
# Comparable description of caches that recording must not fill.
CacheView = Callable[[], Any]
# Process-wide evidence that recording and replay actually happened.
COUNTERS = {"captures": 0, "replays": 0}


_PLAIN = (type(None), bool, int, float, complex, str, bytes, torch.dtype, torch.device)


def _storage(value: torch.Tensor) -> int:
    return value.untyped_storage().data_ptr()


def stored(value: torch.Tensor) -> torch.Tensor:
    """``value`` without its broadcast dimensions' repeats: index 0 of each dimension of size > 1 and stride 0. Such a
    dimension holds one element, which a copy cannot write once per index; every write into a boundary tensor goes
    through this view."""
    for dim, (size, stride) in enumerate(zip(value.shape, value.stride())):
        if stride == 0 and size > 1:
            value = value.narrow(dim, 0, 1)
    return value


def copy_back(destinations, sources) -> None:
    """``destination.copy_(source)`` for each pair, in few kernels: the fused foreach copy takes only a list of one
    dtype (with dense pairs of equal strides), and a list of mixed dtypes copies tensor by tensor, one kernel each.
    So pairs are grouped by dtype and device. Destinations that share a storage keep their order, one ``copy_`` each,
    as before. Same values."""
    shared: dict[int, int] = {}
    for value in destinations:
        shared[_storage(value)] = shared.get(_storage(value), 0) + 1
    groups: dict[tuple, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    ordered = []
    for destination, source in zip(destinations, sources, strict=True):
        if shared[_storage(destination)] > 1:
            ordered.append((destination, source))
        else:
            group = groups.setdefault((destination.dtype, source.dtype, destination.device, source.device), ([], []))
            group[0].append(destination)
            group[1].append(source)
    for group_destinations, group_sources in groups.values():
        torch_compat.foreach_copy_(group_destinations, group_sources)
    for destination, source in ordered:
        destination.copy_(source)


class _EarlyWrites:
    """Boundary tensors of a recording step that a phase of the step may write before the step ends.

    A step holds each output in the graph pool from the phase that forms it until the copy back at its end; an output
    formed early (the radiation carry of a radiation step) pins pool memory through every later phase. ``write``
    copies such an output into its boundary tensor when its phase ends and returns that tensor, so the pool copy dies
    there; the copy back then skips it (the output is the boundary tensor). Only a boundary tensor whose storage no
    other boundary key shares (no alias reads the new value early), outside the protected storages, with the output's
    layout, once per step."""

    def __init__(self, boundary: Mapping[str, Any], protected=frozenset()):
        storages: dict[int, int] = {}
        for value in boundary.values():
            if isinstance(value, torch.Tensor):
                storages[_storage(value)] = storages.get(_storage(value), 0) + 1
        self._boundary = frozenset(storages)
        self._targets = {id(value): value for value in boundary.values() if isinstance(value, torch.Tensor)
                         and storages[_storage(value)] == 1 and _storage(value) not in protected}
        self.written: list[torch.Tensor] = []

    def write(self, new: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
        target = self._targets.get(id(old))
        if (target is None or new is old or new.shape != old.shape or new.stride() != old.stride()
                or new.dtype != old.dtype or new.device != old.device or _storage(new) in self._boundary):
            return new
        stored(old).copy_(stored(new))
        del self._targets[id(old)]
        self.written.append(old)
        return old


_EARLY_WRITES: contextvars.ContextVar[_EarlyWrites | None] = contextvars.ContextVar("step_early_writes", default=None)


@contextlib.contextmanager
def early_writes(boundary: Mapping[str, Any], protected=frozenset()):
    """Let the step that runs inside write its phases' outputs into ``boundary`` early (``write_early``); yields the
    record, whose ``written`` lists the boundary tensors written so."""
    writes = _EarlyWrites(boundary, protected)
    token = _EARLY_WRITES.set(writes)
    try:
        yield writes
    finally:
        _EARLY_WRITES.reset(token)


def write_early(new: Any, old: Any) -> Any:
    """``new`` with each tensor that replaces a boundary tensor of ``old`` (the same place in both trees: dataclass
    fields, dict keys, tuple items) written into that boundary tensor and replaced by it, while a step graph records
    its step (``early_writes``; its replays repeat the copy); otherwise ``new`` itself. The values are the same; only
    where they live changes. A caller writes only outputs whose old values no later phase of the step reads."""
    writes = _EARLY_WRITES.get()
    if writes is None:
        return new

    def walk(n: Any, o: Any) -> Any:
        if isinstance(n, torch.Tensor):
            return writes.write(n, o) if isinstance(o, torch.Tensor) else n
        if n is o:
            return n
        if dataclasses.is_dataclass(n) and not isinstance(n, type) and type(n) is type(o):
            changes = {f.name: walk(getattr(n, f.name), getattr(o, f.name)) for f in dataclasses.fields(n) if f.init}
            changes = {k: v for k, v in changes.items() if v is not getattr(n, k)}
            return dataclasses.replace(n, **changes) if changes else n
        if isinstance(n, dict) and isinstance(o, dict):
            items = {k: walk(v, o[k]) if k in o else v for k, v in n.items()}
            return type(n)(items) if any(items[k] is not n[k] for k in n) else n
        if isinstance(n, tuple) and isinstance(o, tuple) and len(n) == len(o) and type(n) is type(o):
            items = [walk(a, b) for a, b in zip(n, o)]
            if all(a is b for a, b in zip(items, n)):
                return n
            return type(n)(*items) if hasattr(n, "_fields") else type(n)(items)
        return n

    return walk(new, old)


def _is_plain(value: Any) -> bool:
    """True for host values that hold no tensor and compare by value."""
    if isinstance(value, _PLAIN):
        return True
    if isinstance(value, (tuple, list, set, frozenset)):
        return all(_is_plain(item) for item in value)
    if isinstance(value, dict):
        return all(_is_plain(k) and _is_plain(v) for k, v in value.items())
    return False


def _same_value(first: Any, second: Any) -> bool:
    if first is second:
        return True
    try:
        return bool(first == second)
    except Exception:  # noqa: BLE001 - uncomparable values are not steady
        return False


def _shared_storage_groups(
    state: Mapping[str, Any],
) -> frozenset[tuple[tuple[str, int], ...]]:
    """Keys that share a storage, with each view's offset into it."""
    owners: dict[int, list[tuple[str, int]]] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            owners.setdefault(_storage(value), []).append(
                (key, int(value.storage_offset()))
            )
    return frozenset(
        tuple(sorted(views)) for views in owners.values() if len(views) > 1
    )


@dataclass(frozen=True)
class BoundarySignature:
    """What the steady check compares, without holding any boundary tensor."""

    values: dict[str, tuple[Any, ...]]
    aliasing: frozenset[tuple[tuple[str, int], ...]]


def boundary_signature(
    state: Mapping[str, Any], host_view: HostView | None = None
) -> BoundarySignature:
    """Tensor layouts, host values and storage sharing of a boundary.

    ``host_view`` maps a boundary to comparable host values, for example
    receipts that name tensors by key instead of by allocation address.
    """
    host = host_view(state) if host_view else state
    values: dict[str, tuple[Any, ...]] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            values[key] = (
                "tensor",
                tuple(value.shape),
                value.stride(),
                value.dtype,
                value.device,
            )
            continue
        viewed = host.get(key)
        if not (_is_plain(value) and _is_plain(viewed)):
            raise TypeError(
                f"timestep graph boundary value {key!r} is not a plain host value"
            )
        values[key] = ("host", viewed)
    return BoundarySignature(values, _shared_storage_groups(state))


def signature_changes(before: BoundarySignature, after: BoundarySignature) -> list[str]:
    """Keys whose presence, kind, tensor signature or host value differs."""
    changed = sorted(set(before.values) ^ set(after.values))
    for key in sorted(set(before.values) & set(after.values)):
        value, other = before.values[key], after.values[key]
        if value[0] != other[0]:
            same = False
        elif value[0] == "tensor":
            same = value == other
        else:
            same = _same_value(value[1], other[1])
        if not same:
            changed.append(key)
    if not changed and before.aliasing != after.aliasing:
        changed.append("<tensor aliasing>")
    return changed


def boundary_changes(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    host_view: HostView | None = None,
) -> list[str]:
    """Keys whose presence, kind, tensor signature or host value differs."""
    return signature_changes(
        boundary_signature(before, host_view), boundary_signature(after, host_view)
    )


def _released_step(state: dict[str, Any]) -> dict[str, Any]:
    raise RuntimeError("timestep graph was released")


GRAPH_DEVICE_TYPES = ("cuda", "xpu")


def _api(device_type: str):
    """``torch.cuda`` or ``torch.xpu``: the graph, pool, synchronize and capture calls of the device."""
    if device_type not in GRAPH_DEVICE_TYPES:
        raise ValueError(f"device graphs require a CUDA or XPU device, not {device_type}")
    return getattr(torch, device_type)


def is_capturing() -> bool:
    """Whether the current stream of a CUDA or XPU device is recording a graph."""
    return any(getattr(torch, name).is_available() and getattr(torch, name).is_current_stream_capturing()
               for name in GRAPH_DEVICE_TYPES)


def _capture_device(device: torch.device) -> torch.device:
    """The device whose stream records; work elsewhere is not replayed."""
    if device.index is not None:
        return device
    return torch.device(device.type, _api(device.type).current_device())


# torch.distributed calls that issue communication; an XPU capture refuses them (module docstring).
_PROCESS_GROUP_CALLS = ("batch_isend_irecv", "isend", "irecv", "send", "recv", "all_reduce", "all_gather",
                        "all_gather_into_tensor", "all_to_all", "all_to_all_single", "reduce_scatter_tensor",
                        "broadcast", "barrier", "gather", "scatter", "reduce")


# Dynamo refuses to compile during a capture only on CUDA (torch 2.15 ``convert_frame.trace_frame``); an XPU capture
# sets this stance, so a frame that would compile raises this message instead of compiling (and tuning) inside it.
XPU_CAPTURE_COMPILE_MESSAGE = "Detected recompile when torch.compile stance is 'fail_on_recompile'"


@contextlib.contextmanager
def _no_process_group_in_xpu_capture(device_type: str):
    """During an XPU capture, every ``torch.distributed`` communication call raises (module docstring), and a frame
    that would compile raises ``XPU_CAPTURE_COMPILE_MESSAGE``."""
    if device_type != "xpu":
        yield
        return
    if not torch.distributed.is_available():
        with torch.compiler.set_stance("fail_on_recompile"):
            yield
        return
    import torch.distributed as dist
    import torch.distributed.distributed_c10d as c10d

    def refused(name):
        def call(*args, **kwargs):
            raise RuntimeError(f"torch.distributed.{name} inside an XPU graph capture: XCCL transfers do not "
                               f"replay (cuda_graph_timestep)")
        return call

    saved = [(module, name, getattr(module, name)) for module in (dist, c10d) for name in _PROCESS_GROUP_CALLS
             if hasattr(module, name)]
    # One refusal per name in both modules: ``P2POp`` checks its op against ``distributed_c10d.isend``/``irecv``.
    refusals = {name: refused(name) for _, name, _ in saved}
    for module, name, _ in saved:
        setattr(module, name, refusals[name])
    try:
        with torch.compiler.set_stance("fail_on_recompile"):
            yield
    finally:
        for module, name, original in saved:
            setattr(module, name, original)


# Per device: the shared pool's handle and the live graphs recorded into it.
_GRAPH_POOLS: dict[tuple[str, int], tuple[Any, weakref.WeakSet]] = {}
# Every live graph of the process, shared pool or not (``release_graphs``).
_LIVE_GRAPHS: weakref.WeakSet = weakref.WeakSet()


def release_graphs() -> int:
    """Free every recorded CUDA graph of the process; return how many. Call it before a process group that a graph's
    collectives use is destroyed: NCCL's communicator destroy waits while a graph that captured one of its
    collectives is alive. A holder of a
    released graph that replays it gets torch's error for a graph without a capture, never a replay."""
    graphs = list(_LIVE_GRAPHS)
    for name in GRAPH_DEVICE_TYPES:
        if graphs and getattr(torch, name).is_available():
            getattr(torch, name).synchronize()
    for graph in graphs:
        graph.reset()
    _LIVE_GRAPHS.clear()
    _GRAPH_POOLS.clear()  # each pool's graph count is 0 now: the next capture takes a new handle
    return len(graphs)


# A capture refuses the first launch of a Triton kernel that would still compile, benchmark or tune its launch shape
# (Inductor's ``CachingAutotuner.run``): the benchmark launches and the unloading of the losing configurations' modules
# cannot run inside a capture. The refusal names the kernel; a step-graph runner
# drops the recording and runs the step ordinarily, which launches and tunes the kernel outside the capture.
CAPTURE_TUNING_MESSAGE = "cannot compile or tune a Triton kernel during CUDA graph capture"
_TUNING_GUARD: list[Callable] = []


def _first_launch_tunes(autotuner) -> bool:
    """Whether ``autotuner.run`` would compile, benchmark or tune before it launches (torch 2.15 ``run``)."""
    if len(autotuner.launchers) != 1:
        return True
    config, meta = autotuner.launchers[0].config, autotuner.inductor_meta
    return bool((meta.get("coordinate_descent_tuning") and not getattr(config, "found_by_coordesc", False))
                or (meta.get("combo_tuning_groups") and not getattr(config, "found_by_combo_autotune", False)))


def refuse_tuning_in_capture() -> None:
    """Wrap ``CachingAutotuner.run`` once: inside a capture, a launch that would tune raises ``CAPTURE_TUNING_MESSAGE``
    before it runs anything. A kernel already launched (its cached launcher set) pays one attribute read."""
    if _TUNING_GUARD:
        return
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    original = CachingAutotuner.run

    @functools.wraps(original)
    def run(self, *args, **kwargs):
        if (getattr(self, "_cached_launcher", None) is None and _first_launch_tunes(self)
                and is_capturing()):
            raise RuntimeError(f"{CAPTURE_TUNING_MESSAGE}: {self.inductor_meta.get('kernel_name', self.fn.__name__)}")
        return original(self, *args, **kwargs)

    CachingAutotuner.run = run
    _TUNING_GUARD.append(run)


@contextlib.contextmanager
def _no_collection_in_capture():
    """Keep the cyclic garbage collector off during a capture; garbage waits for the next collection after it. A
    Triton ``CompiledKernel`` in a dead cycle (an autotuner's losing configurations, tuned outside any capture) unloads
    its module in ``__del__``; collected inside a capture, that unload is "operation not permitted when stream is
    capturing" and the capture ends in cudaErrorStreamCaptureInvalidated. torch.cuda.graph collects first only under
    ``force_cudagraph_gc``, which is off."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _cuda_capture(record: Callable[[], None], *, shared_pool: bool = True,
                  device_type: str = "cuda") -> Callable[[], None]:
    """Record ``record`` without running it; return the replay launcher.

    ``shared_pool=False`` gives the graph a pool of its own: ``GradientGraph`` reads its outputs, which live in
    its pool, after each replay. The live step graphs of a device share one memory pool: a replay copies its outputs
    into the boundary (outside the pool) and nothing in the pool is read after its replay, so a pool sized for the
    largest step serves every step variant (one pool per graph holds one step's transients per variant). A pool is
    shared only while a graph recorded into it is alive: the allocator counts a private pool's live graphs and keeps a
    pool whose count reached 0 while it still holds memory, and a capture into such a pool fails its ``use_count > 0``
    assert (CUDACachingAllocator.cpp create_or_incref_pool). Once every graph of the pool is gone the next capture
    takes a new handle; the ``empty_cache`` before each capture returns the old pool's free memory.
    """
    refuse_tuning_in_capture()
    api = _api(device_type)
    graph = api.XPUGraph() if device_type == "xpu" else api.CUDAGraph()

    def capturing(**pool):
        # NCCL's watchdog thread queries events; only this thread is recorded (CUDA). XPU graphs take no mode.
        mode = {"capture_error_mode": "thread_local"} if device_type == "cuda" else {}
        return api.graph(graph, **pool, **mode)

    if not shared_pool:
        with _no_collection_in_capture(), _no_process_group_in_xpu_capture(device_type), capturing():
            record()
        _LIVE_GRAPHS.add(graph)
        return graph.replay
    device = (device_type, api.current_device())
    entry = _GRAPH_POOLS.get(device)
    if entry is None or not len(entry[1]):
        entry = _GRAPH_POOLS[device] = (api.graph_pool_handle(), weakref.WeakSet())
    pool, owners = entry
    if device_type == "xpu":
        graphs, replay = _segmented_capture(record, api, pool)
    else:
        with _no_collection_in_capture(), _no_process_group_in_xpu_capture(device_type), capturing(pool=pool):
            record()
        graphs, replay = (graph,), graph.replay
    for recorded in graphs:
        owners.add(recorded)
        _LIVE_GRAPHS.add(recorded)
    return replay


# The cut of the open segmented recording (``graph_cut``).
_CUTS: list[Callable[[Callable[[], None]], None]] = []
# Per XPU device: the stream that records segmented graphs.
_CAPTURE_STREAMS: dict[int, Any] = {}


def graph_cut(transfer: Callable[[], None]) -> bool:
    """End the graph being recorded before ``transfer``; a new graph of the same pool records what follows. Each
    replay runs the graphs in order, with ``transfer`` run eagerly between them. Return False when no segmented
    recording is open: no recording, or a CUDA recording, whose graph records NCCL transfers itself."""
    if not _CUTS:
        return False
    _CUTS[-1](transfer)
    return True


def _after_device(transfer: Callable[[], None], api) -> Callable[[], None]:
    """``transfer`` after a host wait for the current device's queued work (the graph replayed before it).

    A workaround: without the wait, XPU replays on two nodes stall in oneCCL's group end (torch 2.15, oneCCL
    2022.1.2); the defect inside oneCCL is not located. The wait leaves the transfer's order and buffers unchanged;
    a oneCCL 2022.1.2 post already holds the host until earlier device work has run, so the wait moves that hold
    before the post."""
    def run() -> None:
        api.synchronize()
        transfer()
    return run


def _on_idle_device(graph, api) -> Callable[[], None]:
    """``graph.replay`` after a host wait for the current device's queued work.

    An XPU graph submitted while other work is still queued keeps something from that submission: every later
    replay of that graph takes longer, and the cost only grows (torch 2.15, SYCL runtime
    2026.1.2). A segmented step replays each graph right after an eager transfer, so without the wait its replays
    grow slower over a long forecast. The device runs the graph only after the queued work in any case."""
    def run() -> None:
        api.synchronize()
        graph.replay()
    return run


def _segmented_capture(record: Callable[[], None], api, pool) -> tuple[tuple[Any, ...], Callable[[], None]]:
    """Record ``record`` on XPU as graphs cut at its process-group transfers (``graph_cut``), which an XPU graph
    does not replay (module docstring). Return the graphs and the replay launcher.

    The graphs share ``pool`` and are replayed in recording order, so a block that one graph frees and a later one
    reuses is reused in the same order on replay. A transfer's buffers stay referenced by its closure, so no later
    graph reuses their memory.

    Each replayed transfer starts after the host has waited for the device (``_after_device``), and so does each
    graph (``_on_idle_device``)."""
    device = api.current_device()
    stream = _CAPTURE_STREAMS.get(device)
    if stream is None:
        stream = _CAPTURE_STREAMS[device] = api.Stream()
    graphs = [api.XPUGraph()]
    parts: list[Callable[[], None]] = []

    def cut(transfer: Callable[[], None]) -> None:
        graphs[-1].capture_end()
        parts.extend((_on_idle_device(graphs[-1], api), _after_device(transfer, api)))
        graphs.append(api.XPUGraph())
        graphs[-1].capture_begin(pool)

    with _no_collection_in_capture(), _no_process_group_in_xpu_capture("xpu"), api.stream(stream):
        graphs[0].capture_begin(pool)
        _CUTS.append(cut)
        try:
            record()
        finally:
            _CUTS.pop()
            graphs[-1].capture_end()
    parts.append(_on_idle_device(graphs[-1], api))
    if len(parts) == 1:
        return tuple(graphs), parts[0]

    def replay() -> None:
        for part in parts:
            part()

    return tuple(graphs), replay


class TimestepGraph:
    """Record ``step`` once on a steady boundary, then replay it."""

    def __init__(
        self,
        step: StepFn,
        device: torch.device | str,
        *,
        protected: Mapping[str, Any] | None = None,
        host_view: HostView | None = None,
        rebind: Rebind | None = None,
        cache_view: CacheView | None = None,
    ) -> None:
        self.device = torch.device(device)
        _api(self.device.type)  # CUDA or XPU
        self._step = step
        self._host_view = host_view
        self._rebind = rebind
        self._cache_view = cache_view
        self._recorded_view: Mapping[str, Any] = {}
        # Storages a replay must never write, e.g. the caller's input state.
        self._protected = {
            _storage(value)
            for value in (protected or {}).values()
            if isinstance(value, torch.Tensor)
        }
        self._replay: Callable[[], None] | None = None
        self._returned: dict[str, Any] = {}
        self._written: tuple[torch.Tensor, ...] = ()
        self.captures = 0
        self.replays = 0

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        if self._step is _released_step:
            raise RuntimeError("timestep graph was released")
        recording = self._replay is None
        if recording:
            caches = self._cache_view() if self._cache_view else None
            self._record(state)
        else:
            self._require_recorded_inputs(state)
        assert self._replay is not None
        self._replay()
        if recording and self._cache_view is not None and self._cache_view() != caches:
            # Recording runs no kernels: a cache filled then holds unwritten
            # graph-pool memory that later ordinary steps would read.
            raise RuntimeError("timestep graph recording filled a cache")
        self.replays += 1
        COUNTERS["replays"] += 1
        # A replay changes values like an in-place copy; keep version-keyed
        # caches from treating the rewritten boundary as unchanged.
        for value in self._written:
            if not value.is_inference():
                torch.autograd.graph.increment_version(value)
        returned = dict(self._returned)
        if self._rebind is not None:
            # Host receipts name the recorded tensors, as after an ordinary step.
            self._rebind(returned, self._recorded_view)
        return returned

    def record(self, state: dict[str, Any]) -> None:
        """Record without replaying (a later call replays): ranks that replay graphs holding collectives agree on
        every capture outcome before any rank replays."""
        if self._step is _released_step:
            raise RuntimeError("timestep graph was released")
        if self._replay is None:
            self._record(state)

    def release(self) -> None:
        """Free the recorded graph (the shared pool keeps its memory while other graphs use it); the boundary stays."""
        self._replay = None
        self._step = _released_step

    def _require_recorded_inputs(self, state: Mapping[str, Any]) -> None:
        if set(state) != set(self._returned) or any(
            state[key] is not value
            for key, value in self._returned.items()
            if isinstance(value, torch.Tensor)
        ):
            raise RuntimeError(
                "timestep graph input is not the boundary its replay returned"
            )

    def _record(self, state: dict[str, Any]) -> None:
        recorded = dict(state)
        device = _capture_device(self.device)

        def record() -> None:
            with early_writes(recorded, self._protected) as early:
                output = self._step(dict(recorded))
            destinations, sources = _copy_plan(
                recorded, output, self._host_view, device
            )
            if any(_storage(value) in self._protected for value in destinations):
                raise RuntimeError("timestep graph would overwrite a protected input")
            if destinations:
                copy_back(destinations, sources)
            self._written = (*destinations, *early.written)

        self._recorded_view = dict(self._host_view(recorded)) if self._host_view else {}
        api = _api(self.device.type)
        api.synchronize(self.device)
        # Cached ordinary-pool blocks cannot serve the graph pool.
        api.empty_cache()
        self._replay = _cuda_capture(record, device_type=self.device.type)
        self.captures += 1
        COUNTERS["captures"] += 1
        self._returned = recorded


class UnsteadyBoundary(RuntimeError):
    """A recorded step returned tensors whose layout, sharing or host values differ from its boundary's."""


def _copy_plan(
    recorded: Mapping[str, Any],
    output: Mapping[str, Any],
    host_view: HostView | None = None,
    device: torch.device | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Copies that return ``output``'s values in ``recorded``'s tensors."""
    changed = boundary_changes(recorded, output, host_view)
    if changed:
        raise UnsteadyBoundary(
            f"timestep graph boundary is not steady; changed: {changed[:10]}"
        )
    if device is not None:
        elsewhere = sorted(
            key
            for key, target in recorded.items()
            if isinstance(target, torch.Tensor)
            and output[key] is not target
            and not target.device == output[key].device == device
        )
        if elsewhere:
            # Copies off the recording device run once, never on replay.
            raise RuntimeError(
                f"timestep graph boundary leaves {device}: {elsewhere[:10]}"
            )
    destinations: list[torch.Tensor] = []
    sources: list[torch.Tensor] = []
    seen: dict[int, torch.Tensor] = {}
    for key, target in recorded.items():
        value = output[key]
        if not isinstance(target, torch.Tensor) or value is target:
            continue
        if id(target) in seen:
            # Aliased keys must stay one tensor on both sides: the same object, or the same view of one storage
            # (compiled regions return aliased outputs as separate views of one buffer, so a cold eager boundary
            # whose keys hold one object meets a step output whose keys hold two equal views).
            if not _same_view(seen[id(target)], value):
                raise RuntimeError(f"timestep graph aliasing changes at {key}")
            continue
        seen[id(target)] = value
        # The value has the same strides (a steady boundary), so ``stored`` takes the same elements of both.
        destinations.append(stored(target))
        sources.append(stored(value))
    destinations, sources = _drop_covered(destinations, sources)
    targets = {_storage(value) for value in destinations}
    # A source that lives in a destination would be overwritten first: copy it before any copy-back.
    # Other sources are read directly (a clone of each would hold the step's outputs twice).
    sources = [value.clone() if _storage(value) in targets else value for value in sources]
    return tuple(destinations), tuple(sources)


def _same_view(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Whether two tensors are one object or read the same elements of one storage."""
    return first is second or (
        _storage(first) == _storage(second)
        and first.storage_offset() == second.storage_offset()
        and first.shape == second.shape
        and first.stride() == second.stride()
        and first.dtype == second.dtype
    )


def _span(value: torch.Tensor) -> tuple[int, int]:
    """First and one-past-last element offset of ``value`` in its storage."""
    first = value.storage_offset()
    return first, first + 1 + sum((size - 1) * stride for size, stride in zip(value.size(), value.stride()))


def _within(outer: torch.Tensor, inner: torch.Tensor) -> bool:
    """``outer`` (contiguous, of the same dtype) holds every element of ``inner``, a tensor of the same storage."""
    if outer.dtype != inner.dtype or not outer.is_contiguous():
        return False
    start, end = _span(inner)
    return outer.storage_offset() <= start and end <= outer.storage_offset() + outer.numel()


def _drop_covered(
    destinations: list[torch.Tensor], sources: list[torch.Tensor]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Without the copies another copy already writes: a destination inside a larger contiguous destination
    (``qv``, a strided view of ``scalars``). Its source sits at the same place inside the larger source, because
    ``_copy_plan`` accepts only a steady boundary: the same storage sharing, offsets, shapes, strides and dtypes
    on both sides (``boundary_changes``)."""
    kept: list[int] = []
    by_storage: dict[int, list[int]] = {}
    for i in sorted(range(len(destinations)), key=lambda i: -destinations[i].numel()):
        sharing = by_storage.setdefault(_storage(destinations[i]), [])
        if not any(_within(destinations[j], destinations[i]) for j in sharing):
            kept.append(i)
            sharing.append(i)
    kept.sort()
    return [destinations[i] for i in kept], [sources[i] for i in kept]
