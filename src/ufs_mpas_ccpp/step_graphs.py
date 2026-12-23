# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Coupled steps replayed as device graphs (CUDA or XPU), one graph per step variant (``cycle.step_variant``).

An execution policy around ``run_coupled_cycle`` with the same numerics: each graph records
one ordinary step and copies its boundary back into the recorded inputs
(``mpas_pytorch.cuda_graph_timestep.TimestepGraph``), so every replay advances the same tensors.
The boundary is the coupled state flattened to path -> leaf, without the static step index, which
the driver keeps and uses only to pick the graph. ``runtime_policy.set_step_graphs`` must be on:
the step checks then hold no step number.

Host receipts stay out of the boundary, because a replay cannot update them: MPAS's live-boundary
stamps (object, storage view and version of a bound tensor) and the dycore's diagnostic-solve
source receipt (allocation addresses). Recording names each receipt's tensors by boundary key;
after every replay the driver rebuilds the receipts for the recorded tensors, as an ordinary step
would (the diagnostic receipt with the dycore's own rebind). Stamps of static tensors (the mesh)
pass through unchanged.

A replay records no autograd graph and no forward-mode tangents. Under a derivative request (grad
mode or an active dual level) the driver therefore advances with ordinary steps
(``run_coupled_interval``).

Replays accumulate the compaction overflow flag; the driver reads it every
``runtime_policy.overflow_check_steps()`` replays (one host sync per window). On overflow it restores
the window's input, moves the regions one rung up (``runtime_policy.raise_compaction``), drops the
recorded graphs (their buffer shapes changed) and repeats the window; compaction is exact at every rung,
so results equal those of a per-step check. After a capacity change every variant runs one ordinary
step before it records again, so compiled regions that read the raised capacity compile outside a
CUDA-graph capture. Every ordinary step drops the recorded graphs first: a graph keeps its private
memory pool reserved, so no ordinary step runs beside one (each variant records once more after it).
The restore point holds only the boundary tensors the steady variants' ordinary steps wrote (the mesh
and other read-only tensors are left out), in device memory taken per window from the caching allocator,
filled and read back with one stream-ordered ``_foreach_copy_`` each (pinned host memory under
``runtime_policy.set_restore_point_on_host``, for meshes whose restore point does not fit the device).

``StepGraphRunner`` keeps the graphs, the steady variants and the boundary across calls, so a
forecast advanced interval by interval records each variant once.
"""

from __future__ import annotations

import dataclasses
import os
import weakref
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
import torch.distributed as dist
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices
from mpas_pytorch.cuda_graph_timestep import (CAPTURE_TUNING_MESSAGE, GRAPH_DEVICE_TYPES, XPU_CAPTURE_COMPILE_MESSAGE,
                                               TimestepGraph, UnsteadyBoundary, _copy_plan, copy_back, stored,
                                               is_capturing, boundary_changes, early_writes)
from mpas_pytorch.atmosphere_model import (
    _finite_stamp_matches, _record_finite_stamp, _rebind_diagnostic_solve_receipt,
)
from mpas_pytorch.dynamics.solve_diagnostics import (
    DIAGNOSTIC_SOLVE_SOURCE_RECEIPT_KEY,
    diagnostic_solve_checkpoint_metadata,
)
from mpas_pytorch.state import _TensorStamp
from ufs_physics_common import cost_meter
from ufs_physics_common.compaction import overflow_flag, overflowed_regions, reset_overflow

from .cycle import (COMPACTION_LOG, CoupledCycleState, all_finite, frozen_seed_stream, prepare_step,
    run_coupled_cycle_state, run_coupled_interval, settle_compiled_heap, step_variant)
from .distributed import all_ranks, consensus_regions, window_flags
from .runtime_policy import overflow_check_steps, raise_compaction, restore_point_on_host, step_graphs_enabled

_PLAIN = (type(None), bool, int, float, str, bytes)
# Steps run as ordinary steps, graphs recorded and replays, over the process (evidence of use).
COUNTS = {"ordinary": 0, "recorded": 0, "replayed": 0, "capture_compiles": 0, "capture_failures": 0}
# Failed captures of one variant after which a distributed run continues without CUDA graphs (emulated windows).
CAPTURE_FAILURE_LIMIT = 3


class NonfiniteStepError(RuntimeError):
    """A replay window ended with a nonfinite boundary. ``step`` is the first step whose ordinary rerun from the
    window's restore point is nonfinite (``None`` if every ordinary rerun stayed finite: only the replays failed);
    ``window_start`` is the step the runner's boundary was restored to."""

    def __init__(self, message: str, *, step: int | None, window_start: int):
        super().__init__(message)
        self.step, self.window_start = step, window_start


def _boundary_finite(boundary: Mapping[str, Any]) -> torch.Tensor:
    """Device Boolean: every floating tensor of a flattened boundary is finite."""
    values = [v for v in boundary.values() if isinstance(v, torch.Tensor) and v.is_floating_point() and v.numel()]
    return all_finite(values) if values else torch.ones((), dtype=torch.bool)
# Dynamo's refusal to compile while a CUDA graph records (torch 2.15 ``convert_frame.trace_frame``).
CAPTURE_COMPILE_MESSAGE = "cannot JIT compile during CUDA graph capture"


def _recording_refused(error: BaseException) -> bool:
    """Whether a CUDA graph recording failed for a reason of this step alone, with nothing run: a compiled region met
    inputs it has not compiled for (a capture cannot compile), a Triton kernel's first launch would tune inside the
    capture (``CAPTURE_TUNING_MESSAGE``), or the step returned another boundary layout than the one its variant was
    judged steady on."""
    return _refusal_in(error) is not None


def _refusal_in(error: BaseException | None) -> BaseException | None:
    """The refusal (``_recording_refused``) in ``error``'s chain, or None."""
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, UnsteadyBoundary) or any(message in str(error) for message in (
                CAPTURE_COMPILE_MESSAGE, XPU_CAPTURE_COMPILE_MESSAGE, CAPTURE_TUNING_MESSAGE)):
            return error
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return None


def _refusal_message(error: BaseException) -> str:
    """The refusal's type and message (an XPU compile refusal names the frame and its failed guards)."""
    refusal = _refusal_in(error)
    return f"{type(refusal).__name__}: {str(refusal)[:600]}"


def flatten_state(state: CoupledCycleState) -> tuple[dict[str, Any], dict[str, _TensorStamp]]:
    """The step boundary (every leaf of ``state`` by path, without ``step_index``) and its stamps."""
    leaves: dict[str, Any] = {}
    stamps: dict[str, _TensorStamp] = {}

    def visit(value: Any, path: str) -> None:
        if isinstance(value, _TensorStamp) or path == _DIAGNOSTIC:
            stamps[path] = value
        elif isinstance(value, torch.Tensor) or value is None or type(value) in _PLAIN:
            leaves[path] = value
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                if not (value is state and field.name == "step_index"):
                    visit(getattr(value, field.name), f"{path}/{field.name}")
        elif isinstance(value, Mapping):
            for key in value:
                if type(key) is not str or "/" in key:
                    raise TypeError(f"step boundary keys must be plain strings at {path}")
                visit(value[key], f"{path}/{key}")
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                visit(item, f"{path}/{index}")
        else:
            raise TypeError(f"unsupported step boundary value at {path}: {type(value).__name__}")

    visit(state, "")
    visit = None  # the recursive closure holds itself and the listed tensors: free them without the garbage collector
    return leaves, stamps


def unflatten_state(template: CoupledCycleState, leaves: Mapping[str, Any], step_index: int) -> CoupledCycleState:
    """``template``'s structure with the given leaves (boundary and stamps) and static step index."""

    def build(value: Any, path: str) -> Any:
        if path in leaves:
            return leaves[path]
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            changes = {f.name: build(getattr(value, f.name), f"{path}/{f.name}")
                       for f in dataclasses.fields(value) if f.init and not (value is template and f.name == "step_index")}
            return dataclasses.replace(value, **changes)
        if isinstance(value, Mapping):
            return type(value)({key: build(item, f"{path}/{key}") for key, item in value.items()})
        if isinstance(value, (tuple, list)):
            return type(value)(build(item, f"{path}/{index}") for index, item in enumerate(value))
        raise KeyError(f"step boundary lacks {path}")

    return dataclasses.replace(build(template, ""), step_index=step_index)


_DIAGNOSTIC = f"/native_state/{DIAGNOSTIC_SOLVE_SOURCE_RECEIPT_KEY}"
_DIAGNOSTIC_SOURCES = ("u", "rho_zz", "h")


def _diagnostic_mapping(boundary: Mapping[str, Any], receipt: Any) -> dict[str, Any]:
    mapping = {name: boundary[f"/native_state/{name}"] for name in _DIAGNOSTIC_SOURCES
               if f"/native_state/{name}" in boundary}
    mapping[DIAGNOSTIC_SOLVE_SOURCE_RECEIPT_KEY] = receipt
    return mapping


def stamp_names(boundary: Mapping[str, Any], stamps: Mapping[str, Any]) -> dict[str, Any]:
    """Each receipt by the boundary keys it names: a stamp as the key of its tensor (the stamp
    itself for a static tensor), the diagnostic receipt as the dycore's host view of it."""
    names = {}
    for key, value in boundary.items():
        if isinstance(value, torch.Tensor):
            names.setdefault(id(value), key)
    named = {}
    for path, stamp in stamps.items():
        if path == _DIAGNOSTIC:
            mapping = _diagnostic_mapping(boundary, stamp)
            named[path] = ("diagnostic", diagnostic_solve_checkpoint_metadata(mapping)[DIAGNOSTIC_SOLVE_SOURCE_RECEIPT_KEY],
                           stamp)
        else:
            named[path] = names.get(id(stamp.ref()), stamp)
    return named


def _comparable(named: Mapping[str, Any]) -> dict[str, Any]:
    """Receipt names without allocation addresses (what must agree for a steady boundary).

    The diagnostic receipt is compared by each source's layout and the boundary keys it names, not by
    the source's version counter: copy-backs and replays raise the boundary tensors' versions, so after
    replays an ordinary step's fresh outputs never matched (every radiation step stayed ordinary and
    dropped the recorded graphs). Whether a source is fresh is in the names (none when stale)."""
    out = {}
    for path, name in named.items():
        if isinstance(name, _TensorStamp):
            out[path] = ("static", id(name.ref()), name.version)
        elif isinstance(name, tuple) and name[:1] == ("diagnostic",):
            out[path] = ("diagnostic", tuple((layout, keys) for layout, _version, keys in name[1]))
        else:
            out[path] = name
    return out


def restamp(boundary: Mapping[str, Any], named: Mapping[str, Any]) -> dict[str, Any]:
    """Receipts of the boundary's current tensors and versions, as an ordinary step leaves them."""
    stamps = {}
    for path, name in named.items():
        if isinstance(name, _TensorStamp):
            stamps[path] = name
        elif isinstance(name, tuple) and name[:1] == ("diagnostic",):
            mapping = _diagnostic_mapping(boundary, name[2])
            _rebind_diagnostic_solve_receipt(mapping, {DIAGNOSTIC_SOLVE_SOURCE_RECEIPT_KEY: name[1]})
            stamps[path] = mapping[DIAGNOSTIC_SOLVE_SOURCE_RECEIPT_KEY]
        else:
            tensor = boundary[name]
            stamps[path] = _TensorStamp(weakref.ref(tensor), tensor.data_ptr(), tensor.storage_offset(),
                                        tuple(tensor.stride()), tensor._version)
    return stamps


def _finite_paths(boundary: Mapping[str, Any]) -> tuple[str, ...]:
    """Only outputs whose current values passed the dycore's finite check."""
    return tuple(path for path, value in boundary.items()
                 if isinstance(value, torch.Tensor) and _finite_stamp_matches(value))


def _restamp_finite(boundary: Mapping[str, Any], paths: Iterable[str]) -> None:
    # Copy-back changes identities/versions, not the checked values. A recorded graph's
    # output assertions run on every replay, so the same proof follows its returned boundary.
    for path in paths:
        _record_finite_stamp(boundary[path])


class _EmulatedGraph:
    """CPU stand-in for TimestepGraph with the same boundary rules: the step reruns eagerly.

    It checks the driver's host logic (boundary, copy-back, receipts) where no CUDA graph exists.
    """

    def __init__(self, step, device, **_unused):
        self._step = step
        self._recorded: dict[str, Any] | None = None

    def record(self, state: dict[str, Any]) -> None:
        """Recording runs nothing here (the first call takes the boundary)."""

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        if self._recorded is None:
            self._recorded = dict(state)
        elif any(state[k] is not v for k, v in self._recorded.items() if isinstance(v, torch.Tensor)):
            raise RuntimeError("step graph input is not the boundary its replay returned")
        with early_writes(state):
            output = self._step(dict(state))
        destinations, sources = _copy_plan(state, output)
        if destinations:
            copy_back(destinations, sources)
        return dict(self._recorded)


def _extent_bytes(value: torch.Tensor) -> int:
    """Bytes from the start of ``value``'s storage through its last element."""
    last = value.storage_offset() + (1 + sum((size - 1) * stride for size, stride in zip(value.size(), value.stride()))
                                     if value.numel() else 0)
    return last * value.element_size()


def _clone_keeping_views(tensors: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    """Copies of ``tensors`` (by id) with their layouts and storage sharing: each shared storage is copied
    once (from its start through the last element any of them reaches) and every tensor is rebuilt on
    the copy with its size, stride, dtype and storage offset. ``clone()`` of a strided view
    (``qv = scalars[..., 0]``) returns a contiguous tensor apart from ``scalars``, and the boundary,
    whose signature holds strides and sharing, would no longer be steady. Tensors that share a storage
    without one being a view of the other (``set_``) are covered too: a view's ``_base`` need not span
    the storage."""
    groups: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for i, value in tensors.items():
        groups.setdefault(value.untyped_storage().data_ptr(), []).append((i, value))
    copies = {}
    for members in groups.values():
        first = members[0][1]
        end = max(_extent_bytes(value) for _, value in members)
        source = torch.empty(0, dtype=torch.uint8, device=first.device).set_(first.untyped_storage(), 0, (end,), (1,))
        buffer = torch.empty(-(-end // 16) * 16, dtype=torch.uint8, device=first.device)
        buffer[:end].copy_(source)
        for i, value in members:
            copies[i] = buffer.view(value.dtype).as_strided(value.size(), value.stride(), value.storage_offset())
    return copies


def _written_paths(boundary: Mapping[str, Any], output: Mapping[str, Any], versions: Mapping[str, int | None]
                   ) -> set[str]:
    """Boundary tensors an ordinary step wrote: replaced in its output (the copy-back writes them) or
    written in place (version changed; an inference tensor has no version and counts as written), with
    every boundary tensor that shares storage with a written one."""
    written = {k for k, v in boundary.items() if isinstance(v, torch.Tensor)
               and (output[k] is not v or versions[k] is None or v._version != versions[k])}
    shared = {boundary[k].untyped_storage().data_ptr() for k in written}
    return written | {k for k, v in boundary.items()
                      if isinstance(v, torch.Tensor) and v.untyped_storage().data_ptr() in shared}


def _versions(boundary: Mapping[str, Any]) -> dict[str, int | None]:
    return {k: None if v.is_inference() else v._version for k, v in boundary.items() if isinstance(v, torch.Tensor)}


def _registered_graph_transfers() -> str | None:
    """Why CUDA graphs must not record this run's steps, or None: a distributed NCCL run whose captured transfers
    NCCL may register (``distributed.nccl_graph_register_off``; a caller that makes its own process group sets
    ``NCCL_GRAPH_REGISTER=0`` before its first NCCL operation)."""
    if (dist.is_initialized() and dist.get_world_size() > 1 and dist.get_backend() == "nccl"
            and os.environ.get("NCCL_GRAPH_REGISTER") != "0"):
        return "NCCL_GRAPH_REGISTER is not 0: NCCL would register captured halo transfers, which corrupts replays"
    return None


class StepGraphRunner:
    """Step graphs kept across calls: one runner advances a forecast interval by interval.

    The runner holds the recorded graphs, their receipt names, the steady step variants, the boundary
    and the window restore buffers. A call that receives the state the runner returned last (same
    tensors, receipts and step) continues on that boundary: no ordinary step, no recording and no
    boundary copy. Any other state starts the runner afresh. The returned
    state is the runner's boundary: the next call advances it in place, so a caller that keeps
    values across calls copies them first.

    ``graph`` builds a recorder with TimestepGraph's interface (default: TimestepGraph on CUDA, the
    eager emulator elsewhere). ``donated`` names tensors of the input state that the caller hands over:
    the runner writes them in place. Every other input tensor belongs to the caller and is copied before
    its first write. The runner keeps no reference to the donated tensors beyond its boundary. ``events`` lists (step, action) with action ordinary, recorded, replayed,
    capture-compile (a recording met an uncompiled region: the step reruns ordinarily) or overflow (the window of
    that step reruns); ``restore`` counts the bytes the window restore points
    copy and the bytes a copy of every boundary tensor would take.
    """

    def __init__(self, *, graph: Callable | None = None, donated: Iterable[torch.Tensor] = (), **arguments):
        self.arguments = arguments
        self._graph = graph
        self._donated = tuple(donated)
        self._last: CoupledCycleState | None = None
        self.events: list[tuple[int, str]] = []
        self.restore = {"windows": 0, "bytes": 0, "full_bytes": 0}
        self.capture_failures: dict[tuple, list[str]] = {}  # per variant, the failures' reprs (distributed runs)
        self.disabled: str | None = None  # why this runner stopped recording CUDA graphs
        # Replays by the recorder class that ran them: TimestepGraph replays device graphs, _EmulatedGraph runs
        # ordinary kernels. The report states the path from these counts, not from the device type.
        self.replays_by_recorder: dict[str, int] = {}
        # per variant, this rank's refused recordings since the variant last replayed (None: another rank's)
        self.capture_compiles: dict[tuple, list[str | None]] = {}
        self._start(None)

    def _start(self, previous: CoupledCycleState | None) -> None:
        self.graphs: dict[tuple, Any] = {}
        self.named: dict[tuple, dict[str, Any]] = {}
        self.finite: dict[tuple, tuple[str, ...]] = {}
        self.steady: set[tuple] = set()  # keys whose ordinary step left the boundary steady
        # Per steady key, the boundary tensors its ordinary step read without writing (by path).
        self.read_only: dict[tuple, dict[str, torch.Tensor]] = {}
        self._saved: dict[str, torch.Tensor] = {}  # window restore buffers by path, reused
        self.window: dict[str, Any] | None = None
        if previous is None:
            return
        self.template, self.step = previous, previous.step_index
        self.boundary, self.stamps = flatten_state(previous)
        # The caller's tensors (the input state, and whatever it shares, such as a case's initial fields)
        # are never written: before the first copy-back into one of them the driver takes its own copy.
        self.caller_owned = ({id(v) for v in self.boundary.values() if isinstance(v, torch.Tensor)}
                             - {id(v) for v in self._donated})
        self._donated = ()  # handed over with the first state: the runner keeps no reference to them
        self.live = {"stamps": self.stamps}  # the receipts a recording (or the emulator's rerun) reads

    def _continues(self, previous: CoupledCycleState) -> bool:
        """``previous`` is the state this runner returned last, unchanged."""
        if self._last is None or previous is not self._last or previous.step_index != self.step:
            return False
        leaves, stamps = flatten_state(previous)
        return (leaves.keys() == self.boundary.keys() and stamps.keys() == self.stamps.keys()
                and all(v is self.boundary[k] if isinstance(v, torch.Tensor) else v == self.boundary[k]
                        for k, v in leaves.items())
                and all(v is self.stamps[k] for k, v in stamps.items()))

    def _capacity_raised(self) -> None:
        """Buffer shapes changed: run every variant as an ordinary step before it records again, so
        regions that read a raised capacity compile outside a CUDA-graph capture. The next step is
        therefore ordinary, and it drops the graphs first (``_drop_graphs``)."""
        self.steady.clear()

    def _drop_graphs(self, device: torch.device) -> None:
        """Drop the recorded graphs before an ordinary step: a graph keeps its private pool reserved,
        and an ordinary step beside it would need the eager peak on top of that reserve. Each variant
        records again at its next step (once per variant: after every variant ran an ordinary step,
        none runs again unless the capacity is raised). On CUDA and XPU the freed pool returns to the device."""
        if not self.graphs:
            return
        self.graphs.clear()
        devices.empty_cache(device)

    def _restore_paths(self) -> list[str]:
        """Boundary tensors a window's replays may write (every steady key's step is considered), one
        path per tensor, views of a saved tensor left to it."""
        read_only = None
        for key in self.steady:
            found = {k for k, v in self.read_only[key].items() if self.boundary.get(k) is v}
            read_only = found if read_only is None else read_only & found
        read_only = read_only or set()
        chosen: dict[int, str] = {}
        for k, v in self.boundary.items():
            if isinstance(v, torch.Tensor) and k not in read_only:
                chosen.setdefault(id(v), k)
        return [k for i, k in chosen.items()
                if not (self.boundary[k]._base is not None and id(self.boundary[k]._base) in chosen)]

    def _open_window(self, step: int, key: tuple, device: torch.device) -> None:
        reset_overflow(device)
        host = restore_point_on_host()
        # The previous window's buffers are released first: the caching allocators (device, and pinned host) hand
        # the same blocks to the new ones, so no window holds two restore points.
        self._saved = {}
        # A broadcast tensor is saved and restored through its stored elements (``stored``): it cannot be written whole.
        saved = {k: torch.empty(stored(self.boundary[k]).size(), dtype=self.boundary[k].dtype,
                                device="cpu" if host else self.boundary[k].device,
                                pin_memory=host and devices.is_accelerator(self.boundary[k].device))
                 for k in self._restore_paths()}
        if saved:
            torch._foreach_copy_(list(saved.values()), [stored(self.boundary[k]) for k in saved], non_blocking=host)
        self._saved = saved
        # Tensors outside the restore point (no saved path holds them or their base): no replay may write them.
        held = {id(self.boundary[k]) for k in saved}
        excluded = {k: v for k, v in self.boundary.items() if isinstance(v, torch.Tensor) and id(v) not in held
                    and (v._base is None or id(v._base) not in held)}
        self.window = {"step": step, "key": key, "excluded": excluded, "versions": _versions(excluded),
                       "finite": _finite_paths(self.boundary), "host": host}
        self.restore["windows"] += 1
        self.restore["bytes"] += sum(b.numel() * b.element_size() for b in saved.values())
        self.restore["full_bytes"] += sum(v.numel() * v.element_size() for v in self.boundary.values()
                                          if isinstance(v, torch.Tensor))

    def _window_overflowed(self, device: torch.device, exchanger: Any) -> bool:
        if self.window is None:
            return False
        start, self.window = self.window, None
        if _versions(start["excluded"]) != start["versions"]:
            raise RuntimeError("a step graph wrote a boundary tensor left out of its restore point")
        # The replays' own output assertions are the dycore's; the schemes' checks are dropped inside compiled
        # regions. One finite check of the whole boundary per window, read with the overflow flag in one reduction
        # over the ranks; the overflowed regions' names are gathered only when some rank overflowed.
        overflowed, finite = window_flags(overflow_flag(device), _boundary_finite(self.boundary), exchanger)
        regions = consensus_regions(overflowed_regions(device), exchanger) if overflowed else ()
        if not regions:
            if not finite:
                self._restore_window(start)
                self._locate_nonfinite(start, device, exchanger)
            return False
        for name in regions:
            COMPACTION_LOG.append((start["step"], raise_compaction(name)))
        self._restore_window(start)
        self._capacity_raised()
        self.events.append((start["step"], "overflow"))
        self.step = start["step"]
        return True

    def _restore_window(self, start: dict) -> None:
        """Put the boundary back to the window's restore point (the steps it replayed are undone)."""
        if self._saved:
            torch._foreach_copy_([stored(self.boundary[k]) for k in self._saved], list(self._saved.values()),
                                 non_blocking=start["host"])
        _restamp_finite(self.boundary, start["finite"])
        self.stamps = self.live["stamps"] = restamp(self.boundary, self.named[start["key"]])  # new versions

    def _receipts_again(self, finite: Iterable[str]) -> None:
        """Take the boundary's receipts again after a dropped capture. A CUDA capture runs no kernel, so the boundary
        still holds the step's input, but each write it records (in place, and the copy-back) raises the tensor's
        version counter: the stamps, the carried commit entry's among them, and the finite proofs (``finite``: the
        paths proven before the capture) would refuse the ordinary step that follows."""
        _restamp_finite(self.boundary, finite)
        self.stamps = self.live["stamps"] = restamp(self.boundary, stamp_names(self.boundary, self.stamps))

    def _locate_nonfinite(self, start: dict, device: torch.device, exchanger: Any) -> None:
        """Rerun a nonfinite window from its restore point with ordinary steps, check each, and raise
        ``NonfiniteStepError`` naming the first nonfinite step. The runner's boundary stays at the window start."""
        self._drop_graphs(device)  # an ordinary step runs beside no graph pool
        dt = self.arguments["config"]["config_dt"]
        leaves, template = {**self.boundary, **self.stamps}, self.template
        end, self.step = self.step, start["step"]
        for step in range(start["step"], end):
            result = run_coupled_cycle_state(unflatten_state(template, leaves, step), **self.arguments)
            output, stamps = flatten_state(result)
            if not all_ranks(bool(_boundary_finite(output)), exchanger):
                raise NonfiniteStepError(
                    f"nonfinite coupled state after step {step} (forecast seconds {(step - 1) * dt}-{step * dt}); "
                    f"the runner's boundary is the window start, step {start['step']}",
                    step=step, window_start=start["step"])
            leaves, template = {**output, **stamps}, result
        raise NonfiniteStepError(
            f"step-graph replays of steps {start['step']}-{end - 1} gave a nonfinite state, but ordinary "
            f"steps from the same restore point stayed finite; the runner's boundary is step {start['step']}",
            step=None, window_start=start["step"])

    def _recording_dropped(self, key, step: int, device: torch.device, finite: Iterable[str], refusal: str | None,
                           exchanger: Any):
        """A recording refused for this step alone (``_recording_refused``; ``refusal``: this rank's message, None
        when another rank's recording was refused): a capture runs no kernels, so the boundary is unchanged; the
        recording is dropped, the step runs ordinarily (compiling what it meets, or taking the new layout as its
        boundary) and the variant records again at a later step. Not a capture failure, unless the ordinary step did
        not remove the cause: when some rank meets the same refusal of the variant ``CAPTURE_FAILURE_LIMIT`` times
        (agreed over the ranks), recording is off as after failed captures (an XPU capture refuses a frame whose
        guards fail on every call, which an ordinary step runs without an error). Returns the recorder class."""
        self.graphs.pop(key, None)
        if device.type in GRAPH_DEVICE_TYPES:
            if is_capturing():
                raise RuntimeError("a refused step-graph recording left the stream capturing")
            getattr(torch, device.type).synchronize(device)
        self._drop_graphs(device)  # frees the pool before the ordinary step
        self._receipts_again(finite)
        self.steady.discard(key)
        COUNTS["capture_compiles"] += 1
        self.events.append((step, "capture-compile"))
        refusals = self.capture_compiles.setdefault(key, [])
        refusals.append(refusal)
        repeated = refusal is not None and refusals.count(refusal) >= CAPTURE_FAILURE_LIMIT
        if not all_ranks(not repeated, exchanger) and self.disabled is None:
            self.disabled = (f"step variant {key}: the same refused recording {CAPTURE_FAILURE_LIMIT} times; "
                             f"last: {refusal or 'on another rank'}")
            self._graph = _EmulatedGraph
            print(f"step graphs: CUDA graph recording off for this run ({self.disabled}); windows replay "
                  f"ordinary kernels", flush=True)
        return self._graph or (TimestepGraph if device.type in GRAPH_DEVICE_TYPES else _EmulatedGraph)

    def close(self) -> None:
        """Free the recorded graphs now. Each recording's step closure refers to the runner, so a runner nobody
        holds keeps its graphs (their pool memory and captured collectives) until a garbage collection; a graph
        that captured an NCCL collective then also holds up the communicator's destroy."""
        self.graphs.clear()

    def report(self) -> dict[str, Any]:
        """Events by kind, replays by recorder, restore points, capture failures and whether device graph recording was
        turned off."""
        kinds: dict[str, int] = {}
        for _, kind in self.events:
            kinds[kind] = kinds.get(kind, 0) + 1
        return {"events": kinds, "replays_by_recorder": dict(self.replays_by_recorder), "restore": dict(self.restore),
                "disabled": self.disabled,
                "capture_failures": {str(k): v for k, v in self.capture_failures.items()},
                "capture_compiles": {str(k): v for k, v in self.capture_compiles.items()}}

    def _capture_failed(self, key: tuple, step: int, device: torch.device, failure: BaseException | None,
                        finite: Iterable[str]):
        """Some rank's capture failed (``failure``: this rank's error, None when another rank's failed). Every rank
        drops the recording and runs the step ordinarily; the variant records again later. After
        ``CAPTURE_FAILURE_LIMIT`` failures of one variant the runner records no more CUDA graphs: windows replay
        with the emulated recorder (same boundary rules, ordinary kernels), and ``disabled`` says why. Returns the
        recorder class to use from now on."""
        self.graphs.pop(key, None)
        if device.type in GRAPH_DEVICE_TYPES:
            if is_capturing():
                raise RuntimeError("a failed step-graph capture left the stream capturing") from failure
            getattr(torch, device.type).synchronize(device)
        self._drop_graphs(device)
        self._receipts_again(finite)
        self.steady.discard(key)
        if failure is None:
            reason = "another rank's capture failed"
        else:  # the error and its innermost frames: where the step did what a capture cannot record
            import traceback

            frames = traceback.extract_tb(failure.__traceback__)[-8:]
            reason = repr(failure)[:300] + " at " + " <- ".join(
                f"{frame.filename.rsplit('/', 2)[-1]}:{frame.lineno} {frame.name}" for frame in reversed(frames))
        self.capture_failures.setdefault(key, []).append(reason)
        COUNTS["capture_failures"] += 1
        self.events.append((step, "capture-failed"))
        if len(self.capture_failures[key]) >= CAPTURE_FAILURE_LIMIT and self.disabled is None:
            self.disabled = f"step variant {key}: {len(self.capture_failures[key])} failed captures; last: {reason}"
            self._graph = _EmulatedGraph
            print(f"step graphs: CUDA graph recording off for this run ({self.disabled}); windows replay "
                  f"ordinary kernels", flush=True)
        return self._graph or (TimestepGraph if device.type in GRAPH_DEVICE_TYPES else _EmulatedGraph)

    def advance(self, previous: CoupledCycleState, *, duration_seconds: int) -> CoupledCycleState:
        """Advance ``duration_seconds`` with one recorded graph per step variant; returns the last state."""
        arguments = self.arguments
        if not step_graphs_enabled():
            raise RuntimeError("step graphs need runtime_policy.set_step_graphs(True)")
        dt = arguments["config"]["config_dt"]
        if type(duration_seconds) is not int or duration_seconds <= 0 or duration_seconds % dt:
            raise ValueError("step graphs advance whole positive dycore timesteps")
        if torch.is_grad_enabled() or torch_compat.forward_ad_active():
            # Replays and their copy-back are invisible to autograd and forward AD.
            return run_coupled_interval(previous, duration_seconds=duration_seconds, on_overflow="rerun",
                                        **arguments).state
        device = previous.sec.device
        graph = self._graph
        if graph is None:
            graph = TimestepGraph if device.type in GRAPH_DEVICE_TYPES else _EmulatedGraph
            if graph is TimestepGraph and (hazard := _registered_graph_transfers()) is not None:
                self.disabled, self._graph, graph = hazard, _EmulatedGraph, _EmulatedGraph
                print(f"step graphs: CUDA graph recording off for this run ({hazard}); windows replay ordinary "
                      f"kernels", flush=True)
        if not self._continues(previous):
            self._start(previous)
        # The runner's boundary and template hold what the steps need; a cold state the first step
        # replaces is freed once the caller drops it too (no copy is held across a capture).
        previous = self._last = None
        end_step = self.step + int(duration_seconds // dt)
        # Replays accumulate the device overflow flag; it is read (one host sync) every
        # overflow_check_steps() replays, or before an ordinary step or a recording. On overflow the
        # boundary returns to the window's restore point and the window reruns one rung up: compaction is
        # exact at every rung, so the result equals the per-step protocol's bit for bit.
        # On a partition every rank takes each host decision of this driver together (overflow, steady).
        exchanger = arguments["config"].get("_halo_exchanger")
        replays = 0
        while self.step < end_step:
            settle_compiled_heap()  # the previous step's compiles (a no-op unless a graph was added)
            step = self.step
            key = step_variant(step, **arguments)
            if key not in self.steady:
                if self._window_overflowed(device, exchanger):
                    continue
                # An ordinary step; a graph is recorded only for a key whose step is steady.
                self._drop_graphs(device)
                reset_overflow(device)
                versions = _versions(self.boundary)
                result = None  # the previous step's intermediates (template keeps its state) before this one runs
                result = run_coupled_cycle_state(
                    unflatten_state(self.template, {**self.boundary, **self.stamps}, step), **arguments)
                COUNTS["ordinary"] += 1
                self.events.append((step, "ordinary"))
                regions = consensus_regions(overflowed_regions(device), exchanger)
                if regions:
                    for name in regions:
                        COMPACTION_LOG.append((step, raise_compaction(name)))
                    self._capacity_raised()
                    self.events.append((step, "overflow"))
                    continue
                output, out_stamps = flatten_state(result)
                if not all_ranks(bool(_boundary_finite(output)), exchanger):  # the boundary is still the step's input
                    dt = arguments["config"]["config_dt"]
                    raise NonfiniteStepError(f"nonfinite coupled state after step {step} (forecast seconds "
                                             f"{(step - 1) * dt}-{step * dt}), an ordinary step",
                                             step=step, window_start=step)
                finite = _finite_paths(output)
                out_named = stamp_names(output, out_stamps)
                if all_ranks(not boundary_changes(self.boundary, output) and (
                        _comparable(stamp_names(self.boundary, self.stamps)) == _comparable(out_named)), exchanger):
                    # Steady: the step's values go into the boundary's own tensors, which the
                    # recorded graphs read, and the receipts name them.
                    self.steady.add(key)
                    written_paths = _written_paths(self.boundary, output, versions)
                    self.read_only[key] = {k: v for k, v in self.boundary.items()
                                           if isinstance(v, torch.Tensor) and k not in written_paths}
                    written = {id(v): v for k, v in self.boundary.items()
                               if isinstance(v, torch.Tensor) and id(v) in self.caller_owned and output[k] is not v}
                    if written:
                        # Tensors sharing storage with a replaced one are replaced with it (views of one copy).
                        shared = {v.untyped_storage().data_ptr() for v in written.values()}
                        written.update({id(v): v for v in self.boundary.values() if isinstance(v, torch.Tensor)
                                        and v.untyped_storage().data_ptr() in shared})
                        copies = _clone_keeping_views(written)
                        self.boundary = {k: copies.get(id(v), v) if isinstance(v, torch.Tensor) else v
                                         for k, v in self.boundary.items()}
                        self.caller_owned -= set(copies)
                        self.graphs.clear()  # recorded graphs read the replaced tensors
                    destinations, sources = _copy_plan(self.boundary, output)
                    if destinations:
                        copy_back(destinations, sources)
                    self.stamps = restamp(self.boundary, out_named)
                else:
                    self.boundary, self.stamps, self.template = output, out_stamps, result
                    self.graphs.clear()  # they read the previous boundary's tensors
                    # A new boundary (other strides or sharing, e.g. the first compiled radiation step's outputs
                    # after the eager cold step's) can give the step's compiled regions new guards. Each key
                    # takes one ordinary step on it before it is recorded: a CUDA capture cannot compile.
                    self.steady.clear()
                _restamp_finite(self.boundary, finite)
                self.live["stamps"] = self.stamps
                # The step's intermediates and outputs (copied back) are not needed by a recording or a
                # replay: nothing of them is held across the next capture.
                result = output = out_stamps = out_named = destinations = sources = written = copies = None
                self.step += 1
                continue
            # Per-run data the step reads (the radiation seed stream) is prepared here, outside the
            # graph: a capture must not record its preparation, and a replay runs no Python.
            prepare_step(self.boundary, step, **arguments)
            if key not in self.graphs:
                if self._window_overflowed(device, exchanger):
                    continue
                def one_step(state, _step=step, _key=key):
                    result = run_coupled_cycle_state(
                        unflatten_state(self.template, {**state, **self.live["stamps"]}, _step), **arguments)
                    output, out_stamps = flatten_state(result)
                    self.finite[_key] = _finite_paths(output)
                    self.named[_key] = stamp_names(output, out_stamps)
                    return output
                self.graphs[key] = graph(one_step, device)
                COUNTS["recorded"] += 1
                self.events.append((step, "recorded"))
            if self.window is None:
                self._open_window(step, key, device)
                replays = 0
            # cost_meter: the replay is timed whole (the first one also records); off, a null context.
            recording = self.events[-1:] == [(step, "recorded")]
            finite = _finite_paths(self.boundary) if recording else ()  # proven before a capture raises versions
            if recording and exchanger is not None:
                # A graph holds the step's NCCL exchanges: every rank must replay the same graphs. The capture
                # (which runs nothing) is agreed over the ranks before any replay; a failure on any rank makes
                # every rank run the step ordinarily.
                failure = None
                try:
                    with frozen_seed_stream(), cost_meter.replay(step, recorded=True):
                        self.graphs[key].record(self.boundary)
                except Exception as error:
                    failure = error
                if not all_ranks(failure is None, exchanger):
                    if all_ranks(failure is None or _recording_refused(failure), exchanger):
                        refusal = None if failure is None else _refusal_message(failure)
                        failure = None  # the traceback holds the attempt's tensors (graph-pool memory)
                        graph = self._recording_dropped(key, step, device, finite, refusal, exchanger)
                        continue
                    graph = self._capture_failed(key, step, device, failure, finite)
                    failure = None
                    continue
            try:
                with frozen_seed_stream(), cost_meter.replay(step, recorded=recording):
                    self.boundary = self.graphs[key](self.boundary)
            except Exception as error:
                # The emulated recorder ran the step before it found a refusal: only a CUDA capture runs nothing.
                if not (recording and not isinstance(self.graphs[key], _EmulatedGraph) and _recording_refused(error)):
                    raise
                refusal = _refusal_message(error)
                error = None  # the traceback holds the attempt's tensors (graph-pool memory)
                graph = self._recording_dropped(key, step, device, finite, refusal, exchanger)
                continue
            _restamp_finite(self.boundary, self.finite[key])
            if self.disabled is None:  # off: the refusals that turned it off stay in the report
                self.capture_compiles.pop(key, None)
            COUNTS["replayed"] += 1
            self.events.append((step, "replayed"))
            recorder = type(self.graphs[key]).__name__
            self.replays_by_recorder[recorder] = self.replays_by_recorder.get(recorder, 0) + 1
            self.stamps = self.live["stamps"] = restamp(self.boundary, self.named[key])
            replays += 1
            self.step += 1
            if replays >= overflow_check_steps() or self.step == end_step:
                self._window_overflowed(device, exchanger)
        settle_compiled_heap()  # the last step's, inside this call (a benchmark times each call)
        self._last = unflatten_state(self.template, {**self.boundary, **self.stamps}, self.step)
        return self._last
