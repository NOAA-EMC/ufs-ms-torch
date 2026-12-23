# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Per-run precision. Defaults are immutable; tensors carry the compute dtype."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices

from mpas_pytorch.constants import DTYPE
from mpas_pytorch.exceptions import MpasConfigError, MpasUnsupportedCapabilityError


def working_power(base: torch.Tensor, exponent: float) -> torch.Tensor:
    """``base ** exponent`` with an FP32 rounding that does not depend on batch size or device.

    - FP32 on CPU and CUDA: the power is formed in FP64 (``torch.float_power`` with the exponent
      as an FP32 tensor) and rounded once to FP32. The native FP32 power differs between the
      scalar and SIMD paths of a CPU kernel, so its last bit would depend on the batch size.
      On CUDA the FP64 power costs more than an FP32 one: FP64 throughput is a fraction of FP32
      throughput on most GPUs.
    - FP32 on MPS: MPS has no FP64, so the native FP32 ``torch.pow`` is used.
    - FP64: ``torch.pow`` with the Python exponent.
    """
    if base.dtype == torch.float32:
        power = torch.scalar_tensor(exponent, dtype=base.dtype, device=base.device)
        if base.device.type == "mps":
            return torch.pow(base, power)
        return torch.float_power(base, power).to(base.dtype)
    return torch.pow(base, exponent)



# The device assertion rejects messages of this many characters or more: CUDA and XPU 255, MPS 250.
_MESSAGE_LIMITS = {"cuda": 255, "mps": 250, "xpu": 255}


def device_message(message: str, device: torch.device) -> str:
    """``message`` for a device assertion on ``device``: CUDA and XPU reject messages of 255 characters or more, MPS
    of 250 or more, so there a longer one keeps its first limit - 5 characters (250 on CUDA and XPU, 245 on MPS) and
    ends with "...)"."""
    limit = _MESSAGE_LIMITS.get(device.type)
    return message[:limit - 5] + "...)" if limit is not None and len(message) >= limit else message


def assert_async(predicate: torch.Tensor, message: str) -> None:
    """``torch._assert_async`` on every device, without a host read: a false predicate raises ``RuntimeError(message)``
    where the device reports it (on CPU at the call; on CUDA and MPS at a later synchronization, an
    ``AcceleratorError``, a ``RuntimeError``). A message too long for the device is shortened (``device_message``).
    """
    torch_compat.assert_async(predicate, device_message(message, predicate.device))


def combined_by_shape(conditions) -> list[torch.Tensor]:
    """The Boolean tensors of ``conditions`` combined elementwise (and), one per shape and device, in first-seen order.

    Compiled, Inductor does not fuse reductions of different inputs, so a reduction for each condition launched one
    or two kernels; a reduction of each combined condition reads all its conditions in one. Eager, each condition
    after the first of its shape costs one elementwise kernel, as its own reduction did.
    """
    combined: list[torch.Tensor] = []
    for condition in conditions:
        for index, group in enumerate(combined):
            if group.shape == condition.shape and group.device == condition.device:
                combined[index] = group & condition
                break
        else:
            combined.append(condition)
    return combined


def all_true(conditions) -> torch.Tensor:
    """Device Boolean: every element of every Boolean tensor in ``conditions`` is true (no host read).

    One row reduction per shape (``combined_by_shape``; a row is an index of the first axis), then the rows of one
    length combined and reduced once: a stack of one flag per condition copied each flag with a kernel, and a
    global reduction of a combined condition may run in one CUDA block (``containers._finite_flags``).
    """
    rows: list[torch.Tensor] = []
    for group in combined_by_shape(conditions):
        rows.append(group.all(dim=tuple(range(1, group.ndim))) if group.ndim > 1 else group.reshape(-1))
    ok = None
    for flags in combined_by_shape(rows):
        ok = flags.all() if ok is None else ok & flags.all()
    return ok


class DeviceChecks:
    """Conditions checked by one device assertion, without a host read.

    ``require(condition, message)`` takes an elementwise Boolean condition; ``finish()`` asserts that every element
    of every condition is true (``all_true``: one reduction per shape). Compiled, each separate check (its reduction
    and assertion) launched one to three kernels. Every element stays checked. A failure names every check of the
    call (on CPU; a device keeps as many as its message limit holds), not the one that failed. Create and finish
    it inside one compiled graph: across a graph break each condition would become a stored graph output.
    """

    def __init__(self, label: str):
        self._label = label
        self._conditions: list[torch.Tensor] = []
        self._messages: list[str] = []

    def require(self, condition: torch.Tensor, message: str) -> None:
        if condition.dtype != torch.bool:
            raise TypeError(f"device check {message!r} requires a Boolean condition")
        self._conditions.append(condition)
        self._messages.append(message)

    def finish(self) -> None:
        if self._conditions:
            ok = all_true(self._conditions)
            messages = "; ".join(dict.fromkeys(self._messages))
            self._conditions, self._messages = [], []
            assert_async(ok, f"{self._label} (one of: {messages})")


def resolve_dtype(dtype: torch.dtype | str = DTYPE) -> torch.dtype:
    if dtype in (torch.float32, "float32"):
        return torch.float32
    if dtype in (torch.float64, "float64"):
        return torch.float64
    raise MpasUnsupportedCapabilityError(
        f"Unsupported compute dtype {dtype!r}; use float32 or float64",
        capability="compute_dtype",
        requested=dtype,
    )


@dataclass(frozen=True)
class ExecutionPolicy:
    """Model-owned numerical placement and explicit differentiable transfers."""

    dtype: torch.dtype | str = DTYPE
    device: torch.device | str = "cpu"

    def __post_init__(self) -> None:
        dtype = resolve_dtype(self.dtype)
        device = torch.device(self.device)
        if device.type not in ("cpu", "cuda", "xpu", "mps"):
            raise MpasConfigError(f"Unsupported compute device {device}")
        if device.type == "mps" and dtype != torch.float32:
            raise MpasConfigError("MPS execution requires float32")
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.type == "mps" and device.index is None:
            device = torch.device("mps", 0)
        else:
            device = devices.indexed(device)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "device", device)

    def as_dict(self) -> dict[str, str]:
        return {"dtype": str(self.dtype).removeprefix("torch."), "device": str(self.device)}

    @classmethod
    def from_tensors(cls, *sources: Mapping[str, Any]) -> "ExecutionPolicy":
        dtype = require_uniform_precision(*sources)
        devices = {value.device for source in sources for value in source.values()
                   if isinstance(value, torch.Tensor) and value.is_floating_point()}
        if len(devices) != 1:
            raise MpasConfigError("execution policy requires one floating-point device")
        return cls(dtype, devices.pop())

    def transfer(self, value: torch.Tensor) -> torch.Tensor:
        """Copy/cast at an explicit host boundary without breaking either AD mode.

        MPS cannot hold float64, including an intermediate in a combined to().
        Widen after leaving MPS; narrow before entering it. Integer fields keep
        their dtype. This operation does not grant runtime/release admission.
        """
        if value.is_complex():
            raise MpasConfigError("complex model transfers are unsupported")
        if not value.is_floating_point():
            return value.to(device=self.device)
        resolve_dtype(value.dtype)
        if value.device.type == "mps":
            return value.to(device=self.device).to(dtype=self.dtype)
        return value.to(dtype=self.dtype).to(device=self.device)


def floating_dtype(*sources: Any) -> torch.dtype:
    """Choose a reference dtype for allocations, including geometry-only helpers."""
    for source in sources:
        if isinstance(source, torch.Tensor) and source.is_floating_point():
            return resolve_dtype(source.dtype)
        if isinstance(source, Mapping):
            for key in ("u", "rho_zz", "theta", "rho", "dcEdge", "areaCell"):
                value = source.get(key)
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    return resolve_dtype(value.dtype)
            for value in source.values():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    return resolve_dtype(value.dtype)
        elif hasattr(source, "u"):
            return resolve_dtype(source.u.dtype)
    return DTYPE


def require_uniform_precision(*sources: Mapping[str, Any]) -> torch.dtype:
    """Reject mixed buffers before any conversion could conceal the mismatch."""
    dtype = floating_dtype(*sources)
    for source in sources:
        for key, value in source.items():
            if isinstance(value, torch.Tensor) and (
                value.is_complex()
                or (value.is_floating_point() and value.dtype != dtype)
            ):
                raise MpasUnsupportedCapabilityError(
                    f"{key}: mixed or unsupported compute dtype {value.dtype}; expected {dtype}",
                    capability="uniform_compute_dtype",
                    requested={"field": key, "dtype": value.dtype, "expected": dtype},
                )
    return dtype


def require_workspace_precision(
    workspace: Any, dtype: torch.dtype, device: torch.device
) -> None:
    """Reject reused scratch from another precision/device before any stepping."""
    if workspace is None:
        return

    def canonical_device(value: torch.device) -> torch.device:
        if value.type == "mps" and value.index is None:
            return torch.device("mps", 0)
        return devices.indexed(value)

    device = canonical_device(device)
    workspace_device = getattr(workspace, "device", None)
    if getattr(workspace, "dtype", None) != dtype or (
        not isinstance(workspace_device, torch.device)
        or canonical_device(workspace_device) != device
    ):
        raise MpasConfigError(f"workspace must use {dtype} on {device}")

    def check(values: Mapping[str, Any], prefix: str) -> None:
        for key, value in values.items():
            name = f"{prefix}.{key}"
            if isinstance(value, torch.Tensor):
                if (
                    value.device != device
                    or value.is_complex()
                    or (value.is_floating_point() and value.dtype != dtype)
                ):
                    raise MpasConfigError(
                        f"{name}: workspace precision/device mismatch"
                    )
            elif isinstance(value, SimpleNamespace):
                check(vars(value), name)
            elif isinstance(value, Mapping):
                check(value, name)

    check(vars(workspace), "workspace")
