# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Device queries for the GPU back ends the model runs on, in one place.

The model runs on CPU, on CUDA and on Intel XPU (``torch.xpu``); MPS runs FP32 for development. CUDA and XPU are
*accelerators*: devices with an indexed device module of the same API (``torch.cuda``, ``torch.xpu``), streams, timing
events, a caching allocator and a collective backend of their own. Code that made a decision for CUDA because CUDA is a
discrete GPU (pinned host buffers, events instead of host clocks, totals off on the device) asks ``is_accelerator``;
code that is about CUDA itself (CUDA Graphs, NCCL, CUDA-only compile tunings) keeps its ``"cuda"`` test.

For ``cpu``, ``cuda`` and ``mps`` every query returns the decision the code made before XPU support.
"""

from __future__ import annotations

import torch

#: Device types with an indexed ``torch.<type>`` module of the CUDA API.
ACCELERATORS = frozenset({"cuda", "xpu"})
#: The collective backend of each device type's numerical transport; every other type uses Gloo.
_BACKENDS = {"cuda": "nccl", "xpu": "xccl"}


def is_accelerator(device: torch.device | str) -> bool:
    """Whether ``device`` is a CUDA or XPU device."""
    return torch.device(device).type in ACCELERATORS


def module(device: torch.device | str):
    """``torch.cuda`` or ``torch.xpu`` for an accelerator ``device``; ``ValueError`` otherwise."""
    kind = torch.device(device).type
    if kind not in ACCELERATORS:
        raise ValueError(f"{kind} is not an accelerator device")
    return getattr(torch, kind)


def available(device: torch.device | str) -> bool:
    """Whether the accelerator of ``device`` is present (CPU: always; MPS: its backend reports it)."""
    kind = torch.device(device).type
    if kind in ACCELERATORS:
        return module(kind).is_available()
    return kind != "mps" or torch.backends.mps.is_available()


def indexed(device: torch.device | str) -> torch.device:
    """``device`` with the current index filled in on an accelerator (``cuda`` -> ``cuda:0``); others unchanged."""
    device = torch.device(device)
    if device.type in ACCELERATORS and device.index is None:
        return torch.device(device.type, module(device).current_device())
    return device


def set_device(device: torch.device | str) -> torch.device:
    """Make ``device`` current for its accelerator module and return it indexed."""
    module(device).set_device(torch.device(device))
    return indexed(device)


def distributed_backend(device: torch.device | str) -> str:
    """The numerical collective backend for ``device``: ``nccl`` on CUDA, ``xccl`` on XPU, ``gloo`` otherwise."""
    return _BACKENDS.get(torch.device(device).type, "gloo")


def synchronize(device: torch.device | str) -> None:
    """Wait for the device's queued work (CPU: nothing to wait for)."""
    device = torch.device(device)
    if device.type in ACCELERATORS:
        module(device).synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def timing_event(device: torch.device | str):
    """A recorded timing event on the device's current stream, or None where the host clock is the timer."""
    if not is_accelerator(device):
        return None
    event = module(device).Event(enable_timing=True)
    event.record()
    return event


def current_stream(device: torch.device | str):
    """The device's current stream."""
    return module(device).current_stream(torch.device(device))


def capturing(device: torch.device | str) -> bool:
    """Whether the device's current stream is recording a CUDA graph (only CUDA records graphs in this model)."""
    device = torch.device(device)
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def device_name(device: torch.device | str) -> str | None:
    """The accelerator's product name, or None for other devices."""
    return module(device).get_device_name(torch.device(device)) if is_accelerator(device) else None


def empty_cache(device: torch.device | str) -> None:
    """Return the accelerator allocator's unused cached blocks (nothing for other devices)."""
    if is_accelerator(device):
        module(device).empty_cache()


def rng_state(device: torch.device | str):
    """The accelerator generator's state, or None for other devices."""
    return module(device).get_rng_state(torch.device(device)) if is_accelerator(device) else None


def set_rng_state(state, device: torch.device | str) -> None:
    """Restore a state from ``rng_state`` (nothing for None)."""
    if state is not None:
        module(device).set_rng_state(state, torch.device(device))
