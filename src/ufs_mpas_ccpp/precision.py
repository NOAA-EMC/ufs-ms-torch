# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Working precision of the coupled model: the dtype of the state, not a module constant.

The coupled model runs in the floating dtype of its case. Float64 is the default and the parity
dtype (cases are prepared in float64 and stay bitwise to the Fortran-derived references); float32
is separately qualified. Runtime code takes its working dtype from a state tensor it already
holds (``x.dtype``). FP32 uses FP64 evaluation at selected powers, then rounds once, on CPU and
CUDA alike; scalar/SIMD power differences otherwise change results with spatial ownership.
``ufs_physics_common.precision.working_power`` defines this
on-device, differentiable precision policy. It does not change FP64 arithmetic.

``prepare_case`` makes a case of another precision from a prepared case in memory: every floating
tensor of the whole case, including configuration tensors, is rounded to ``dtype``
(integer and boolean tensors, Python scalars and strings are kept). The native MPAS boundary marker
is rebound to the converted tensors with its configuration digest and timestep, so the first step
takes the same restart path as the float64 case.

Float64 by design in every working dtype on CPU and CUDA, float32 on MPS (no float64; the device's
``ufs_physics_common.precision.wide_dtype``): the clock and calendar (``clock.py``, the cycle's ``sec``,
solar orbit and Julian dates in ``rrtmgp_radiation_torch/setup.py``, ozone time interpolation), and FP32's
wide evaluations (FP64 operations rounded once; native FP32 on MPS). Dates and radiation seeds come from
the clock's exact integer milliseconds, identical on every device. A dataclass field marked
``field(metadata={"dtype": "wide"})`` keeps the device's wide dtype in every working dtype (``move_tree``): the
MERRA-2 bilinear weights, whose corner sums are FP64 sums rounded once. The accuracy of the ozone and MERRA-2
time interpolation on MPS is not yet established. McICA uses the same integer
Mersenne-Twister words in both precisions; FP64 uniforms divide by ``2**32 - 1``, while FP32 uses exact
integer threshold predicates; the random index of the seed permutation is the FP64 form, on MPS formed from
the integer bits (``radiation_seeds._random_index_rows``).
Host tables (fpvs, CO2) are built in float64 and held in the working dtype.

Where float32 loses meaning (these thresholds are not tuned for float32):
- The native commit mass check uses producer-conditioned FP32 interface/ratio roundoff.
  Its original FP64 bound stays 1e-10. A sub-ULP thin-layer mass error cannot be resolved from stored interfaces.
- Guards that count float64 rounding steps scale by the epsilon ratio, including the SAMF water/energy
  reconciliation (``samf_interstitials.py`` 5e-13, 2.7e-4 in float32).
- ``roundoff_floor``: the absolute tracer floors (``projection.py`` -1e-10, -1e-8 for ni/nr) are below
  float32 resolution; float32 uses 64 ulp of the field maximum (ni reached -0.03 kg-1 at the first commit after the physics group),
  and the reverse bridge also 64 ulp of each point's value before physics (a tendency applied as old + (0 - old) / dtp * dtp
  left nr = -3.0e-8 at a point with no rain after physics).
- Divide guards of 1e-300 round to 0 in float32 (0/0 in masked lanes): TEMPO ``torch_native.py``
  (42 sites, e.g. 4667, 6103, 14543), Noah-MP ``land_energy.py`` 1974; ``frac > 1e-300`` in RRTMGP
  ``shortwave.py`` 568 and ``longwave_main.py`` 488 becomes ``frac > 0``.
- Additive guards below float32 epsilon are no-ops: ``surface_mirror.py`` 161 (``smc + 1e-12``),
  surface layer ``driver.py`` 333/337 (``wind2 >= 1e-12`` fallback).
- RRTMGP thresholds from float64 epsilon (``radiation_group.py`` 125-135: WP_EPS, LW_TAU_THRESH,
  SW_MIN_K, SW_MIN_MU0); a float32 Fortran build would take epsilon(1._sp).
- The CCPP fill value ``huge`` (9.97e36) times a squared wind overflows float32 in unused surface
  lanes (surface layer ``driver.py`` 332-334, masked afterwards).
- Ordered column sums (``ledger._ordered_totals``: limiter ledgers, reservoirs, reference geometry) are
  exact fixed-point sums rounded once in float32, on every device (float64 keeps the source-ordered CPU scan).
- TEMPO collection and freezing tables (``real(table_dp)`` in module_mp_tempo_params.F90) and its
  ``real(dp)`` diagnostics are float32 here.
- The dycore's compiled normal-mode AD is qualified for float64 only (``compile_utils.py``);
  float32 runs the no-grad and eager differentiable paths.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import torch
from ufs_physics_common.precision import wide_dtype

WORKING_DTYPES = (torch.float32, torch.float64)
_HOST_SCALAR_TYPES = frozenset((int, float, bool, str, bytes, complex, type(None)))


def working_like(value: Any, reference: torch.Tensor) -> bool:
    """True when ``value`` is a tensor of the working dtype of ``reference`` (float32 or float64).

    A zero-dimensional ``value`` may have either working dtype: scalars such as the clock's float64
    timestep never promote the arrays they meet (PyTorch type promotion), so they cannot upcast.
    """
    return (isinstance(value, torch.Tensor) and reference.dtype in WORKING_DTYPES and value.dtype in WORKING_DTYPES
            and (value.ndim == 0 or value.dtype == reference.dtype))


def roundoff_floor(floor64: float, value: torch.Tensor, *, source: torch.Tensor | None = None
                   ) -> float | torch.Tensor:
    """The negative floor of a fail-closed check on ``value``: ``floor64`` in float64.

    In float32 the floor is at least 64 ulp of the largest ``|value|`` below zero, the roundoff of a
    field of that size (a float64 absolute floor such as -1e-10 is below float32 resolution).
    ``source`` is the value each point had before the update that produced ``value``. In float32 a point
    may also reach 64 ulp of its own ``|source|`` below zero: a host applies a scheme's tendency
    ``(new - old) / dtp`` as ``old + tendency * dtp`` (``mp_tempo.F90`` ``dnr``), which leaves +-1 ulp of
    ``old`` where ``new`` is 0. The field maximum misses it on a rank where nothing is left after the update.
    """
    if value.dtype == torch.float64:
        return floor64
    eps = torch.finfo(value.dtype).eps
    floor = torch.clamp_max(value.abs().amax() * (-64.0 * eps), floor64)
    if source is None:
        return floor
    return torch.minimum(floor, source.abs() * (-64.0 * eps))


def resolve_dtype(dtype: torch.dtype | str) -> torch.dtype:
    """Resolve the public precision names; reject reduced precision and spelling errors."""
    from mpas_pytorch.precision import resolve_dtype as resolve

    return resolve({"f32": "float32", "f64": "float64"}.get(dtype, dtype))


def move_tree(tree: Any, *, dtype: torch.dtype | str | None = None,
              device: torch.device | str | None = None, memo: dict | None = None) -> Any:
    """Convert setup tensors once, preserving object aliases and the autograd graph.

    Integer/bool tensors keep their dtype. Named tuples and device metadata are
    included. No conversion occurs inside a timestep or a compiled region. A converted tensor keeps the
    Dynamo dimension marks of its source (the MERRA-2 month-slot axis, ``merra2_to``): without them an f32
    run's compiled radiation group guards the slot count of its start date.
    """
    dtype = resolve_dtype(dtype) if dtype is not None else None
    # The device tensors report (e.g. cuda:0 for "cuda"): device metadata is compared with tensor devices. The probe
    # is an integer tensor: a float64 default dtype cannot be allocated on MPS.
    device = torch.empty(0, dtype=torch.uint8, device=device).device if device is not None else None
    memo = {} if memo is None else memo

    def wide(value: Any) -> Any:  # a field marked wide: the device's wide dtype, never the working dtype
        if not isinstance(value, torch.Tensor):
            return build(value)
        target = device if device is not None else value.device
        return value.to(device=target, dtype=wide_dtype(target))

    def build(value: Any) -> Any:
        # Host column metadata contains millions of immutable scalar leaves.
        if type(value) in _HOST_SCALAR_TYPES:
            return value
        key = id(value)
        if key in memo:
            return memo[key]
        if isinstance(value, torch.Tensor):
            if value.is_complex():
                raise ValueError("complex tensors are not supported in a coupled case")
            out = value.to(device=device, dtype=dtype if value.is_floating_point() else None)
            if out is not value:  # a converted tensor keeps its Dynamo dimension marks (maybe_mark_dynamic)
                for name, mark in vars(value).items():
                    if name.startswith(("_dynamo_", "_has_dynamo_")):
                        setattr(out, name, mark)
        elif isinstance(value, torch.device):
            out = value if device is None else device
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            changes = {f.name: (wide(getattr(value, f.name)) if f.metadata.get("dtype") == "wide" else
                                build(getattr(value, f.name))) for f in dataclasses.fields(value) if f.init}
            out = value if all(v is getattr(value, k) for k, v in changes.items()) else dataclasses.replace(value, **changes)
        elif isinstance(value, Mapping):
            items = {k: build(v) for k, v in value.items()}
            out = value if all(items[k] is value[k] for k in value) else type(value)(items)
        elif isinstance(value, (tuple, list)):
            items = [build(v) for v in value]
            out = (value if all(a is b for a, b in zip(items, value)) else
                   type(value)(*items) if hasattr(value, "_fields") else type(value)(items))
        else:
            out = value
        memo[key] = out
        return out

    return build(tree)


def prepare_case(case: Mapping[str, Any], *, dtype: torch.dtype | str | None = None,
                 device: torch.device | str | None = None) -> dict[str, Any]:
    """Convert one complete case and rebind its restart boundary to the new tensors.

    Inspect every leaf, even when the primary state already has the requested
    dtype. A single memo keeps aliases shared across native, mesh and arguments.
    The input case is not modified.
    """
    from mpas_pytorch.state import (
        _BOUNDARY_MARKER, _live_boundary_snapshot, has_complete_step_boundary,
        continuation_configuration_digest,
    )

    native = dict(case["native"])
    marker = native.pop(_BOUNDARY_MARKER, None)
    out = dict(move_tree({**case, "native": native}, dtype=dtype, device=device))
    native, mesh = out["native"], out["mesh"]
    arguments = dict(out["arguments"])
    if "mesh" in arguments:
        arguments["mesh"] = mesh
    if "config" in arguments:
        arguments["config"] = out["config"]
    if "radiation_tables" in arguments:
        # Conversion creates a new coefficient bundle; finish its static setup before timestepping.
        from rrtmgp_radiation_torch.radiation_group import _table_metadata

        _table_metadata(arguments["radiation_tables"])
    out["arguments"] = arguments
    if marker is not None:
        unchanged = (mesh is case["mesh"] and out["config"] is case["config"]
                     and all(v is case["native"][k] for k, v in native.items()))
        if unchanged:
            out["native"] = case["native"]
            _prepare_table_metadata(out)
            return out
        if not has_complete_step_boundary(
                case["native"], mesh=case["mesh"] if marker.get("mesh") is not None else None,
                config=case["config"] if marker.get("config") is not None else None,
                dt=marker.get("dt")):
            raise ValueError("cannot convert an edited complete-step boundary")
        # Never mutate an unchanged input native mapping while rebinding metadata.
        native = out["native"] = dict(native)
        native[_BOUNDARY_MARKER] = {
            **marker,
            "state": _live_boundary_snapshot(native),
            "mesh": _live_boundary_snapshot(mesh, all_keys=True, device=native["u"].device)
            if marker.get("mesh") is not None else None,
            "config": continuation_configuration_digest(out["config"])
            if marker.get("config") is not None else None,
        }
    _prepare_table_metadata(out)
    return out


def _prepare_table_metadata(case: Mapping[str, Any]) -> None:
    """Read the converted radiation tables' constant metadata once, at setup (``radiation_group._table_metadata``), as
    the case builder does for its own tables: a converted bundle is a new object, and its first radiation step would
    otherwise make these host reads inside the step."""
    tables = case["arguments"].get("radiation_tables")
    if tables is not None:
        from rrtmgp_radiation_torch.radiation_group import _table_metadata

        _table_metadata(tables)
