# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Runtime-owned static dycore payload cache.

The hot dycore kernels build topology payloads from mesh connectivity and
namelist-static loop bounds.  Those payloads should be owned by the runner
configuration and passed through RK-stage shallow copies, not hidden in
module-global caches as the primary execution model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

import torch

_MISSING = object()

from mpas_pytorch.dynamics.stencil_ops import (
    _sum_weighted_stencil_slots,
    _tensor_carries_autodiff,
    _tensor_version_cache_key,
    gather_rows,
)
from mpas_pytorch.region_compile import graph_node

_MESH_CONNECTIVITY_REQUIRED_KEYS = (
    "cellsOnEdge",
    "edgesOnCell",
    "nEdgesOnCell",
    "advCellsForEdge",
    "nAdvCellsForEdge",
    "edgesOnVertex",
    "edgesOnEdge",
    "nEdgesOnEdge",
    "cellsOnCell",
    "verticesOnCell",
)
_USE_RELATION_WEIGHTS = object()


def _fill_static_invalid(
    values: torch.Tensor,
    valid: torch.Tensor | None,
    fill_value: float | torch.Tensor,
    *,
    valid_all: bool | None,
) -> torch.Tensor:
    if valid is None or valid_all is True:
        return values
    mask = valid
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    fill = _fill_like(values, fill_value)
    return torch.where(mask, values, fill)


@graph_node
def static_pair_gather(
    field: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    valid: torch.Tensor | None,
    valid_all: bool | None,
    *,
    fill_value: float | torch.Tensor = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Functional static pair gather shared by plans and relation objects.

    All tensor inputs are explicit; derivatives are autograd's.
    """
    first_values = _fill_static_invalid(
        gather_rows(field, first), valid, fill_value, valid_all=valid_all
    )
    second_values = _fill_static_invalid(
        gather_rows(field, second), valid, fill_value, valid_all=valid_all
    )
    return first_values, second_values


def static_slot_reduce(
    field: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    valid_all_by_slot: tuple[bool, ...] | None,
    *,
    slot_factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Functional ordered static slot reduction with explicit AD transpose."""
    return _sum_weighted_stencil_slots(
        field=field,
        indices=indices,
        weights=weights,
        valid_mask=valid_mask,
        valid_all_by_slot=valid_all_by_slot,
        slot_factor=slot_factor,
    )


def static_patch_gather(
    field: torch.Tensor,
    patch: torch.Tensor,
    indices: torch.Tensor,
    local_indices: torch.Tensor,
    local_valid: torch.Tensor,
    local_all: bool | None,
) -> torch.Tensor:
    """Gather a compact row patch with a static base-field fallback."""
    if local_all is True:
        return gather_rows(patch, local_indices)
    base_values = gather_rows(field, indices)
    patch_values = gather_rows(patch, local_indices)
    return _fill_static_invalid(
        patch_values,
        local_valid,
        base_values,
        valid_all=local_all,
    )


@dataclass
class StaticPayloadEntry:
    """One cache entry keyed by the builder's mutation-sensitive payload key."""

    cache_key: Any
    payload: Any


@dataclass(frozen=True)
class StaticRange:
    """Contiguous static row range owned by a dycore topology payload."""

    name: str
    start: int
    stop: int

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)

    def to(self, device: torch.device | str) -> StaticRange:
        return self

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "start": self.start,
            "stop": self.stop,
        }


@dataclass(frozen=True)
class StaticPairRelation:
    """Static two-sided cell/edge relation with optional masks and local rows."""

    name: str
    first: torch.Tensor
    second: torch.Tensor
    valid: torch.Tensor | None = None
    valid_2d: torch.Tensor | None = None
    valid_all: bool | None = None
    first_local: torch.Tensor | None = None
    second_local: torch.Tensor | None = None
    first_local_valid: torch.Tensor | None = None
    second_local_valid: torch.Tensor | None = None
    first_local_all: bool | None = None
    second_local_all: bool | None = None
    active: torch.Tensor | None = None
    active_3d: torch.Tensor | None = None
    active_all: bool | None = None

    def gather_pair(
        self, field: torch.Tensor, *, fill_value: float | torch.Tensor = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather both relation sides, replacing invalid rows with ``fill_value``."""
        return static_pair_gather(
            field,
            self.first,
            self.second,
            self.valid,
            self.valid_all,
            fill_value=fill_value,
        )

    def average(
        self, field: torch.Tensor, *, fill_value: float | torch.Tensor = 0.0
    ) -> torch.Tensor:
        """Gather both sides and return their ordered arithmetic mean."""
        first, second = self.gather_pair(field, fill_value=fill_value)
        return 0.5 * (first + second)

    def to(self, device: torch.device | str) -> StaticPairRelation:
        target = torch.device(device)
        return StaticPairRelation(
            name=self.name,
            first=_move_payload(self.first, target),
            second=_move_payload(self.second, target),
            valid=_move_payload(self.valid, target),
            valid_2d=_move_payload(self.valid_2d, target),
            valid_all=self.valid_all,
            first_local=_move_payload(self.first_local, target),
            second_local=_move_payload(self.second_local, target),
            first_local_valid=_move_payload(self.first_local_valid, target),
            second_local_valid=_move_payload(self.second_local_valid, target),
            first_local_all=self.first_local_all,
            second_local_all=self.second_local_all,
            active=_move_payload(self.active, target),
            active_3d=_move_payload(self.active_3d, target),
            active_all=self.active_all,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "first_shape": tuple(self.first.shape),
            "second_shape": tuple(self.second.shape),
            "has_valid": self.valid is not None,
            "valid_all": self.valid_all,
        }


@dataclass(frozen=True)
class StaticSlotRelation:
    """Static row-slot relation with optional masks, signs, weights, and metadata."""

    name: str
    indices: torch.Tensor
    valid: torch.Tensor | None = None
    sign: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    coefficients: torch.Tensor | None = None
    coefficients_3rd: torch.Tensor | None = None
    valid_all_by_slot: tuple[bool, ...] | None = None
    valid_weight: torch.Tensor | None = None
    local_indices: torch.Tensor | None = None
    local_valid: torch.Tensor | None = None
    local_all: bool | None = None

    def gather(
        self, field: torch.Tensor, *, fill_value: float | torch.Tensor = 0.0
    ) -> torch.Tensor:
        """Gather row-slot values with GraphCast-style fill semantics."""
        values = gather_rows(field, self.indices)
        if self.valid is None:
            return values
        return _fill_static_invalid(values, self.valid, fill_value, valid_all=None)

    def reduce(
        self,
        field: torch.Tensor,
        *,
        weights: torch.Tensor | None | object = _USE_RELATION_WEIGHTS,
        valid_mask: torch.Tensor | None = None,
        valid_all_by_slot: tuple[bool, ...] | None = None,
        slot_factor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply this static ordered row-slot reduction to ``field``."""
        if weights is _USE_RELATION_WEIGHTS:
            weights = self.weights
        weights_tensor = cast(torch.Tensor | None, weights)
        if valid_mask is None:
            valid_mask = self.valid
        if valid_all_by_slot is None:
            valid_all_by_slot = self.valid_all_by_slot
        return static_slot_reduce(
            field,
            self.indices,
            weights_tensor,
            valid_mask,
            valid_all_by_slot,
            slot_factor=slot_factor,
        )

    def to(self, device: torch.device | str) -> StaticSlotRelation:
        target = torch.device(device)
        return StaticSlotRelation(
            name=self.name,
            indices=_move_payload(self.indices, target),
            valid=_move_payload(self.valid, target),
            sign=_move_payload(self.sign, target),
            weights=_move_payload(self.weights, target),
            coefficients=_move_payload(self.coefficients, target),
            coefficients_3rd=_move_payload(self.coefficients_3rd, target),
            valid_all_by_slot=self.valid_all_by_slot,
            valid_weight=_move_payload(self.valid_weight, target),
            local_indices=_move_payload(self.local_indices, target),
            local_valid=_move_payload(self.local_valid, target),
            local_all=self.local_all,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "indices_shape": tuple(self.indices.shape),
            "has_valid": self.valid is not None,
            "has_sign": self.sign is not None,
            "has_weights": self.weights is not None,
            "valid_all_by_slot": self.valid_all_by_slot,
            "has_local": self.local_indices is not None
            and self.local_valid is not None,
            "local_all": self.local_all,
        }


def _fill_like(values: torch.Tensor, fill_value: float | torch.Tensor) -> torch.Tensor:
    if isinstance(fill_value, torch.Tensor):
        return torch.zeros_like(values) + fill_value.to(
            dtype=values.dtype, device=values.device
        )
    return torch.full_like(values, float(fill_value))


@dataclass(frozen=True)
class DycoreStaticPayload(Mapping[str, Any]):
    """Immutable typed view of one runner-owned static topology payload."""

    name: str
    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def to(self, device: torch.device | str) -> DycoreStaticPayload:
        target = torch.device(device)
        return DycoreStaticPayload(
            name=self.name,
            data={
                key: _move_payload(value, target) for key, value in self.data.items()
            },
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "keys": sorted(str(key) for key in self.data),
        }


def _move_payload(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (StaticPairRelation, StaticSlotRelation, StaticRange)):
        return value.to(device)
    if isinstance(value, DycoreStaticPayload):
        return value.to(device)
    try:
        from mpas_pytorch.dynamics.pattern_c import PatternCOperator
    except Exception:  # noqa: BLE001, S110
        pass
    else:
        if isinstance(value, PatternCOperator):
            return value.to(device)
    if isinstance(value, dict):
        return {key: _move_payload(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_payload(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_payload(item, device) for item in value)
    return value


class DycoreStaticPayloads:
    """Cache of immutable dycore topology payloads for one runner/config."""

    def __init__(
        self,
        entries: Mapping[str, StaticPayloadEntry] | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self._entries: dict[str, StaticPayloadEntry] = dict(entries or {})
        self._validated_static_input_keys: set[Any] = set()
        self._static_scalar_values: dict[Any, Any] = {}
        self._numeric_plans: dict[tuple[str, Any], Any] = {}
        self.device = torch.device(device) if device is not None else None

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def clear(self) -> None:
        self._entries.clear()
        self._validated_static_input_keys.clear()
        self._static_scalar_values.clear()
        self._numeric_plans.clear()

    def has_validated_static_inputs(self, cache_key: Any) -> bool:
        """Return whether static input validation passed for ``cache_key``."""
        return cache_key in self._validated_static_input_keys

    def mark_validated_static_inputs(self, cache_key: Any) -> None:
        """Record successful static input validation for ``cache_key``."""
        self._validated_static_input_keys.add(cache_key)

    def cached_static_scalar(self, cache_key: Any, default: Any = _MISSING) -> Any:
        """Return a cached static scalar value or a private missing sentinel."""
        return self._static_scalar_values.get(cache_key, default)

    def get_or_build_numeric_plan(
        self,
        name: str,
        cache_key: Any,
        build: Callable[[], Any],
    ) -> Any:
        """Return one immutable numeric plan for an exact static variant."""
        key = (str(name), cache_key)
        if key not in self._numeric_plans:
            # Ordinary forecast entry points run under inference mode, but the
            # cached plans outlive that call and may later be reused by an AD
            # execution. Derived plan tensors must therefore be regular
            # tensors that autograd may save, just like the cached topology
            # payloads from ``_prebound_static_payload``.
            with torch.inference_mode(False):
                self._numeric_plans[key] = build()
        return self._numeric_plans[key]

    def get_or_build(
        self,
        name: str,
        cache_key: Any,
        build: Callable[[], Any],
    ) -> Any:
        """Return a cached payload for ``name`` or build/store a new one."""
        cached = self._entries.get(name)
        if cached is not None and cached.cache_key == cache_key:
            return cached.payload
        # Like numeric plans, topology payloads outlive the forecast that first
        # builds them. Indices created in inference mode cannot later be saved
        # by autograd, even when the caller's prognostics are ordinary tensors.
        with torch.inference_mode(False):
            payload = build()
        self._entries[name] = StaticPayloadEntry(cache_key=cache_key, payload=payload)
        return payload

    def get_or_build_typed(
        self,
        name: str,
        cache_key: Any,
        build: Callable[[], Mapping[str, Any]],
    ) -> DycoreStaticPayload:
        """Return a typed immutable payload for hot dycore call sites."""
        payload = self.get_or_build(
            name,
            cache_key,
            lambda: DycoreStaticPayload(name=name, data=build()),
        )
        if isinstance(payload, DycoreStaticPayload):
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"static payload {name!r} must be a mapping, got {type(payload).__name__}"
            )
        typed = DycoreStaticPayload(name=name, data=payload)
        self._entries[name] = StaticPayloadEntry(cache_key=cache_key, payload=typed)
        return typed

    def to(self, device: torch.device | str) -> DycoreStaticPayloads:
        """Return a payload store with cached tensors moved to ``device``.

        Payload cache keys remain mutation-sensitive.  If the caller later asks
        for a payload using source tensors whose cache key differs from the moved
        entries, the normal ``get_or_build`` path safely rebuilds that payload.
        """
        target = torch.device(device)
        moved = {
            name: StaticPayloadEntry(
                cache_key=entry.cache_key,
                payload=_move_payload(entry.payload, target),
            )
            for name, entry in self._entries.items()
        }
        return DycoreStaticPayloads(moved, device=target)

    def snapshot(self) -> dict[str, Any]:
        """Return lightweight cache metadata for manifests/tests."""
        payload_types = {
            name: type(entry.payload).__name__
            for name, entry in sorted(self._entries.items())
        }
        return {
            "type": self.__class__.__name__,
            "device": str(self.device) if self.device is not None else None,
            "payload_names": list(self.names()),
            "payload_count": len(self),
            "payload_types": payload_types,
            "validated_static_input_count": len(self._validated_static_input_keys),
            "static_scalar_count": len(self._static_scalar_values),
            "numeric_plan_count": len(self._numeric_plans),
            "numeric_plan_names": sorted({name for name, _ in self._numeric_plans}),
            "numeric_plan_counts": {
                name: sum(key[0] == name for key in self._numeric_plans)
                for name in sorted({name for name, _ in self._numeric_plans})
            },
        }


def _legacy_dict_to_store(value: Mapping[str, Any]) -> DycoreStaticPayloads:
    entries: dict[str, StaticPayloadEntry] = {}
    for name, cached in value.items():
        if isinstance(name, str) and isinstance(cached, tuple) and len(cached) == 2:
            entries[name] = StaticPayloadEntry(cache_key=cached[0], payload=cached[1])
    return DycoreStaticPayloads(entries)


def mesh_connectivity_cache_key(
    mesh: Mapping[str, torch.Tensor],
    *,
    nCells: int,
    nEdges: int,
    nVertices: int,
    nCellsSolve: int | None = None,
    nEdgesSolve: int | None = None,
) -> tuple[object, ...] | None:
    """Return a mutation-sensitive key for package-level mesh connectivity."""
    tensor_keys: list[tuple[object, ...]] = []
    for name in _MESH_CONNECTIVITY_REQUIRED_KEYS:
        tensor = mesh.get(name)
        if not isinstance(tensor, torch.Tensor):
            return None
        if _tensor_carries_autodiff(tensor):
            return None
        tensor_key = _tensor_version_cache_key(tensor)
        if tensor_key is None:
            return None
        tensor_keys.append((name, *tensor_key))
    return (
        "mesh_connectivity",
        int(nCells),
        int(nEdges),
        int(nVertices),
        None if nCellsSolve is None else int(nCellsSolve),
        None if nEdgesSolve is None else int(nEdgesSolve),
        *tensor_keys,
    )


def ensure_static_payload_store(
    config: MutableMapping[str, Any],
) -> DycoreStaticPayloads:
    """Attach and return the runner-owned static payload store for ``config``."""
    current = config.get("_dycore_static_payloads")
    if isinstance(current, DycoreStaticPayloads):
        return current
    if isinstance(current, Mapping):
        store = _legacy_dict_to_store(current)
    else:
        store = DycoreStaticPayloads()
    config["_dycore_static_payloads"] = store
    return store


__all__ = [
    "DycoreStaticPayload",
    "DycoreStaticPayloads",
    "StaticPairRelation",
    "StaticPayloadEntry",
    "StaticRange",
    "StaticSlotRelation",
    "ensure_static_payload_store",
    "mesh_connectivity_cache_key",
]
