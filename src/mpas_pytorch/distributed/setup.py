# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Bounded delivery of trusted CPU setup shards, outside numerical transport."""

from __future__ import annotations

import hashlib
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist


def scatter_cpu_shards(output, payload=None, *, src=0, group=None):
    """Stream root's shards in 16 MiB messages with length and SHA-256 checks.

    A single large object scatter stalls on the macOS Gloo setup path. The halo
    transport is unchanged, and no GPU receives the whole case.
    """
    rank, world = dist.get_rank(), dist.get_world_size()
    if (src != 0 or len(output) != 1 or dist.get_backend(group) != "gloo"
            or dist.get_world_size(group) != world or dist.get_rank(group) != rank):
        raise ValueError("chunked setup scatter requires the complete Gloo world")
    chunk_bytes = 16 * 1024 * 1024
    failure = [None]
    if rank == src and (payload is None or len(payload) != world):
        failure[0] = "one cold-start shard is required per rank"
    dist.broadcast_object_list(failure, src=src, group=group)
    if failure[0] is not None:
        raise ValueError(failure[0])
    if rank == src:
        output[0] = payload[src]
    for destination in range(1, world):
        with tempfile.TemporaryFile() as archive:
            metadata = [None]
            if rank == src:
                try:
                    torch.save(payload[destination], archive)
                    size = archive.tell()
                    archive.seek(0)
                    digest = hashlib.file_digest(archive, "sha256").hexdigest()
                    archive.seek(0)
                    metadata[0] = {"bytes": size, "sha256": digest}
                except Exception as exc:
                    metadata[0] = {"error": f"{type(exc).__name__}: {exc}"}
            dist.broadcast_object_list(metadata, src=src, group=group)
            info = metadata[0]
            if "error" in info:
                raise ValueError(f"cold-start serialization failed: {info['error']}")
            size = info["bytes"]
            if not isinstance(size, int) or size <= 0:
                raise ValueError("invalid cold-start archive length")
            failure = None
            if rank in (src, destination):
                buffer = bytearray(min(chunk_bytes, size))
                view = memoryview(buffer)
                tensor = torch.frombuffer(buffer, dtype=torch.uint8)
                digest = hashlib.sha256()
                for offset in range(0, size, chunk_bytes):
                    count = min(chunk_bytes, size - offset)
                    if rank == src:
                        if archive.readinto(view[:count]) != count:
                            raise ValueError("truncated cold-start archive")
                        dist.send(tensor[:count], dst=destination, group=group)
                    else:
                        dist.recv(tensor[:count], src=src, group=group)
                        archive.write(view[:count])
                        digest.update(view[:count])
                if rank == destination:
                    try:
                        if digest.hexdigest() != info["sha256"]:
                            raise ValueError("cold-start archive SHA-256 mismatch")
                        archive.seek(0)
                        output[0] = torch.load(archive, map_location="cpu", weights_only=False)
                    except Exception as exc:
                        failure = f"rank {rank}: {type(exc).__name__}: {exc}"
            failures = [None] * world
            dist.all_gather_object(failures, failure, group=group)
            if any(item is not None for item in failures):
                raise ValueError(f"cold-start delivery failed: {failures}")


# The Gloo group of a load in which each rank reads only its own rows (``ic_loader.load_initial_state(rows=...)``):
# a setup decision that reads every row of the mesh (a stencil width, a field's presence, a scaling maximum) is
# then the maximum over the ranks. The ranks' rows together cover the mesh, so the result is the one-rank value.
_ROW_GROUP: ContextVar[tuple | None] = ContextVar("row_group", default=None)


@contextmanager
def rows_per_rank(group):
    token = _ROW_GROUP.set((group,))
    try:
        yield
    finally:
        _ROW_GROUP.reset(token)


def mesh_max(value: torch.Tensor) -> torch.Tensor:
    """``value`` (a maximum over this process's rows) as the maximum over the whole mesh."""
    active = _ROW_GROUP.get()
    if active is None:
        return value
    result = value.clone().reshape(-1)
    dist.all_reduce(result, op=dist.ReduceOp.MAX, group=active[0])
    return result.reshape(value.shape)


def localize_rows(raw: dict, rows: dict) -> None:
    """Connectivity read for ``rows`` (ascending zero-based global rows per dimension), in place: each one-based
    global ID becomes the one-based position of its row among the rows read, 0 stays 0, and an ID outside them
    (or the padding ID) becomes the padding row (count + 1), as ``partition_initial_state`` maps out-of-block IDs."""
    from .partition import _DIMENSIONS, _RELATIONS

    for name, (_, target) in _RELATIONS.items():
        value = raw.get(name)
        if not isinstance(value, torch.Tensor):
            continue
        ids = rows[_DIMENSIONS[target]]
        position = torch.searchsorted(ids, (value.long() - 1).clamp_min(0))
        found = position.clamp_max(max(ids.numel() - 1, 0))
        inside = (value > 0) & (position < ids.numel()) & (ids[found] == value.long() - 1)
        local = torch.where(inside, found + 1, ids.numel() + 1)
        raw[name] = torch.where(value == 0, 0, local).to(value.dtype)
