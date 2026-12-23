# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Packed neighbor copies and their transpose for spatial MPAS partitions.

Communication is a policy around the same tensor arithmetic. It does not
average gradients, replicate the global state, or implement numerical kernels.
The initial policy completes each phase before returning; overlap comes after
complete distributed timestep correctness.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from math import prod
from typing import Any, cast

import torch
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices
from mpas_pytorch.cuda_graph_timestep import graph_cut as _graph_cut
import torch.distributed as dist

from .partition import CLONE_LAYER, MeshPartition


@dataclass(frozen=True)
class _Direction:
    """One direction's messages in one flat buffer, peers in rank order.

    The pack gathers each field's rows for all peers at once into a field-major
    staging buffer and ``order`` permutes it into the peer-major messages; the
    unpack gathers the messages back into staging with ``inverse``. Both are
    None when the two layouts agree: one field, or one peer. The values on the
    wire are those of a per-peer pack.
    """

    # peer -> (message elements, ((field position, rows, offset, elements), ...)),
    # offsets within the peer's message
    messages: dict[int, tuple[int, tuple[tuple[int, torch.Tensor, int, int], ...]]]
    # peer -> (start, elements) in the flat buffer
    slices: dict[int, tuple[int, int]]
    elements: int
    # per field: (rows of all peers in rank order, staging offset, elements)
    fields: tuple[tuple[torch.Tensor | None, int, int], ...]
    # message element -> staging element, and staging element -> message element
    order: torch.Tensor | None
    inverse: torch.Tensor | None


@dataclass(frozen=True)
class _TransferSchedule:
    """Peer order, message sizes and per-field slices for one field signature."""

    peers: tuple[int, ...]
    send: _Direction
    recv: _Direction


@dataclass(frozen=True)
class HaloPlan:
    rank: int
    world_size: int
    local_count: int
    send: dict[int, torch.Tensor]
    recv: dict[int, torch.Tensor]
    index_device: torch.device | None = None
    # The process group of a bound plan's transport (None: the default group).
    group: Any = dataclass_field(default=None, repr=False, compare=False)
    # The bound transport's same-node peer memory (``HaloTransport(same_node=True)``), or None.
    node: Any = dataclass_field(default=None, repr=False, compare=False)
    returned_rows: torch.Tensor = dataclass_field(init=False, repr=False, compare=False)
    buffers: dict[object, tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]] = (
        dataclass_field(default_factory=dict, init=False, repr=False, compare=False)
    )
    schedules: dict[object, _TransferSchedule] = dataclass_field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not 0 <= self.rank < self.world_size or self.local_count < 0:
            raise ValueError("invalid halo rank or local entity count")
        for lists in (self.send, self.recv):
            for peer, indices in lists.items():
                if not 0 <= peer < self.world_size or peer == self.rank:
                    raise ValueError("invalid halo peer")
                if indices.dtype != torch.int64 or indices.ndim != 1:
                    raise ValueError("halo row indices must be int64 vectors")
                if bool(((indices < 0) | (indices >= self.local_count)).any()):
                    raise ValueError(
                        "halo row index addresses padding or is out of range"
                    )
                if indices.unique().numel() != indices.numel():
                    raise ValueError("duplicate row in a peer's halo list")
        if self.recv:
            rows = torch.cat(tuple(self.recv.values()))
            if rows.unique().numel() != rows.numel():
                raise ValueError("a halo row has more than one incoming owner")
        devices = {
            ids.device for lists in (self.send, self.recv) for ids in lists.values()
        }
        if len(devices) > 1:
            raise ValueError("halo index plans must share a device")
        device = self.index_device or next(iter(devices), torch.device("cpu"))
        if any(value != device for value in devices):
            raise ValueError("halo index plan differs from its bound device")
        object.__setattr__(
            self,
            "returned_rows",
            torch.unique(torch.cat(tuple(self.send.values())))
            if self.send
            else torch.empty(0, dtype=torch.int64, device=device),
        )


@dataclass(frozen=True)
class HaloGroupPlan:
    """One field-ordered mixed-entity message, with each field's native halo depth."""

    field_plans: tuple[HaloPlan, ...]
    buffers: dict[object, tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]] = (
        dataclass_field(default_factory=dict, init=False, repr=False, compare=False)
    )
    schedules: dict[object, _TransferSchedule] = dataclass_field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.field_plans or any(
            (p.rank, p.world_size) != (self.rank, self.world_size)
            for p in self.field_plans
        ):
            raise ValueError("mixed halo fields must share a nonempty process group")

    @property
    def rank(self) -> int:
        return self.field_plans[0].rank

    @property
    def world_size(self) -> int:
        return self.field_plans[0].world_size


def build_halo_plan(
    partitions: Sequence[MeshPartition],
    *,
    rank: int,
    entity: str,
    layers: tuple[int, ...],
) -> HaloPlan:
    """Address requested halo layers directly to their authoritative owner."""
    world_size = len(partitions)
    if not 0 <= rank < world_size or tuple(p.rank for p in partitions) != tuple(
        range(world_size)
    ):
        raise ValueError("partitions must be in unique rank order")
    if any(p.world_size != world_size for p in partitions):
        raise ValueError("partition process groups differ")
    if not layers or len(set(layers)) != len(layers) or min(layers) < 1:
        raise ValueError("halo layers must be distinct positive integers")
    here = partitions[rank].entity(entity)
    all_owned = torch.cat(
        [
            p.entity(entity).global_ids[: p.entity(entity).owned_count]
            for p in partitions
        ]
    )
    if not torch.equal(all_owned.sort().values, torch.arange(here.global_count)):
        raise ValueError("entity ownership is incomplete or duplicated")
    global_owners = torch.empty(here.global_count, dtype=torch.int64)
    for partition in partitions:
        e = partition.entity(entity)
        global_owners[e.global_ids[: e.owned_count]] = partition.rank
    send, recv = {}, {}
    for peer, partition in enumerate(partitions):
        there = partition.entity(entity)
        if there.global_count != here.global_count:
            raise ValueError("partitions refer to different global meshes")
        if not torch.equal(there.owners, global_owners[there.global_ids]):
            raise ValueError("halo ID and authoritative owner disagree")
        if peer == rank:
            continue
        recv_mask = (here.owners == peer) & torch.isin(
            here.layers, torch.tensor(layers)
        )
        incoming = torch.nonzero(recv_mask).flatten()
        send_mask = (there.owners == rank) & torch.isin(
            there.layers, torch.tensor(layers)
        )
        requested = there.global_ids[send_mask]
        outgoing = here.global_to_local[requested + 1] - 1
        if bool(((outgoing < 0) | (outgoing >= here.owned_count)).any()):
            raise ValueError("halo request does not address an owned source")
        if incoming.numel():
            recv[peer] = incoming
        if outgoing.numel():
            send[peer] = outgoing
    return HaloPlan(rank, world_size, here.local_count, send, recv)


_ENTITIES = ("cell", "edge", "vertex")


def build_local_halo_plans(
    partition: MeshPartition,
    keys: Sequence[tuple[str, tuple[int, ...]]],
    *,
    group=None,
) -> dict[tuple[str, tuple[int, ...]], HaloPlan]:
    """``build_halo_plan`` for each (entity, layers) key from this rank's partition alone.

    Each rank sends every owner the global IDs and layers of the halo rows it holds from that
    owner, in local row order: one exchange over ``group`` (Gloo). The owner maps them to its
    owned rows. The plans equal ``build_halo_plan`` over all partitions.
    """
    rank, world = partition.rank, partition.world_size
    if dist.get_rank(group) != rank or dist.get_world_size(group) != world:
        raise ValueError("halo requests need the partition's full process group in rank order")
    for kind in _ENTITIES:
        e = partition.entity(kind)
        owned = torch.tensor([e.owned_count])
        dist.all_reduce(owned, group=group)
        if int(owned) != e.global_count:
            raise ValueError(f"{kind} ownership is incomplete or duplicated")
    # Requests to each owner: rows of (entity, global ID, layer), entities in _ENTITIES order.
    outgoing = []
    for peer in range(world):
        rows = []
        for code, kind in enumerate(_ENTITIES):
            e = partition.entity(kind)
            held = torch.nonzero((e.owners == peer) & (e.layers != CLONE_LAYER)).flatten()
            if peer == rank:
                held = held[:0]
            rows.append(torch.stack((torch.full_like(held, code), e.global_ids[held], e.layers[held]), dim=1))
        outgoing.append(torch.cat(rows))
    sizes = [3 * len(rows) for rows in outgoing]
    counts = torch.empty(world, dtype=torch.int64)
    dist.all_to_all_single(counts, torch.tensor(sizes, dtype=torch.int64), group=group)
    incoming = [int(n) for n in counts]  # setup message sizes (host integers, as Gloo takes them)
    received = torch.empty(sum(incoming), dtype=torch.int64)
    dist.all_to_all_single(received, torch.cat(outgoing).flatten(), incoming, sizes, group=group)
    requests = dict(zip(range(world), received.view(-1, 3).split([n // 3 for n in incoming]), strict=True))
    plans = {}
    for kind, layers in keys:
        here = partition.entity(kind)
        wanted = torch.tensor(layers)
        if not layers or len(set(layers)) != len(layers) or min(layers) < 1:
            raise ValueError("halo layers must be distinct positive integers")
        send, recv = {}, {}
        for peer in range(world):
            if peer == rank:
                continue
            incoming = torch.nonzero((here.owners == peer) & torch.isin(here.layers, wanted)).flatten()
            asked = requests[peer]
            asked = asked[(asked[:, 0] == _ENTITIES.index(kind)) & torch.isin(asked[:, 2], wanted)]
            outgoing_rows = here.global_to_local[asked[:, 1] + 1] - 1
            if bool(((outgoing_rows < 0) | (outgoing_rows >= here.owned_count)).any()):
                raise ValueError("halo request does not address an owned source")
            if incoming.numel():
                recv[peer] = incoming
            if outgoing_rows.numel():
                send[peer] = outgoing_rows
        plans[kind, tuple(layers)] = HaloPlan(rank, world, here.local_count, send, recv)
    return plans


@dataclass(frozen=True)
class _NodeMemory:
    """The ranks on this rank's host and their process group, for messages through symmetric memory."""

    group: Any
    # global rank -> rank in ``group``
    ranks: dict[int, int]


def _node_memory(group) -> _NodeMemory:
    """Group the world's ranks by host name (collective: every rank of ``group`` calls it once, in the same order)."""
    world = dist.get_world_size(group)
    hosts: list[Any] = [None] * world
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    mine = None
    for host in sorted(set(hosts), key=hosts.index):
        members = [r for r in range(world) if hosts[r] == host]
        node_group = dist.new_group(members)  # collective: every rank creates every node's group
        if host == hosts[dist.get_rank(group)]:
            mine = _NodeMemory(node_group, {r: i for i, r in enumerate(members)})
    return mine


class HaloTransport:
    """One collectively initialized transport, reused by all numerical phases."""

    def __init__(self, device: torch.device | str = "cpu", *, group=None, same_node: bool | None = None) -> None:
        """``group``: the full world in rank order that carries the transfers (default: the default group), e.g.
        the Gloo setup group for a CPU transport of setup beside an NCCL or XCCL run.

        ``same_node``: messages between ranks on one host go through symmetric memory (``torch.distributed.
        _symmetric_memory``): each rank copies its message into the peer's receive buffer on the device and the
        host's ranks meet at a device-side barrier, so the host does not wait for the device as in an XCCL call
        (whose fixed cost also grows with the number of peers). Ranks on other hosts keep the process
        group. The values are copies, as before. Default: on when ``MPAS_HALO_PEER_MEMORY=1`` and the backend is
        XCCL; it needs a device with symmetric memory."""
        if not dist.is_initialized():
            raise RuntimeError("initialize the process group before halo transport")
        self.device = torch.device(device)
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if group is not None and (self.rank != dist.get_rank() or self.world_size != dist.get_world_size()):
            raise ValueError("a halo transport group must be the full world in rank order")
        # Keep both objects: identity-key reuse must never alias an unrelated plan.
        self._bound_plans: dict[int, tuple[HaloPlan, HaloPlan]] = {}
        self._bound_groups: dict[int, tuple[HaloGroupPlan, HaloGroupPlan]] = {}
        backend = dist.get_backend(group)
        if backend in ("nccl", "xccl"):
            if devices.distributed_backend(self.device) != backend:
                raise ValueError(f"{backend.upper()} halo transport requires a "
                                 f"{'CUDA' if backend == 'nccl' else 'XPU'} device")
            self.device = devices.set_device(self.device)
        ready = torch.ones(1, device=self.device, dtype=torch.int64)
        dist.all_reduce(ready, group=group)
        if int(ready) != self.world_size:
            raise RuntimeError("halo transport collective initialization failed")
        if same_node is None:
            same_node = backend == "xccl" and os.environ.get("MPAS_HALO_PEER_MEMORY") == "1"
        self.node = _node_memory(group) if same_node else None

    def bind_plan(self, plan: HaloPlan) -> HaloPlan:
        """Copy immutable topology once, including the reverse returned-row union."""
        cached = self._bound_plans.get(id(plan))
        if cached is not None:
            assert cached[0] is plan
            return cached[1]
        bound = HaloPlan(
            plan.rank,
            plan.world_size,
            plan.local_count,
            {
                peer: ids.to(device=self.device, copy=True)
                for peer, ids in plan.send.items()
            },
            {
                peer: ids.to(device=self.device, copy=True)
                for peer, ids in plan.recv.items()
            },
            index_device=self.device,
            group=self.group,
            node=self.node,
        )
        self._bound_plans[id(plan)] = (plan, bound)
        self._bound_plans[id(bound)] = (bound, bound)
        return bound

    def exchange(
        self,
        plan: HaloPlan | HaloGroupPlan,
        *fields: torch.Tensor,
        inplace: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if torch.compiler.is_compiling():
            raise RuntimeError(
                "halo exchange must remain outside compiled numeric regions"
            )
        if plan.rank != self.rank or plan.world_size != self.world_size:
            raise ValueError("halo plan does not match the active process group")
        if not fields:
            raise ValueError("a halo phase must have at least one field")
        plans = (
            plan.field_plans
            if isinstance(plan, HaloGroupPlan)
            else (plan,) * len(fields)
        )
        if len(plans) != len(fields):
            raise ValueError("mixed halo plan and field count differ")
        for field, field_plan in zip(fields, plans, strict=True):
            # Plans never address the padding row, so it is optional; padding
            # an unpadded field would copy the whole field at every exchange.
            if field.ndim < 1 or field.shape[0] not in (
                field_plan.local_count,
                field_plan.local_count + 1,
            ):
                raise ValueError(
                    "halo fields must have their local entity rows, "
                    "optionally followed by one padding row"
                )
            if field.device != self.device or field.dtype != fields[0].dtype:
                raise ValueError("packed halo fields must share device and dtype")
        bound = (
            self.bind_group(plan)
            if isinstance(plan, HaloGroupPlan)
            else self.bind_plan(plan)
        )
        if inplace:
            if torch.is_grad_enabled() or any(
                field.requires_grad
                or torch.autograd.forward_ad.unpack_dual(field).tangent is not None
                or torch_compat.is_functorch_wrapped(field)
                for field in fields
            ):
                raise ValueError("in-place halo writes require inference-owned buffers")
            return _transfer(bound, tuple(fields), transpose=False, inplace=True)
        return cast(tuple[torch.Tensor, ...], _HaloExchange.apply(bound, *fields))

    def bind_group(self, plan: HaloGroupPlan) -> HaloGroupPlan:
        cached = self._bound_groups.get(id(plan))
        if cached is not None:
            assert cached[0] is plan
            return cached[1]
        bound = HaloGroupPlan(tuple(self.bind_plan(p) for p in plan.field_plans))
        self._bound_groups[id(plan)] = (plan, bound)
        self._bound_groups[id(bound)] = (bound, bound)
        return bound


def _transfer(
    plan: HaloPlan | HaloGroupPlan,
    fields: tuple[torch.Tensor, ...],
    *,
    transpose: bool,
    inplace: bool = False,
) -> tuple[torch.Tensor, ...]:
    plans = (
        plan.field_plans if isinstance(plan, HaloGroupPlan) else (plan,) * len(fields)
    )
    tails = tuple(tuple(field.shape[1:]) for field in fields)
    schedule = plan.schedules.get((transpose, tails))
    if schedule is None:
        schedule = _build_schedule(plans, tails, transpose=transpose)
        plan.schedules[transpose, tails] = schedule
    send, recv = schedule.send, schedule.recv
    stream = (
        devices.current_stream(fields[0].device).stream_id
        if devices.is_accelerator(fields[0].device)
        else None
    )
    key = (
        transpose,
        tuple((tail, f.dtype, f.device) for tail, f in zip(tails, fields)),
        stream,
    )
    transformed = any(
        torch_compat.is_functorch_wrapped(f) for f in fields
    )
    recording = devices.capturing(fields[0].device)
    buffers = None if transformed else plan.buffers.get(key)
    if buffers is None:
        # Buffers allocated while a device graph records belong to that graph's
        # pool; caching them would keep the pool alive after its release.
        node = plans[0].node if not transformed else None
        peers_here = None if node is None else _peers_here(plan, node, send, recv, fields[0], key[:2], recording)
        buffers = (
            fields[0].new_empty(send.elements),
            fields[0].new_empty(recv.elements),
            None if send.order is None else fields[0].new_empty(send.elements),
            None if recv.order is None else fields[0].new_empty(recv.elements),
            peers_here,
        )
        # Function transforms cannot mutate a tensor captured from an earlier
        # invocation. They use fresh packing storage, with identical wire values.
        if not transformed and not recording:
            plan.buffers[key] = buffers
    outgoing, incoming, outgoing_stage, incoming_stage, peers_here = buffers

    def select(source, ids, destination, shape):
        if inplace:
            # Inference-owned scratch can receive the gather directly.
            # AD and function transforms keep their functional gather.
            torch.index_select(source, 0, ids, out=destination.view(shape))
        else:
            destination.copy_(source.index_select(0, ids).reshape(-1))

    # One gather per field for all peers, then one permutation into messages.
    stage = outgoing if send.order is None else outgoing_stage
    for position, (ids, offset, size) in enumerate(send.fields):
        if size:
            select(fields[position], ids, stage[offset : offset + size],
                   (ids.numel(),) + tails[position])
    if send.order is not None:
        select(outgoing_stage, send.order, outgoing, (send.elements,))
    messages = []  # (send, buffer, peer)
    for peer in schedule.peers:
        if peers_here is not None and peer in peers_here.ranks:
            continue  # through symmetric memory, below
        if peer in send.slices:
            start, size = send.slices[peer]
            messages.append((True, outgoing[start : start + size], peer))
        if peer in recv.slices:
            start, size = recv.slices[peer]
            messages.append((False, incoming[start : start + size], peer))
    if messages:
        group = plans[0].group

        def send_receive() -> None:
            requests = dist.batch_isend_irecv([dist.P2POp(dist.isend if sends else dist.irecv, buffer, peer, group)
                                               for sends, buffer, peer in messages])
            for request in requests:
                request.wait()

        # A segmented recording (XPU, whose captured process-group transfers do not replay) ends its graph here:
        # each replay runs the transfer eagerly on these buffers between the graphs before and after it.
        if not recording or not _graph_cut(send_receive):
            send_receive()
    if peers_here is not None:
        # Every peer has read its receive buffer's previous contents (its unpack precedes this barrier on its
        # stream); then each message is written into its peer's buffer, and the second barrier orders all writes
        # into this rank's buffer before its unpack. Both barriers run on the device.
        peers_here.memory.barrier(channel=0)
        for destination, start, size in peers_here.writes:
            destination.copy_(outgoing[start : start + size])
        peers_here.memory.barrier(channel=1)
        # The process group received into ordinary memory; the same-node messages join them here. (With its
        # receives in the symmetric allocation, an XCCL exchange holds the host longer.)
        torch.where(peers_here.mask, peers_here.landing, incoming, out=incoming)
    result = fields if inplace else tuple(field.clone() for field in fields)
    if not transpose:
        # Each halo row has one owner, so all peers' rows of a field are written
        # by one copy.
        if recv.inverse is not None:
            select(incoming, recv.inverse, incoming_stage, (recv.elements,))
        stage = incoming if recv.order is None else incoming_stage
        for field, (ids, offset, size), tail in zip(result, recv.fields, tails, strict=True):
            if size:
                field.index_copy_(0, ids, stage[offset : offset + size].view((ids.numel(),) + tail))
        return result
    # Incoming forward values overwrite previous halo values. Their VJP
    # has no identity contribution to the overwritten local input.
    for field, field_plan in zip(result, plans, strict=True):
        for indices in field_plan.recv.values():
            field.index_fill_(0, indices, 0)
        field.index_fill_(0, field_plan.returned_rows, 0)
    # Include the owner's direct contribution in global rank order, not always
    # first. The returned rows are unique within a peer, including in backward.
    peers = set(recv.slices)
    if any(p.send for p in plans):
        peers.add(plan.rank)
    for peer in sorted(peers):
        if peer == plan.rank:
            for field, original, field_plan in zip(result, fields, plans, strict=True):
                returned_rows = field_plan.returned_rows
                if not returned_rows.numel():
                    continue
                field.index_copy_(
                    0,
                    returned_rows,
                    field.index_select(0, returned_rows)
                    + original.index_select(0, returned_rows),
                )
            continue
        start = recv.slices[peer][0]
        for position, incoming_rows, offset, size in recv.messages[peer][1]:
            field = result[position]
            values = incoming[start + offset : start + offset + size].reshape(
                (incoming_rows.numel(),) + tails[position]
            )
            # A peer requests unique rows; peer contributions are added in
            # rank order. No atomics or averaging are needed here.
            field.index_copy_(
                0, incoming_rows, field.index_select(0, incoming_rows) + values
            )
    return result


@dataclass(frozen=True)
class _PeersHere:
    """One field signature's symmetric receive buffer: its handle, the on-node peers, and this rank's writes."""

    memory: Any
    ranks: frozenset[int]
    # this rank's receive layout in the symmetric allocation, and where the same-node messages lie in it
    landing: torch.Tensor
    mask: torch.Tensor
    # (view of the peer's receive buffer at this rank's message, start, elements in the outgoing buffer)
    writes: tuple[tuple[torch.Tensor, int, int], ...]


def _peers_here(plan, node: _NodeMemory, send: _Direction, recv: _Direction, like: torch.Tensor, signature,
                recording: bool) -> _PeersHere:
    """The field signature's same-node buffers, set up once by an ordinary exchange and reused on every stream.

    A graph capture reuses them too: their setup is collective over the host's ranks, which a capture must not
    record, and the capture stream misses the stream-keyed packing buffers of the ordinary step. The two device
    barriers of each exchange order its use of the receive buffer after the previous exchange's, replayed or not."""
    peers = plan.buffers.get(("peers", signature))
    if peers is None:
        if recording:
            raise RuntimeError("same-node halo memory is set up by an ordinary exchange, never while a graph records")
        peers = plan.buffers[("peers", signature)] = _node_buffers(node, plan.rank, send, recv, like)
    return peers


def _node_buffers(node: _NodeMemory, rank: int, send: _Direction, recv: _Direction, like: torch.Tensor):
    """This signature's same-node receive buffer in symmetric memory, the views of the peers' buffers this rank
    writes into, and the mask of the same-node messages (collective over the host's ranks: each calls it at the
    same exchange)."""
    from torch.distributed import _symmetric_memory as symm_mem

    # Every buffer of the group has one size; each rank's own messages lie at its slices' starts.
    size = torch.tensor([recv.elements], dtype=torch.int64, device=like.device)
    dist.all_reduce(size, op=dist.ReduceOp.MAX, group=node.group)
    incoming = symm_mem.empty(max(int(size), 1), dtype=like.dtype, device=like.device)
    memory = symm_mem.rendezvous(incoming, group=node.group)
    starts: list[Any] = [None] * len(node.ranks)
    dist.all_gather_object(starts, {peer: start for peer, (start, _) in recv.slices.items()}, group=node.group)
    writes = []
    for peer, (start, elements) in send.slices.items():
        if peer in node.ranks:
            remote = starts[node.ranks[peer]][rank]
            writes.append((memory.get_buffer(node.ranks[peer], (elements,), like.dtype, remote), start, elements))
    mask = torch.zeros(recv.elements, dtype=torch.bool, device=like.device)
    for peer, (start, elements) in recv.slices.items():
        if peer in node.ranks:
            mask[start : start + elements] = True
    return _PeersHere(memory, frozenset(node.ranks), incoming[: recv.elements], mask, tuple(writes))


def _build_schedule(
    plans: tuple[HaloPlan, ...],
    tails: tuple[tuple[int, ...], ...],
    *,
    transpose: bool,
) -> _TransferSchedule:
    """Field-ordered message layout; rebuilt only for a new field signature."""
    widths = tuple(prod(tail) for tail in tails)

    def layout(tables: tuple[dict[int, torch.Tensor], ...]) -> _Direction:
        items: dict[int, list[tuple[int, torch.Tensor, int, int]]] = {}
        sizes: dict[int, int] = {}
        for position, (table, width) in enumerate(zip(tables, widths, strict=True)):
            for peer, rows in table.items():
                size = rows.numel() * width
                offset = sizes.get(peer, 0)
                items.setdefault(peer, []).append((position, rows, offset, size))
                sizes[peer] = offset + size
        peers = sorted(items)
        slices, start = {}, 0
        for peer in peers:
            slices[peer] = (start, sizes[peer])
            start += sizes[peer]
        # Field-major staging: each field's rows for all peers in rank order.
        merged, stage_starts, offset = [], {}, 0
        for position, (table, width) in enumerate(zip(tables, widths, strict=True)):
            ranked = [peer for peer in peers if peer in table]
            rows = [table[peer] for peer in ranked]
            size = sum(r.numel() for r in rows) * width
            for peer in ranked:
                stage_starts[peer, position] = offset
                offset += table[peer].numel() * width
            merged.append((torch.cat(rows) if rows else None, offset - size, size))
        nonempty = sum(1 for _, _, size in merged if size)
        order = inverse = None
        if nonempty > 1 and len(peers) > 1:
            device = next(rows for rows, _, size in merged if size).device
            order = torch.cat([
                torch.arange(stage_starts[peer, position],
                             stage_starts[peer, position] + size, device=device)
                for peer in peers
                for position, _, _, size in items[peer]
            ])
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.numel(), device=device)
        return _Direction({peer: (sizes[peer], tuple(items[peer])) for peer in peers},
                          slices, start, tuple(merged), order, inverse)

    send = layout(tuple(p.recv if transpose else p.send for p in plans))
    recv = layout(tuple(p.send if transpose else p.recv for p in plans))
    return _TransferSchedule(tuple(sorted(set(send.slices) | set(recv.slices))), send, recv)


class _HaloExchange(torch.autograd.Function):
    @staticmethod
    def forward(
        plan: HaloPlan | HaloGroupPlan, *fields: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        return _transfer(plan, tuple(fields), transpose=False)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.plan = inputs[0]
        # The copy is linear; retaining the full pre-exchange tensors would
        # unnecessarily multiply reverse-mode storage at every halo boundary.
        ctx.field_specs = tuple((tuple(x.shape), x.dtype, x.device) for x in inputs[1:])

    @staticmethod
    def backward(ctx: Any, *gradients: torch.Tensor | None) -> tuple[Any, ...]:
        values = tuple(
            torch.zeros(shape, dtype=dtype, device=device) if grad is None else grad
            for (shape, dtype, device), grad in zip(
                ctx.field_specs, gradients, strict=True
            )
        )
        return (None, *_transfer(ctx.plan, values, transpose=True))

    @staticmethod
    def jvp(
        ctx: Any, plan_tangent: None, *tangents: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        values = tuple(
            torch.zeros(shape, dtype=dtype, device=device)
            if tangent is None
            else tangent
            for (shape, dtype, device), tangent in zip(
                ctx.field_specs, tangents, strict=True
            )
        )
        return _transfer(ctx.plan, values, transpose=False)
