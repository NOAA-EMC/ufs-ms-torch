"""Owned CUDA graph replay of an unchanged, pure tensor stage.

AD and CPU calls execute the original function. CUDA inference captures the
already-warmed function; it does not replace its tensor operations or compiler.
stage_graphs() installs these calls on the listed stages as an execution option.
A reentrant checkpoint runs its forward under no_grad, which looks like inference:
its caller opens suspended() so that the AD schedule never captures or replays.
"""
import contextlib
import functools
import importlib
import os
import weakref

import torch
from . import _torch_compat
from torch.utils._pytree import tree_flatten, tree_unflatten


_suspended = 0
_pools = {}
# Largest call, in bytes of distinct tensor inputs, that a stage graph captures; a larger call runs its original
# function. Each capture holds a copy of its inputs, and its outputs in the pool, so the sum over compacted
# bucket sizes and argument variants grows with the grid and can exceed device memory on large grids.
# Large calls have kernels long enough that launches do not bound them.
# The default, 3*2**29 bytes, admits every mx100 FP32 stage call;
# MOM6_GRAPH_CAPTURE_BYTES sets another value for a run.
CAPTURE_BYTES = int(os.environ.get('MOM6_GRAPH_CAPTURE_BYTES', 3*2**29))


def _pool(device):
    """One graph memory pool per device, shared by every capture. Sharing is safe here because each replay's
    outputs are copied out before any other graph replays, and graphs never run concurrently (one stream)."""
    if device not in _pools:
        _pools[device] = torch.cuda.graph_pool_handle()
    return _pools[device]


def _copy_all(pairs):
    """destination.copy_(source) for each pair, as one torch._foreach_copy_ per (dtypes, device) group."""
    groups = {}
    for destination, source in pairs:
        group = groups.setdefault((destination.dtype, source.dtype, destination.device), ([], []))
        group[0].append(destination)
        group[1].append(source)
    for destinations, sources in groups.values():
        torch._foreach_copy_(destinations, sources)


@contextlib.contextmanager
def suspended():
    """Run every installed stage graph as its original function while the context is open."""
    global _suspended
    _suspended += 1
    try:
        yield
    finally:
        _suspended -= 1


class CUDAGraphCall:
    def __init__(self, function):
        functools.update_wrapper(self, function)
        self.function = function
        self.cache = {}
        self.captures = 0
        self.replays = 0
        self.eager = 0

    def __call__(self, *args, **kwargs):
        from .regions import _traced
        leaves, spec = tree_flatten((args, kwargs))
        tensors = [x for x in leaves if isinstance(x, torch.Tensor)]
        # Inside another stage's capture (a nested stage), the call is part of that graph.
        if (_suspended or not tensors or any(x.device.type != 'cuda' for x in tensors)
                or torch.cuda.is_current_stream_capturing()
                or torch.compiler.is_compiling()
                or _traced(tensors)
                or _torch_compat.forward_ad_active()
                or _torch_compat.functorch_active()
                or torch.is_grad_enabled() and any(x.requires_grad for x in tensors)):
            return self.function(*args, **kwargs)
        if len({x.device for x in tensors}) != 1:
            raise ValueError('A stage graph requires one CUDA device')
        if sum(x.numel()*x.element_size() for x in {id(x): x for x in tensors}.values()) > CAPTURE_BYTES:
            self.eager += 1
            return self.function(*args, **kwargs)
        aliases = {}
        layout = []
        for index, value in enumerate(leaves):
            if isinstance(value, torch.Tensor):
                owner = aliases.setdefault(id(value), index)
                layout.append((owner, value.shape, value.stride(), value.dtype, value.device))
            else:
                layout.append(value)
        key = (spec, tuple(layout))
        found = self.cache.get(key)
        if found is None:
            found = self._capture(leaves, spec)
            self.cache[key] = found
            self.captures += 1
        graph, buffers, output_spec, recipes, sources = found
        # An input that is the same live tensor as at its last copy, with an unchanged version counter
        # (shared by views; every in-place write bumps it, with or without grad), still holds those bytes
        # in its buffer and is not copied again. The other copies run as one foreach copy per dtype.
        stale = []
        for index, buffer in buffers.items():
            leaf = leaves[index]
            seen = sources.get(index)
            if (seen is not None and not leaf.is_inference() and seen[0]() is leaf
                    and seen[1] == leaf._version):
                continue
            stale.append((buffer, leaf))
            sources[index] = None if leaf.is_inference() else (weakref.ref(leaf), leaf._version)
        _copy_all(stale)
        graph.replay()
        self.replays += 1
        # The graph's outputs live in the shared pool and change at the next replay of any graph: copy them out with
        # clone's strides and bytes, one foreach copy per dtype.
        owners = {}
        for kind, value in recipes:
            if kind == 'tensor' and id(value) not in owners:
                owners[id(value)] = (value, torch.empty_like(value, memory_format=torch.preserve_format))
        _copy_all([(copy, value) for value, copy in owners.values()])
        result = []
        for kind, value in recipes:
            if kind == 'input':
                result.append(leaves[value])
            elif kind == 'view':
                index, shape, stride, offset = value
                original = leaves[index]
                result.append(original.as_strided(shape, stride, original.storage_offset()+offset))
            elif kind == 'tensor':
                result.append(owners[id(value)][1])
            else:
                result.append(value)
        return tree_unflatten(result, output_spec)

    def _capture(self, leaves, spec):
        from .regions import _recording, _traced
        tensors = [x for x in leaves if isinstance(x, torch.Tensor)]
        if _recording(tensors) or _traced(tensors):
            raise RuntimeError('A stage graph cannot capture AD or tracing tensors')
        buffers = {}
        owners = {}
        packed = []
        for index, value in enumerate(leaves):
            if isinstance(value, torch.Tensor):
                if id(value) not in owners:
                    buffer = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=value.device)
                    buffer.copy_(value)
                    buffers[index] = buffer
                    owners[id(value)] = buffer
                value = owners[id(value)]
            packed.append(value)

        def invoke():
            args, kwargs = tree_unflatten(packed, spec)
            return self.function(*args, **kwargs)

        stream = torch.cuda.Stream(device=next(iter(buffers.values())).device)
        stream.wait_stream(torch.cuda.current_stream())
        versions = {index: value._version for index, value in buffers.items()}
        with torch.cuda.stream(stream), torch.no_grad():
            # The existing region schema and compiler must both be warm before capture.
            for _ in range(3):
                warm = invoke()
                del warm
        torch.cuda.current_stream().wait_stream(stream)
        if any(value._version != versions[index] for index, value in buffers.items()):
            raise ValueError('A stage graph cannot mutate tensor inputs')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=_pool(stream.device), stream=stream), torch.no_grad():
            output = invoke()
        flat_output, output_spec = tree_flatten(output)
        identities = {id(value): index for index, value in buffers.items()}
        storage = {value.untyped_storage()._cdata: index for index, value in buffers.items()}
        recipes = []
        for value in flat_output:
            if not isinstance(value, torch.Tensor):
                recipes.append(('static', value))
            elif id(value) in identities:
                recipes.append(('input', identities[id(value)]))
            elif value.untyped_storage()._cdata in storage:
                index = storage[value.untyped_storage()._cdata]
                recipes.append(('view', (index, value.shape, value.stride(), value.storage_offset())))
            else:
                recipes.append(('tensor', value))
        # No input sources yet: the first replay copies every input.
        return graph, buffers, output_spec, recipes, {}


# Dynamics, ALE and one ePBL pass: the stages of the graph option.
# kappa_shear._rino_fast, _rino_pass: the kappa-shear Richardson pass regions (one graph per compacted bucket size).
# kappa_shear._rino_block: the passes between two host reads as one graph (nested pass stages run inline).
# kappa_shear._tke_start, _projected, _acceptable: the kappa regions outside the passes (start of each solve,
# every projection, every trial test), one graph per compacted bucket size.
STAGES = ('first_two_dynamics', 'advance_ocean_ale', 'energetic_pbl._pass',
          'kappa_shear._rino_fast', 'kappa_shear._rino_pass', 'kappa_shear._rino_block',
          'kappa_shear._tke_start', 'kappa_shear._projected', 'kappa_shear._acceptable')


@contextlib.contextmanager
def stage_graphs(labels=STAGES):
    """Replay the named stages as CUDA graphs while the context is open; yields label -> CUDAGraphCall.

    A plain label names an ocean_interval function; a dotted label names a function of another
    mom6_torch module. Callers look these up at call time, so AD and CPU calls run the originals."""
    installed = []
    graphs = {}
    try:
        for label in labels:
            name, attribute = label.split('.') if '.' in label else ('ocean_interval', label)
            module = importlib.import_module('mom6_torch.'+name)
            function = getattr(module, attribute)
            graphs[label] = CUDAGraphCall(function)
            setattr(module, attribute, graphs[label])
            installed.append((module, attribute, function))
        yield graphs
    finally:
        for module, attribute, function in reversed(installed):
            setattr(module, attribute, function)
        for graph in graphs.values():
            graph.cache.clear()
