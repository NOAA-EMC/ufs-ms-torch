"""Numerical regions with both AD modes, optionally compiled.

region(fn) returns a callable with fn's behaviour. fn(static, values) takes a
hashable static key and a pytree of tensors, and returns a pytree of tensors.
Reverse mode saves only the region inputs and recomputes fn with torch.func.vjp;
forward mode applies torch.func.jvp to fn. Only outputs that receive cotangents
and inputs that carry tangents enter those transforms, so absent derivatives stay
absent rather than becoming added zeros. With MOM6_COMPILE=1 the primal, pullback
and pushforward run through torch.compile under the exact-numerics policy;
otherwise the same functions run eagerly. Arithmetic is fn's in either case.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import functools
import os
import types

import torch
from . import _torch_compat
import torch.utils.checkpoint
from .precision import MODEL_DTYPE,install_compile_precision
from torch.utils._pytree import tree_flatten,tree_map_only,tree_unflatten
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode

ENABLED=os.environ.get("MOM6_COMPILE","0")=="1"
REPORT=os.environ.get("MOM6_REGION_REPORT")
_backend=None
calls={}
eager_recompute_calls={}
# Generated kernels per call of each compiled variant (from its latest compile)
# and their running total.
kernels_per_call={}
kernel_calls=0
# Nesting depth of region primals; a census counts ops outside regions with it.
depth=0
# True while a compiled primal variant runs (so while Dynamo traces one); see apply.
_PRIMAL=False


def apply(function,*args):
    """function.apply(*args) for every custom autograd.Function of the model.

    allow_in_graph registration keeps the Function's own derivative rules in compiled VJPs and JVPs. A compiled
    primal records no derivative (grad mode off, no transform), so its trace calls the forward inline:
    the same tensor operations. Kept as an allow_in_graph call, the Function makes AOT Autograd bypass
    its cache and trace the graph again in every process."""
    if _PRIMAL and torch.compiler.is_compiling():return function.forward(*args)
    return function.apply(*args)


def _allow_pointwise_autotuning():
    """Keep Triton launch-config autotuning of pointwise kernels in deterministic mode.

    Torch turns it off under torch.use_deterministic_algorithms because benchmarks can pick a
    different config in another run. A pointwise config only tiles independent elements; each
    element's arithmetic, and so its bits, do not depend on it. Reductions are unaffected. Without
    autotuning, register-heavy FP64 kernels keep a default launch config that spills registers.
    The flag reaches the runtime only through the generated kernels' inductor_meta, whose single
    use is triton_heuristics.disable_pointwise_autotuning; it is cleared at code generation (main
    process), so compile workers see it too. Lowering fallbacks still read the global flag.
    """
    from torch.utils._triton import has_triton
    if not has_triton():return   # no Triton kernels (CPU-only host)
    from torch._inductor import config
    from torch._inductor.codegen.triton import TritonKernel
    from torch._inductor.custom_graph_pass import CustomGraphPass
    tag=_interleave_triton_statements()
    class _AutotuneKey(CustomGraphPass):
        """No-op pass: its uuid keys the FX-graph cache, so kernels generated without this
        metadata are never served. A program-order compile adds its tag (_interleave_triton_statements); an
        INDUCTOR_ORDER_MODULES compile keeps the plain key of the code it generates."""
        def __call__(self,graph):return None
        def uuid(self):return "mom6-pointwise-autotune-1"+("+"+tag if _program_order[0] else "")
    if config.post_grad_custom_post_pass is not None:
        raise RuntimeError("pointwise autotuning key needs the free post_grad_custom_post_pass slot")
    config.post_grad_custom_post_pass=_AutotuneKey()
    TritonKernel.inductor_meta_common=staticmethod(_pointwise_autotuned(TritonKernel.inductor_meta_common))


def _interleave_triton_statements():
    """Emit each Triton kernel's loads, compute and stores in program order (except INDUCTOR_ORDER_MODULES regions);
    returns the cache-key tag.

    Inductor 2.8 keeps three buffers and writes a kernel as every load, then the compute, then every store
    (TritonKernel.codegen_body). A long fused column chain then holds all its inputs and outputs live at once, so
    its kernel needs many registers and spills. In program order a load is written where its value is first needed
    and a store where its value is ready, which shortens those live ranges. Only the statement order changes. Each
    statement keeps its operations, and contraction stays off (TRITON_DEFAULT_FP_FUSION=0 / the precision policy),
    so the bits do not change. Inductor already places indirect loads in the compute buffer, and swap_buffers lets
    loads and compute share one buffer, so one shared buffer is a layout its code generation supports. The tag
    enters the FX-graph cache key (_AutotuneKey), so code generated in the other order is never served."""
    from torch._inductor.codegen.common import IndentedBuffer
    from torch._inductor.codegen.triton import TritonKernel
    tag="interleave-1"
    if getattr(TritonKernel,"_mom6_interleaved",False):return tag
    initialize=TritonKernel.__init__
    def __init__(self,*args,**kwargs):
        initialize(self,*args,**kwargs)
        if _program_order[0]:self.loads=self.stores=self.compute
    body=TritonKernel.codegen_body
    def codegen_body(self):
        shared=self.compute
        if self.loads is not shared or self.stores is not shared:return body(self)
        # The shared buffer is spliced once, as compute; codegen_body then clears it.
        self.loads,self.stores=IndentedBuffer(),IndentedBuffer()
        try:return body(self)
        finally:self.loads=self.stores=self.compute
    TritonKernel.__init__=__init__
    TritonKernel.codegen_body=codegen_body
    TritonKernel._mom6_interleaved=True
    return tag


# Regions of INDUCTOR_ORDER_MODULES keep Inductor's all-loads/compute/all-stores order. Program order makes the
# dynamics and ALE kernels faster but the kappa-shear and ePBL kernels slower: those long column-chain kernels
# lose memory-level parallelism when each load waits for its first use.
INDUCTOR_ORDER_MODULES=frozenset({"mom6_torch.kappa_shear","mom6_torch.energetic_pbl"})
_program_order=[True]


def _inductor_order(backend):
    """backend generating Triton code in Inductor's order (and its plain FX-graph cache key)."""
    def compile(gm,example_inputs):
        _program_order[0]=False
        try:return backend(gm,example_inputs)
        finally:_program_order[0]=True
    return compile


def _reuse_coordesc_results():
    """Launch a kernel with its saved coordinate-descent config instead of tuning it again in every process.

    The compile policy sets coordinate_descent_tuning. Inductor (2.8) saves each tuned config beside the kernel
    source, but on an FX-cache load recheck_autotune_cache uses it only when the kernel has more than one
    candidate config and the best is not among them, and read_best requires the candidate-list hash of the
    saving process. Other loads lose the found_by_coordesc mark and tune again at the first launch in every
    process, even with warm caches. The saved entry is
    keyed by the kernel source and holds a complete config, so it is launched as Inductor itself launches a
    coordinate-descent cache hit (autotune_cache._load_cached_autotuning). Without a saved entry, tuning runs."""
    from torch.utils._triton import has_triton
    if not has_triton():return   # no Triton kernels (CPU-only host)
    from torch._inductor.runtime.autotune_cache import AutotuneCache, _load_cached_autotuning
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    tune=CachingAutotuner.coordinate_descent_tuning
    if getattr(tune,"_mom6_reuse",False):return
    def coordinate_descent_tuning(self,launcher,*args,**kwargs):
        cache=AutotuneCache.create(self.inductor_meta,self.filename,"") if self.filename else None
        saved=cache._read() if cache is not None else None
        if saved is not None and saved.get("found_by_coordesc"):
            config=_load_cached_autotuning(dict(saved),saved.get("configs_hash"),[launcher.config],self.inductor_meta)
            if config is not None and getattr(config,"found_by_coordesc",False):
                if self.fn.fn is None:self.fn=self._reload_kernel().fn
                with self.lock:return self._precompile_config(config).make_launcher()
        return tune(self,launcher,*args,**kwargs)
    coordinate_descent_tuning._mom6_reuse=True
    CachingAutotuner.coordinate_descent_tuning=coordinate_descent_tuning


def _pointwise_autotuned(common):
    def inductor_meta_common():
        return {**common(),"are_deterministic_algorithms_enabled":False}
    return inductor_meta_common


# Inductor cat limit for the regions of FUSED_MODULES. The
# remap block regions stack 16 subcells per output; above Inductor's default of 8 pointwise cat inputs a stack is
# one copy kernel per input. With 16 a block stack is
# one pointwise kernel. Only this limit: a larger fusion-size limit makes spilling kernels and very long cold
# compiles. The value enters the Inductor cache key, so other regions keep their cached kernels.
FUSION=dict(max_pointwise_cat_inputs=16)
FUSED_MODULES=frozenset({"mom6_torch.remap"})


def _patched(backend,settings):
    def compile(gm,example_inputs):
        from torch._inductor import config
        with config.patch(settings):return backend(gm,example_inputs)
    return compile


def _fused(backend):
    def compile(gm,example_inputs):
        from torch._inductor import config
        with config.patch(FUSION):return backend(gm,example_inputs)
    return compile


# Regions of INDEXED_MODULES are lowered with Inductor's own indexed stores. Under torch.use_deterministic_algorithms
# Inductor 2.8 lowers every index_put and scatter as the ATen fallback (lowering.py index_put_impl_, utils.py
# use_scatter_fallback), and deterministic CUDA index_put sorts its indices and synchronizes the host. A module listed
# here writes each destination at most once per call (one slot per column; see its slot writes), so the native store
# has no write order to fix and its bytes do not depend on the flag. The flag is read at lowering and in the FX-graph
# cache key, never by the generated kernels; it is cleared only while the region compiles.
INDEXED_MODULES=frozenset({"mom6_torch.wave_speed"})


def _indexed(backend):
    def compile(gm,example_inputs):
        deterministic,warn=torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(False)
        try:return backend(gm,example_inputs)
        finally:torch.use_deterministic_algorithms(deterministic,warn_only=warn)
    return compile


def _region_backend(fn,static=None):
    """The compiler backend for one region: with the fusion limits for a region of FUSED_MODULES and the native
    indexed stores for a region of INDEXED_MODULES. A region function with a _fusion_for(static) attribute gets
    the Inductor settings it returns for this static key (None: none); they enter the FX-graph cache key."""
    backend=_fused(_compiler()) if fn.__module__ in FUSED_MODULES else _compiler()
    settings=fn._fusion_for(static) if hasattr(fn,"_fusion_for") else None
    if settings:backend=_patched(backend,settings)
    backend=_inductor_order(backend) if fn.__module__ in INDUCTOR_ORDER_MODULES else backend
    return _indexed(backend) if fn.__module__ in INDEXED_MODULES else backend


def _compiler():
    global _backend,_zero_kernels
    if _backend is None:
        from ufs_physics_common.compile_policy import install_exact_numerics,_inductor_backend
        install_exact_numerics()
        install_compile_precision()
        torch._dynamo.config.fail_on_recompile_limit_hit=True
        _allow_pointwise_autotuning()
        _reuse_coordesc_results()
        _zero_kernels=torch.library.Library("aten","IMPL")
        for name,kernel in (("add.Tensor",_zero_add),("sub.Tensor",_zero_sub),("mul.Tensor",_zero_mul),("div.Tensor",_zero_div)):
            _zero_kernels.impl(name,kernel,"ZeroTensor")
        for name in torch._C._dispatch_get_all_op_names():
            if name.startswith("aten::") and not torch._C._dispatch_has_kernel_for_dispatch_key(name,"ZeroTensor"):
                base,_,overload=name[6:].partition(".")
                _zero_kernels.impl(name[6:],_zero_fallback(getattr(getattr(torch.ops.aten,base),overload or "default")),
                    "ZeroTensor",with_keyset=True)
        _backend=_inductor_backend
    return _backend


# Forward mode gives each operand without a tangent an efficient zero tensor. The torch 2.8
# ZeroTensor kernels (BinaryOps.cpp) and the ZeroTensor fallback (ZeroTensorFallback.cpp, every
# other op) read concrete sizes(), which specializes every compiled pushforward to its column
# count. These do the same operations with symbolic sizes; values, dtype and device follow ATen.
_zero_kernels=None
_ZERO_BELOW=torch._C._dispatch_keyset_full_after(torch._C.DispatchKey.ZeroTensor)
def _zero_fallback(op):
    """ZeroTensorFallback.cpp: materialize zero inputs as expanded zeros, then redispatch below."""
    mutable=[a.name for a in op._schema.arguments if a.alias_info is not None and a.alias_info.is_write]
    view=any(a.alias_info is not None for a in op._schema.arguments) and not mutable
    def materialize(x):
        return torch.zeros((),dtype=x.dtype,device=x.device).expand(x.shape) if isinstance(x,torch.Tensor) and x._is_zerotensor() else x
    def kernel(keyset,*args,**kwargs):
        if not view:
            named=dict(zip((a.name for a in op._schema.arguments),args),**kwargs)
            for n in mutable:
                if any(isinstance(x,torch.Tensor) and x._is_zerotensor() for x in tree_flatten(named.get(n))[0]):
                    raise RuntimeError("ZeroTensors are immutable. Please use the materialized zero tensor obtained using .clone() if you want a mutable tensor.")
            args,kwargs=tree_map_only(torch.Tensor,materialize,(args,kwargs))
        return op.redispatch(keyset&_ZERO_BELOW,*args,**kwargs)
    return kernel
def _zero_out(self,other,kind=None):
    # Either operand may arrive as a Python number (a wrapped scalar of the Tensor overload): it promotes as a scalar.
    from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND,elementwise_dtypes
    a,b=(x if isinstance(x,torch.Tensor) else None for x in (self,other))
    device=b.device if b is not None and (a is None or a.device.type=="cpu") else a.device
    dtype=elementwise_dtypes(self,other,type_promotion_kind=kind or ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT)[1]
    return torch.broadcast_shapes(*(x.shape for x in (a,b) if x is not None)),dtype,device
def _zero_tensor(x):
    return isinstance(x,torch.Tensor) and x._is_zerotensor()
def _zero_add(self,other,alpha=1):
    shape,dtype,device=_zero_out(self,other)
    self,other=(x if isinstance(x,torch.Tensor) else torch.scalar_tensor(x,dtype=dtype,device=device) for x in (self,other))
    if self._is_zerotensor() and other._is_zerotensor():return torch._efficientzerotensor(shape,dtype=dtype,device=device)
    res=torch.ops.aten._to_copy.default((other if self._is_zerotensor() else self).expand(shape),dtype=dtype,device=device)
    return res.mul(alpha) if self._is_zerotensor() and alpha!=1 else res
def _zero_sub(self,other,alpha=1):return _zero_add(self,other,-alpha)
def _zero_mul(self,other):
    shape,dtype,device=_zero_out(self,other);return torch._efficientzerotensor(shape,dtype=dtype,device=device)
def _zero_div(self,other):
    from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
    shape,dtype,device=_zero_out(self,other,ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT)
    def zero(x):return _zero_tensor(x) or (not isinstance(x,torch.Tensor) and x==0)
    if zero(other):return torch.full(shape,float("nan") if zero(self) else float("inf"),dtype=dtype,device=device)
    return torch._efficientzerotensor(shape,dtype=dtype,device=device)


def _distinct(function,name):
    """A copy with its own code object, so each variant has its own Dynamo cache."""
    code=function.__code__.replace(co_name=name)
    return types.FunctionType(code,function.__globals__,name,function.__defaults__,function.__closure__)


def _lowered(fn,*args):
    """Run a compiled transform below an active functorch level.

    A custom Function's jvp/backward runs inside the caller's torch.func level, where
    Dynamo cannot start (pytorch#128711). Functorch runs Function.forward by unwrapping
    for its level and lowering; do the same here, then rewrap the results at that level."""
    from torch.utils._pytree import tree_map_only
    # A backward under torch.func.vjp runs after its level exited; its saved tensors are dead
    # wrappers, which eager ops treat as their values. Give Dynamo, and a custom Function's
    # transform inside the region (energetic_pbl._PotentialEnergy), those values.
    args=tree_map_only(torch.Tensor,_torch_compat.alive,args)
    if not ENABLED:return fn(*args)
    interpreter=_torch_compat.functorch_interpreter()
    if interpreter is None:return fn(*args)
    level=interpreter.level()
    unwrapped=tree_map_only(torch.Tensor,lambda x:_torch_compat.unwrap_for_grad(x,level),args)
    with _torch_compat.temporarily_pop_interpreter_stack():
        # Dynamo cannot convert functorch view tensors at entry; own those views.
        # Clone below the level, or the copies would be wrapped at it again.
        out=fn(*tree_map_only(torch.Tensor,lambda x:x.clone() if x._is_view() else x,unwrapped))
    return tree_map_only(torch.Tensor,lambda x:_torch_compat.wrap_for_grad(x,level),out)


def _counted(compiled,variant):
    from torch._inductor import metrics
    def call(*args):
        global kernel_calls
        before=metrics.generated_kernel_count
        out=compiled(*args)
        if metrics.generated_kernel_count!=before:kernels_per_call[variant]=metrics.generated_kernel_count-before
        kernel_calls+=kernels_per_call.get(variant,0)
        return out
    return call


def _stackable(obj):
    """A same-shape, same-dtype tensor list, carried as one stacked tensor across a region boundary.

    Each list then enters the compiled graph as one input, so aliasing among its elements (shared
    zero planes) cannot specialize guards. stack/unbind copy values."""
    if not isinstance(obj,list) or len(obj)<2 or not isinstance(obj[0],torch.Tensor):return False
    shape,dtype=obj[0].shape,obj[0].dtype
    for x in obj:
        if not isinstance(x,torch.Tensor) or x.shape!=shape or x.dtype!=dtype:return False
    return True


class _Layers(list):
    """A layer list returned by a region; it remembers its stacked source and members, so the same
    unmodified list passes to the next region without unbind/stack copies (same values)."""
    __slots__=("stacked","members")


# Transforms and torch's pytree see a _Layers list as a plain list.
torch.utils._pytree.register_pytree_node(_Layers,lambda x:(list(x),None),lambda xs,_:list(xs))


# Region values are dicts, lists and tuples of tensors. A specialized flatten keeps the leaf order of
# torch's pytree (dict insertion order, sequences in order; stackable lists as one stacked leaf) and
# returns a nested-tuple spec, which hashes in C: the generic TreeSpec hash dominated region calls.
def _flatten(obj,leaves):
    if isinstance(obj,torch.Tensor):leaves.append(obj);return 0
    if isinstance(obj,_Layers) and len(obj)==len(obj.members) and all(a is b for a,b in zip(obj,obj.members)):
        leaves.append(obj.stacked);return 1
    if _stackable(obj):leaves.append(torch.stack(obj));return 1
    if isinstance(obj,dict):return ("d",*[(k,_flatten(v,leaves)) for k,v in obj.items()])
    if isinstance(obj,(list,tuple)):return ("l" if isinstance(obj,list) else "t",*[_flatten(x,leaves) for x in obj])
    raise TypeError("Region values must be a pytree of tensors")


def _unflatten(spec,leaves,remember=False,stacked_lists=False):
    """Inverse of _flatten over an iterator of leaves; stacked leaves return as lists, which
    remember their stacked source when remember is set (the runtime path, never inside traces).
    With stacked_lists they return as the stacked tensor itself (a stack_outputs region)."""
    if type(spec) is int:
        if spec==0:return next(leaves)
        stacked=next(leaves)
        if stacked_lists:return stacked
        if not remember:return list(stacked.unbind(0))
        layers=_Layers(stacked.unbind(0));layers.stacked=stacked;layers.members=tuple(layers)
        return layers
    if spec[0]=="d":return {k:_unflatten(x,leaves,remember,stacked_lists) for k,x in spec[1:]}
    values=[_unflatten(x,leaves,remember,stacked_lists) for x in spec[1:]]
    return values if spec[0]=="l" else tuple(values)


def _stack_lists(obj):
    """obj with each stackable list stacked, as _flatten stacks it: a stack_outputs body run inline."""
    if _stackable(obj):return torch.stack(obj)
    if isinstance(obj,dict):return {k:_stack_lists(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        values=[_stack_lists(x) for x in obj]
        return values if isinstance(obj,list) else tuple(values)
    return obj


def _tensors(obj):
    """The tensors of nested argument tuples and lists, in order."""
    if isinstance(obj,torch.Tensor):return [obj]
    return [x for item in obj for x in _tensors(item)] if isinstance(obj,(list,tuple)) else []


def _flat(fn,static,spec,leaves):
    out=[];_flatten(fn(static,_unflatten(spec,iter(leaves))),out)
    return tuple(out)


def _owned(out,aliased):
    """Fresh owners for outputs that are input objects; a transform cannot unwrap those
    when the input belongs to an exited outer level. clone has an identity derivative.
    aliased holds those output positions, recorded by the eager first call (static per key)."""
    return tuple(x.clone() if i in aliased else x for i,x in enumerate(out))


def _owned_tree(obj,aliased,position=None):
    """_owned on an unflattened output: positions count leaves as _flatten does."""
    position=[0] if position is None else position
    if _stackable(obj):position[0]+=1;return obj
    if isinstance(obj,dict):return {k:_owned_tree(x,aliased,position) for k,x in obj.items()}
    if isinstance(obj,(list,tuple)):return type(obj)(_owned_tree(x,aliased,position) for x in obj)
    position[0]+=1
    return obj.clone() if position[0]-1 in aliased else obj


def _schema_metadata(leaves):
    return tuple((tuple(x.shape),x.dtype,x.device) for x in leaves)


class _Region:
    def __init__(self,fn,static_shapes=False):
        self.fn=fn;self.cache={};self.out_specs={};self.aliased={};self.variants=0;self.static_shapes=static_shapes

    def schema_key(self,static,spec,leaves):
        # New shape/dtype/device contracts must run eager validation before compilation.
        return (static,spec,_schema_metadata(leaves)) if self.static_shapes else (static,spec)

    def get(self,kind,key,build):
        calls[self.fn.__name__,kind]=calls.get((self.fn.__name__,kind),0)+1
        found=self.cache.get((kind,key))
        if found is None:
            found=build()
            if ENABLED:found=self._compiled(kind,key,found)
            self.cache[(kind,key)]=found
        return found

    def _compiled(self,kind,key,function):
        # The rank, dtype, device and contiguity of the arguments, and the layer count (axis -3,
        # which region bodies unroll in Python), select the compiled variant. Each variant has its
        # own code object and Dynamo cache, so batched, strided or other-nz callers do not spend
        # another layout's recompile limit; other sizes, such as compacted columns, stay dynamic.
        # Static-shape regions (fixed grids) key on full shapes and compile without symbolic sizes.
        # requires_grad and storage offsets (views) are guarded too, so they select variants as well.
        variants={};static=self.static_shapes
        def call(*args):
            values,structure=tree_flatten(args)
            if (kind=="pullback" and MODEL_DTYPE==torch.float32 and
                    self.fn.__module__=="mom6_torch.kappa_shear" and
                    self.fn.__name__ in ("_rino_coupled","_rino_pass","_projected") and values[0].device.type=="cuda"):
                # Compiling this transformed graph can exceed the host memory of a GPU worker.
                # Keep the same PyTorch VJP; only its compiler route is bypassed.
                eager_recompute_calls[self.fn.__name__]=eager_recompute_calls.get(self.fn.__name__,0)+1
                return function(*args)
            scalars=tuple(isinstance(x,torch.Tensor) and x.ndim==0 for x in values)
            # CPU scalar inputs create value-reading Dynamo guards. Restore their
            # public shapes inside the graph, including AD tangents and cotangents.
            buffers=tuple(x.reshape(1) if scalar else x for x,scalar in zip(values,scalars))
            layout=tuple((x.dtype,x.device,x.is_contiguous(),x.requires_grad,x.storage_offset(),tuple(x.shape)) if static else
                (x.ndim,x.dtype,x.device,x.is_contiguous(),x.requires_grad,x.storage_offset()!=0,
                 x.shape[-3] if x.ndim>=3 else None)
                for x in _tensors(args))
            compiled=variants.get(layout);first=compiled is None
            if first:
                index=self.variants;self.variants+=1
                def tensor_args(*flat):
                    restored=tuple(x.reshape(()) if scalar else x for x,scalar in zip(flat,scalars))
                    return function(*tree_unflatten(restored,structure))
                compiled=variants[layout]=_counted(torch.compile(_distinct(tensor_args,f"{self.fn.__name__}_{kind}_{index}"),
                    backend=_region_backend(self.fn,key[0]),fullgraph=True,dynamic=not static),(self.fn.__name__,kind,index,key[0]))
            if kind!="primal":return compiled(*buffers)
            global _PRIMAL
            previous,_PRIMAL=_PRIMAL,True
            try:
                if not first:return compiled(*buffers)
                # The compiling call: outputs that view inputs (a layer of a stacked input) are rebuilt by
                # as_strided, same values; AOT Autograd caches such a graph only without view replay,
                # which it reads when it builds the graph's wrappers.
                with torch._functorch.config.patch(view_replay_for_aliased_outputs=False):return compiled(*buffers)
            finally:_PRIMAL=previous
        return call

    def primal(self,static,spec,leaves):
        key=self.schema_key(static,spec,leaves)
        if key not in self.out_specs:
            # The first call per static key runs eagerly and records the output structure.
            out=[];self.out_specs[key]=_flatten(self.fn(static,_unflatten(spec,iter(leaves))),out)
            inputs={id(x) for x in leaves}
            self.aliased[key]=frozenset(i for i,x in enumerate(out) if id(x) in inputs)
            # Eager only establishes the schema; the compiled result is returned from the first call
            # on. Eager and compiled kernels can round differently on CUDA, so returning the eager
            # result would make the first forecast differ from later ones and would move compilation into it.
            if not ENABLED:return tuple(out)
        fn=self.fn
        return self.get("primal",key,lambda:lambda *values:_flat(fn,static,spec,values))(*leaves)

    def pullback(self,static,spec,wrt,used):
        fn=self.fn;slot={i:j for j,i in enumerate(wrt)};aliased=self.aliased[(static,spec)]
        def build():
            def pullback(leaves,cotangents):
                def selected(*values):
                    # A tuple comprehension, not list assignment: Dynamo would trace the index symbolically.
                    full=tuple(values[slot[i]] if i in slot else x for i,x in enumerate(leaves))
                    out=_owned(_flat(fn,static,spec,full),aliased)
                    return tuple(out[i] for i in used)
                _,pull=torch.func.vjp(selected,*(leaves[i] for i in wrt))
                return pull(tuple(cotangents))
            return pullback
        return self.get("pullback",(static,spec,wrt,used),build)

    def pushforward(self,static,spec,wrt,floating):
        fn=self.fn;slot={i:j for j,i in enumerate(wrt)};aliased=self.aliased[(static,spec)]
        def build():
            def pushforward(leaves,tangents):
                def selected(*values):
                    # A tuple comprehension, not list assignment: Dynamo would trace the index symbolically.
                    full=tuple(values[slot[i]] if i in slot else x for i,x in enumerate(leaves))
                    return _owned_tree(fn(static,_unflatten(spec,iter(full))),aliased)
                # Stack the output lists after the transform: torch 2.8 stack_jvp/cat_jvp build absent
                # tangents from concrete sizes() and would specialize the column count. Absent output
                # tangents are zeros either way.
                out=[];_flatten(torch.func.jvp(selected,tuple(leaves[i] for i in wrt),tuple(tangents))[1],out)
                return tuple(out[i] for i in floating)
            return pushforward
        return self.get("pushforward",(static,spec,wrt,floating),build)


def _primal(region,static,spec,leaves,aliases=False):
    # Outputs must be distinct owners: copy an unchanged input or a repeated output. With aliases (a
    # primal_region call that records nothing) an unchanged input returns as that input: the wrapper
    # returns the input object there anyway, so a copy would be a full-field clone that it discards.
    # A repeated output is still copied.
    global depth
    inputs={id(x) for x in leaves};seen=set();owned=[];depth+=1
    try:out=region.primal(static,spec,leaves)
    finally:depth-=1
    for x in out:
        if id(x) in seen or (id(x) in inputs and not aliases):x=x.clone()
        seen.add(id(x));owned.append(x)
    return tuple(owned)


def _distinct_owners(values):
    """One owner per position (clone has an identity derivative): autograd and the transforms may
    pass one tensor for several cotangents or tangents, which would specialize compiled guards."""
    seen=set();owned=[]
    for x in values:
        owned.append(x.clone() if id(x) in seen else x);seen.add(id(x))
    return tuple(owned)


class _Apply(torch.autograd.Function):
    generate_vmap_rule=True

    @staticmethod
    def forward(region,static,spec,*leaves):
        return _primal(region,static,spec,leaves)

    @staticmethod
    def setup_context(ctx,inputs,output):
        region,static,spec,*leaves=inputs
        ctx.region,ctx.static,ctx.spec=region,static,spec
        ctx.floating=tuple(i for i,x in enumerate(output) if x.is_floating_point())
        ctx.outputs=len(output)
        ctx.save_for_backward(*leaves);ctx.save_for_forward(*leaves)
        ctx.mark_non_differentiable(*(x for x in output if not x.is_floating_point()))
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx,*cotangents):
        leaves=ctx.saved_tensors
        wrt=tuple(i for i,x in enumerate(leaves) if x.is_floating_point() and ctx.needs_input_grad[3+i])
        used=tuple(i for i in ctx.floating if cotangents[i] is not None)
        grads=[None]*len(leaves)
        if wrt and used:
            values=_lowered(ctx.region.pullback(ctx.static,ctx.spec,wrt,used),leaves,
                _distinct_owners(cotangents[i] for i in used))
            for i,g in zip(wrt,values):grads[i]=g
        return (None,None,None,*grads)

    @staticmethod
    def jvp(ctx,_region,_static,_spec,*tangents):
        leaves=ctx.saved_tensors
        wrt=tuple(i for i,t in enumerate(tangents) if t is not None)
        result=[None]*ctx.outputs
        if wrt and ctx.floating:
            values=_lowered(ctx.region.pushforward(ctx.static,ctx.spec,wrt,ctx.floating),leaves,
                _distinct_owners(tangents[i] for i in wrt))
            for i,t in zip(ctx.floating,values):result[i]=t
        return tuple(result)


def _traced(leaves):
    """Whether these values belong to a fake, functional or proxy trace rather than real data."""
    return get_proxy_mode() is not None or any(isinstance(x,(FakeTensor,FunctionalTensor)) or
        torch._is_functional_tensor(x) for x in leaves)


def _recording(leaves):
    """Whether any AD transform or autograd records this call."""
    return (_torch_compat.functorch_active() or
            torch.is_grad_enabled() and any(x.requires_grad for x in leaves))


def region(fn=None,*,primal_only=False,static_shapes=None,stack_outputs=False):
    """Wrap fn(static, values) as a numerical region that saves only its inputs.

    primal_only=True compiles the primal only: whenever an AD transform or autograd records the
    call, the body runs inline, so both AD modes are exactly those of the plain code. Used for the
    dynamics components, where a region recompute changes VJP rounding and compiled
    pushforwards meet torch 2.8 ZeroTensor views with symbolic sizes. Their grids are fixed, so
    they also compile with static shapes: symbolic grid sizes add guards whose negations the torch
    2.8 FX-graph-cache reload cannot evaluate (TypeError: unary ~ on SymBool).
    static_shapes defaults to primal_only; a primal-only region of varying column counts passes False.
    stack_outputs=True returns each stackable output list as the boundary's stacked tensor, without
    an unbind: the body returns lists and the boundary stacks them after any derivative transform,
    because inside the pushforward's torch.func.jvp torch 2.8 stack_jvp builds absent tangents from
    concrete sizes and would specialize a dynamic column count."""
    if fn is None:return lambda fn:region(fn,primal_only=primal_only,static_shapes=static_shapes,
        stack_outputs=stack_outputs)
    state=_Region(fn,static_shapes=primal_only if static_shapes is None else static_shapes)
    inline=(lambda static,values:_stack_lists(fn(static,values))) if stack_outputs else fn
    def call(static,values,aliases=False):
        # Inside an enclosing torch.compile trace the body is traced inline; that compile owns fusion and AD.
        # Raw torch.autograd.forward_ad also runs the body inline: its single dual level cannot nest
        # the torch.func.jvp of the pushforward (a torch limitation; workaround, not a region path).
        if torch.compiler.is_compiling() or (_torch_compat.forward_ad_active() and
                not _torch_compat.functorch_active()):
            return inline(static,values)
        leaves=[];spec=_flatten(values,leaves)
        # Any other tracer (AOT/make_fx tracing an allow_in_graph custom Function's forward, export)
        # sees fake or functional tensors; that trace, too, owns the body.
        if _traced(leaves):return inline(static,values)
        if primal_only and _recording(leaves):return inline(static,values)
        # One owner per input position: repeated objects would specialize compiled guards.
        leaves=list(_distinct_owners(leaves))
        # Nothing can record a derivative: no grad-requiring input under grad mode, no forward-AD
        # level (handled above) and no torch.func transform. Then the autograd.Function is pure cost.
        if (not _torch_compat.functorch_active() and
                not (torch.is_grad_enabled() and any(x.requires_grad for x in leaves))):
            out=_primal(state,static,spec,leaves,aliases)
        else:out=_Apply.apply(state,static,spec,*leaves)
        return _unflatten(state.out_specs[state.schema_key(static,spec,leaves)],iter(out),remember=True,
            stacked_lists=stack_outputs)
    call.__wrapped__=fn;call.region=state
    return call


def checkpoint(fn,*args,**kwargs):
    """Exact reverse-mode recompute of fn: non-reentrant torch.utils.checkpoint.

    The autograd graph keeps its nodes and accumulation order; only saved tensors are dropped and
    recomputed in backward, so gradients are bitwise. The numerics use no RNG, and on CUDA the RNG
    state query would be a host read, so it is not stashed. torch.func transforms, raw forward AD
    and compile traces cannot carry saved-tensor hooks (a torch limitation; workaround): there,
    and without grad mode, fn runs directly, and its derivatives are those of fn itself. A region
    recompute under torch.func would change the VJP accumulation order and so its rounding."""
    if (not torch.is_grad_enabled() or torch.compiler.is_compiling() or
            _torch_compat.functorch_active() or _torch_compat.forward_ad_active()):
        return fn(*args,**kwargs)
    return torch.utils.checkpoint.checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False,**kwargs)


def checkpointed(fn):
    """fn with its reverse-mode saved storage recomputed in backward (see checkpoint)."""
    @functools.wraps(fn)
    def call(*args,**kwargs):return checkpoint(fn,*args,**kwargs)
    return call


class _Tensor:
    """Marks a tensor position in a primal_region call's static template."""
    def __repr__(self):return "<tensor>"


_TENSOR=_Tensor()


def primal_region(fn):
    """fn(*args, **kwargs) as a primal-only, static-shape region (see region): its tensor arguments
    are the values, every other argument is part of the static key. Non-tensor outputs are recorded
    per key and value shapes; a change raises. If the static arguments are unhashable, fn runs directly."""
    outputs={}
    def body(static,values):
        spec,template=static;it=iter(values)
        args,kwargs=tree_unflatten([next(it) if x is _TENSOR else x for x in template],spec)
        out,out_spec=tree_flatten(fn(*args,**kwargs))
        # The eager first call per key records the structure; traces of later calls skip the check.
        # An output that is an input tensor is recorded by its input position, so the wrapper returns
        # that input object (the plain function's aliasing) in place of the region's copy.
        if not torch.compiler.is_compiling():
            position={id(x):i for i,x in enumerate(values)}
            record=(out_spec,tuple((_TENSOR,position.get(id(x))) if isinstance(x,torch.Tensor) else x for x in out))
            # Output structure may depend on shapes (layer lists), as the compiled variants do.
            key=(static,_schema_metadata(values))
            if outputs.setdefault(key,record)!=record:raise RuntimeError("Region output structure changed")
        return tuple(x for x in out if isinstance(x,torch.Tensor))
    body.__name__=body.__qualname__=fn.__name__;body.__module__=fn.__module__   # the module selects FUSION
    call=region(body,primal_only=True)
    @functools.wraps(fn)
    def wrapper(*args,**kwargs):
        # Inside traces and whenever AD records, the plain function is what the region would run.
        if (torch.compiler.is_compiling() or _torch_compat.forward_ad_active() or
                _torch_compat.functorch_active() or get_proxy_mode() is not None):
            return fn(*args,**kwargs)
        leaves,spec=tree_flatten((args,kwargs))
        static=(spec,tuple(_TENSOR if isinstance(x,torch.Tensor) else x for x in leaves))
        try:hash(static)
        except TypeError:return fn(*args,**kwargs)
        values=tuple(x for x in leaves if isinstance(x,torch.Tensor))
        out=iter(call(static,values,aliases=True))
        out_spec,template=outputs[(static,_schema_metadata(values))];rebuilt=[]
        for x in template:
            if isinstance(x,tuple) and x[:1]==(_TENSOR,):
                y=next(out);x=y if x[1] is None else values[x[1]]
            rebuilt.append(x)
        return tree_unflatten(rebuilt,out_spec)
    return wrapper


def one_element(x,like):
    """Region controls as tensors, scalars as one-element tensors."""
    return torch.atleast_1d(torch.as_tensor(x,dtype=like.dtype,device=like.device))


def report():
    """Region counters, so a caller can confirm which paths ran compiled."""
    return dict(compiled=ENABLED,calls={"/".join(k):v for k,v in calls.items()},kernel_calls=kernel_calls,
        kernels_per_call={"/".join(map(str,k)):v for k,v in kernels_per_call.items()},
        eager_recompute_calls=dict(eager_recompute_calls))


if REPORT:
    import atexit,json
    atexit.register(lambda:open(REPORT,"w").write(json.dumps(report(),indent=1)+"\n"))

# MOM6_COMPILE_CACHE=<file>: a portable pre-warmed compile cache (torch mega-cache: Inductor and AOT
# Autograd artifacts). An existing file is loaded into the local caches at import. Without one, the
# artifacts this process generates are written at exit; the file is never overwritten, because a
# later run records only its own new artifacts (delete the file to rebuild it). Dynamo still traces
# each region once per process.
CACHE=os.environ.get("MOM6_COMPILE_CACHE")
if ENABLED and CACHE:
    if os.path.exists(CACHE):
        with open(CACHE,"rb") as handle:torch.compiler.load_cache_artifacts(handle.read())
    else:
        import atexit
        def _save_cache():
            saved=torch.compiler.save_cache_artifacts()
            if saved is not None and saved[0]:
                with open(CACHE+".tmp","wb") as handle:handle.write(saved[0])
                os.replace(CACHE+".tmp",CACHE)
        atexit.register(_save_cache)
