# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exact-numerics policy for ``torch.compile`` over whole physics schemes.

Measured with captured coupled inputs:

* Inductor lowers ``x / c`` for a Python constant ``c`` to ``x * (1 / c)``, and
  ``x ** n`` for scalar ``n`` to multiplication chains (|n| >= 4, n <= -2) or to
  ``pow`` (n = -0.5); both differ from eager in the last bit.
* Inductor's vectorized CPU C++ code returned a wrong water-vapour tendency for
  the whole-scheme SATMEDMF graph (5184 of 140800 values, up to q/dt), while
  ``eager``, ``aot_eager`` and scalar CPU code (``cpp.simdlen = 1``) matched eager.
* Clang merged ``std::sin``/``std::cos`` of one argument into ``sincos`` and
  ``pow(10, x)`` into ``exp10`` in Inductor's CPU kernels, and Inductor lowers
  ``pow(2, x)`` to ``exp2``; each differs from eager by an ulp.
* CPU FP32 transcendental functions differ between ATen's vector path and scalar libm. The
  compiled 240km pressure projection differed at 1594 interface values. FP32
  CPU functions with measured mismatches retain ATen calls; FP64 and CUDA keep their existing lowering.
  This includes the three power overloads and the FP32 tanh backward tail. CPU FP64 tanh backward
  also keeps ATen's kernel, whose rounding depends on the wheel's build (FMA on linux-aarch64).
* MPS FP32 powers use native ATen too. Its scalar square/cube differ from multiplication
  chains, including in reciprocal-square-root backward. Native ``rsqrt`` also differs
  from Inductor's Metal intrinsic. Native MPS sums retain eager's accumulation order.
  Native MPS ``log1p`` and ``expm1`` preserve their dedicated evaluation; generic codegen uses
  ``log(1 + x)`` and ``exp(x) - 1``, losing small cloud-cover and radiative source terms.
  Native MPS ``log10`` also preserves the eager rounding of graupel number moments.
* Torch2.8's MPS ``any`` codegen can corrupt a fused strided producer by nesting independent
  reduction-index loops. A fused Boolean consumer can also receive a string dtype.
  Native ATen MPS ``any`` avoids both defects without changing the assertion or moving data to CPU.
* MPS masked concat branches can use untyped ``0.0`` padding for integer/Boolean values.
  Metal then rounds random words through FP32 or rejects Boolean consumers. Cast the padding
  to the computed branch's type; do not change the integer stream or force extra stores.
* Metal permits 31 separately bound buffers. A four-node fusion of recurrence assembly can
  still require 76 buffers. Bound MPS fusion by external reads plus all produced buffers,
  not only node count; this conservative estimate includes stores that codegen may remove.
  Static-shape regions can then retain useful fusion without a global four-node cap.
  Scalar backward addition chains can already exceed this limit before scheduling. Realize
  their existing operands before combining more than 30 distinct reads; addition order stays fixed.
  Pointwise concatenation can inline an equally large read set before scheduling. Use the original
  materialized concat lowering when its union exceeds 29 reads, reserving output and assertion buffers.
  Scheduling then bounds each kernel.
  Torch2.15 also copies CPU constants anew for each MPS read, after dependency accounting.
  Reuse each graph's immutable device constant; repeated reads must bind the same buffer.
* Torch 2.8's ``pointless_convert`` removes CPU FP64 -> FP32 -> FP64 chains,
  losing the required intermediate rounding between mixed-precision powers.
  TEMPO's sedimentation snow moment differed at 2128 values. Keep that rounding.
* Triton contracts ``a * b + c`` into FMA unless told not to; eager CUDA runs the two operations as separate
  kernels. Torch 2.8 left it to ``TRITON_DEFAULT_FP_FUSION=0``; torch 2.15 passes ``enable_fp_fusion`` to Triton
  in every kernel's ``triton_meta`` (``not config.emulate_precision_casts``, so True), which overrides the variable:
  the policy sets it False (``_no_fp_fusion``). Contracted kernels gave different bytes under neighbouring launch
  configurations, so coordinate-descent tuning changed GPU results between processes.
* Triton lowers an FP32 ``x / y`` to the approximate ``div.full``; eager CUDA divides with round-to-nearest. Compiled
  and eager forms of the dycore's physics energy conversion differed at a third of the values,
  and the difference grew to full amplitude in 30 coupled steps. The policy turns on
  ``eager_numerics.division_rounding`` (``div_rn``), after which both regions matched eager bitwise.
* The policy turns on Inductor's coordinate-descent tuning of Triton launch shapes: it changes only GPU
  launch configurations, not CPU code. Only a kernel slow enough to matter is tuned (``compile_cost``). Set
  ``TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=0`` before the first compile to turn it off.
* Inductor's in-place buffer reuse (``inplace_buffers``) gave wrong gradients for the RRTMGP SW
  two-stream solver (``radiation_group._sw_solve``): its compiled backward overwrote a saved
  activation that other saved views (``unbind`` of one buffer) still read. Compiled VJPs were off
  by up to 7 % on random inputs and by 1e7 relative in the coupled radiation entry, while the
  forward, the FX graphs run eagerly and each compiled graph on cloned inputs were exact
  (torch 2.8.0, CPU). Off in this policy; it changes where results are stored, not their values.
* Inductor decomposes ``aten._assert_async`` to nothing (torch 2.8 ``_inductor/decomposition.py``),
  and AOT tracing drops the one-argument form as dead code, so every finiteness, error-flag and
  bound check inside a compiled region is off: a NaN raises in eager but not in compiled code.
  By default the policy removes assertions, as on Torch 2.8. On Torch 2.15 those predicates otherwise
  add device reductions and realization costs (at 60 km, FP32, CUDA step graphs: 20,600 reductions and
  302 ms in the 10-step graph period). ``set_compiled_asserts(True)`` retains native side-effecting
  assertion calls and enters the cache key. Forecast execution selects this policy and restores the
  caller's setting afterward. The coupled interval driver checks the cycle state's finiteness outside
  compiled code instead (``cycle.run_coupled_interval``).
* Torch 2.15 hashes the complete supplied decomposition table in ``get_decomp_fn``.
  Its native operator handles cannot pickle, so otherwise reusable FX graphs bypass the cache.
  Capture the assertion/native-tanh choices in a serializable provider that rebuilds the same
  table. Its captured policy key and choices also apply to lazy backward compilation.
* Torch 2.15 lowers a one-dimension right pad on a non-CPU device as ``cat([x, fill])``
  (``lowering._pad_as_cat``). When ``x`` has another consumer the cat becomes a ``ConcatKernel``: ``x``
  is stored, then copied, and a separate kernel fills the pad. The 60 km dycore's level pads went
  from 188 to 715 kernels and +30 ms per step. The policy keeps torch 2.8's masked-load pad
  (``_keep_pad_lowering``); both store the same values.

CPU backward reductions use ATen's tensor sum so parameter gradients keep eager's
accumulation order and operand layout. Full backward reductions use it on CUDA too. Accumulating index puts and scatter adds use
functional ATen outputs: repeated-index gradients keep the native accumulation order,
and consumers depend on the completed accumulation rather than a mutable zero buffer.
CPU loop reshaping preserves manually installed allocation and mutation-order dependencies.
Torch 2.8 otherwise drops these edges and can schedule a backward write before allocation.
Floating zero additions/subtractions remain in the graph: Inductor's identity
removal otherwise changes +0 + -0 to -0 (four 60 km surface-w values).

CPU FP32 and FP64 forward sums also retain ATen's order and operand layout. In FP32 the PBL
negative-tracer recovery otherwise differs at six captured values, with later
differences surviving in subnormal ice-number tracers. In FP64 Inductor's scalar CPU code adds
``torch.sum`` over a dimension in index order, while eager ATen adds the vector lanes first (four
float64 values on arm64: ``(x0 + x2) + (x1 + x3)``); a recompiled variant can switch to the scalar
code. The SA-TKE negative-energy borrowing sum then gave 1 ulp of TKE in one x1.10242 column at
cycle 15 and a different 25-cycle state; Noah-MP soilwater ``rsat`` gave 1 ulp of
``runoff`` in one x1.163842 column.
CPU floating minimum/maximum also keep ATen and its operand layouts. On arm64 their vector bodies
and scalar tails choose different signed-zero operands. Scalar Inductor code otherwise changes
one carried Noah-MP canopy-evaporation zero at +354 h, despite matching every published field.
CPU FP32 clamp also keeps ATen: its vector body and scalar tail use different zero-tie rules.

With this policy the compiled PBL, NSST, sea-ice and surface-layer calls are
bitwise equal to eager on CPU. Install it before the first compilation. The
policy id and a hash of this file enter Inductor's FX-graph cache key, so graphs compiled under
different lowerings never share a cache entry, and a cache kept between runs never serves a graph
lowered by an earlier version of this file.

The policy and its state (the installed lowerings and patches, the compiled-region registry) are
process-wide module globals, and no lock guards them. Install the policy from one thread, before the first
compile of the process.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import logging
import math
import os
import re
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar

import torch
from mpas_pytorch import _torch_compat as torch_compat
from torch._inductor.custom_graph_pass import CustomGraphPass

from ufs_physics_common import compile_cost, cost_meter

POLICY_ID = "ufs-exact-numerics-v36"
# Every lowering and patch of the policy is in this file; its bytes key the compile cache.
POLICY_KEY = POLICY_ID + "+src." + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
Result = TypeVar("Result")
_log = logging.getLogger(__name__)

_installed = False
_pointwise_factory_installed = False
_compiled_asserts = False
# Graphs one compiled region may hold, scoped to its calls (the process-wide limit stays 8). The
# compaction capacity ladders give a region a static variant per rung: TEMPO's sedimentation tiers up
# to 24 per shape (48 with column chunks), convection 5 or 10, the shortwave daylit buffer up to 6.
REGION_RECOMPILE_LIMIT = 64
_compiled: dict[Callable[..., object] | tuple[Callable[..., object], str], Callable[..., object]] = {}
# The keys of _compiled that ``compiled`` filled with a region (the registered compiled forms stay: ``forget_regions``).
_made: set[Callable[..., object] | tuple[Callable[..., object], str]] = set()
_eager = contextvars.ContextVar("ufs_compile_policy_eager", default=False)


@contextlib.contextmanager
def eager_regions(enabled: bool = True) -> Iterator[None]:
    """Fill caches without compiling cold-step-only variants, including nested dycore regions.

    Region implementations must preserve their ownership contracts in eager mode too.
    The acoustic pack regions explicitly preserve their shared inputs for this reason.
    ``False`` pins normal execution during replay, even inside an outer eager scope.
    """
    token = _eager.set(enabled)
    try:
        with torch.compiler.set_stance("force_eager" if enabled else "default"):
            yield
    finally:
        _eager.reset(token)


def eager_regions_active() -> bool:
    return _eager.get()


# True while an orchestration region (``compiled(..., orchestration=True)``) runs or traces, outside its islands.
# A module global, not a context variable: Dynamo reads it while tracing and guards on it.
_orchestrating = False


def dispatcher(fn: Callable[..., Result]) -> Callable[..., Result]:
    """Mark an island dispatcher: Dynamo inlines it into a region it traces, but never compiles it as a frame.

    Inside an orchestration region Dynamo compiles every frame it enters; a dispatcher frame would compile
    one variant per island it dispatches (167 for SA-SAS at x1.10242) until the recompile limit.
    """
    torch._dynamo.eval_frame.skip_code(fn.__code__)
    return fn


@torch.compiler.disable
def _outside(call, args, kwargs):
    """``call(*args, **kwargs)`` outside the orchestration region (a graph break while it traces)."""
    global _orchestrating
    previous, _orchestrating = _orchestrating, False
    try:
        return call(*args, **kwargs)
    finally:
        _orchestrating = previous


@torch.compiler.disable
def _outside_island(fn, normalize_layouts, /, *args, **kwargs):
    # The island's region call leaves the orchestration itself (``_outside``).
    return compiled(fn, normalize_layouts=normalize_layouts)(*args, **kwargs)


@dispatcher
def island(fn: Callable[..., Result], args: tuple, kwargs: dict | None = None, *,
           normalize_layouts: bool) -> Result:
    """A scheme's compiled tensor island called from its orchestration code: ``compiled(fn)``.

    While a region traces, ``fn`` is inlined into it (``compiled``). Inside an orchestration region (tracing or
    running) the island runs outside it, through its own region: a graph break while the orchestration traces, so
    each island stays one region that its repeated calls reuse and only the code between islands joins the
    orchestration graphs.
    """
    kwargs = {} if kwargs is None else kwargs
    if _orchestrating:
        return _outside_island(fn, normalize_layouts, *args, **kwargs)
    return compiled(fn, normalize_layouts=normalize_layouts)(*args, **kwargs)


def orchestrating() -> bool:
    """True inside an orchestration region, outside its islands (``island`` then runs each island outside it)."""
    return _orchestrating


class _PolicyKey(CustomGraphPass):
    """No-op post-grad pass whose uuid separates cache entries by policy."""

    def __call__(self, graph: torch.fx.graph.Graph) -> None:
        return None

    def uuid(self) -> str:
        return POLICY_KEY + ("+asserts" if _compiled_asserts else "")


def _exact_div_prim(a, b):
    from torch._inductor import ir, lowering

    if all(lowering.is_boolean_type(x) or lowering.is_integer_type(x) for x in (a, b)):
        return lowering.truncdiv(a, b)
    # Eager CUDA divides by a Python-scalar divisor as a * (1/b), 1/b rounded once in the operand's math type
    # (div_true_kernel_cuda). A tensor divisor, and every CPU division, is a true division. FP16/BF16 (math in FP32,
    # result rounded to the operand type) are not covered.
    divisor = b.unwrap_view() if isinstance(b, ir.BaseView) else b  # a scalar is an (expanded) ir.Constant
    if (
        isinstance(divisor, ir.Constant)
        and a.get_device().type == "cuda"
        and divisor.dtype in (torch.float32, torch.float64)
    ):
        if divisor.value == 0:
            return lowering.mul(a, math.copysign(math.inf, divisor.value))
        if divisor.dtype == torch.float64:
            return lowering.mul(a, 1.0 / divisor.value)
        # Division in FP64 rounded to FP32 is the FP32 division: 53 >= 2 * 24 + 2 bits.
        return lowering.mul(a, _float32(1.0 / _float32(divisor.value)))
    return lowering.make_pointwise(lambda *args: lowering.ops.truediv(*args))(a, b)


def _float32(value: float) -> float:
    """``value`` rounded to the nearest FP32 number."""
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:  # beyond the FP32 range after rounding
        return math.copysign(math.inf, value)


def _typed_mps_integer_constants() -> None:
    """Keep int64 constants wide before Metal shifts, not only at the final store."""
    from torch._inductor.codegen.mps import MetalOverrides

    original = MetalOverrides.constant

    def constant(value, dtype):
        code = original(value, dtype)
        return f"static_cast<long>({code})" if dtype == torch.int64 else code

    MetalOverrides.constant = staticmethod(constant)


def _make_exact_pow(original):
    """Scalar exponents as eager ATen: x*x, x*x*x, sqrt, rsqrt, 1/x, 1/(x*x), else libm pow.

    Inductor otherwise expands integer exponents into multiplication chains and
    sends -0.5 to pow; both differ from eager in the last bit.
    """
    from torch._inductor import lowering

    native = {name: lowering.fallback_handler(getattr(torch.ops.aten.pow, name), add_to_fallback_set=False)
              for name in ("Tensor_Scalar", "Tensor_Tensor", "Scalar")}

    def exact_pow(a, b):
        tensor = b if isinstance(a, (int, float)) else a
        if (not isinstance(tensor, (int, float)) and tensor.get_device().type in ("cpu", "mps")
                and tensor.get_dtype() == torch.float32):
            overload = ("Scalar" if isinstance(a, (int, float)) else
                        "Tensor_Scalar" if isinstance(b, (int, float)) else "Tensor_Tensor")
            return native[overload](a, b)
        if isinstance(a, (int, float)) and not isinstance(a, bool) and not isinstance(b, (int, float)):
            if a != 1 and lowering.is_float_dtype(b.get_dtype()):
                return lowering.pow_native(float(a), b)  # not exp2 for a == 2
            return original(a, b)
        if (not isinstance(b, (int, float)) or isinstance(b, bool) or isinstance(a, (int, float))
                or not lowering.is_float_dtype(a.get_dtype())):
            return original(a, b)
        if b == 2:
            return lowering.mul(a, a)
        if b == 3:
            return lowering.mul(lowering.mul(a, a), a)
        if b == 0.5:
            return lowering.sqrt(a)
        if b == -0.5:
            return lowering.rsqrt(a)
        if b == -1:
            return lowering.reciprocal(a)
        if b == -2:
            return lowering.reciprocal(lowering.mul(a, a))
        if b in (0, 1):
            return original(a, b)
        return lowering.pow_native(a, float(b))

    return exact_pow


def _make_float32_unary(original, aten_op, *, device_type):
    """Keep measured ATen FP32 rounding differences scoped to one device."""
    from torch._inductor import lowering

    native = lowering.fallback_handler(aten_op, add_to_fallback_set=False)

    def exact_unary(x):
        if x.get_device().type == device_type and x.get_dtype() == torch.float32:
            return native(x)
        return original(x)

    return exact_unary


def _make_backward_sum(original):
    """Keep native backward sums and CPU/MPS forward sums, including operand layout."""
    from torch._inductor import lowering
    from torch._inductor.virtualized import V

    native = lowering.fallback_handler(torch.ops.aten.sum.default, add_to_fallback_set=False)
    native_dim = lowering.fallback_handler(torch.ops.aten.sum.dim_IntList, add_to_fallback_set=False)

    def exact_sum(x, axis=None, keepdims=False, *, dtype=None):
        rank = len(x.get_size())
        selected = (axis,) if isinstance(axis, int) else axis
        axes = tuple(range(rank)) if selected is None or selected == [] else tuple(a % rank for a in selected)
        device = x.get_device().type
        native_forward = ((device == "cpu" and x.get_dtype() in (torch.float32, torch.float64))
                          or (device == "mps" and x.get_dtype() == torch.float32))
        if (_backward_codegen[0] or native_forward) and lowering.is_float_dtype(x.get_dtype()):
            if device in ("cpu", "mps"):
                # ATen's reduction order also depends on strides. Inductor can otherwise
                # materialize a pointwise producer in a different layout than eager FX.
                x = lowering.constrain_to_fake_tensor(x, V.graph.current_node.args[0].meta["val"])
            if set(axes) == set(range(rank)):
                result = native(x, dtype=dtype)
                return lowering.view(result, [1] * rank) if keepdims else result
            if device in ("cpu", "mps"):
                return native_dim(x, list(axes), keepdims, dtype=dtype)
        return original(x, axis, keepdims, dtype=dtype)

    return exact_sum


def _make_mps_any(original, aten_op):
    """Avoid Torch2.8's strided any fusion and string-dtype reduction defects."""
    from torch._inductor import lowering

    native = lowering.fallback_handler(aten_op, add_to_fallback_set=False)

    def exact_any(x, dim=None, keepdim=False):
        if x.get_device().type == "mps":
            return native(x) if dim is None else native(x, dim, keepdim)
        return original(x, dim, keepdim)

    return exact_any


def _make_mps_integer_extreme(original, aten_op):
    """Keep native int64 extrema: Metal's partial-SIMD reduction can return zero."""
    from torch._inductor import lowering

    native = lowering.fallback_handler(aten_op, add_to_fallback_set=False)

    def exact(x, axis=None, keepdims=False, *, dtype=None):
        if x.get_device().type == "mps" and x.get_dtype() == torch.int64:
            axes = [] if axis is None else [axis] if isinstance(axis, int) else list(axis)
            return native(x, axes, keepdims)
        return original(x, axis, keepdims, dtype=dtype)

    return exact


def _keep_mps_mask_types() -> None:
    """Keep concat/padding values in the computed branch's Metal type."""
    from torch._inductor.codegen.mps import MetalOverrides, value_to_metal
    original = MetalOverrides.where

    def where(mask, value, other):
        # Keep the literal numeric until after Inductor's dtype propagation.
        # Only the emitted Metal conditional needs its explicit branch type.
        if isinstance(other, (bool, int, float)):
            return f"{mask} ? {value} : static_cast<decltype({value})>({value_to_metal(other)})"
        return original(mask, value, other)

    MetalOverrides.where = staticmethod(where)


def _functional_accumulate() -> None:
    """Use a functional ATen producer for repeated-index sums (torch 2.8).

    Generated CPU atomic adds change order between calls. IndexPutFallback also loses a
    read-after-write dependency in large graphs. Fusing consumers of scatter_add's mutable
    reduction buffer changed the actual TEMPO substep VJP by 26.6%. A functional result
    owns fresh storage, so consumers depend on the completed accumulation.
    ATen controls device determinism; this does not change the process-wide setting.
    """
    from torch._inductor import lowering

    native = lowering.fallback_handler(torch.ops.aten.index_put.default, add_to_fallback_set=False)
    original_impl = lowering.index_put_impl_

    def functional_fallback(target, indices, values, accumulate):
        result = native(target, indices, values, accumulate)
        return lowering.mutate_to(target, result)

    def implementation(target, indices, values, accumulate, check, may_realize=False):
        if accumulate:
            return functional_fallback(target, indices, values, accumulate)
        return original_impl(target, indices, values, accumulate, check, may_realize)

    lowering.index_put_fallback = functional_fallback
    lowering.index_put_impl_ = implementation
    for op in (torch.ops.aten.index_put.default, torch.ops.aten._unsafe_index_put.default):
        original = lowering.lowerings[op]

        def functional(target, indices, values, accumulate=False, _original=original):
            return native(target, indices, values, True) if accumulate else _original(target, indices, values, False)

        lowering.register_lowering(op, type_promotion_kind=None)(functional)

    scatter = lowering.fallback_handler(torch.ops.aten.scatter_add.default, add_to_fallback_set=False)

    def scatter_inplace(target, dim, index, source):
        return lowering.mutate_to(target, scatter(target, dim, index, source))

    lowering.register_lowering(torch.ops.aten.scatter_add.default, type_promotion_kind=None)(scatter)
    lowering.register_lowering(torch.ops.aten.scatter_add_.default, type_promotion_kind=None)(scatter_inplace)


def _keep_separate_libm_calls() -> None:
    """Append -fmath-errno -fno-builtin-pow -fsigned-zeros to Inductor's C++ flags (CPU).

    With -fno-math-errno clang merges std::sin and std::cos of one argument into a
    sincos call that can differ from the separate calls eager makes by one ulp
    (measured in GWD mountain blocking on macOS arm64), and rewrites pow(10, x)
    into exp10(x) (Noah-MP czil). Inductor's -fno-signed-zeros turned -0.0 into
    +0.0 in Noah-MP etran. Triton ignores these flags.
    """
    from torch._inductor import cpp_builder

    original = cpp_builder._get_optimization_cflags

    extra = ["fmath-errno", "fno-builtin-pow", "fsigned-zeros"]

    def optimization_cflags(*args, **kwargs):
        cflags, ldflags = original(*args, **kwargs)
        return [*cflags, *extra], ldflags

    cpp_builder._get_optimization_cflags = optimization_cflags


def eager_cpu_math_is_libm() -> bool:
    """Whether eager CPU FP64 ``exp`` gives the platform libm result for every element.

    torch's macOS arm64 wheels build ATen with SLEEF (``AT_BUILD_ARM_VEC256_WITH_SLEEF``); from torch 2.15 its
    FP64 NEON kernels then evaluate exp, log and pow in vector lanes with SLEEF (within 1 ulp) and pow's last
    ``n mod 4`` elements with libm, so results depend on position. The Fortran reference calls libm. The
    validation build omits that define; this probe tells the two apart.
    """
    import math

    points = [-10.0 + 20.0 * i / 4095 for i in range(4096)]
    expected = torch.tensor([math.exp(v) for v in points], dtype=torch.float64)
    return torch.equal(torch.exp(torch.tensor(points, dtype=torch.float64)), expected)


def _vector_math_as_eager() -> None:
    """Compiled CPU kernels evaluate transcendental functions as eager does.

    Inductor's NEON ISA adds ``AT_BUILD_ARM_VEC256_WITH_SLEEF`` to every compiled kernel whatever ATen was built
    with. Under a libm build of ATen (``eager_cpu_math_is_libm``) the define is dropped, so the ``at::vec``
    functions in compiled kernels call libm per element, as eager does.
    """
    from torch._inductor import cpu_vec_isa

    if eager_cpu_math_is_libm():
        cpu_vec_isa.VecNEON._macro = [m for m in cpu_vec_isa.VecNEON._macro if m != "AT_BUILD_ARM_VEC256_WITH_SLEEF"]


def _no_cpu_outer_loop_fusion() -> None:
    """Turn off Inductor's CPU outer-loop fusion (torch 2.8.0), whose local buffers can be undersized.

    A compiled-reverse coupling test (x1.10242, column chunk 2561) aborted on heap corruption: the
    generated backward kernel allocated ``make_unique<double []>(1)`` for an outer-loop local buffer and
    wrote it at ``[x1]`` for x1 in 0..52 (the size is sliced from the global layout with a negative
    offset). Without outer-loop fusion every node keeps its global buffer; the arithmetic is unchanged.
    Triton (CUDA) does not use this path.
    """
    from torch._inductor.codegen import cpp

    cpp.CppScheduling.can_fuse_vertical_outer_loop = lambda self, node1, node2: False


def _mps_symbolic_slots(*nodes) -> int:
    """Bound from above the ``constant long&`` slots a Metal kernel binds for symbolic sizes; 0 for static shapes.

    A dynamic kernel binds each symbolic stride or offset (``ks0``) and each symbolic iteration length
    (``xnumel``) beside its buffers. The radiation band regions mark the column dimension dynamic: one fused
    kernel bound 6 outputs, 23 inputs, ``ks0`` and ``xnumel``, which the buffer count did not see."""
    import sympy
    from torch._inductor.dependencies import MemoryDep

    symbolic = set()
    for node in nodes:
        for dep in (*node.read_writes.reads, *node.read_writes.writes):
            if isinstance(dep, MemoryDep):
                ones = dict.fromkeys(dep.var_names, 1)
                symbolic.update(term.subs(ones) for term in sympy.Add.make_args(sympy.expand(dep.index)))
                symbolic.update(dep.size)
        symbolic.update(node.group[1])
    return sum(1 for expr in symbolic if getattr(expr, "free_symbols", None))


def _make_mps_bounded_fusion(original):
    """Conservatively bound Metal kernel arguments (buffers and symbolic sizes) before nodes fuse."""
    @functools.wraps(original)
    def can_fuse(self, node1, node2, *args, **kwargs):  # torch 2.15 adds can_reorder, check_cycle, ...
        device = node1.get_device()
        if device is not None and device.type == "mps":
            writes = set(node1.get_buffer_names()) | set(node2.get_buffer_names())
            reads = {dep.name for node in (node1, node2) for dep in node.read_writes.reads}
            # Indexed Metal kernels also bind one error buffer outside scheduler dependencies.
            if len(reads - writes) + len(writes) + _mps_symbolic_slots(node1, node2) > 30:
                return False
        return original(self, node1, node2, *args, **kwargs)

    return can_fuse


# GPU devices whose Inductor kernels are Triton: the fusion, tiling and table rules measured on CUDA apply to Intel
# XPU too. Without them the Intel Triton backend failed to compile a TEMPO reduction fused with its rates and a
# 2-D overflow-grid tile at 60 and 24 km ("PassManager::run failed").
_GPU_TRITON = ("cuda", "xpu")


def _make_cuda_reduction_fusion(original):
    """On CUDA and XPU, keep pointwise work over a reduction's whole (rows x reduced) range out of the reduction's kernel.

    Inductor fuses such nodes into the reduction loop when the sizes match, so a long pointwise computation that
    only shares the iteration space runs inside a per-row reduction kernel: TEMPO's microphysics rates beside the
    column ``any`` of their supersaturation ran at 77-94 GB/s, 25 ms per 60 km step on one GPU,
    where the same rates as pointwise kernels run at 0.7-1.5 TB/s. The reduction reads the buffers it needs. Values
    do not change: Triton contracts no multiply-adds under this policy (``_no_fp_fusion``).
    """
    @functools.wraps(original)
    def can_fuse(self, node1, node2, *args, **kwargs):  # torch 2.15 adds can_reorder, check_cycle, ...
        device = node1.get_device()
        if device is not None and device.type in _GPU_TRITON and node1.is_reduction() != node2.is_reduction():
            reduction, pointwise = (node1, node2) if node1.is_reduction() else (node2, node1)
            groups = getattr(reduction, "group", None), getattr(pointwise, "group", None)
            if all(isinstance(group, tuple) and len(group) == 2 and len(group[1]) == 2 for group in groups):
                (numel, rnumel), (pnumel, prnumel) = groups[0][1], groups[1][1]
                if rnumel != 1 and prnumel == 1 and pnumel == numel * rnumel:
                    return False
        return original(self, node1, node2, *args, **kwargs)

    return can_fuse


def _make_mps_bounded_add(original):
    """Keep ordered lazy addition chains within one Metal argument table."""
    @functools.wraps(original)
    def add(a, b, **kwargs):
        from torch._inductor.ir import TensorBox

        if isinstance(a, TensorBox) and isinstance(b, TensorBox) and a.get_device().type == "mps":
            reads = (set(a.get_read_names()), set(b.get_read_names()))
            # The output and an error buffer take two of Metal's 31 slots, as in pointwise_cat.
            if len(reads[0] | reads[1]) > 29:
                for value, names in zip((a, b), reads, strict=True):
                    if len(names) > 1:
                        value.realize()
        return original(a, b, **kwargs)

    return add


def _make_mps_constant_names(original):
    """Copy a graph's immutable CPU constant to MPS once, not once per band read."""
    @functools.wraps(original)
    def constant_name(self, name, device_override):
        if device_override is None or device_override.type != "mps":
            return original(self, name, device_override)
        device = torch.device("mps", device_override.index or 0)
        cache = self.__dict__.setdefault("_ufs_mps_constant_names", {})
        key = name, device
        if key not in cache:
            cache[key] = original(self, name, device)
        return cache[key]

    return constant_name


def _make_mps_bounded_pointwise_cat(original):
    """Keep an inlined level assembly within Metal's buffer argument table."""
    @functools.wraps(original)
    def pointwise_cat(inputs, dim=0):
        if inputs and inputs[0].get_device().type == "mps":
            reads = set().union(*(value.get_read_names() for value in inputs))
            if len(reads) > 29:
                from torch._inductor.ir import ConcatKernel, TensorBox

                return TensorBox(ConcatKernel.create(inputs, dim))
        return original(inputs, dim)

    return pointwise_cat


def _per_kernel_metal_headers() -> None:
    """Give each Metal kernel its own header set.

    Torch 2.15 declares ``MetalKernel.headers`` on the class, and kernels add to it in place. After the first
    bounds-checked (indexed) load of a process, every later kernel included ``error.h`` and bound an unused
    ``error_buf``; a kernel at Metal's 31 slots then failed to compile, but only after an earlier check had
    compiled an indexed load (for example the radiation band regions and the PBL recurrence)."""
    from torch._inductor.codegen.mps import MetalKernel
    from torch.utils._ordered_set import OrderedSet

    original = MetalKernel.__init__

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.headers = OrderedSet(["utils"])

    MetalKernel.__init__ = __init__


def _bitset_fusion_cycle_check() -> None:
    """Inductor's ``Scheduler.will_fusion_create_cycle`` with the same answer, over bit sets (compile time only).

    torch 2.15 walks from the fused nodes among the ancestors of node1 and node2: through each fused node whose
    operations are not all such ancestors, to the fused nodes of its other ancestors; there is a cycle when one of them
    has an operation of node1 or node2 among its ancestors. It expands the ancestors of every fused node it visits
    again, name by name, so one check costs the sum of their sizes, a third of the compile time of the Noah-MP region
    under grad. This form walks the same fused nodes with each name expanded once per check, and holds each node's
    ancestors and operations as bits of one Python int (bit i: the i-th name this scheduler met), built once per node
    and rebuilt when its ancestors set is replaced or changes size (ForeachKernelSchedulerNode's constructor updates
    an older node's set in place). The answer is the same boolean, so the fusions and the kernels are the same."""
    from collections import deque
    from itertools import compress, repeat

    from torch._inductor import scheduler

    original = scheduler.Scheduler.will_fusion_create_cycle
    fused_type = scheduler.FusedSchedulerNode
    digits, flags_of = bytes.maketrans(b"\0\1", b"01"), bytes.maketrans(b"01", b"\0\1")

    @functools.wraps(original)
    def will_fusion_create_cycle(self, node1, node2):
        cache = self.__dict__.get("_bitset_cycle_check")
        if cache is None:
            cache = self._bitset_cycle_check = ({}, [], {})
        index, order, by_node = cache  # name -> bit, bit -> name, node -> its sets and their bits

        def bits(names):
            for name in names:
                if name not in index:
                    index[name] = len(order)
                    order.append(name)
            if not names:
                return 0
            flags = bytearray(len(order))
            deque(map(flags.__setitem__, map(index.__getitem__, names), repeat(1)), maxlen=0)
            return int(flags.translate(digits)[::-1], 2)

        def sets(node):
            operations, ancestors = node.get_operation_names(), node.ancestors
            entry = by_node.get(node)
            if (entry is None or entry[0] is not operations or entry[1] is not ancestors
                    or entry[2] != (len(operations), len(ancestors))):
                entry = by_node[node] = (operations, ancestors, (len(operations), len(ancestors)), bits(operations),
                                         bits(ancestors))
            return entry[3], entry[4]

        def names_of(found):
            return compress(order, bin(found)[:1:-1].encode().translate(flags_of))

        operations1, ancestors1 = sets(node1)
        operations2, ancestors2 = sets(node2)
        combined_names = operations1 | operations2
        combined_ancestors = (ancestors1 | ancestors2) & ~combined_names
        name_to_fused = self.name_to_fused_node
        seen = frontier = combined_ancestors
        visited = set()
        while frontier:
            pending = set(map(name_to_fused.__getitem__, names_of(frontier)))
            frontier = 0
            for node in pending:
                if node in visited or not isinstance(node, fused_type):
                    continue
                visited.add(node)
                operations, ancestors = sets(node)
                if not operations & ~combined_ancestors:
                    continue  # its operations add no path (the cases in torch's comment)
                if ancestors & combined_names:
                    scheduler.WhyNoFuse(node1, node2)("will create cycle")
                    return True
                new = ancestors & ~seen
                seen |= new
                frontier |= new
        return False

    scheduler.Scheduler.will_fusion_create_cycle = will_fusion_create_cycle


def _bound_mps_fusion() -> None:
    from torch._inductor import graph, lowering, scheduler

    _per_kernel_metal_headers()

    graph.GraphLowering.constant_name = _make_mps_constant_names(graph.GraphLowering.constant_name)
    scheduler.Scheduler.can_fuse = _make_mps_bounded_fusion(scheduler.Scheduler.can_fuse)
    lowering.pointwise_cat = _make_mps_bounded_pointwise_cat(lowering.pointwise_cat)
    lowering.add = _make_mps_bounded_add(lowering.add)
    for op in (torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar):
        lowering.lowerings[op] = _make_mps_bounded_add(lowering.lowerings[op])
    scheduler.Scheduler.can_fuse = _make_cuda_reduction_fusion(scheduler.Scheduler.can_fuse)


def _make_cpu_clamp(original, bound_wins, aten_op):
    """CPU FP64 clamp keeps its argument on ties; FP32 preserves native vector/tail rules.

    Inductor lowers clamp_min/clamp_max to maximum/minimum, where the bound wins
    the tie (+0.0). NaN arguments pass through both forms. CUDA keeps Inductor's
    lowering until its own eager tie rule is measured.
    """
    from torch._inductor import lowering
    from torch._inductor.virtualized import V

    native = lowering.fallback_handler(aten_op, add_to_fallback_set=False)

    def clamp(a, bound):
        if (not isinstance(bound, (int, float)) or isinstance(bound, bool)
                or a.get_device().type != "cpu" or not lowering.is_float_dtype(a.get_dtype())):
            return original(a, bound)
        if a.get_dtype() == torch.float32:
            a = lowering.constrain_to_fake_tensor(a, V.graph.current_node.args[0].meta["val"])
            return native(a, bound)
        def fn(x):
            limit = lowering.ops.constant(bound, a.get_dtype())
            beyond = bound_wins(x, limit)
            return lowering.ops.where(beyond, limit, x)
        return lowering.make_pointwise(fn)(a)

    return clamp


def _make_cpu_minmax(original, aten_op):
    """Preserve native floating signed-zero ties, including vector/scalar layout boundaries."""
    from torch._inductor import lowering
    from torch._inductor.virtualized import V

    native = lowering.fallback_handler(aten_op, add_to_fallback_set=False)

    def exact(a, b):
        if a.get_device().type == "cpu" and a.get_dtype() in (torch.float32, torch.float64):
            a = lowering.constrain_to_fake_tensor(a, V.graph.current_node.args[0].meta["val"])
            b = lowering.constrain_to_fake_tensor(b, V.graph.current_node.args[1].meta["val"])
            return native(a, b)
        return original(a, b)

    return exact


_NUMERIC_INDEX = re.compile(r"^[0-9\s+\-*/()]+$")


def _no_fp_fusion() -> None:
    """Triton contracts no multiply-adds (module docstring): every kernel's ``triton_meta`` says so."""
    from torch._inductor.codegen import triton

    original = triton.TritonKernel.triton_meta_common.__func__

    @functools.wraps(original)
    def triton_meta_common(cls):
        meta = original(cls)
        meta["enable_fp_fusion"] = False
        return meta

    triton.TritonKernel.triton_meta_common = classmethod(triton_meta_common)


def _tensor_constant_triton_index() -> None:
    """Make a constant Triton load/store index a tensor before ``tl.broadcast_to``.

    Inductor 2.8 tests only ``sympy.Integer`` for constant indices. A gather whose
    indirect index folds to a literal prints as e.g. ``1800 + 18*(9)`` and is passed
    to ``tl.broadcast_to``, which Triton rejects (whole-scheme SATMEDMF on CUDA).
    Only purely numeric index strings change; arithmetic on data is untouched.
    """
    import dataclasses

    from torch._inductor.codegen import triton

    original = triton.TritonKernel.indexing

    def indexing(self, *args, **kwargs):
        options = original(self, *args, **kwargs)
        text = getattr(options, "index_str", None)
        if not (isinstance(text, str) and text.startswith("tl.broadcast_to(") and text.endswith(")")):
            return options
        body = text[len("tl.broadcast_to("):-1]
        shape = options.expand_str
        if shape is None or not body.endswith(", " + shape):
            inner, _, shape = body.rpartition(", ")
        else:
            inner = body[:-len(", " + shape)]
        if not _NUMERIC_INDEX.match(inner):
            return options
        index_str = f"tl.full({shape}, {inner}, {self.index_dtype})"  # as Inductor's Integer branch
        return dataclasses.replace(options, index_str=index_str)

    triton.TritonKernel.indexing = indexing


_backward_codegen = [False]  # set while _policy_inner_compile generates a backward graph
_PERSISTENT_DECORATOR = "@triton_heuristics.persistent_reduction("
# Compile workers load kernel source with the parent's sys.path, so they can import this module.
_WIDE_DECORATOR = "@__import__('ufs_physics_common.compile_policy', fromlist=['_']).wide_persistent_reduction("


def _normalize_tiling_solutions() -> None:
    """Remove torch's non-evaluating Identity from integer tiling solutions (2.8).

    ``55 * Identity(3)`` reports constant/integer/number, but ``int`` raises
    ``Expected a number but got Mul``. Identity has no indexing semantics.
    Normalize before solving too: FloorDiv/ModularIndexing validation substitutes
    the solution back into the index expression. Keep all coalescing heuristics.
    A zero solution is no tile: the analyzer would divide the variable's range by it
    (ZeroDivisionError compiling the UGWP v1 ``ngw_solv2`` training graph on CUDA).
    """
    from torch._inductor import tiling_utils
    from torch.utils._sympy.functions import Identity

    original = tiling_utils.solve_for_tiling

    @functools.wraps(original)
    def solve(expr):
        expr = expr.replace(Identity, lambda value: value)
        result = original(expr)
        if result is None:
            return None
        result = result.replace(Identity, lambda value: value)
        return None if result == 0 else result

    tiling_utils.solve_for_tiling = solve


def _keep_signed_zero_operations() -> None:
    """Floating +/- zero are not identities: +0 + -0 is +0, not -0."""
    from torch._inductor.fx_passes import joint_graph

    original = joint_graph.remove_no_ops

    @functools.wraps(original)
    def remove(gm, zeros, ones):
        integer_zeros = type(zeros)(node for node in zeros
            if not (node.meta["val"].is_floating_point() or node.meta["val"].is_complex()))
        return original(gm, integer_zeros, ones)

    joint_graph.remove_no_ops = remove


def _keep_pad_lowering() -> None:
    """Lower ``constant_pad_nd`` as a masked load on every device, as torch 2.8 did (module docstring).

    ``constant_pad_nd`` calls ``_pad_as_cat`` by module name and keeps its own lowering when it returns None.
    """
    from torch._inductor import lowering

    lowering._pad_as_cat = lambda x, padding, fill_value: None


def _keep_cpu_narrowing_casts() -> None:
    """A CPU FP64 -> FP32 -> FP64 chain is rounding, not an AMP identity."""
    from torch._inductor.fx_passes import joint_graph

    found = False
    for entries in joint_graph.patterns.patterns.values():
        for entry in entries:
            if getattr(entry, "handler", None) is not joint_graph.pointless_convert:
                continue
            original = entry.extra_check

            def safe(match, original=original):
                value = match.kwargs["arg"].meta.get("val")
                if (isinstance(value, torch.Tensor) and value.device.type == "cpu"
                        and value.dtype == torch.float64 and match.kwargs["dtype1"] == torch.float32
                        and match.kwargs["dtype2"] == torch.float64):
                    return False
                return original(match)

            entry.extra_check = safe
            found = True
    if not found:
        raise RuntimeError("exact-numerics policy requires Inductor's conversion-chain pattern")


def _widen_reduction_configs(configs, size_hints, max_warps=32):
    """Give each persistent-reduction config at least two threads per block element.

    Triton 3.4 (sm_80) fails `TritonGPURemoveLayoutConversions` ("operand does not dominate
    this use") on large fused backward reductions whenever a block holds more than half an
    element per thread (SATMEDMF r=9 and SA-SAS deep r=55 kernels, every XBLOCK/num_warps
    pair checked); with at least two threads per element every checked layout compiled.
    """
    from torch._inductor.runtime.runtime_utils import next_power_of_2
    from torch._inductor.runtime.triton_heuristics import get_total_reduction_numel

    rblock = next_power_of_2(get_total_reduction_numel(size_hints))
    for cfg in configs:
        tile = 1
        for name in ("XBLOCK", "YBLOCK"):
            tile *= cfg.kwargs.get(name, 1)
        needed = next_power_of_2(-(-2 * tile * rblock // 32))
        cfg.num_warps = max(cfg.num_warps, min(needed, max_warps))
    return configs


def wide_persistent_reduction(size_hints, reduction_hint=False, triton_meta=None, filename=None,
                              inductor_meta=None):
    """Inductor's persistent_reduction heuristic with _widen_reduction_configs applied to its configs."""
    from torch._inductor.runtime import triton_heuristics as heuristics

    inductor_meta = {} if inductor_meta is None else inductor_meta
    configs = heuristics.persistent_reduction(size_hints, reduction_hint, triton_meta, filename, inductor_meta,
                                              return_configs=True)
    if not isinstance(configs, list):  # combo kernels: torch returns their autotuner before return_configs
        return configs
    return heuristics.cached_autotune(size_hints, _widen_reduction_configs(configs, size_hints),
                                      triton_meta=triton_meta, inductor_meta=inductor_meta, filename=filename,
                                      heuristic_type=heuristics.HeuristicType.PERSISTENT_REDUCTION)


def _route_backward_persistent_reductions() -> None:
    """While a backward graph is generated, persistent reductions use wide_persistent_reduction.

    The decorator is rewritten in the kernel source before Inductor embeds it in the wrapper,
    so FX-cache hits reuse the rewritten source. Forward kernels are unchanged.
    """
    from torch._inductor.codegen import triton

    original = triton.TritonScheduling.define_kernel

    def define_kernel(self, src_code, node_schedule, kernel):
        if _backward_codegen[0] and _PERSISTENT_DECORATOR in src_code:
            src_code = src_code.replace(_PERSISTENT_DECORATOR, _WIDE_DECORATOR)
        return original(self, src_code, node_schedule, kernel)

    triton.TritonScheduling.define_kernel = define_kernel


# Largest inlined expression tree (op calls, without CSE) a lowered Pointwise keeps before it is realized.
_INLINE_TREE_LIMIT = 2000


class _InlineTreeCounter:
    """Ops handler that counts every op call of a traced ``inner_fn`` (no CSE) and forwards it."""

    def __init__(self, parent):
        self._parent, self.count = parent, 0

    def __getattr__(self, name):
        method = getattr(self._parent, name)

        def counted(*args, **kwargs):
            self.count += 1
            return method(*args, **kwargs)

        return counted


def _realize_deep_inline_trees() -> None:
    """Count a Pointwise's inlined expression tree as large above ``_INLINE_TREE_LIMIT`` op calls, so it is realized.

    Inductor inlines an unrealized Pointwise into each consumer and traces the whole inlined tree again whenever it
    asks for reads, reduction splits, fusion or code. Its size guard (``has_large_inner_fn``; ``run_node`` realizes a
    lowered Pointwise above 100 ops) counts ops with CSE, so a chain that loads its previous value more than once
    (``x = where(m, g(x), x)`` in an unrolled loop) stays inlined while each trace grows exponentially with the chain.
    In the 60 km Noah-MP finish region (14,483 nodes) one rank's compile ran for over 40 min in ``reduce_any``'s
    reduction-split trace while the other ranks waited in the halo exchange. Here the guard also counts every op call
    (no CSE). Each node is checked when it is lowered, so every inlined tree stays at or below the limit and a count
    costs at most (loads x limit). A realized node is stored and loaded in its own dtype and Triton contracts no
    multiply-adds (``_no_fp_fusion``), so the arithmetic is unchanged; only the kernel split is.
    """
    from unittest.mock import patch

    from torch._inductor import ir
    from torch._inductor.virtualized import V

    original = ir.Pointwise.has_large_inner_fn

    @functools.wraps(original)
    def has_large_inner_fn(self, threshold=None):
        if original(self, threshold):
            return True
        tree = self.__dict__.get("_policy_inline_tree")
        if tree is None:
            counter = _InlineTreeCounter(V.MockHandler())
            with V.set_ops_handler(counter), patch.object(ir.FlexibleLayout, "allow_indexing", True):
                self.inner_fn(*self.inner_fn_args())
            tree = self.__dict__["_policy_inline_tree"] = counter.count
        return tree > _INLINE_TREE_LIMIT

    ir.Pointwise.has_large_inner_fn = has_large_inner_fn


def _nearest_reduction_ranges() -> None:
    """Find the reduction inputs' nearest reductions once per buffer, with Inductor's result.

    For a reduction to one value, Inductor's ``extract_input_node_reduction_ranges`` walks the input's ancestor buffers
    level by level until a level holds reductions; it returns their (size, reduction size) when all agree, else
    (None, None). Its seen-set lasts one level and ``get_reads`` traces each buffer's body again on every visit, so
    one walk costs about (graph depth x width) traces. In the 60 km Noah-MP finish region (14,484 nodes) one rank's
    compile did not finish in 40 min on XPU (also with ``_realize_deep_inline_trees``). The level that first holds a
    reduction is the shortest-path distance to the nearest reductions, so this computes each buffer's distance and
    nearest specs once per graph and keeps the original for the inputs it answers without a walk.
    """
    import weakref

    from torch._inductor import dependencies, ir
    from torch._inductor.virtualized import V
    from torch.utils._ordered_set import OrderedSet

    original = dependencies.extract_input_node_reduction_ranges
    memos: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    unreachable = (float("inf"), ())

    def read_names(reads):
        return OrderedSet(read.name for read in reads if isinstance(read, dependencies.MemoryDep))

    def nearest(name, memo):
        """(distance to the nearest reductions, their distinct (size, reduction size)) of buffer ``name``."""
        stack, active = [name], set()
        while stack:
            current = stack[-1]
            if current in memo:
                stack.pop()
                continue
            buffer = V.graph.try_get_buffer(current)
            op = None if buffer is None else buffer.get_defining_op()
            if op is None or isinstance(op, ir.ExternKernel):
                memo[current] = unreachable
            elif isinstance(op, ir.ComputedBuffer) and len(op.get_reduction_size()) > 0:
                memo[current] = (0, ((tuple(op.get_size()), tuple(op.get_reduction_size())),))
            else:
                children = memo.setdefault(("reads", current), tuple(read_names(op.get_reads())))
                pending = [child for child in children if child not in memo and child not in active]
                if pending:
                    active.add(current)
                    stack.extend(pending)
                    continue
                found = [memo[child] for child in children if child in memo]
                distance = min((d for d, _ in found), default=float("inf"))
                specs = []
                for d, child_specs in found:
                    specs += [spec for spec in child_specs if d == distance and spec not in specs]
                memo[current] = (distance + 1, tuple(specs)) if specs else unreachable
            active.discard(current)
            stack.pop()
        return memo[name]

    @functools.wraps(original)
    def extract_input_node_reduction_ranges(input_node):
        from unittest.mock import patch

        walked = []

        def probe():  # the original reaches its walk: stop it there, with no reads
            walked.append(True)
            return OrderedSet()

        with patch.object(input_node, "get_reads", probe):
            head = original(input_node)
        if not walked:  # realized input, or no loop body: the original's own answer
            return head
        memo = memos.setdefault(V.graph, {})
        found = [nearest(name, memo) for name in read_names(input_node.get_reads())]
        distance = min((d for d, _ in found), default=float("inf"))
        specs = []
        for d, level_specs in found:
            specs += [spec for spec in level_specs if d == distance and spec not in specs]
        if len(specs) != 1:
            return (None, None)
        return ([*specs[0][0]], [*specs[0][1]])

    dependencies.extract_input_node_reduction_ranges = extract_input_node_reduction_ranges
    ir.extract_input_node_reduction_ranges = extract_input_node_reduction_ranges


_ASSERT_OPS = (torch.ops.aten._assert_async.msg, torch.ops.aten._functional_assert_async.msg)
_ASSERT_DEFAULT_MESSAGE = "Expected Tensor with single nonzero value, but got zero"


def _keep_device_asserts() -> None:
    """Keep native device assertions as side-effecting ATen calls."""
    from torch._inductor import ir, lowering

    lowering.make_fallback(torch.ops.aten._assert_async.msg, override_decomp=True)
    original = ir.FallbackKernel.has_side_effects

    def has_side_effects(self):
        return getattr(self, "op_overload", None) is torch.ops.aten._assert_async.msg or original(self)

    ir.FallbackKernel.has_side_effects = has_side_effects


def set_compiled_asserts(enabled: bool) -> bool:
    """Select assertion retention before compilation; return the previous policy."""
    global _compiled_asserts
    if type(enabled) is not bool:
        raise TypeError("compiled asserts switch requires a bool")
    previous, _compiled_asserts = _compiled_asserts, enabled
    return previous


def _no_assertion(tensor, msg):
    """Default compiled policy omits assertions; forecast execution explicitly retains them."""
    return None


@dataclasses.dataclass(frozen=True)
class _DecompositionPolicy:
    """Capture the table's choices without serializing its native operator handles."""

    assertions: bool
    cpu_tanh_backward: bool
    policy_key: str = POLICY_KEY

    def __call__(self) -> dict:
        from torch._inductor.decomposition import select_decomp_table

        table = {**select_decomp_table(), **({op: _no_assertion for op in _ASSERT_OPS} if not self.assertions else {})}
        excluded = set(_ASSERT_OPS) if self.assertions else set()
        if self.cpu_tanh_backward:
            # Keep the native FP32 tail and the wheel's FP64 FMA behavior.
            excluded.add(torch.ops.aten.tanh_backward.default)
        return {op: fn for op, fn in table.items() if op not in excluded} if excluded else table


def _policy_decompositions(example_inputs=()) -> _DecompositionPolicy:
    return _DecompositionPolicy(_compiled_asserts,
        any(isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in (torch.float32, torch.float64)
            for x in example_inputs))


def _assert_messages(gm: torch.fx.GraphModule) -> int:
    """Give one-argument assertions eager's message so AOT retains their side effect."""
    if not _compiled_asserts:
        return 0
    count = 0
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target is torch_compat.assert_async and len(node.args) == 1:
            node.args = (*node.args, _ASSERT_DEFAULT_MESSAGE)
            count += 1
    if count:
        gm.recompile()
    return count


_FOLDED_MESSAGE_LIMIT = 240


def _fold_device_asserts(gm: torch.fx.GraphModule, example_inputs) -> int:
    """One assertion per graph on CUDA and XPU: the conjunction of the graph's predicates, at its end.

    Each retained assertion is a fallback kernel launch after its own predicate kernel. CUDA and XPU device assertions
    report no message, so the joined message loses nothing there and the predicates may fuse. Every predicate is still
    checked. CPU and MPS keep each assertion and its message: there the message names the failed check."""
    if not _compiled_asserts:
        return 0
    kinds = {x.device.type for x in example_inputs if isinstance(x, torch.Tensor)}
    if not kinds or not kinds <= {"cuda", "xpu"}:
        return 0
    nodes = [node for node in gm.graph.nodes
             if node.op == "call_function" and node.target is torch_compat.assert_async and len(node.args) == 2]
    if len(nodes) < 2:
        return 0
    output = next(node for node in gm.graph.nodes if node.op == "output")
    with gm.graph.inserting_before(output):
        combined = nodes[0].args[0]
        for node in nodes[1:]:
            combined = gm.graph.call_function(torch.logical_and, (combined, node.args[0]))
        message = "; ".join(dict.fromkeys(str(node.args[1]) for node in nodes))
        if len(message) > _FOLDED_MESSAGE_LIMIT:  # the XPU kernel refuses a message of 255 characters or more
            message = message[: _FOLDED_MESSAGE_LIMIT - 12] + " (and more)"
        gm.graph.call_function(torch_compat.assert_async, (combined, message))
    for node in nodes:
        gm.graph.erase_node(node)
    gm.recompile()
    return len(nodes)


_DRIVER_OOM_MESSAGES = ("Triton Error [CUDA]: out of memory", "CUDA driver error: out of memory")


def _reclaim_driver_autotune_oom(original):
    """Release unused Torch cache when CUDA needs memory outside its allocator, then retry once
    (autotune benchmarks and kernel launches).

    A spilling kernel's locals live in driver local memory, sized at its first launch for every
    resident thread (13.6 KB per thread measured at 60 km, about 3 GB on a large GPU). The caching
    allocator does not count it: after a radiation step it may hold most of the device as unused
    cache, and the launch (or an autotune benchmark) then fails with a driver out-of-memory error.
    A failed launch has not run, so one retry after the cache is released repeats nothing. Both launchers
    report the error: Triton's Python launcher ("Triton Error [CUDA]: out of memory") and Inductor's C++
    wrapper ("CUDA driver error: out of memory"). During a CUDA graph capture the error is raised as it is:
    releasing cache and launching again would act inside the capture.
    """
    @functools.wraps(original)
    def bench(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except RuntimeError as error:
            if (self.device_props.type != "cuda"
                    or not any(message in str(error) for message in _DRIVER_OOM_MESSAGES)
                    or torch.cuda.is_current_stream_capturing()):
                raise
            with torch.cuda.device(self.device_props.index):
                allocated = torch.cuda.memory_allocated()
                reserved = torch.cuda.memory_reserved()
                if reserved <= allocated:
                    raise
                free_before, _ = torch.cuda.mem_get_info()
                torch.cuda.empty_cache()
                free_after, _ = torch.cuda.mem_get_info()
                _log.warning("CUDA driver OOM in %s of %s: allocated=%d reserved=%d; "
                             "released unused cache, driver free=%d -> %d; retry once",
                             original.__name__, self.inductor_meta.get("kernel_name", "unknown"),
                             allocated, reserved, free_before, free_after)
                return original(self, *args, **kwargs)

    return bench


def _drop_unloadable_xpu_candidates(original):
    """Drop an XPU candidate config whose binary the Level Zero driver does not load, as Torch does under Triton's launcher.

    For a binary the driver rejects, Triton's own XPU launcher raises IntelGPUError, which ``_make_launcher`` counts
    as a failed candidate; the static XPU launcher raises a plain RuntimeError ("L0 runtime error: ..."), which ended
    the whole compile. Measured on Aurora (torch 2.15 XPU): one candidate (XBLOCK 32, 2 warps) of an FP64 persistent
    reduction in the convection region fails with ZE_RESULT_ERROR_INVALID_KERNEL_NAME under both launchers; its
    XBLOCK 1 and 8 candidates load. The other candidates are unchanged, and when none loads Torch raises as before.
    """
    @functools.wraps(original)
    def make_launcher(self, compile_result):
        try:
            return original(self, compile_result)
        except RuntimeError as error:
            if self.device_props.type != "xpu" or not str(error).startswith("L0 runtime error"):
                raise
            _log.warning("XPU driver did not load candidate %s of %s: %s; candidate dropped",
                         getattr(compile_result, "config", "unknown"),
                         self.inductor_meta.get("kernel_name", "unknown"), error)
            return None, error

    return make_launcher


def _benchmark_spilling_pointwise(original):
    """Measure pointwise candidates when Torch would reject every candidate for spills.

    Torch 2.8 returns infinity above its spill threshold, then selects the first candidate
    if every cost is infinite. TEMPO selected n_spills=1976 without measuring its
    n_spills=134 alternative. This driver metric includes local stack bytes / 4.
    Keep reduction configurations and their arithmetic unchanged.
    """
    from torch._inductor.runtime.hints import HeuristicType

    @functools.wraps(original)
    def benchmark(self, *args, **kwargs):
        threshold = self.inductor_meta.get("spill_threshold", 16)
        if (self.heuristic_type is not HeuristicType.POINTWISE or self.custom_kernel
                or not self.launchers or not all(x.n_spills > threshold for x in self.launchers)):
            return original(self, *args, **kwargs)
        had_threshold = "spill_threshold" in self.inductor_meta
        self.inductor_meta["spill_threshold"] = max(x.n_spills for x in self.launchers)
        try:
            timings = original(self, *args, **kwargs)
        finally:
            if had_threshold:
                self.inductor_meta["spill_threshold"] = threshold
            else:
                del self.inductor_meta["spill_threshold"]
        _log.warning("Measured all-spilling pointwise candidates for %s: %s",
                     self.inductor_meta.get("kernel_name", "unknown"),
                     [(str(x.config), x.n_spills, milliseconds) for x, milliseconds in timings.items()])
        return timings

    return benchmark


def _overflow_pointwise(original):
    """Do not enlarge Y tiles for a limit already handled by the overflow grid.

    Inductor's ``triton_config`` doubles YBLOCK while ``YBLOCK * 65535 < y`` (torch 2.8 and 2.15), even for
    Grid2DWithYZOverflow, whose grid already folds Y beyond 65535. At 60 km this created 64x1024 tiles and
    multi-minute native builds. Here torch's own pointwise heuristic proposes the candidate configs for Y capped
    at 65535 (``return_configs=True``); the autotuner and the generated grid keep the complete problem size.
    """
    from torch._inductor.runtime import triton_heuristics as heuristics
    from torch._inductor.runtime.hints import HeuristicType

    @functools.wraps(original)
    def pointwise(size_hints, triton_meta, tile_hint=None, filename=None,
                  min_elem_per_thread=0, inductor_meta=None, return_configs=False):
        meta = {} if inductor_meta is None else inductor_meta
        if (return_configs or len(size_hints) != 2 or meta.get("grid_type") != "Grid2DWithYZOverflow"
                or not 65535 < size_hints.get("y", 0) <= 65535**2
                or getattr(triton_meta.get("device"), "type", None) not in _GPU_TRITON):
            return original(size_hints, triton_meta, tile_hint, filename, min_elem_per_thread, inductor_meta,
                            return_configs=return_configs)
        configs = original({**size_hints, "y": 65535}, triton_meta, tile_hint, filename, min_elem_per_thread,
                           meta, return_configs=True)
        return heuristics.cached_autotune(
            size_hints, configs, triton_meta=triton_meta, inductor_meta=meta,
            heuristic_type=HeuristicType.POINTWISE, filename=filename)

    return pointwise


def _install_pointwise_factory() -> None:
    global _pointwise_factory_installed
    if not _pointwise_factory_installed:
        from torch._inductor.runtime import triton_heuristics

        triton_heuristics.pointwise = _overflow_pointwise(triton_heuristics.pointwise)
        _pointwise_factory_installed = True


def _policy_worker_compile_triton(load_kernel, extra_env, extra_config):
    # Torch's fresh compiler subprocess does not inherit parent monkeypatches.
    # This module-level callable survives the existing pool's pickle boundary.
    from torch._inductor.runtime.compile_tasks import _worker_compile_triton

    _install_pointwise_factory()
    return _worker_compile_triton(load_kernel, extra_env, extra_config)


def install_exact_numerics() -> None:
    """Make Inductor keep eager's arithmetic for the measured cases; idempotent.

    The shared release is 2.15.0. Replacements of 2.8-only bodies do not run.
    Unknown releases are rejected."""
    torch_compat.require_supported_torch()
    global _installed
    if _installed:
        return
    # Triton workers read this when they compile; it must precede the first compile.
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
    from torch._inductor import config, lowering

    if config.post_grad_custom_pre_pass is not None:
        raise RuntimeError("exact-numerics policy needs the free post_grad_custom_pre_pass slot")
    lowering.div_prim = _exact_div_prim  # aten.div/true_divide call it by module name
    # Lookups use overload keys; registering a packet would add an unused key.
    lowering.register_lowering([torch.ops.prims.div.default], broadcast=True)(_exact_div_prim)
    exact_pow = _make_exact_pow(lowering.pow)
    lowering.pow = exact_pow  # the original recurses through this module name
    pow_ops = torch.ops.aten.pow
    lowering.register_lowering([pow_ops.Tensor_Scalar, pow_ops.Tensor_Tensor, pow_ops.Scalar],
                               broadcast=True)(exact_pow)
    for name in ("exp", "log", "log10", "log1p", "expm1", "sin", "cos", "tan",
                 "asin", "acos", "atan", "tanh", "erf", "erfc"):
        aten_op = getattr(torch.ops.aten, name).default
        for op in (aten_op, getattr(torch.ops.prims, name).default):
            lowering.register_lowering([op])(
                _make_float32_unary(lowering.lowerings[op], aten_op, device_type="cpu"))
    for name in ("log10", "log1p", "expm1"):
        aten_op = getattr(torch.ops.aten, name).default
        for op in (aten_op, getattr(torch.ops.prims, name).default):
            lowering.register_lowering([op])(
                _make_float32_unary(lowering.lowerings[op], aten_op, device_type="mps"))
    aten_rsqrt = torch.ops.aten.rsqrt.default
    lowering.rsqrt = _make_float32_unary(lowering.rsqrt, aten_rsqrt, device_type="mps")
    lowering.register_lowering([aten_rsqrt, torch.ops.prims.rsqrt.default])(lowering.rsqrt)
    lowering.register_lowering([torch.ops.aten.tanh_backward.default])(
        lowering.fallback_handler(torch.ops.aten.tanh_backward.default, add_to_fallback_set=False))
    aten = torch.ops.aten
    lowering.register_lowering([aten.sum.default, aten.sum.dim_IntList, torch.ops.prims.sum.default])(
        _make_backward_sum(lowering.sum_))
    for op in (aten.any.default, aten.any.dim, aten.any.dims):
        lowering.register_lowering([op])(_make_mps_any(lowering.lowerings[op], op))
    for op in (aten.amin.default, aten.amax.default):
        lowering.register_lowering([op])(_make_mps_integer_extreme(lowering.lowerings[op], op))
    for name in ("minimum", "maximum"):
        aten_op = getattr(aten, name).default
        for op in (aten_op, getattr(torch.ops.prims, name).default):
            lowering.register_lowering([op])(_make_cpu_minmax(lowering.lowerings[op], aten_op))
    lowering.register_lowering([aten.clamp_min.default])(
        _make_cpu_clamp(lowering.maximum, lambda x, m: lowering.ops.lt(x, m), aten.clamp_min.default))
    lowering.register_lowering([aten.clamp_max.default])(
        _make_cpu_clamp(lowering.minimum, lambda x, m: lowering.ops.gt(x, m), aten.clamp_max.default))
    config.cpp.simdlen = 1
    config.inplace_buffers = False  # in-place reuse overwrote aliased saved views (module docstring)
    # Triton math as eager CUDA's (GPU kernels only; FP32 division by div_rn is set below): log from libdevice, and
    # libdevice without flush-to-zero. Without these, compiled physics
    # graphs differ from their eager forms.
    config.eager_numerics.use_pytorch_libdevice = True
    config.eager_numerics.disable_ftz = True
    # Triton launch shapes by coordinate descent (GPU kernels only; CPU code has no Triton launch). At 60 km FP32
    # the 10-step graph period fell 4.690 -> 4.526 s with equal digests. TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=0
    # turns it off.
    if "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING" not in os.environ:
        config.coordinate_descent_tuning = True
    compile_cost.tune_slow_kernels()
    compile_cost.cheap_fusion_search()
    # Loop reordering when two kernels fuse; Inductor reorders GPU nodes only (Scheduler.shared_data_after_reordering_loop
    # returns 0 for CPU nodes). At 60 km FP32 the 10-step graph period fell 3.279 -> 3.238 s with equal digests.
    # TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION=0 turns it off.
    if "TORCHINDUCTOR_LOOP_ORDERING_AFTER_FUSION" not in os.environ:
        config.loop_ordering_after_fusion = True
    # A region that calls a custom autograd.Function (TEMPO's _IceMassSum) keeps the AOTAutograd cache. Dynamo traces
    # the function's forward and backward into the region's graph, so both are in the key: an edited backward compiles
    # again. torch 2.15 bypasses the cache for such graphs by default, so each process traced and partitioned them
    # again.
    torch._functorch.config.autograd_cache_allow_custom_autograd_functions = True
    _tensor_constant_triton_index()
    _typed_mps_integer_constants()
    config.eager_numerics.division_rounding = True  # div_rn on CUDA, as eager (module docstring)
    _no_fp_fusion()
    _normalize_tiling_solutions()
    _keep_signed_zero_operations()
    _keep_pad_lowering()
    _keep_cpu_narrowing_casts()
    _route_backward_persistent_reductions()
    _keep_separate_libm_calls()
    _vector_math_as_eager()
    _bound_mps_fusion()
    _bitset_fusion_cycle_check()
    _keep_mps_mask_types()
    _no_cpu_outer_loop_fusion()
    _functional_accumulate()
    _keep_device_asserts()
    _realize_deep_inline_trees()
    _nearest_reduction_ranges()
    from torch._inductor import async_compile
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    _install_pointwise_factory()
    async_compile._worker_compile_triton = _policy_worker_compile_triton
    CachingAutotuner.bench = _reclaim_driver_autotune_oom(CachingAutotuner.bench)
    CachingAutotuner.run = _reclaim_driver_autotune_oom(CachingAutotuner.run)
    CachingAutotuner.benchmark_all_configs = _benchmark_spilling_pointwise(
        CachingAutotuner.benchmark_all_configs)
    CachingAutotuner._make_launcher = _drop_unloadable_xpu_candidates(CachingAutotuner._make_launcher)
    config.post_grad_custom_pre_pass = _PolicyKey()
    _installed = True


def _global_tables_as_device_constants(gm: torch.fx.GraphModule, example_inputs, target=None):
    """Turn CPU tensors lifted from module globals into constants on the graph's device.

    Dynamo lifts static NumPy tables (``G[...]._STATIC_*``) as CPU graph inputs; a
    CUDA graph then copies them host-to-device on every call, which syncs and
    blocks CUDA-graph capture. The tables are read-only, so one device copy made
    at compile time is equivalent. The original inputs stay in the signature,
    unused. ``target`` defaults to the single CUDA or XPU device of the other inputs.
    """
    if target is None:
        devices = {t.device for t in example_inputs if isinstance(t, torch.Tensor) and t.device.type in _GPU_TRITON}
        if len(devices) != 1:
            return 0
        target = next(iter(devices))
    count = 0
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    for node, value in zip(placeholders, example_inputs):
        grapharg = node.meta.get("grapharg")
        source = grapharg.source.name if grapharg is not None and grapharg.source is not None else ""
        if not (isinstance(value, torch.Tensor) and value.device.type == "cpu" and "G['" in source):
            continue
        name = f"_policy_global_table_{count}"
        gm.register_buffer(name, value.detach().clone().to(target))
        if hasattr(gm, "_param_name_to_source"):  # AOT dispatch maps every lifted buffer to a source
            from torch._dynamo.source import ConstantSource

            gm._param_name_to_source[name] = ConstantSource(name)
        with gm.graph.inserting_after(node):
            constant = gm.graph.get_attr(name)
        node.replace_all_uses_with(constant)
        count += 1
    if count:
        gm.recompile()
    return count


# Backward graphs only: one launch config per Triton kernel instead of runtime autotuning.
# Triton 3.4 (sm_80) fails `TritonGPURemoveLayoutConversions` ("operand #0 does not dominate
# this use") on some XBLOCK/num_warps configs of large fused backward reductions; Inductor
# precompiles every candidate config, so one bad config aborts the compile. With one config,
# wide_persistent_reduction gives it enough warps to compile, and the fixed layout keeps one
# summation order from run to run. CPU code ignores both.
_BACKWARD_CONFIG = {"triton.autotune_pointwise": False}


def _policy_inner_compile(gm, example_inputs, *, decomposition_policy, **kwargs):
    from torch._inductor import config
    from torch._inductor.compile_fx import compile_fx_inner

    # Torch 2.15 hashes get_decomp_fn, including unused entries of a supplied table.
    # Keep the same captured choices for cache reload and lazy backward compilation.
    kwargs["get_decomp_fn"] = decomposition_policy
    if kwargs.get("is_backward"):
        _backward_codegen[0] = True
        try:
            with config.patch(_BACKWARD_CONFIG):
                return compile_fx_inner(gm, example_inputs, **kwargs)
        finally:
            _backward_codegen[0] = False
    return compile_fx_inner(gm, example_inputs, **kwargs)


def _inductor_backend(gm, example_inputs):
    from torch._inductor.compile_fx import compile_fx

    _global_tables_as_device_constants(gm, example_inputs)
    _assert_messages(gm)
    _fold_device_asserts(gm, example_inputs)
    policy = _policy_decompositions(example_inputs)
    return compile_fx(gm, example_inputs,
                      inner_compile=functools.partial(_policy_inner_compile, decomposition_policy=policy),
                      decompositions=policy())


_PRODUCER_DIMS = "_dynamo_propagated_dynamic_indices"


def _drop_producer_dims(value) -> None:
    """Remove from the base of each view in ``value`` the dynamic dimensions that AOTAutograd (torch 2.15) puts on
    the outputs of a compiled graph (``_dynamo_propagated_dynamic_indices``, which Dynamo reads as
    ``maybe_mark_dynamic`` without a guard). A region's trace then depends on its arguments' own marks, not on
    whether their producer ran compiled. Without this a view's base differs with the producer's state: Inductor
    returns a fresh tensor (marked, so it becomes the base of the views a caller takes of it), while the eager
    first call returns a view of an unmarked base, so a region stored from one state would miss in the other. Marks on
    the arguments themselves are the same in either state and stay. Walks ``value`` as ``_canonical_layout`` does."""
    if isinstance(value, torch.Tensor):
        base = value._base
        if base is not None and hasattr(base, _PRODUCER_DIMS):
            delattr(base, _PRODUCER_DIMS)
    elif isinstance(value, dict):
        for item in value.values():
            _drop_producer_dims(item)
    elif isinstance(value, tuple) and not hasattr(value, "_fields"):
        for item in value:
            _drop_producer_dims(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            _drop_producer_dims(getattr(value, f.name))


def _keep_dynamic_dims(value: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out`` (a copy or alias of ``value``) with the dimensions ``value`` has marked dynamic."""
    for dim in getattr(value, "_dynamo_weak_dynamic_indices", ()):
        torch._dynamo.maybe_mark_dynamic(out, dim)
    return out


def _canonical_layout(value, seen: set[int]):
    """``value`` with each tensor contiguous and no tensor object twice (later occurrences are aliases).

    A scheme region takes the whole carried state, and Dynamo guards every tensor it passes through on
    strides and on object identity between inputs. The carry alternates layouts (a contiguous cold-start
    field, a strided view of qgrs after Noah-MP, a fresh field after a radiation step; two names bound
    to one object or not), so one region collected a variant per combination: apply_surface_layer
    reached torch's recompile limit after the first radiation step (x1.10242, 13 cycles), a hard error
    under fullgraph. Only views into a larger buffer are copied (their strides depend on the producer);
    a tensor that owns its whole storage keeps its layout, so the column-major TEMPO tables (0.9 GiB) are
    never copied, and broadcast (stride-0) views stay as they are. Values are unchanged.
    A later occurrence of one tensor object is a distinct alias (``view_as``, no copy; a copied view is
    copied again): Dynamo then sees distinct objects whatever the carry binds twice, and no bytes move
    (a copy of each repeat cost 67 mesh tensors per microphysics-prefix call at 60 km).
    A copy or alias keeps the dimensions its tensor has marked dynamic (``maybe_mark_dynamic``). Without them a
    marked view became static in the region: under grad the banded radiation regions, which read strided views
    of the layer optics, compiled one graph per band width (stored cycle 13, radiation alone: 125 recompiles,
    51 with the marks kept).
    """
    if isinstance(value, torch.Tensor):
        copy = (not value.is_contiguous() and 0 not in value.stride()
                and value.untyped_storage().nbytes() > value.numel() * value.element_size())
        if id(value) in seen:
            return _keep_dynamic_dims(value, value.contiguous() if copy else value.view_as(value))
        seen.add(id(value))
        return _keep_dynamic_dims(value, value.contiguous()) if copy else value
    if isinstance(value, dict):
        out = {k: _canonical_layout(v, seen) for k, v in value.items()}
        return out if any(out[k] is not v for k, v in value.items()) else value
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        # Lists stay opaque: in scheme inputs they hold per-column Python records (Noah-MP's case has
        # 10,243 column dicts; walking them cost 1.1 s per call), not carried tensors.
        out = [_canonical_layout(v, seen) for v in value]
        return tuple(out) if any(a is not b for a, b in zip(out, value)) else value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        changed = {}
        for f in dataclasses.fields(value):
            current = getattr(value, f.name)
            new = _canonical_layout(current, seen)
            if new is not current:
                changed[f.name] = new
        if not changed:
            return value
        if not hasattr(value, "__dict__"):  # slotted dataclass
            return dataclasses.replace(value, **changed)
        copy = object.__new__(type(value))  # field values only; no __init__/__post_init__ re-validation
        copy.__dict__.update(value.__dict__)
        copy.__dict__.update(changed)
        return copy
    return value


def _static_signature(kwargs) -> tuple:
    """One eager first call per static keyword signature (e.g. deep vs shallow convection)."""
    return tuple(sorted((k, v) for k, v in kwargs.items() if type(v) in (bool, int, str)))


def warm_through(wrapper: Callable[..., Result]) -> Callable[..., Result]:
    """Give ``wrapper`` (eager orchestration around compiled islands, registered as a function's compiled form) the
    ``warm``/``warm_pending`` pair of a ``compiled`` region: ``warm`` runs the wrapper itself, so each island it
    reaches makes its eager first call there. A full-batch caller makes that call on a column slice
    (``column_chunks.run_full_batch``); the islands then run compiled on the whole batch."""
    warmed: set[tuple] = set()

    def warm(*args, **kwargs):
        warmed.add(_static_signature(kwargs))
        # Every island call inside stays eager: an island called twice in one wrapper call would otherwise compile
        # a graph for the slice's shapes on its second call (more recompiles).
        with eager_regions():
            wrapper(*args, **kwargs)

    wrapper.warm = warm
    wrapper.warm_pending = lambda kwargs: _static_signature(kwargs) not in warmed and not _eager.get()
    return wrapper


def compiled(fn: Callable[..., Result], *, normalize_layouts: bool = True,
             orchestration: bool = False) -> Callable[..., Result]:
    """Whole-call ``torch.compile`` of ``fn`` under the exact policy, built once per function.

    The first call per signature also runs ``fn`` eagerly, on clones of its tensors, and drops that result: schemes
    fill their table caches there (file parsing, coefficient reduction), which Dynamo must not trace. Every call's
    result comes from the compiled region, which equals eager bit for bit under this policy on the CPU. On CUDA a
    few graphs still differ from eager (Noah-MP calendar regions, TEMPO tendencies), so a first call that returned
    the eager result would make a step's bits depend on whether a process started before it. With ``cost_meter`` on,
    each call outside a traced region is a timed region named ``fn.__name__``.
    ``normalize_layouts=False`` is for qualified read-only tensor islands/assembly only. Their
    producer layouts stay explicit in guards; all carried-state regions keep normalization.

    ``orchestration=True`` is for a scheme's container orchestration around its islands, forward only (with
    gradients enabled ``fn`` runs as it is): ``fullgraph=False`` and no layout normalization, each island call
    (``island``, or another region of this function) a graph break, so the code between islands compiles
    into graphs while every island keeps its own reusable region. Its first call runs ``fn`` itself (its
    islands warm and compile as usual); inside another orchestration region it is inlined. Dynamo (torch 2.8)
    runs a frame eagerly when a graph break falls inside one of its loops; the functions such a loop calls
    still compile as frames of their own.
    """
    # Do not guard an enclosing graph on unrelated registry growth. Orchestration
    # still dispatches an island outside tracing, where its wrapper lookup belongs.
    if torch.compiler.is_compiling():
        if _orchestrating and not orchestration:
            return functools.partial(_outside_island, fn, normalize_layouts)
        return fn
    cache_key = (fn, "orchestration") if orchestration else fn if normalize_layouts else (fn, "borrowed_layouts")
    found = _compiled.get(cache_key)
    if found is None:
        install_exact_numerics()
        from mpas_pytorch import region_compile

        if orchestration and region_compile.active():
            # A store holds fullgraph regions only: the orchestration around the islands runs as Python, and each
            # island is its own region.
            return fn
        flags = "orchestration" if orchestration else "" if normalize_layouts else "borrowed_layouts"
        region = region_compile.compile_region(
            fn, key=region_compile.region_key(f"{fn.__module__}.{fn.__qualname__}:{flags}", fn),
            backend=_inductor_backend, fullgraph=not orchestration, dynamic=False)
        warmed: set[tuple] = set()

        signature = _static_signature

        def eager_call(*args, **kwargs):
            # Nested regions become part of the outer graph. Warm their tables,
            # not compiled variants that the outer graph will never call.
            if _eager.get():
                return fn(*args, **kwargs)
            with eager_regions():
                return fn(*args, **kwargs)

        def call(*args, **kwargs):
            global _orchestrating
            # Called while an enclosing region is traced: inline, so that region holds one graph. An
            # orchestration region instead breaks its graph here and calls this region at run time.
            if _orchestrating and not orchestration:
                return _outside(call, args, kwargs)
            if torch.compiler.is_compiling():
                return fn(*args, **kwargs)
            # torch 2.8's compiled regions drop forward-mode tangents without an error (their
            # outputs come back as plain tensors). Under an active dual level run the eager
            # function, which equals the region bit for bit under this policy.
            if torch_compat.forward_ad_active() or (orchestration and torch.is_grad_enabled()):
                return fn(*args, **kwargs)
            meter = cost_meter.METER  # None (off): no timing, nothing else changes
            timed = meter is not None and meter.enter(fn.__name__)
            try:
                key = signature(kwargs)
                if _eager.get():
                    warmed.add(key)
                    return fn(*args, **kwargs) if orchestration else eager_call(*args, **kwargs)
                if key not in warmed:
                    warmed.add(key)
                    first = fn if orchestration else eager_call
                    _eager_on_clones(first, args, kwargs)  # table caches only (docstring)
                seen: set[int] = set()
                limit = torch._dynamo.config.patch(recompile_limit=REGION_RECOMPILE_LIMIT)
                limit.__enter__()
                previous, _orchestrating = _orchestrating, orchestration
                try:
                    _drop_producer_dims(args)
                    _drop_producer_dims(kwargs)
                    if normalize_layouts and not orchestration:
                        return region(*_canonical_layout(args, seen), **_canonical_layout(kwargs, seen))
                    return region(*args, **kwargs)
                finally:
                    _orchestrating = previous
                    limit.__exit__(None, None, None)
            finally:
                if timed:
                    meter.exit()

        def warm(*args, **kwargs):
            """Make the eager first call now (e.g. before a checkpoint), unless this signature had it."""
            key = signature(kwargs)
            if key not in warmed:
                warmed.add(key)
                meter = cost_meter.METER
                timed = meter is not None and meter.enter(fn.__name__)
                try:
                    _eager_on_clones(eager_call, args, kwargs)
                finally:
                    if timed:
                        meter.exit()

        def warm_pending(kwargs) -> bool:
            """True while a call with these keywords would still make the eager first call."""
            return signature(kwargs) not in warmed and not _eager.get()

        call.__wrapped__ = fn
        call.warm = warm
        call.warm_pending = warm_pending
        found = _compiled[cache_key] = call
        _made.add(cache_key)
    return found  # type: ignore[return-value]


def forget_regions() -> None:
    """Forget the regions ``compiled`` made, as a new process has none: each is made again at its next call, under
    the region compiler then installed (``region_compile``). The compiled forms a module registers in ``_compiled``
    (land, PBL, radiation, ...) are not regions and stay."""
    for key in _made:
        _compiled.pop(key, None)
    _made.clear()


def _drop_saved(_tensor: torch.Tensor) -> None:
    return None


def _dropped_saved(_packed: None) -> torch.Tensor:
    raise RuntimeError("the eager first call of a compiled region keeps no saved tensors: its result is dropped")


def _eager_on_clones(call, args, kwargs) -> None:
    """Run ``call`` on clones of the tensors in ``args``/``kwargs`` and leave the global overflow flags as they were
    (``warm_slice`` does the same): on CUDA an eager count can exceed a capacity that the compiled count does not, and
    the bit it sets would raise a rung that the run without this first call does not raise.

    The result is dropped, so the call saves no tensor for a backward (``_drop_saved``). Under grad it saved them,
    and inside a non-reentrant checkpoint (the radiation spectral blocks, ``radiation_group._reverse_checkpoint``) they
    were saved into the checkpoint, which the recompute (the region warm) does not repeat: the backward of a region's
    first compiled call raised ``CheckpointError`` (stored cycle 13, radiation alone compiled: 3738 tensors saved in
    the forward, 1718 in the recompute)."""
    from ufs_physics_common import compaction

    before = {device: flag.clone() for device, flag in compaction._flags.items()}
    try:
        with torch.autograd.graph.saved_tensors_hooks(_drop_saved, _dropped_saved):
            call(*_tensor_clones(args), **_tensor_clones(kwargs))
    finally:
        for device, flag in compaction._flags.items():
            flag.copy_(before[device]) if device in before else flag.zero_()


def _tensor_clones(tree):
    """``tree`` with each tensor replaced by a clone: the eager first call must not change the caller's state."""
    from torch.utils._pytree import tree_map

    return tree_map(lambda leaf: leaf.clone() if isinstance(leaf, torch.Tensor) else leaf, tree)


def stored(x: torch.Tensor) -> torch.Tensor:
    """``x`` itself (an identity view); under ``torch.compile`` Inductor stores it in its own buffer.

    Inductor inlines a cheap elementwise result (a select, a column gather) into each consumer
    instead of storing it; for a field read by many kernels that repeats the work and re-reads
    its inputs in every consumer. Inductor realizes the input of ``as_strided``, so this view
    marks the store point. Use it on the direct result of a computing op. A view, or a tensor
    that is not contiguous, is returned unchanged: Inductor's ``as_strided`` lowering drops the
    view's storage offset. (So does a clone or alias of such a view, which Inductor removes as
    a no-op: do not pass one.)
    """
    if x._base is not None or not x.is_contiguous():
        return x
    return x.as_strided(x.size(), x.stride())
