"""Process-wide arithmetic precision for the same MOM6 tensor equations.

Set MOM6_DTYPE before importing mom6_torch. FP64 is the default;
FP32 state uses FP64 guard weights, convex solves, mixed-layer rates, LOTW energy
and four-layer H4 boundary carries.
This mixed-precision configuration is experimental; it does not reproduce FP64 results.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import os

import torch


_name = os.environ.get("MOM6_DTYPE", "float64")
if _name not in ("float32", "float64"):
    raise ValueError("MOM6_DTYPE must be float32 or float64")
MODEL_DTYPE = getattr(torch, _name)

# Device-keyed execution policies ({"cpu": ..., "cuda": ...}) are looked up with policy_device(). Setting
# MOM6_POLICY_DEVICE=cuda makes a CPU run take the CUDA entries, so CPU tests exercise the CUDA branches.
# Unset, the tensor's own device type selects.
_POLICY_DEVICE=os.environ.get("MOM6_POLICY_DEVICE") or None
if _POLICY_DEVICE not in (None,"cpu","cuda"):
    raise ValueError("MOM6_POLICY_DEVICE must be cpu or cuda")


def policy_device(tensor):
    """The key of a device-keyed policy for a call on tensor (MOM6_POLICY_DEVICE when set)."""
    return _POLICY_DEVICE or tensor.device.type


COMPILE_PRECISION_POLICY='mom6-fp32-rn-v5' if MODEL_DTYPE==torch.float32 else None
_compile_installed=False


def install_compile_precision():
    """Keep FP32 CUDA arithmetic and elementary functions consistent with ATen."""
    global _compile_installed
    if MODEL_DTYPE!=torch.float32 or _compile_installed:return
    from torch._inductor import config,lowering
    from torch._inductor.codegen import triton
    from torch._inductor.custom_graph_pass import CustomGraphPass
    # Triton links libdevice with __CUDA_FTZ=1 (triton 3.4 set_nvvm_reflect_ftz, unconditional), so libdevice.div_rn,
    # libdevice.sqrt_rn and tl.div_rn compile to div.rn.ftz.f32 and sqrt.rn.ftz.f32: subnormal operands and results
    # become 0 (3e-40/1e-39 gives NaN). ATen's CUDA kernels use the IEEE div.rn.f32 and sqrt.rn.f32, which the FP32
    # forecast needs in near-massless ePBL columns (energies near 1e-37); emit those two instructions.
    def ieee(op,*args):
        operands=", ".join(f"tl.cast({a}, tl.float32)" for a in args)
        places=", ".join(f"${i+1}" for i in range(len(args)))
        return (f'tl.inline_asm_elementwise("{op}.rn.f32 $0, {places};", "=r{",r"*len(args)}", [{operands}], '
                'dtype=tl.float32, is_pure=True, pack=1)')
    original=triton.TritonOverrides.truediv
    def division(x,y):
        if triton.get_dtype_handler().truediv(x,y)==torch.float32:
            return ieee("div",x,y)
        return original(x,y)
    triton.TritonOverrides.truediv=staticmethod(division)
    original_sqrt=triton.TritonOverrides.sqrt
    def sqrt(x):
        if triton.get_dtype_handler().sqrt(x)==torch.float32:
            return ieee("sqrt",x)
        return original_sqrt(x)
    triton.TritonOverrides.sqrt=staticmethod(sqrt)
    original_exp=triton.TritonOverrides.exp
    def exp(x):
        if triton.get_dtype_handler().exp(x)==torch.float32:
            return f'libdevice.exp({x})'
        return original_exp(x)
    triton.TritonOverrides.exp=staticmethod(exp)
    original_pow=lowering.pow
    def tensor_pow(a,b):
        if a.get_device().type=='cuda' and a.get_dtype()==torch.float32:
            # libdevice.pow differs from ATen CUDA pow even with contraction/FTZ disabled.
            return lowering.fallback_pow_tensor_tensor(a,b)
        return original_pow(a,b)
    lowering.register_lowering([torch.ops.aten.pow.Tensor_Tensor],broadcast=True)(tensor_pow)
    base=config.post_grad_custom_pre_pass
    if base is None:raise RuntimeError('Install the shared exact-numerics policy first')
    class PrecisionKey(CustomGraphPass):
        def __call__(self,graph):return base(graph)
        def uuid(self):return base.uuid()+'+'+COMPILE_PRECISION_POLICY
    config.post_grad_custom_pre_pass=PrecisionKey()
    _compile_installed=True


def signed_magnitude(magnitude,sign):
    """torch.copysign(magnitude, sign) for a nonnegative magnitude (+0 included), bit for bit, with the same first
    derivatives (torch's copysign gives 0 in the magnitude where it is 0) and second derivatives that stay finite
    there: torch's copysign rules divide the result by the magnitude, and the reverse derivative of that
    forward-mode rule is 0/0 at a zero magnitude (reverse-over-forward second derivatives)."""
    nonzero=magnitude!=0.
    return torch.where(nonzero,torch.where(torch.signbit(sign),-magnitude,magnitude),
                       torch.copysign(torch.zeros_like(magnitude),sign))
