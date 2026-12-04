"""WRIGHT_FULL analytic T/S density partials, retaining higher-order AD.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_EOS_Wright_full.F90:calculate_density_derivs_elem_Wright_full.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import struct

import torch
from .precision import MODEL_DTYPE
from .regions import apply


def _binary32(x):
    """x rounded to the nearest binary32 (as a Python float)."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _fold(a, b):
    """a*b rounded once in MODEL_DTYPE, as the Fortran source folds 3.0*b3 and c3*3.0 of two real parameters in
    the build's real kind (MOM_EOS_Wright_full.F90:199-200, 297-298); in FP64 Python's double product. The product
    of two binary32 values is exact in binary64, so one rounding gives the binary32 product."""
    return _binary32(_binary32(a)*_binary32(b)) if MODEL_DTYPE == torch.float32 else a*b


# The folded factors appear as literals in the expressions below (_b3_3, _c3_3): Dynamo lifts a float or tensor
# global into a graph input that is read back on the host, so a global constant cannot carry them. FP32: the
# binary32 folds 0x1.f22ac6p+8 and 0x1.db7638p-4 (checked against _fold); FP64: the
# source products.
def _b3_3(x):
    return 498.1670837402344 if x.dtype == torch.float32 else 3.0*1.660557e2


def _c3_3(x):
    return 0.11607953906059265 if x.dtype == torch.float32 else 3.869318e-2*3.0


def wright_full_density_partials(temperature, salinity, pressure):
    """Return d(rho)/d(T), d(rho)/d(S) at physical degC, PSU, Pa inputs."""
    if any(value.dtype != MODEL_DTYPE for value in (temperature, salinity, pressure)):
        raise TypeError("The parity path requires float64 tensors")
    if temperature.shape != salinity.shape or temperature.shape != pressure.shape:
        raise ValueError("Density partial inputs must have matching shapes")
    if any(value.device != temperature.device for value in (salinity, pressure)):
        raise ValueError("Density partial inputs must use the same device")
    alpha = 7.133718e-4+(2.724670e-7*temperature + -1.646582e-7*salinity)
    p0 = 5.613770e8+(6.844158e5*salinity+temperature*(
        3.600337e6+(temperature*(-3.727194e4+1.660557e2*temperature) + -8.389457e3*salinity)))
    lam = 1.609893e5+(-1.664201e2*salinity+temperature*(
        8.427815e2+(temperature*(-6.931554+3.869318e-2*temperature) + -2.765195*salinity)))
    inverse_squared = 1.0/(lam+alpha*(pressure+p0)).square()
    dt = inverse_squared*(lam*(3.600337e6+(temperature*(2.0*-3.727194e4+_b3_3(temperature)*temperature) + -8.389457e3*salinity)) -
        (pressure+p0)*((pressure+p0)*2.724670e-7+(8.427815e2+(temperature*(-6.931554*2.0+_c3_3(temperature)*temperature) + -2.765195*salinity))))
    ds = inverse_squared*(lam*(6.844158e5 + -8.389457e3*temperature) -
        (pressure+p0)*((pressure+p0)*-1.646582e-7+(-1.664201e2 + -2.765195*temperature)))
    return dt, ds


class _SpecificVolumePartials(torch.autograd.Function):
    """Source-rounded first partials with their grouped analytic Hessian in AD."""

    generate_vmap_rule = True

    @staticmethod
    def forward(temperature, salinity, pressure):
        """Source-ordered WRIGHT_FULL specific-volume partials in identity SI units."""
        t, s, p = temperature, salinity, pressure
        p0 = 5.613770e8 + (6.844158e5*s + t*(3.600337e6 + (t*(-3.727194e4 + 1.660557e2*t) + -8.389457e3*s)))
        lam = 1.609893e5 + (-1.664201e2*s + t*(8.427815e2 + (t*(-6.931554 + 3.869318e-2*t) + -2.765195*s)))
        inverse = 1./(p+p0)
        dt = 2.724670e-7 + inverse*((8.427815e2 + (t*(2.*-6.931554 + _c3_3(t)*t) + -2.765195*s)) -
            (inverse*lam)*(3.600337e6 + (t*(2.*-3.727194e4 + _b3_3(t)*t) + -8.389457e3*s)))
        ds = -1.646582e-7 + inverse*((-1.664201e2 + -2.765195*t) - (inverse*lam)*(6.844158e5 + -8.389457e3*t))
        return dt, ds

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def coefficients(t, s, p):
        p0 = 5.613770e8 + (6.844158e5*s + t*(3.600337e6 + (t*(-3.727194e4 + 1.660557e2*t) + -8.389457e3*s)))
        lam = 1.609893e5 + (-1.664201e2*s + t*(8.427815e2 + (t*(-6.931554 + 3.869318e-2*t) + -2.765195*s)))
        inverse = 1./(p+p0)
        squared = inverse*inverse
        cubed = squared*inverse
        pt = 3.600337e6 + (t*(2.*-3.727194e4 + _b3_3(t)*t) + -8.389457e3*s)
        ps = 6.844158e5 + -8.389457e3*t
        lt = 8.427815e2 + (t*(2.*-6.931554 + _c3_3(t)*t) + -2.765195*s)
        ls = -1.664201e2 + -2.765195*t
        ptt = 2.*-3.727194e4 + 6.*1.660557e2*t
        ltt = 2.*-6.931554 + 6.*3.869318e-2*t
        tt = ltt*inverse-(2.*lt*pt+lam*ptt)*squared+2.*lam*pt*pt*cubed
        ts = -2.765195*inverse-(lt*ps+ls*pt+lam*-8.389457e3)*squared+2.*lam*pt*ps*cubed
        ss = -2.*ls*ps*squared+2.*lam*ps*ps*cubed
        tp = -lt*squared+2.*lam*pt*cubed
        sp = -ls*squared+2.*lam*ps*cubed
        return tt, ts, ss, tp, sp

    @staticmethod
    def backward(ctx, t_gradient, s_gradient):
        tt, ts, ss, tp, sp = _SpecificVolumePartials.coefficients(*ctx.saved_tensors)
        return t_gradient*tt+s_gradient*ts, t_gradient*ts+s_gradient*ss, t_gradient*tp+s_gradient*sp

    @staticmethod
    def jvp(ctx, t_dot, s_dot, p_dot):
        tt, ts, ss, tp, sp = _SpecificVolumePartials.coefficients(*ctx.saved_tensors)
        return (tt*t_dot+ts*s_dot)+tp*p_dot, (ts*t_dot+ss*s_dot)+sp*p_dot


torch.compiler.allow_in_graph(_SpecificVolumePartials)


def wright_full_specific_volume_derivatives(temperature, salinity, pressure):
    """Source-rounded WRIGHT_FULL specific-volume partials with analytic tensor AD."""
    if any(value.dtype != MODEL_DTYPE for value in (temperature, salinity, pressure)):
        raise TypeError("The parity path requires float64 tensors")
    if temperature.shape != salinity.shape or temperature.shape != pressure.shape:
        raise ValueError("Specific-volume partial inputs must have matching shapes")
    if any(value.device != temperature.device for value in (salinity, pressure)):
        raise ValueError("Specific-volume partial inputs must use the same device")
    return apply(_SpecificVolumePartials,temperature, salinity, pressure)
