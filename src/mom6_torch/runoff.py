"""Selected FMS cyclic, on-grid monthly runoff interpolation.

FMS 2025.04 time_interp_list and time_interp_external2; the NUOPC
forcing data_table selects on-grid interpolation. See SOURCE_NOTICE.md.
Translated from MOM6 and FMS (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from .regions import apply


class _RunoffBlend(torch.autograd.Function):
    """Retained FMS fused blend with its grouped real-arithmetic derivative."""

    generate_vmap_rule = True

    @staticmethod
    def forward(first, second, weight):
        coefficient = 1.-weight
        product = first*coefficient
        # Veltkamp split constant of the working precision: 2**27+1 splits binary64, 2**12+1 binary32 (with
        # 134217729 the binary32 product error is lost and the emulated fused product becomes two roundings).
        split = 4097. if first.dtype == torch.float32 else 134217729.
        split_first, split_coefficient = split*first, split*coefficient
        first_high = split_first-(split_first-first)
        coefficient_high = split_coefficient-(split_coefficient-coefficient)
        first_low, coefficient_low = first-first_high, coefficient-coefficient_high
        product_error = ((first_high*coefficient_high-product)+first_high*coefficient_low)+first_low*coefficient_high
        product_error = product_error+first_low*coefficient_low
        other = second*weight
        total = product+other
        virtual_other = total-product
        sum_error = (product-(total-virtual_other))+(other-virtual_other)
        compensated = total+(product_error+sum_error)
        # Exact zero products use IEEE addition directly, preserving negative zero.
        return torch.where((first == 0.) | (coefficient == 0.), total, compensated)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        first, second, weight = ctx.saved_tensors
        return gradient*(1.-weight), gradient*weight, (gradient*(second-first)).sum_to_size(weight.shape)

    @staticmethod
    def jvp(ctx, first_dot, second_dot, weight_dot):
        first, second, weight = ctx.saved_tensors
        return first_dot*(1.-weight)+second_dot*weight+(second-first)*weight_dot


def interpolate_runoff(records, record_times, record_valid, phase_seconds, missing, factor):
    """Interpolate the selected twelve-record, 365-day climatology on its grid.

    Supply FP64 records (12,...,y,x), ordered scalar record times (12,) in
    seconds within the reference year, matching boolean validity and scalar
    phase/missing/factor tensors. File decoding and calendar mapping happen
    outside numerics. FMS maps month/day into the reference year; a leap-year
    February 29 maps to March 1. This function consumes that mapped phase.
    Both bracketing records must be valid even at a knot with zero weight.
    The source has no spatial interpolation, scale_factor or add_offset in
    the selected file. Derivatives are piecewise within a fixed bracket and
    fixed validity mask; clock ticks and knot transitions have no classical derivative.
    The retained FMS library fuses the first weighted product into the sum.
    Compensated tensor arithmetic preserves that rounding for normal finite
    runoff values.
    """
    if not isinstance(records, torch.Tensor) or records.ndim < 3 or records.shape[0] != 12:
        raise ValueError("Runoff requires twelve monthly grid records")
    if record_times.shape != (12,) or record_valid.shape != records.shape:
        raise ValueError("Runoff time/validity extents differ from the records")
    if record_valid.dtype != torch.bool or record_valid.device != records.device:
        raise TypeError("Runoff validity requires a matching boolean tensor")
    if any(value.ndim != 0 for value in (phase_seconds, missing, factor)):
        raise ValueError("Runoff phase, missing value and factor require scalars")
    if any(value.dtype != MODEL_DTYPE or value.device != records.device
           for value in (records, record_times, phase_seconds, missing, factor)):
        raise TypeError("Runoff interpolation requires matching FP64 tensors")
    period = phase_seconds.new_full((), 365.*86400.)
    phase = torch.remainder(phase_seconds, period)
    before, after = phase < record_times[0], phase >= record_times[-1]
    cyclic = before | after
    insertion = torch.searchsorted(record_times, phase, right=True)
    lower = torch.where(cyclic, torch.full_like(insertion, 11), insertion-1)
    upper = torch.where(cyclic, torch.zeros_like(insertion), insertion)
    lo = torch.index_select(record_times, 0, lower.reshape(1)).squeeze(0)
    hi = torch.index_select(record_times, 0, upper.reshape(1)).squeeze(0)
    gap = period-(record_times[-1]-record_times[0])
    interval = torch.where(cyclic, torch.ones_like(lo), hi-lo)
    weight = torch.where(before, 1.-(record_times[0]-phase)/gap,
                         torch.where(after, (phase-record_times[-1])/gap, (phase-lo)/interval))
    first = torch.index_select(records, 0, lower.reshape(1)).squeeze(0)
    second = torch.index_select(records, 0, upper.reshape(1)).squeeze(0)
    valid = torch.index_select(record_valid, 0, lower.reshape(1)).squeeze(0) & \
            torch.index_select(record_valid, 0, upper.reshape(1)).squeeze(0)
    # Invalid file payloads do not participate in arithmetic or AD.
    first = torch.where(valid, first, torch.zeros_like(first))
    second = torch.where(valid, second, torch.zeros_like(second))
    return torch.where(valid, apply(_RunoffBlend, first, second, weight), missing)*factor
