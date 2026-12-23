# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Elapsed-time controls shared by the MPAS host and CCPP timestep setup.

The clock holds the elapsed seconds ``sec`` in the wide dtype of its device (``ufs_physics_common.precision.
wide_dtype``): float64 on CPU and CUDA in every working dtype, float32 on MPS, which has no float64. Float32 holds
whole seconds exactly to 2**24 s (194 days), and multiples of 2**-k s to 2**(24 - k) s. Dates and seeds come from
the clock's exact integer milliseconds; the float values (hours, Julian day, solar hour) are the source formulas
evaluated in the clock dtype from exact integers, so float64 keeps the source bits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mpas_pytorch import _torch_compat as torch_compat
from ufs_physics_common.precision import wide_dtype

from .containers import static_tensor
from rrtmgp_radiation_torch.setup import _iw3jdn


def _nint_nonnegative(value: torch.Tensor) -> torch.Tensor:
    """Fortran NINT without rounding a value just below a half-integer upward."""
    integral = torch.floor(value)
    return integral.to(torch.int64) + ((value - integral) >= 0.5).to(torch.int64)


def clock_milliseconds(seconds: torch.Tensor) -> torch.Tensor:
    """The int64 milliseconds of a clock value (elapsed seconds in the clock dtype), exactly: the whole seconds and
    their exact fraction (``seconds - floor(seconds)``) are converted separately, so no product rounds."""
    whole = torch.floor(seconds)
    return whole.to(torch.int64) * 1000 + _nint_nonnegative((seconds - whole) * 1000.0)


def advance_utc_date(
    initial_date: torch.Tensor, elapsed_seconds: torch.Tensor
) -> torch.Tensor:
    """W3MOVDAT/W3REDDAT interval of ``elapsed_seconds`` (the source passes the hours ``sec / 3600``).

    The interval is the clock's exact integer milliseconds (``clock_milliseconds``). The source rounds the float
    hours' remainder to whole milliseconds; for a clock of whole milliseconds that rounding recovers the same
    integers (its float64 error is below 1e-3 ms for intervals under 2**20 hours), so the dates are the source's,
    in float64 and in the float32 clock of MPS alike.
    """
    if (
        initial_date.shape != (8,)
        or initial_date.dtype != torch.int32
        or elapsed_seconds.numel() != 1
        or elapsed_seconds.dtype != wide_dtype(initial_date)
        or elapsed_seconds.device != initial_date.device
    ):
        raise ValueError("UTC advancement requires int32 NCEP date and elapsed seconds in the clock dtype")
    date = initial_date.to(torch.int64)
    year, month, day, zone, hour, minute, second, millisecond = date.unbind()
    torch_compat.assert_async(
        (year >= 1583)
        & (year <= 3300)
        & (month >= 1)
        & (month <= 12)
        & (day >= 1)
        & (day <= 31)
        & (zone == 0)
        & (hour >= 0)
        & (hour < 24)
        & (minute >= 0)
        & (minute < 60)
        & (second >= 0)
        & (second < 60)
        & (millisecond >= 0)
        & (millisecond < 1000),
        "invalid UTC initial date",
    )
    elapsed = elapsed_seconds.reshape(())
    torch_compat.assert_async(
        torch.isfinite(elapsed) & (torch.abs(elapsed) < 2147483647.0 * 3600.0),
        "UTC forecast interval exceeds source int32 hours",
    )
    elapsed_ms = clock_milliseconds(elapsed)
    integral_hours = hour + torch.div(elapsed_ms, 3600000, rounding_mode="floor")
    remainder_ms = torch.remainder(elapsed_ms, 3600000) + millisecond
    # Source canonicalization rounds fractional units before the integer carry chain.
    ms = torch.remainder(remainder_ms, 1000)
    seconds = second + (remainder_ms - ms) // 1000
    ss = torch.remainder(seconds, 60)
    minutes = minute + (seconds - ss) // 60
    mm = torch.remainder(minutes, 60)
    hours_int = integral_hours + (minutes - mm) // 60
    hh = torch.remainder(hours_int, 24)
    jdn = _iw3jdn(year, month, day) + (hours_int - hh) // 24

    # W3FS26 uses positive integer quotients throughout this Gregorian range.
    length = jdn + 68569
    century = 4 * length // 146097
    length = length - (146097 * century + 3) // 4
    y = 4000 * (length + 1) // 1461001
    length = length - 1461 * y // 4 + 31
    m = 80 * length // 2447
    d = length - 2447 * m // 80
    length = m // 11
    m = m + 2 - 12 * length
    y = 100 * (century - 49) + y + length
    torch_compat.assert_async(
        (y >= 1583) & (y <= 3300), "UTC date exceeds source calendar range"
    )
    return torch.stack((y, m, d, zone, hh, mm, ss, ms)).to(torch.int32)


@dataclass(frozen=True)
class StepClock:
    sec: torch.Tensor
    phour: torch.Tensor
    zhour: torch.Tensor
    fhour: torch.Tensor
    kdt: torch.Tensor
    first_time_step: torch.Tensor
    lsswr: torch.Tensor
    lslwr: torch.Tensor
    solhr: torch.Tensor


def prepare_physics_calendar(
    jdat: torch.Tensor, yearlen: torch.Tensor, *, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Source zero-based Noah-MP day (in the clock dtype) and pinned-host year-length carry.

    GFS_time_vary_pre assigns yearlen only in years divisible by four.
    Preserve the supplied host buffer in other years, including its source
    cold value 365, as the reference build does with the unassigned intent(out) value. Seconds do not enter julian.
    """
    if (
        jdat.shape != (8,)
        or jdat.dtype != torch.int32
        or yearlen.shape != ()
        or yearlen.dtype != torch.int32
        or yearlen.device != jdat.device
    ):
        raise ValueError("physics calendar requires int32 date and year-length carry")
    dtype = wide_dtype(jdat) if dtype is None else dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("physics calendar requires float32 or float64 fractions")
    date = jdat.to(torch.int64)
    year, month, day, hour, minute = (date[i] for i in (0, 1, 2, 4, 5))
    fourth = torch.remainder(year, 4) == 0
    leap = fourth & ((torch.remainder(year, 100) != 0) | (torch.remainder(year, 400) == 0))
    month_days = static_tensor((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
                               dtype=torch.int64, device=jdat.device)
    days = month_days.gather(0, torch.clamp(month - 1, 0, 11).reshape(1)).reshape(())
    days = days + ((month == 2) & leap)
    torch_compat.assert_async(
        (year >= 1583) & (year <= 3300) & (month >= 1) & (month <= 12)
        & (day >= 1) & (day <= days) & (date[3] == 0)
        & (hour >= 0) & (hour < 24) & (minute >= 0) & (minute < 60)
        & (date[6] >= 0) & (date[6] < 60) & (date[7] >= 0) & (date[7] < 1000)
        & ((yearlen == 365) | (yearlen == 366)),
        "invalid source physics calendar",
    )
    day_index = _iw3jdn(year, month, day) - _iw3jdn(year, 1, 1)
    # The source formula in the clock dtype, from exact integers (float64: the source bits).
    fraction = hour.to(dtype) / 24.0 + minute.to(dtype) / 1440.0
    julian = day_index.to(dtype) + fraction
    updated_yearlen = torch.where(fourth, 365 + leap.to(torch.int32), yearlen)
    return julian, updated_yearlen


def prepare_timestep_clock(
    sec: torch.Tensor,
    dtp: torch.Tensor,
    *,
    initial_hour: int | torch.Tensor,
    nsswr: int,
    nslwr: int,
    nhfrad: int,
) -> StepClock:
    """Source clock arithmetic after elapsed seconds, before first radiation.

    GFS_time_vary_pre_timestep_init sets zhour=phour, replacing the earlier
    host bucket-hour reduction. UTC date construction, Julian day/year length,
    diagnostic resets and lifecycle initialization remain separate operations.
    ``initial_hour`` is the start hour (``idate(1)``): an int, or the 0-d integer tensor the cycle passes
    (``initial_date[4]``), which a compiled region reads as a graph input rather than guarding its value, so one
    region serves every start hour.
    """
    if any(type(v) is not int for v in (nsswr, nslwr, nhfrad)):
        raise TypeError("timestep clock configuration must be static integers")
    if nsswr < 1 or nslwr < 1 or nhfrad < 0:
        raise ValueError("invalid timestep clock configuration")
    if isinstance(initial_hour, torch.Tensor):
        if initial_hour.numel() != 1 or initial_hour.is_floating_point() or initial_hour.device != sec.device:
            raise ValueError("initial hour tensor must be one integer on the clock's device")
        torch_compat.assert_async(((initial_hour >= 0) & (initial_hour < 24)).all(), "invalid initial hour")
    elif type(initial_hour) is not int or not 0 <= initial_hour < 24:
        raise ValueError("invalid timestep clock configuration")
    if (
        sec.numel() != 1
        or dtp.numel() != 1
        or sec.dtype not in (torch.float32, torch.float64)
        or dtp.dtype != sec.dtype
        or sec.device != dtp.device
    ):
        raise ValueError("invalid elapsed time/timestep dtype, shape or device")
    torch_compat.assert_async(
        (torch.isfinite(sec) & (sec >= 0.0)).all()
        & (torch.isfinite(dtp) & (dtp > 0.0)).all(),
        "invalid elapsed time or physics timestep",
    )
    sec, dtp = sec.reshape(()), dtp.reshape(())
    # The start hour in the clock dtype: an exact integer, so the sums below have the bits of the int form.
    hour = (initial_hour.reshape(()).to(sec.dtype) if isinstance(initial_hour, torch.Tensor)
            else torch.full_like(sec, initial_hour))
    hour_seconds = torch.full_like(sec, 3600.) if sec.dtype == torch.float32 else 3600.
    phour = sec / hour_seconds
    step = (sec + dtp) / dtp
    torch_compat.assert_async(
        step < 2147483647.5, "physics step counter exceeds source int32"
    )
    kdt = _nint_nonnegative(step).to(torch.int32)
    lsswr = (torch.fmod(kdt, nsswr) == 1) | (nsswr == 1) | (kdt <= nhfrad)
    lslwr = (torch.fmod(kdt, nslwr) == 1) | (nslwr == 1) | (kdt <= nhfrad)
    return StepClock(
        sec,
        phour,
        phour,
        (sec + dtp) / hour_seconds,
        kdt,
        kdt == 1,
        lsswr,
        lslwr,
        (torch.fmod(torch.remainder(sec, torch.full_like(sec, 86400.)) / hour_seconds + hour,
                    torch.full_like(sec, 24.))
         if sec.dtype == torch.float32 else torch.fmod(phour + hour, 24.0)),
    )
