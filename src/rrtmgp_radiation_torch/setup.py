# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Solar astronomy of ``GFS_rrtmgp_setup`` (``module_radiation_astronomy``: orbit, declination, ``coszmn``) and
the annual solar-constant and CO2 tables it reads."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from mpas_pytorch import _torch_compat as torch_compat
from ufs_physics_common.precision import wide_dtype


CZLIMT = 0.0001


def _iw3jdn(year: int, month: int, day: int) -> int:
    """Gregorian Julian day number equivalent to the NCEP W3 helper for SCM dates."""

    a = (14 - month) // 12
    y = year + 4800 - a
    m = month + 12 * a - 3
    return day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045


def _fortran_mod(a: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    return torch.fmod(a, p)


def _load_annual_solar_constant(
    year: int,
    *,
    filename: str,
    physics_input_dir: str | Path,
) -> float:
    """Load the annual TSI value used by `module_radiation_astronomy::sol_update` from ``physics_input_dir``."""

    path = Path(physics_input_dir) / filename
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"empty solar table: {path}")
    header = lines[0].split()
    if len(header) < 5:
        raise ValueError(f"invalid solar table header in {path}")
    iyr1 = int(header[0])
    iyr2 = int(header[1])
    icy1 = int(header[2])
    icy2 = int(header[3])
    smean = float(header[4])
    lookup_year = int(year)
    if lookup_year < iyr1:
        icy = icy1 - iyr1 + 1
        while lookup_year < iyr1:
            lookup_year += icy
    elif lookup_year > iyr2:
        icy = iyr2 - icy2 + 1
        while lookup_year > iyr2:
            lookup_year -= icy
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 2:
            continue
        if int(parts[0]) == lookup_year:
            return smean + float(parts[1])
    raise ValueError(f"solar table {path} has no usable year {lookup_year} mapped from {year}")


CO2_MIN_YEAR = 1957  # radiation_gases MINYEAR


def load_co2_year(input_dir: str | Path, year: int, *, ictm: int = 1) -> tuple[torch.Tensor, float]:
    """``gas_update`` (``ico2 = 2``, ``ictm = 1``) for one model year: ``co2vmr_sav`` and ``co2_glb``.

    Host preparation. Returns the monthly 15-degree table ``[month, lat, lon]`` and the global
    annual mean (volume mixing ratios). As in the source, a missing year falls back to the latest
    earlier ``co2historicaldata_YYYY.txt`` in ``input_dir`` and adds 2 ppmv per year
    (``lextpl``); the header and data fields are read at their fixed Fortran columns
    (``(i4,a94,f7.2,16x,f5.2)`` and ``(24f7.2)``).
    """
    if ictm != 1:
        raise NotImplementedError("only ictm = 1 (data at the forecast time, extrapolated) is ported")
    if year < CO2_MIN_YEAR:
        raise NotImplementedError("CO2 years before 1957 use the global-mean table branch (not ported)")
    input_dir = Path(input_dir)
    iyr = int(year)
    path = input_dir / f"co2historicaldata_{iyr:04d}.txt"
    while not path.exists():
        iyr -= 1
        if iyr < CO2_MIN_YEAR:
            raise FileNotFoundError(f"no co2historicaldata_YYYY.txt at or before {year} in {input_dir}")
        path = input_dir / f"co2historicaldata_{iyr:04d}.txt"
    lines = path.read_text().splitlines()
    file_year = int(lines[0][0:4])
    co2g1 = float(lines[0][98:105])
    rate = 2.00 * (year - file_year)
    values = []
    for line in lines[1:1 + 12 * 12]:
        values.extend(float(line[7 * i:7 * i + 7]) for i in range(24))
    table = (torch.tensor(values, dtype=torch.float64).reshape(12, 12, 24) + rate) * 1.0e-6
    return table, (co2g1 + rate) * 1.0e-6


def _solar_state(
    jdate: torch.Tensor | tuple[int, ...],
    *,
    con_pi: float,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Source solar-update date arithmetic on the numerical device, in its wide dtype (float64; float32 on MPS)."""
    if not isinstance(jdate, torch.Tensor):
        jdate = torch.tensor(jdate, dtype=torch.int32, device=device)
    if jdate.numel() != 8 or jdate.dtype not in (torch.int32, torch.int64):
        raise ValueError("jdate must contain eight NCEP date integers")
    if device is not None and jdate.device != torch.device(device):
        raise ValueError("solar date and numerical state must share a device")
    dtype = wide_dtype(jdate) if dtype is None else dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("solar date requires float32 or float64 fractions")
    vals = jdate.reshape(8).to(torch.int64)
    iyear, imon, iday, ihr, imin, isec = (vals[i] for i in (0, 1, 2, 4, 5, 6))
    torch_compat.assert_async(
        (iyear >= 1583)
        & (iyear <= 9999)
        & (imon >= 1)
        & (imon <= 12)
        & (iday >= 1)
        & (iday <= 31)
        & (ihr >= 0)
        & (ihr < 24)
        & (imin >= 0)
        & (imin < 60)
        & (isec >= 0)
        & (isec < 60),
        "invalid Gregorian solar date",
    )
    hrday = 1.0 / 24.0
    minday = 1.0 / 1440.0
    secday = 1.0 / 86400.0
    jd1 = _iw3jdn(iyear, imon, iday)
    morning = ihr < 12
    wide = dtype
    hour = ihr.to(wide)
    minute = imin.to(wide)
    second = isec.to(wide)
    fraction = torch.where(
        morning,
        0.5 + hour * hrday + minute * minday + second * secday,
        (hour - 12.0) * hrday + minute * minday + second * secday,
    )
    # The source's fjd1 = fraction + jd and jd = trunc(fjd1), fjd = fjd1 - jd: the fraction (below 1) rounded to
    # the float64 spacing at jd, 2**-31 day below jd 2**22 (year 6771), 2**-30 above, with the same ties to even;
    # here formed from the integer day, so that float32 (MPS), whose spacing at jd is a quarter day, keeps the
    # fraction to that spacing as well.
    jd = jd1 - morning.to(torch.int64)
    spacing = torch.where(jd >= 2**22, torch.full((), 2.0**-30, dtype=wide, device=jd.device),
                          torch.full((), 2.0**-31, dtype=wide, device=jd.device))
    return _solar_orbit(jd, torch.round(fraction / spacing) * spacing, con_pi=con_pi)


def _solar_orbit(
    jd: torch.Tensor, fjd: torch.Tensor, *, con_pi: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Source solar orbit, including both eleven-iteration Newton ceilings."""
    if (
        jd.numel() != 1
        or jd.dtype not in (torch.int32, torch.int64)
        or fjd.numel() != 1
        or fjd.dtype != wide_dtype(fjd)
        or jd.device != fjd.device
    ):
        raise ValueError("solar orbit requires scalar integer day/fraction in the wide dtype")
    torch_compat.assert_async(torch.isfinite(fjd).all(), "nonfinite solar day fraction")
    jd, fjd = jd.reshape(()), fjd.reshape(())

    def real(value):
        # Scalar duals otherwise promote Python coefficients through the global default dtype.
        return fjd.new_full((), value) if fjd.dtype == torch.float32 else value

    cyear = real(365.25)
    ccr = real(1.3e-6)
    tpp = real(1.55)
    svt6 = real(78.035)
    jdor = 2415020
    tpi = real(2.0 * con_pi)
    degrad = real(180.0 / con_pi)
    t1 = (jd - jdor).to(fjd.dtype) / real(36525.0)
    year = real(0.25964134) + real(0.304e-5) * t1
    tyear = real(0.24219879e0) - real(0.614e-5) * t1
    ec = real(0.01675104e0) - (real(0.418e-4) + real(0.126e-6) * t1) * t1
    angin = real(23.452294e0) - (real(0.0130125e0) + real(0.164e-5) * t1) * t1
    if fjd.dtype == torch.float32:
        quotient = torch.div(svt6 * cyear, year - tyear)
        # Cancel the large quotient analytically before multiplying its fraction.
        deleqn = ((jdor - jd).to(fjd.dtype) * (year - tyear) / cyear + svt6
            - (quotient - torch.floor(quotient)) * (year - tyear) / cyear)
    else:
        jdoe = torch.trunc(jdor + torch.div(svt6 * cyear, year - tyear)).to(torch.int64)
        deleqn = (jdoe - jd).to(fjd.dtype) * (year - tyear) / cyear
    year_fraction = year
    year = year + real(365.0)
    sni = torch.sin(angin / degrad)
    tini = torch.div(real(1.0), torch.tan(angin / degrad))
    er = torch.sqrt((real(1.0) + ec) / (real(1.0) - ec))
    qq = deleqn * tpi / year

    def eccentric_anomaly(mean: torch.Tensor) -> torch.Tensor:
        e1 = torch.ones_like(mean)
        delta = torch.ones_like(mean)
        for _ in range(11):
            active = delta > ccr
            ep = e1 - (e1 - ec * torch.sin(e1) - mean) / (real(1.0) - ec * torch.cos(e1))
            delta = torch.where(active, torch.abs(e1 - ep), delta)
            e1 = torch.where(active, ep, e1)
        return e1

    if fjd.dtype == torch.float32:
        offset = jd - jdor
        cycles = torch.trunc(offset.to(fjd.dtype) / year).to(torch.int64)
        # Keep the small fractional-year coefficient before adding 365.
        dat = (offset - 365 * cycles).to(fjd.dtype) - cycles.to(fjd.dtype) * year_fraction - tpp + fjd
    else:
        dat = (jd - jdor).to(fjd.dtype) - tpp + fjd
    date = _fortran_mod(dat, year)
    em = tpi * date / year
    # Both Newton solves (qq, then em) run element by element in one loop: the same arithmetic.
    anomaly = eccentric_anomaly(torch.stack((qq, em)))
    eq = real(2.0) * torch.atan(er * torch.tan(real(0.5) * anomaly[0]))
    e1 = anomaly[1]
    w1 = real(2.0) * torch.atan(er * torch.tan(real(0.5) * e1))
    r1 = real(1.0) - ec * torch.cos(e1)
    sindec = sni * torch.sin(w1 - eq)
    cosdec = torch.sqrt(real(1.0) - sindec * sindec)
    dlt = torch.asin(sindec)
    if fjd.dtype == torch.float32:
        # asin loses right-ascension accuracy at the solstices; atan2 keeps both components.
        alp = torch.atan2(torch.cos(angin / degrad) * torch.sin(w1 - eq), torch.cos(w1 - eq))
    else:
        alp = torch.asin(torch.tan(dlt) * tini)
        alp = torch.where(torch.cos(w1 - eq) < 0.0, con_pi - alp, alp)
    alp = torch.where(alp < 0.0, alp + tpi, alp)
    sun = tpi * (date - deleqn) / year
    sun = torch.where(sun < 0.0, sun + tpi, sun)
    sollag = sun - alp - real(0.03255e0)
    return r1, sollag, sindec, cosdec


def _coszmn(
    *,
    xlon: torch.Tensor,
    sinlat: torch.Tensor,
    coslat: torch.Tensor,
    solhr: float | torch.Tensor,
    sollag: float | torch.Tensor,
    sindec: float | torch.Tensor,
    cosdec: float | torch.Tensor,
    deltsw: float,
    deltim: float,
    con_pi: float,
) -> torch.Tensor:
    """Port `module_radiation_astronomy::coszmn` for checkpoint-shaped columns."""

    pid12 = con_pi / 12.0
    ratio = deltsw / deltim
    whole = math.floor(ratio)
    nswr = max(1, whole + int(ratio - whole >= 0.5))
    nstp = max(6, nswr)
    anginc = pid12 * (deltsw / 3600.0) / float(nstp)
    solang = pid12 * (solhr - 12.0)
    coszen = torch.zeros_like(xlon)
    istsun = torch.zeros_like(xlon, dtype=torch.int64)
    for it in range(1, nstp + 1):
        cns = solang + (float(it) - 0.5) * anginc + sollag
        coszn = sindec * sinlat + cosdec * coslat * torch.cos(xlon + cns)
        coszen = coszen + torch.clamp(coszn, min=0.0)
        istsun = istsun + (coszn > CZLIMT).to(dtype=torch.int64)
    divisor = torch.clamp_min(istsun, 1).to(dtype=xlon.dtype)
    return torch.where((istsun > 0) & (coszen != 0.0), coszen / divisor, coszen)
