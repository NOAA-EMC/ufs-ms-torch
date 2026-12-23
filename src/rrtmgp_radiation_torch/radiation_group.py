# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""RRTMGP radiation group of the GFS v17 suite.

This module ports the radiation group of the custom suite
``MPAS_GFS_v17_tempo_rrtmgp`` (ccpp-physics of GFS v17 with the changes noted
below, rte-rrtmgp v1.7):

``GFS_rrtmgp_setup`` -> ``GFS_rrtmgp_pre`` -> ``GFS_radiation_surface`` ->
``GFS_rrtmgp_cloud_mp`` -> ``GFS_rrtmgp_cloud_overlap`` ->
``GFS_cloud_diagnostics`` -> ``rrtmgp_aerosol_optics`` -> ``rrtmgp_sw_main`` -> ``rrtmgp_lw_main`` ->
``GFS_radiation_post``.

Layout follows the package checkpoint convention: layer fields are
``[nlay, ncol]``, interface fields ``[nlay+1, ncol]``, g-point fields
``[ngpt, nlay, ncol]``; the vertical index 0 is the surface (``top_at_1`` is
false for the MPAS host, which is the only orientation supported here).

Scope and declared inputs:

* ``GFS_radiation_surface`` uses the profile's uncoupled Noah-MP
  ``ialb=iems=2`` inputs (``frac_grid`` either way). ``GFS_cloud_diagnostics``
  ports bottom-up ``gethml`` (maximum-random or decorrelation length). ``fluxr``
  retains the source accumulation order. Solar astronomy uses a tensor NCEP date
  (or static date tuple) and the ``isol=0`` source constant or the ``isol=2``
  annual table, with all orbit arithmetic on the numerical device.
* Supported runtime configuration: ``iovr`` maximum-random (1) or
  decorrelation length (3, GFS v17), ``isubc_sw = isubc_lw = 2`` (host seeds),
  ``doGP_lwscat``, one Gauss angle, ``iaerflg = 0`` (no aerosol) or MERRA-2
  ``iaer = 1011`` (``merra2.py``), ``ico2`` 0 or 2, no MYNN, SAMF deep
  convection, ``rrtmgp_*_phys_blksz = 1``. Other values raise.
* McICA random numbers come from a native port of the GFS
  ``mersenne_twister`` generator seeded with ``icsdsw``/``icsdlw``.

The rte-rrtmgp v1.7 kernels used here (level Planck source, LW quadrature,
``tau_thresh`` series, SW ``min_k``/``min_mu0`` and the direct-beam clamps)
are written in this module; the gas-optics interpolation and the cloud
look-up tables reuse the package kernels, whose Fortran counterparts did not
change numerically between 74a0e09 and v1.7.

All tensor work is torch; branches are masks. Static configuration and offline
coefficient preparation remain host-side. Date/hour and solar scalars can stay
on the numerical device. This does not close skipped-step lifecycle ownership.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping


import torch
from mpas_pytorch import _torch_compat as torch_compat
from tempo_torch import mp_tempo as tempo_mp_tempo
from tempo_torch import torch_native as tempo_native


def static_tensor(values, *, dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    """Device copy of a static host constant, built once per values, dtype and device.

    A per-call host constant costs a pageable copy and a stream sync on CUDA and
    blocks graph capture. Callers must not modify the result in place.
    """
    if torch.compiler.is_compiling():  # traced as a graph constant; no cache lookup
        return torch.tensor(values, dtype=dtype, device=device)
    return _static_tensor(_freeze(values), dtype, torch.device(device), torch.is_inference_mode_enabled())


def _freeze(values):
    return tuple(_freeze(v) for v in values) if isinstance(values, (list, tuple)) else values


def _exact(values):
    """Cache key that keeps -0.0 apart from 0.0 and matches NaN to itself."""
    if isinstance(values, tuple):
        return tuple(_exact(v) for v in values)
    return values.hex() if isinstance(values, float) else values


_STATIC_TENSORS: dict = {}


def _static_tensor(values, dtype, device, inference):
    key = (_exact(values), dtype, device, inference)
    cached = _STATIC_TENSORS.get(key)
    if cached is None:
        cached = _STATIC_TENSORS[key] = torch.tensor(values, dtype=dtype, device=device)
    return cached

from .cloud import compute_hogan_decorrelation_length
from .gas_optics import (
    AVOGADRO,
    GRAV,
    M_DRY,
    M_H2O,
    ReducedGasOpticsTable,
    _GasInterpolationPlan,
    _build_interpolation_plan,
    _build_plan_and_major,
    _interpolation_coordinates_tensor,
    _interp_planck_tensor,
    _interp3d_all_gpoints,
    _interp3d_lw_major_planck,
    _interp3d_lw_major_planck_tensor,
    _accumulate_minor_tau,
    _accumulate_minor_tau_slots,
    SpectralBlock,
    spectral_block,
    _rayleigh_and_finalize_shortwave,
    compute_shortwave_solar_source,
    reduce_gas_optics_table,
)
from .longwave_main import _longwave_cloud_table_inputs, compute_longwave_cloud_optics_byband
from .post import compute_heating_rate
from .pre import AMDO3, AMDW, compute_nonprognostic_gases, fpvs
from .setup import _coszmn, _solar_state
from .shortwave import (_increment_shortwave_same_spectral_kernel, _shortwave_cloud_table_inputs,
                        compute_shortwave_cloud_optics_byband)
from .tables import RrtmgpTableBundle
from ufs_physics_common.compaction import run_compacted
from ufs_physics_common.precision import wide_dtype
from .diagnostics import radiation_surface, cloud_diagnostics, radiation_fluxr
from .merra2 import NBDLW, NBDSW, _aerosol_preparation, merra2_aer_nm, merra2_aod550, merra2_band_optics, merra2_sw_optics

# --- physical constants (physcons.F90 / GFS_rrtmgp_pre / rte-rrtmgp v1.7) -------
CON_G = 9.80665
CON_RD = 287.05
CON_RV = 461.50
CON_EPS = CON_RD / CON_RV
CON_EPSM1 = CON_EPS - 1.0
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_EPSQS = 1.0e-10
CON_TTP = 2.7316e2
CON_PI = 4.0 * math.atan(1.0)
EPS_PRE = 1.0e-6  # GFS_rrtmgp_pre: eps
ONEMINUS = 1.0 - EPS_PRE
FTINY = 1.0e-12
WP_EPS = 2.220446049250313e-16  # epsilon(1._wp)


def _optics_eps(dtype: torch.dtype) -> float:
    """``3*tiny(1._wp)`` (``mo_optical_props_kernels``) of the working dtype."""
    return 3.0 * torch.finfo(dtype).tiny
PI_RTE = math.acos(-1.0)
LW_TAU_THRESH = math.sqrt(math.sqrt(WP_EPS))
SW_MIN_K = 1.0e4 * WP_EPS
SW_MIN_MU0 = math.sqrt(WP_EPS)
_SW_LAYER_CHUNK = 8
# Levels per compiled region call of the LW and SW sweeps; each level computes as before, so any block gives the
# same values. Larger blocks make fewer region calls (host dispatch) and larger graphs (compile time).
_LEVEL_BLOCK = 16
# G-points per spectral block of the inference gas optics (_spectral_blocks): the banded LW and SW solves form each
# block's gas optics in their band loop, so only one block's spectra are live, not the whole spectrum's. Any block
# size gives the same values; larger blocks make fewer graphs and more memory.
_SPECTRAL_BLOCK_GPOINTS = 16
GAUSS_DS_1 = 1.0 / 0.6096748751  # rte_lw gauss_Ds(1,1)
CZLIMT_DAY = 0.0001  # GFS_rrtmgp_pre daylight threshold

# GFS_rrtmgp_cloud_mp module parameters
RELIQ_DEF = 10.0
REICE_DEF = 50.0
# module_mp_thompson effective-radius bounds used by cmp_reff_TEMPO
RE_QC_MIN, RE_QC_MAX = 2.50e-6, 50.0e-6
RE_QI_MIN, RE_QI_MAX = 2.50e-6, 125.0e-6
RE_QS_MIN, RE_QS_MAX = 5.00e-6, 999.0e-6

# rrtmgp_lw_cloud_optics precipitation absorption
ABSRAIN = 0.33e-3
ABSSNOW0 = 1.5
# rrtmgp_sw_cloud_optics precipitation coefficients
SW_A0R = 3.07e-3
SW_A0S = 0.0
SW_A1S = 1.5
SW_B0R = (0.496, 0.466, 0.437, 0.416, 0.391, 0.374, 0.352, 0.183, 0.048, 0.012, 0.000, 0.000, 0.000, 0.000)
SW_B0S = (0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000)
SW_B1S = (0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.62e-5, 1.62e-5, 0.000, 0.000, 0.000, 0.000)
SW_C0R = (0.980, 0.975, 0.965, 0.960, 0.955, 0.952, 0.950, 0.944, 0.894, 0.884, 0.883, 0.883, 0.883, 0.883)
SW_C0S = (0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.700, 0.700, 0.700, 0.700)
NIR_UVVIS_BND = (12850.0, 16000.0)
UVB_BND_LOWER = 29000.0

IMP_PHYSICS_THOMPSON = 8
IMP_PHYSICS_GFDL = 11
IMP_PHYSICS_TEMPO = 88


class RadiationConfigError(ValueError):
    """Raised for a configuration the Fortran radiation group would reject or that is not ported."""


@dataclass(frozen=True)
class RadiationConfig:
    """Host scalars of the radiation group (``GFS_Control`` and constants)."""

    imp_physics: int
    ntcw: int
    ntiw: int
    ntrw: int
    ntsw: int
    ntgl: int
    ntinc: int
    ntoz: int
    ntrac: int
    nleffr: int
    nieffr: int
    nseffr: int
    lmfshal: bool
    lmfdeep2: bool
    imfdeepcnv: int
    imfdeepcnv_samf: int
    imfdeepcnv_gf: int
    do_mynnedmf: bool
    ltaerosol: bool
    lgfdlmprad: bool
    doGP_smearclds: bool
    ico2: int
    iovr: int
    iovr_convcld: int
    idcor: int
    isubc_sw: int
    isubc_lw: int
    iaerflg: int
    swhtr: bool
    lwhtr: bool
    doGP_lwscat: bool
    nGauss_angles: int
    nrghice: int
    tend_opt_lwrad: int
    tend_opt_swrad: int
    lsswr: bool
    lslwr: bool
    fhswr: float
    fhlwr: float
    dtp: float
    dtf: float
    solhr: float | torch.Tensor
    solcon: float | torch.Tensor
    jdat: tuple[int, ...] | torch.Tensor
    co2_year: int
    co2_month: int
    slag: float | None = None
    sdec: float | None = None
    cdec: float | None = None
    rrtmgp_sw_phys_blksz: int = 1
    rrtmgp_lw_phys_blksz: int = 1
    use_LW_jacobian: bool = False
    ialb: int = 2
    iems: int = 2
    lsm: int = 2
    frac_grid: bool = False
    cplice: bool = False
    use_cice_alb: bool = False
    lndp_type: int = 0
    min_seaice: float = 1.0e-11
    min_lakeice: float = 0.15
    lssav: bool = True
    kb: int = 0
    kd: int = 0
    kt: int = 0
    con_pi: float = CON_PI
    # v17 radiation options (host-prepared data; see ``ufs_mpas_ccpp.initialization``):
    # isol = 2 annual solar constant and ico2 = 2 monthly CO2 tables by model year
    # (index year - data_year0, a 0-d int64 tensor: an int would be compiled into the radiation regions, which
    # would serve no other start year), iaermdl = 1 MERRA-2 climatology and optics, and the date at
    # ``fhour`` of the phys_time_vary aerosol interpolation.
    isol: int = 0
    iaermdl: int = 0
    data_year0: int | torch.Tensor = 0
    solc0: torch.Tensor | None = None
    co2_monthly: torch.Tensor | None = None
    co2_global: torch.Tensor | None = None
    merra2: Any = None
    merra2_optics: Any = None
    aer_jdat: torch.Tensor | None = None

    def require_supported(self) -> None:
        """Refuse a configuration outside the ported one."""

        problems = []
        if self.iovr not in (1, 3) or self.iovr_convcld != 1:
            problems.append(f"iovr={self.iovr}, iovr_convcld={self.iovr_convcld} (only maximum-random=1 and "
                            "decorrelation-length=3 with maximum-random convective overlap are ported)")
        if self.isubc_sw != 2 or self.isubc_lw != 2:
            problems.append(f"isubc_sw={self.isubc_sw}, isubc_lw={self.isubc_lw} (only host seeds=2 are ported)")
        if self.idcor != 1:
            problems.append(f"idcor={self.idcor} (only Hogan=1 is ported)")
        if self.iaerflg != 0 and not (self.iaermdl == 1 and self.iaerflg == 11):
            problems.append(f"iaermdl={self.iaermdl}, iaerflg={self.iaerflg} (only no aerosol and MERRA-2 "
                            "iaer=1011 are ported)")
        if self.iaerflg != 0 and (self.merra2 is None or self.merra2_optics is None or self.aer_jdat is None):
            problems.append("MERRA-2 aerosol needs the prepared climatology, optics and aer_jdat")
        if self.isol not in (0, 2) or (self.isol == 2 and self.solc0 is None):
            problems.append(f"isol={self.isol} (only 0 and 2 with prepared annual values are ported)")
        if self.ico2 not in (0, 2) or (self.ico2 == 2 and self.co2_monthly is None):
            problems.append(f"ico2={self.ico2} (only 0 and 2 with prepared monthly tables are ported)")
        if not self.doGP_lwscat or self.nGauss_angles != 1:
            problems.append("only doGP_lwscat=T with one Gauss angle is ported")
        if self.do_mynnedmf:
            problems.append("MYNN PBL clouds are not ported")
        if self.imfdeepcnv != self.imfdeepcnv_samf:
            problems.append(f"imfdeepcnv={self.imfdeepcnv} (only SAMF is ported)")
        if self.doGP_smearclds:
            problems.append("doGP_smearclds=T is not ported")
        if self.ltaerosol:
            problems.append("aerosol-aware TEMPO/Thompson effective radii are not ported")
        if not (self.lsswr and self.lslwr):
            problems.append("radiation-off steps are not ported")
        if self.rrtmgp_sw_phys_blksz != 1 or self.rrtmgp_lw_phys_blksz != 1:
            problems.append("only rrtmgp_{sw,lw}_phys_blksz = 1 is ported (block-level cloud decisions and cldtausw)")
        if self.use_LW_jacobian:
            problems.append("the LW surface-temperature Jacobian is not ported")
        if problems:
            raise RadiationConfigError("; ".join(problems))


# ---------------------------------------------------------------------------
# Mersenne Twister (GFS ``Radiation/mersenne_twister.f``)
# ---------------------------------------------------------------------------
_MT_N = 624
_MASK32 = 0xFFFFFFFF
_MT_UPPER = 0x80000000
_MT_LOWER = 0x7FFFFFFF
_MT_MATA = 0x9908B0DF  # mata = -1727483681
_MT_TMASKB = 0x9D2C5680  # tmaskb = -1658038656
_MT_TMASKC = 0xEFC60000  # tmaskc = -272236544
_MT_DEFAULT_SEED = 4357
_MT_DENOM = 4294967295.0  # 2**32 - 1


def _mt_seed_powers() -> tuple[int, ...]:
    powers = [1]
    for _ in range(1, _MT_N):
        powers.append((powers[-1] * 69069) & _MASK32)
    return tuple(powers)


_MT_SEED_POWERS = _mt_seed_powers()


def _mulmod32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``(a*b) mod 2**32`` for operands in ``[0, 2**32)`` without int64 overflow."""

    lo = b & 0xFFFF
    hi = b >> 16
    return (a * lo + (((a * hi) & 0xFFFF) << 16)) & _MASK32


# The generator state is held as int32 bit patterns of the unsigned words (half the bytes of int64): the twist has
# only and/or/xor and right shifts, the latter made logical by masking off the sign extension. _unsigned widens.
_MT_UPPER32 = _MT_UPPER - (1 << 32)
_MT_MATA32 = _MT_MATA - (1 << 32)


def _unsigned(words: torch.Tensor) -> torch.Tensor:
    """int32 bit patterns of unsigned 32-bit words as their int64 values."""
    return words.to(torch.int64) & _MASK32


def _mt_mix(cur: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    """``(y >> 1) ^ mag01(y & 1)`` with ``y`` the upper bit of ``cur`` and the lower bits of ``nxt`` (int32 words)."""

    y = (cur & _MT_UPPER32) | (nxt & _MT_LOWER)
    return ((y >> 1) & _MT_LOWER) ^ ((y & 1) * _MT_MATA32)


def _mt_twist(mt: torch.Tensor) -> torch.Tensor:
    """One state regeneration of ``random_number_t`` (``mti >= n``), in four ordered slices.

    ``mt(kk) = mt(kk+m) ^ mix(mt(kk), mt(kk+1))``: the mix terms of ``kk = 0 .. n-2`` read only the
    old state, so they are formed at once; the four XOR slices then follow the source order
    (``kk >= n-m`` reads new words). Integer XOR is exact, so the words equal the per-slice form.

    The slices after the first read ``new0`` and the mix terms, not ``new1``: XOR is exact and associative, so
    ``new0[:169] ^ mix[227:396]`` is ``new1[:169]``. Read by three slices, ``new1`` (five reads of ``mt``) would be
    stored by a kernel of its own and read back (Inductor's reuse rule); this way each slice forms its words in the
    one kernel that writes the state.
    """

    mix = _mt_mix(mt[:, 0:623], mt[:, 1:624])
    new0 = mt[:, 397:624] ^ mix[:, 0:227]  # kk = 0 .. n-m-1, old mt(kk+m)
    new1 = new0 ^ mix[:, 227:454]  # kk = 227 .. 453, new mt(kk-227)
    new2 = new0[:, 0:169] ^ mix[:, 227:396] ^ mix[:, 454:623]  # kk = 454 .. 622: new1[:, 0:169] ^ mix
    # kk = n-1: new mt(m-1) = new1[:, 169:170] and new mt(0)
    new3 = new0[:, 169:170] ^ mix[:, 396:397] ^ _mt_mix(mt[:, 623:624], new0[:, 0:1])
    return torch.cat((new0, new1, new2, new3), dim=1)


def _mt_temper(y: torch.Tensor) -> torch.Tensor:
    y = y ^ (y >> 11)
    y = y ^ ((y << 7) & _MT_TMASKB)
    y = y ^ ((y << 15) & _MT_TMASKC)
    return y ^ (y >> 18)


def _mt_seed_state(seeds: torch.Tensor) -> torch.Tensor:
    """The generator state of each seed (``random_setseed``: seed 0 is 4357, then the 69069 fill), int32 words."""
    seed = seeds.to(dtype=torch.int64).reshape(-1)
    seed = torch.where(seed == 0, torch.full_like(seed, _MT_DEFAULT_SEED), seed) & _MASK32
    powers = static_tensor(_MT_SEED_POWERS, dtype=torch.int64, device=seed.device)
    return _mulmod32(seed.unsqueeze(1), powers.unsqueeze(0)).to(torch.int32)


def gfs_mersenne_twister_words(seeds: torch.Tensor, count: int) -> torch.Tensor:
    """The first ``count`` unsigned source words of each seed's stream, int64 ``[nseed, count]``."""
    state = _mt_seed_state(seeds)
    # The twist is serial over blocks; tempering is word by word, so it runs once on the words read.
    blocks = []
    for _ in range((int(count) + _MT_N - 1) // _MT_N):
        state = _mt_twist(state)
        blocks.append(state)
    del state
    words = torch.cat(blocks, dim=1)[:, : int(count)]
    del blocks
    return _mt_temper(_unsigned(words))


def gfs_mersenne_twister_uniform(seeds: torch.Tensor, count: int) -> torch.Tensor:
    """Source FP64 uniforms: the unsigned words divided by ``2**32 - 1``."""
    return gfs_mersenne_twister_words(seeds, count).to(dtype=torch.float64) / _MT_DENOM


def _uniform_cut(threshold: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The threshold side of ``u > t`` for integer words (``_greater_than_cut``): ``(cutoff, negative, below_one)``."""
    if threshold.dtype != torch.float32:
        raise TypeError("integer McICA predicates require FP32 thresholds")
    # floor(t*(2**32-1)) without rounding the uniforms or using device FP64.
    # Scaling by 2**32 is exact. Nonintegral q has a fractional part greater
    # than t; integral positive q needs the one-word correction. n=0 also
    # covers tiny thresholds on devices that flush subnormal input values.
    inside = (threshold > 0.0) & (threshold < 1.0)
    t = torch.where(inside, threshold, torch.zeros_like(threshold))
    q = t * 4294967296.0
    n = torch.floor(q).to(torch.int64)
    remainder = q - n.to(torch.float32)
    cutoff = n - ((n > 0) & (remainder < t)).to(torch.int64)
    # MPS comparisons flush negative subnormals. Their sign bits remain exact;
    # exclude -0 explicitly. The final comparison still excludes either NaN.
    bits = threshold.view(torch.int32)
    negative = (bits < 0) & (bits != -2147483648)
    return cutoff, negative, threshold < 1.0


def _greater_than_cut(draws: torch.Tensor, cut: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """``draws > threshold`` for source uniforms (``cut = (threshold,)``) or integer words (``cut = _uniform_cut``)."""
    if draws.dtype != torch.int64:
        return draws > cut[0]
    cutoff, negative, below_one = cut
    return ((draws > cutoff) | negative) & below_one


def _less_equal_cut(draws: torch.Tensor, cut: tuple[torch.Tensor, ...], nan: torch.Tensor) -> torch.Tensor:
    """``draws <= threshold`` for source uniforms (``cut = (threshold,)``) or integer words (``cut = _uniform_cut``;
    ``nan``: where the threshold is NaN, which no draw is at or below)."""
    if draws.dtype != torch.int64:
        return draws <= cut[0]
    return ~_greater_than_cut(draws, cut) & ~nan


def _mcica_cuts(cld_frac, overlap_param, *, iovr: int, integer: bool, column_cloudy=None):
    """Per-layer operands of the mask predicates, every layer at once (``[nlay, ncol]`` each): the cut of the
    threshold ``1 - cld_frac``, and per overlap rule its layer flags (maximum-random: where a cloudy run opens, layer
    0 set so that its own draw is carried; decorrelation: the cut of the bound ``overlap(l-1)``, its NaN flag, the
    first-cloudy-layer and in-run flags). ``column_cloudy`` (``[ncol]``): the flags that set mask elements also
    require it (``mcica_cloud_mask``)."""
    nlay = cld_frac.shape[0]
    threshold = 1.0 - cld_frac
    cut = _uniform_cut(threshold) if integer else (threshold,)
    cloudy = cld_frac > 0.0
    level = torch.arange(nlay, device=cld_frac.device).unsqueeze(1)
    previous = (level[:, 0] - 1).clamp_min(0)
    keep = (lambda flags: flags) if column_cloudy is None else (lambda flags: flags & column_cloudy.unsqueeze(0))
    if iovr != 3:
        reset = (cloudy & ~cloudy.index_select(0, previous)) | (level == 0)
        return cut, (keep(cloudy), reset)
    bound = overlap_param.index_select(0, previous)
    bound_cut = _uniform_cut(bound) if integer else (bound,)
    first = torch.argmax(cloudy.to(torch.int8), dim=0).unsqueeze(0)
    last = (nlay - 1 - torch.argmax(cloudy.flip(0).to(torch.int8), dim=0)).unsqueeze(0)
    at_first = keep((level == first) & cloudy.any(0))
    between = keep((level > first) & (level <= last) & cloudy.any(0))
    return cut, (bound_cut, torch.isnan(bound), at_first, between)


def _mcica_layer_maxrand(draws, local, cut, cloudy, reset):
    """One layer of the maximum-random mask, ``[ncol, ngpt]`` words (int32 bit patterns of the generator state,
    tempered here, or FP64 uniforms; ``mcica_cloud_mask``): the draw that opened the cloudy run is carried."""
    local = torch.where(reset.unsqueeze(1), draws, local)
    values = _mt_temper(_unsigned(local)) if local.dtype == torch.int32 else local
    cut = tuple(x.unsqueeze(1) for x in cut)
    return (cloudy.unsqueeze(1) & _greater_than_cut(values, cut)).t().contiguous(), local


def _mcica_layer_dcorr(draws, above, cut, bound_cut, bound_nan, at_first, between):
    """One layer of the decorrelation-length mask (``rrtmgp_sampling::sampled_mask`` with ``overlap_param``),
    ``[ncol, ngpt]`` words of this layer (``draws``) and of the layer above (``above``): int32 bit patterns of the
    generator state, tempered here, or FP64 uniforms (``mcica_cloud_mask``)."""
    if draws.dtype == torch.int32:
        draws, above = _mt_temper(_unsigned(draws)), _mt_temper(_unsigned(above))
    cut = tuple(x.unsqueeze(1) for x in cut)
    own = _greater_than_cut(draws, cut)
    below = _greater_than_cut(above, cut)
    use_below = _less_equal_cut(draws, tuple(x.unsqueeze(1) for x in bound_cut), bound_nan.unsqueeze(1))
    inner = torch.where(use_below, below, own)
    return ((at_first.unsqueeze(1) & own) | (between.unsqueeze(1) & inner)).t().contiguous()


def mcica_cloud_mask(seeds: torch.Tensor, cld_frac: torch.Tensor, overlap_param: torch.Tensor | None, *, ngpt: int,
                     iovr: int, region=None, column_cloudy: torch.Tensor | None = None,
                     packed: bool = False) -> torch.Tensor:
    """McICA cloud mask ``[ngpt, nlay, ncol]`` (``sampled_mask`` of the draws) without the draws of the whole column.

    The source draws ``ngpt * nlay`` numbers per column from its Mersenne Twister, layer by layer (``rng3D(:, iLay,
    col)``), and compares them with the layer's cloud fraction. Here the generator is twisted one block at a time and
    each layer's ``ngpt`` words are compared as soon as they exist; the overlap rules need only the layer above
    (decorrelation: ``r(l-1)``; maximum-random: the draw that opened the current cloudy run, carried). The same words
    and the same predicates give the same mask bit for bit. No word array of the column exists (``ngpt * nlay``
    int64 per column, 9 GB at 60 km for LW), and with ``region`` the twist and each layer are their own regions, so
    spent twist blocks are released (one region over all layers keeps every block until its last kernel). FP32
    compares the integer words, FP64 the source uniforms (words / (2**32 - 1)). Tempering is word by word, so FP32
    tempers each layer's words in its layer region, as it reads them: the twist region writes the state only.
    ``column_cloudy`` (``[ncol]``): the mask ANDed with it, as each layer is formed (an AND of the whole mask
    afterwards would read and write it again).
    ``packed``: each layer's row is stored eight g-points per byte as it is formed (``pack_gpoint_mask``), so the
    mask is ``[ceil(ngpt / 8), nlay, ncol]`` bytes; the band solves read a band's rows from it (``gpoint_mask_rows``).
    The boolean mask is 1 byte per element and live through the band solves.
    """
    nlay, ncol = cld_frac.shape
    if cld_frac.dtype not in (torch.float32, torch.float64):
        raise TypeError("McICA physical thresholds must be FP32 or FP64")
    integer = cld_frac.dtype == torch.float32
    call = (lambda fn: fn) if region is None else region
    state = call(_mt_seed_state)(seeds)
    cut, flags = call(_mcica_cuts)(cld_frac, overlap_param, iovr=iovr, integer=integer, column_cloudy=column_cloudy)
    made, blocks = 0, {}  # twisted blocks made so far; the ones still to be read, by index
    width = max(_MT_N, ngpt)  # row stride of an integer layer's words (a block slice, or joined pieces)
    # The words above layer 0 (never read: layer 0 is never inside a cloudy run that started above it), a tensor of
    # the layers' layout, not layer 0's own words: a region called with one tensor in two arguments is a graph of its
    # own.
    unread = (cld_frac.new_zeros((ncol, width), dtype=torch.int32)[:, :ngpt] if integer
              else cld_frac.new_zeros((ncol, ngpt), dtype=torch.float64))

    def layer_draws(lay):
        nonlocal state, made
        start, stop = lay * ngpt, (lay + 1) * ngpt  # the layer's words in the column's stream
        while made * _MT_N < stop:
            state = blocks[made] = call(_mt_twist)(state)
            made += 1
        last = (stop - 1) // _MT_N
        pieces = [blocks[b][:, max(start - b * _MT_N, 0):stop - b * _MT_N] for b in range(start // _MT_N, last + 1)]
        for b in [b for b in blocks if b < last]:
            del blocks[b]
        if len(pieces) == 1:
            words = pieces[0]  # [ncol, ngpt] int32 state words, a slice of the block
        elif integer:
            # A layer spanning two twist blocks is joined into rows with a block's stride, so every layer region
            # sees one signature (a tuple of pieces, whose widths change with the layer, was a graph per width).
            words, at = state.new_empty((ncol, width))[:, :ngpt], 0
            for piece in pieces:
                words[:, at:at + piece.shape[1]].copy_(piece)
                at += piece.shape[1]
        else:
            words = torch.cat(pieces, dim=1)
        return words if integer else _mt_temper(_unsigned(words)).to(dtype=torch.float64) / _MT_DENOM

    rows = []
    if iovr == 3:  # the decorrelation-length overlap (rrtmgp_sampling::sampled_mask with overlap_param)
        bound_cut, bound_nan, at_first, between = flags
        above = None
        for lay in range(nlay):
            draws = layer_draws(lay)
            layer = _mcica_layer_dcorr_packed if packed else _mcica_layer_dcorr
            rows.append(call(layer)(draws, unread if above is None else above, tuple(x[lay] for x in cut),
                                    tuple(x[lay] for x in bound_cut), bound_nan[lay], at_first[lay], between[lay]))
            above = draws
    else:  # maximum-random (sampled_mask without overlap_param)
        cloudy, reset = flags
        local = None
        # Layer 0's carried words: the layout of the region's own output (``torch.where``: contiguous), never read.
        unread_local = cld_frac.new_zeros((ncol, ngpt), dtype=torch.int32 if integer else torch.float64)
        for lay in range(nlay):
            draws = layer_draws(lay)
            layer = _mcica_layer_maxrand_packed if packed else _mcica_layer_maxrand
            row, local = call(layer)(draws, unread_local if local is None else local, tuple(x[lay] for x in cut),
                                     cloudy[lay], reset[lay])
            rows.append(row)
    return torch.stack(rows, dim=1)


def pack_gpoint_mask(mask: torch.Tensor) -> torch.Tensor:
    """A boolean mask ``[ngpt, ...]`` as bytes ``[ceil(ngpt / 8), ...]``: g-point ``i`` is bit ``i % 8`` of byte
    ``i // 8`` (``gpoint_mask_rows`` reads it back)."""
    ngpt, rest = mask.shape[0], mask.shape[1:]
    bits = torch.nn.functional.pad(mask.to(torch.int32).reshape(ngpt, -1), (0, 0, 0, -ngpt % 8))
    shift = torch.arange(8, dtype=torch.int32, device=mask.device).view(1, 8, 1)
    return (bits.view(-1, 8, bits.shape[1]) << shift).sum(1).to(torch.uint8).view(-1, *rest)


def _mcica_layer_maxrand_packed(draws, local, cut, cloudy, reset):
    """``_mcica_layer_maxrand`` with the layer's row packed in its region (``pack_gpoint_mask``)."""
    row, local = _mcica_layer_maxrand(draws, local, cut, cloudy, reset)
    return pack_gpoint_mask(row), local


def _mcica_layer_dcorr_packed(draws, above, cut, bound_cut, bound_nan, at_first, between):
    """``_mcica_layer_dcorr`` with the layer's row packed in its region (``pack_gpoint_mask``)."""
    return pack_gpoint_mask(_mcica_layer_dcorr(draws, above, cut, bound_cut, bound_nan, at_first, between))


def gpoint_mask_rows(packed: torch.Tensor, gpoints: torch.Tensor) -> torch.Tensor:
    """The boolean rows ``gpoints`` (0-based g-point indices, ``[n]``) of a mask packed by ``pack_gpoint_mask``:
    ``[n, ...]``, equal to the unpacked mask's rows."""
    shift = (gpoints & 7).to(torch.uint8).view(-1, *(1,) * (packed.dim() - 1))
    return (torch.bitwise_right_shift(packed.index_select(0, gpoints >> 3), shift) & 1).to(torch.bool)


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------
def _level_major_bands(values: torch.Tensor) -> torch.Tensor:
    """A band array computed as ``[nlay, nband, ncol]`` (``band_axis=1`` of its producer), written level-major and
    returned as its transposed view ``[nband, nlay, ncol]``: the band solves read its band rows column-innermost, and
    the compiled producer reads each layer's rows once for all bands. Computed band-major and transposed here, the
    producer's kernel would run band-outermost and read its per-layer inputs once per band from memory."""
    return values.contiguous().transpose(0, 1)


def _column_innermost(values: torch.Tensor) -> torch.Tensor:
    """``values``, copied contiguous unless its column (last) axis already has unit stride."""
    return values if values.stride(-1) == 1 else values.contiguous()


def _band_to_gpt(values: torch.Tensor, gpt_to_band: torch.Tensor) -> torch.Tensor:
    return values.index_select(0, gpt_to_band.to(device=values.device, dtype=torch.int64))


def _inc_2str(tau1, ssa1, g1, tau2, ssa2, g2):
    eps = torch.full((), _optics_eps(tau1.dtype), dtype=tau1.dtype, device=tau1.device)
    return _increment_shortwave_same_spectral_kernel(tau1, ssa1, g1, tau2, ssa2, g2, eps)


def _sum_gpoints_by_band_then_bands(flux: torch.Tensor, band_lims_gpt: list[tuple[int, int]]) -> torch.Tensor:
    """``sum(bnd_flux, dim=3)`` of ``ty_fluxes_byband``: sequential g-point sums per band, then over bands."""

    limits = [(int(lo) - 1, int(hi)) for lo, hi in band_lims_gpt]
    total = None
    for lo, hi in limits:
        band = flux[lo]
        for igpt in range(lo + 1, hi):
            band = band + flux[igpt]
        total = band if total is None else total + band
    return total


def _band_sums(flux: torch.Tensor, band_lims_gpt: list[tuple[int, int]]) -> list[torch.Tensor]:
    out = []
    for lo, hi in band_lims_gpt:
        lo0 = int(lo) - 1
        band = flux[lo0]
        for igpt in range(lo0 + 1, int(hi)):
            band = band + flux[igpt]
        out.append(band)
    return out


def _tracer(gq0: torch.Tensor, index_1based: int) -> torch.Tensor:
    return gq0[index_1based - 1]


@torch.inference_mode(False)
def _table_metadata(bundle: RrtmgpTableBundle) -> dict[str, Any]:
    """Host copies of constant coefficient-table metadata, read once per bundle.

    These are configuration constants of the frozen tables (reference
    pressure/temperature limits, LUT radius bounds, band limits), not state;
    the one-time read keeps every later call free of device-to-host transfers.
    """

    if bundle._metadata is not None:
        return bundle._metadata
    lw_gas = bundle.files["lw_gas"].tensors
    lw_cloud = bundle.files["lw_cloud"].tensors
    sw_gas_table = reduce_gas_optics_table(bundle.files["sw_gas"])
    lw_gas_table = reduce_gas_optics_table(bundle.files["lw_gas"])

    def host(t: torch.Tensor) -> list:
        return t.detach().to(device="cpu").tolist()

    meta = {
        "press_min": min(host(lw_gas["press_ref"].reshape(-1))),
        "press_max": max(host(lw_gas["press_ref"].reshape(-1))),
        "temp_min": min(host(lw_gas["temp_ref"].reshape(-1))),
        "temp_max": max(host(lw_gas["temp_ref"].reshape(-1))),
        "radliq_lwr": host(lw_cloud["radliq_lwr"].reshape(-1))[0],
        "radliq_upr": host(lw_cloud["radliq_upr"].reshape(-1))[0],
        "radice_lwr": host(lw_cloud["radice_lwr"].reshape(-1))[0],
        "radice_upr": host(lw_cloud["radice_upr"].reshape(-1))[0],
        "sw_band_lower": [row[0] for row in host(bundle.files["sw_gas"].tensors["bnd_limits_wavenumber"])],
        "sw_band_lims_gpt": [tuple(int(v) for v in row) for row in host(sw_gas_table.band_lims_gpt)],
        "lw_band_lims_gpt": [tuple(int(v) for v in row) for row in host(lw_gas_table.band_lims_gpt)],
    }
    # Each band's g-points share one (lower, upper) flavor pair: (first g-point, end, lower, upper),
    # 0-based, covering every g-point in order (the banded LW major interpolation, the spectral blocks' flavor views).
    for name, table in (("lw", lw_gas_table), ("sw", sw_gas_table)):
        flavor = host(table.gpoint_flavor)
        bands = tuple((lo - 1, hi, int(flavor[0][lo - 1]), int(flavor[1][lo - 1]))
                      for lo, hi in meta[f"{name}_band_lims_gpt"])
        if ([b[0] for b in bands] != [0] + [b[1] for b in bands[:-1]] or bands[-1][1] != len(flavor[0])
                or any(flavor[i][g] != b[2 + i] for b in bands for g in range(b[0], b[1]) for i in range(2))):
            raise ValueError(f"{name.upper()} g-points do not form contiguous bands of one flavor pair")
        meta[f"{name}_band_flavors"] = bands
    # The cloud-table views of every ice roughness are this bundle's setup too. A compiled radiation region guards
    # that cache: filled lazily, a second case in the same process (new tables, empty cache, warm call already made)
    # would miss every variant.
    for role, prepare in (("sw_cloud", _shortwave_cloud_table_inputs), ("lw_cloud", _longwave_cloud_table_inputs)):
        table = bundle.files[role]
        for roughness in range(int(table.dimensions.get("nrghice", table.tensors["lut_extice"].shape[0]))):
            prepare(table, ice_roughness_index=roughness)

    # Table-owned constants survive for exactly this bundle's lifetime. Dynamo
    # guards their contents rather than a temporary object's id in a global cache.
    object.__setattr__(bundle, "_metadata", meta)
    return meta


# ---------------------------------------------------------------------------
# GFS_rrtmgp_pre
# ---------------------------------------------------------------------------


def run_rrtmgp_pre(
    state: Mapping[str, torch.Tensor],
    config: RadiationConfig,
    *,
    tables: RrtmgpTableBundle,
    solar: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Port ``GFS_rrtmgp_pre_run`` (MPAS bottom-up layout) plus ``coszmn``.

    ``solar`` is ``(sollag, sindec, cosdec)`` of ``config.jdat`` when the caller already has them
    (the group computes the solar state once); otherwise they are computed here.
    """

    prsi = state["prsi"]
    prsl = state["prsl"]
    gt0 = state["gt0"]
    gq0 = state["gq0"]
    nlay, ncol = prsl.shape
    meta = _table_metadata(tables)
    press_min, press_max = meta["press_min"], meta["press_max"]
    temp_min, temp_max = meta["temp_min"], meta["temp_max"]

    q_lay = _tracer(gq0, 1)
    q_lay = torch.where(q_lay < 1.0e-6, torch.full_like(q_lay, 1.0e-6), q_lay)
    p_lev = prsi
    p_lay = prsl
    t_lay = gt0
    t_lay = torch.where(t_lay <= temp_min, torch.full_like(t_lay, temp_min + WP_EPS), t_lay)
    p_lay = torch.where(p_lay <= press_min, torch.full_like(p_lay, press_min + WP_EPS), p_lay)
    t_lay = torch.where(t_lay >= temp_max, torch.full_like(t_lay, temp_max - WP_EPS), t_lay)
    p_lay = torch.where(p_lay >= press_max, torch.full_like(p_lay, press_max - WP_EPS), p_lay)

    # radiation_tools::cmp_tlev, bottom-up branch (iTOA = nlay)
    tem2da = torch.log(p_lay)
    tem2db_rows = [torch.log(p_lev[ilev]) for ilev in range(nlay)]
    tem2db_rows[nlay - 1] = torch.log(torch.clamp_min(p_lev[nlay - 1], press_min))
    tem2db = torch.stack(tem2db_rows, dim=0)
    tsfc = state["tsfc"]
    interior = t_lay[:-1] + (t_lay[1:] - t_lay[:-1]) * (tem2db[1:nlay] - tem2da[:-1]) / (tem2da[1:] - tem2da[:-1])
    t_lev = torch.cat((tsfc.unsqueeze(0), interior, t_lay[-1:]), dim=0)
    t_lev = torch.where(t_lev <= temp_min, torch.full_like(t_lev, temp_min + WP_EPS), t_lev)
    t_lev = torch.where(t_lev >= temp_max, torch.full_like(t_lev, temp_max - WP_EPS), t_lev)

    es = torch.minimum(p_lay, fpvs(t_lay))
    qs_lay = torch.maximum(torch.full_like(p_lay, CON_EPSQS), CON_EPS * es / (p_lay + CON_EPSM1 * es))
    relhum = torch.clamp(torch.maximum(torch.full_like(q_lay, CON_EPSQS), q_lay) / qs_lay, min=0.0, max=1.0)
    tv_lay = t_lay * (1.0 + CON_FVIRT * q_lay)

    delta_p = torch.abs(p_lev[1:] - p_lev[:-1])
    con_rdog = CON_RD / CON_G
    log_p_lev = torch.log(p_lev)
    delta_z = con_rdog * torch.abs(log_p_lev[:-1] - log_p_lev[1:]) * tv_lay
    hgtb = [torch.zeros_like(tsfc)]
    for ilay in range(nlay):
        hgtb.append(hgtb[-1] + delta_z[ilay])
    log_p_lay = torch.log(p_lay)
    hgtc = []
    for ilay in range(nlay):
        pfac = torch.abs(log_p_lev[ilay] - log_p_lay[ilay]) / torch.abs(log_p_lev[ilay] - log_p_lev[ilay + 1])
        hgtc.append(hgtb[ilay] + pfac * (hgtb[ilay + 1] - hgtb[ilay]))
    delta_zc = torch.stack([hgtc[0] - hgtb[0]] + [hgtc[ilay] - hgtc[ilay - 1] for ilay in range(1, nlay)], dim=0)

    if config.ntoz <= 0:
        raise RadiationConfigError("climatological ozone (i_o3 <= 0) is not ported")
    o3_lay = torch.clamp_min(_tracer(gq0, config.ntoz), CON_EPSQS)
    vmr_o2, vmr_ch4, vmr_n2o, vmr_co2 = compute_nonprognostic_gases(p_lev)
    if config.co2_monthly is not None:
        vmr_co2 = _co2_from_tables(p_lev, state["xlon"], state["xlat"], config)
    vmr_h2o = torch.where(q_lay != 1.0, (q_lay / (1.0 - q_lay)) * AMDW, torch.zeros_like(q_lay))
    vmr_o3 = torch.where(o3_lay > 0.0, o3_lay * AMDO3, torch.zeros_like(o3_lay))

    tsfg = t_lev[0]
    tsfa = t_lay[0]

    if solar is None:
        _, sollag, sindec, cosdec = _solar_state(
            config.jdat, con_pi=CON_PI, device=state["prsl"].device
        )
    else:
        sollag, sindec, cosdec = solar
    coszen, coszdg = coszmn_with_daily(
        xlon=state["xlon"],
        sinlat=state["sinlat"],
        coslat=state["coslat"],
        solhr=config.solhr,
        sollag=sollag,
        sindec=sindec,
        cosdec=cosdec,
        deltsw=config.fhswr,
        deltim=config.dtf,
    )
    day = coszen >= CZLIMT_DAY
    sfc_emiss_byband = state["semis_prev"].unsqueeze(0).expand(len(meta["lw_band_lims_gpt"]), ncol)
    return {
        "p_lay": p_lay,
        "p_lev": p_lev,
        "t_lay": t_lay,
        "t_lev": t_lev,
        "q_lay": q_lay,
        "qs_lay": qs_lay,
        "relhum": relhum,
        "tv_lay": tv_lay,
        "deltaP": delta_p,
        "deltaZ": delta_z,
        "deltaZc": delta_zc,
        "vmr_o2": vmr_o2,
        "vmr_h2o": vmr_h2o,
        "vmr_o3": vmr_o3,
        "vmr_ch4": vmr_ch4,
        "vmr_n2o": vmr_n2o,
        "vmr_co2": vmr_co2,
        "tsfg": tsfg,
        "tsfa": tsfa,
        "tsfc_radtime": tsfc,
        "coszen": coszen,
        "coszdg": coszdg,
        "day": day,
        "raddt": torch.full((), min(config.fhswr, config.fhlwr), dtype=wide_dtype(prsl), device=prsl.device),
        "sfc_emiss_byband": sfc_emiss_byband,
    }


def _data_year_index(config: RadiationConfig, nyear: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Year index into the host-prepared year tables and the month of ``config.jdat`` (device)."""
    jdat = config.jdat if isinstance(config.jdat, torch.Tensor) else torch.tensor(config.jdat, device=device)
    date = jdat.to(device=device, dtype=torch.int64)
    index = date[0] - config.data_year0
    torch_compat.assert_async((index >= 0) & (index < nyear), "radiation date outside the prepared data years")
    return index, date[1]


def _co2_from_tables(p_lev: torch.Tensor, xlon: torch.Tensor, xlat: torch.Tensor,
                     config: RadiationConfig) -> torch.Tensor:
    """``getgases`` with ``ico2 = 2`` (``ictm = 1``, so ``gco2cyc = 0``) on the prepared tables.

    The source passes ``p_lev/100.`` and compares the upper interface with 788 hPa. ``ilon`` and
    ``ilat`` are Fortran ``int`` truncations clamped to the table range ``1..IMXCO2`` (24) and
    ``1..JMXCO2`` (12). The upstream source clamps only the upper bound: at a pole where
    ``hfpi - xlat < 0`` (float32 grid latitude above pi/2) it gets ``ilat = 0`` and reads
    ``co2vmr_sav`` out of bounds. Deliberate change from GFS v17: both bounds are clamped, in the Fortran
    reference as well, so the pole column reads the first latitude row of its month.
    """
    monthly, glb = config.co2_monthly, config.co2_global
    year, month = _data_year_index(config, monthly.shape[0], p_lev.device)
    raddeg = 180.0 / CON_PI
    hfpi = 0.5 * CON_PI
    tmp = raddeg / 15.0
    xlon1 = torch.where(xlon < 0.0, xlon + CON_PI, xlon)
    xlat1 = hfpi - xlat
    ilon = torch.clamp(torch.trunc(xlon1 * tmp + 1).to(torch.int64), 1, 24)
    ilat = torch.clamp(torch.trunc(xlat1 * tmp + 1).to(torch.int64), 1, 12)
    flat = (month - 1) * 288 + (ilat - 1) * 24 + (ilon - 1)
    # The clamp keeps ilon/ilat in range; the check still catches a month outside 1..12.
    torch_compat.assert_async((flat >= 0).all() & (flat < 12 * 288).all(), "CO2 table index outside the source array")
    column = monthly.index_select(0, year.reshape(1))[0].reshape(-1)[flat]
    upper = (p_lev / 100.0)[1:] >= 788.0
    return torch.where(upper, column.unsqueeze(0), (glb.index_select(0, year.reshape(1))[0] + 0.0).expand_as(column).unsqueeze(0))


def coszmn_with_daily(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """``module_radiation_astronomy::coszmn``: return ``coszen`` and ``coszdg``."""

    pid12 = CON_PI / 12.0
    ratio = deltsw / deltim
    whole = math.floor(ratio)
    nswr = max(1, whole + int(ratio - whole >= 0.5))
    nstp = max(6, nswr)
    anginc = pid12 * (deltsw / 3600.0) / float(nstp)
    solang = pid12 * (solhr - 12.0)
    rstp = 1.0 / float(nstp)
    total = torch.zeros_like(xlon)
    for it in range(1, nstp + 1):
        cns = solang + (float(it) - 0.5) * anginc + sollag
        coszn = sindec * sinlat + cosdec * coslat * torch.cos(cns + xlon)
        total = total + torch.clamp_min(coszn, 0.0)
    coszen = _coszmn(
        xlon=xlon,
        sinlat=sinlat,
        coslat=coslat,
        solhr=solhr,
        sollag=sollag,
        sindec=sindec,
        cosdec=cosdec,
        deltsw=deltsw,
        deltim=deltim,
        con_pi=CON_PI,
    )
    return coszen, total * rstp


# ---------------------------------------------------------------------------
# GFS_rrtmgp_cloud_mp (Thompson/TEMPO branch with SAMF convective clouds)
# ---------------------------------------------------------------------------
def cld_frac_xu_randall(
    p_lay_hpa: torch.Tensor,
    qs_lay: torch.Tensor,
    relhum: torch.Tensor,
    cld_mr: torch.Tensor,
    alpha: float,
    *,
    cond_cfrac_on_rh: bool,
    lam: float = 0.5,
    factor: float = 1.0,
    alpha_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``module_radiation_clouds::cld_frac_XuRandall`` (p in hPa).

    ``alpha_scale`` (a 0-d tensor; None: no op) multiplies ``alpha`` (the trainable ``rad.alpha0`` scale).
    """

    clwt = 1.0e-6 * (p_lay_hpa * 0.001)
    clwm = clwt * factor
    onemrh = torch.clamp_min(1.0 - relhum, 1.0e-10)
    # A real Fortran exponent uses pow, not the scalar-exponent sqrt shortcut.
    power = torch.pow(onemrh * qs_lay, torch.full_like(qs_lay, lam))
    tem1 = torch.div(alpha if alpha_scale is None else alpha * alpha_scale, torch.clamp(power, min=0.0001, max=1.0))
    tem2 = torch.clamp(tem1 * (cld_mr - clwm), min=0.0, max=50.0)
    tem3 = torch.sqrt(torch.sqrt(relhum))
    frac = torch.clamp_min(tem3 * (1.0 - torch.exp(-tem2)), 0.0)
    if cond_cfrac_on_rh:
        frac = torch.where(relhum > 0.99, torch.ones_like(frac), frac)
    return torch.where(cld_mr > clwt, frac, torch.zeros_like(frac))


def cmp_reff_tempo(
    *,
    q_lay: torch.Tensor,
    p_lay: torch.Tensor,
    t_lay: torch.Tensor,
    qc: torch.Tensor,
    qi: torch.Tensor,
    qs: torch.Tensor,
    ni: torch.Tensor,
    lsmask: torch.Tensor,
    nt_c_land_scale: torch.Tensor | None = None,
    nt_c_ocean_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``GFS_rrtmgp_cloud_mp::cmp_reff_TEMPO`` for ``ltaerosol=F`` (microns).

    Uses the TEMPO port's ``*_check_and_update`` and ``effective_radius``
    kernels; requires the CCPP host-constant profile of the TEMPO port.
    ``nt_c_land_scale`` and ``nt_c_ocean_scale`` (0-d tensors; None: no op) multiply the constant cloud
    number of the land rows (``Nt_c_l``) and of the other rows (``Nt_c_o``); ``nu_c`` follows the scaled number.
    """

    tempo_mp_tempo.require_host_constants(False)
    one_minus_q = 1.0 - q_lay
    qv_mp = q_lay / one_minus_q
    rho = CON_EPS * p_lay / (CON_RD * t_lay * (qv_mp + CON_EPS))
    # TEMPO kernels take [ncol, nz]
    rho_c = rho.transpose(0, 1).contiguous()
    qc1d = (qc / one_minus_q).transpose(0, 1).contiguous()
    qi1d = (qi / one_minus_q).transpose(0, 1).contiguous()
    qs1d = (qs / one_minus_q).transpose(0, 1).contiguous()
    ni1d = (ni / one_minus_q).transpose(0, 1).contiguous()
    zeros = torch.zeros_like(rho_c)
    land = torch.round(lsmask).to(dtype=torch.int64)
    ncsave = tempo_native.get_constant_cloud_number(shape=tuple(rho_c.shape), reference=rho_c, land=land)
    if nt_c_land_scale is not None or nt_c_ocean_scale is not None:
        one = torch.ones((), dtype=rho_c.dtype, device=rho_c.device)
        # The rows of get_constant_cloud_number: land == 1 takes Nt_c_l, every other row Nt_c_o.
        ncsave = ncsave * torch.where(land[:, None] == 1, one if nt_c_land_scale is None else nt_c_land_scale,
                                      one if nt_c_ocean_scale is None else nt_c_ocean_scale)
    cloud = tempo_native.cloud_check_and_update(
        rho=rho_c, qc1d=qc1d, nc=zeros, qcten=zeros, ncten=zeros, dt=1.0, odt=1.0, ncsave=ncsave
    )
    ice = tempo_native.ice_check_and_update(rho=rho_c, qi1d=qi1d, ni1d=ni1d, qiten=zeros, niten=zeros, dt=1.0, odt=1.0)
    snow = tempo_native.snow_check_and_update(rho=rho_c, qs1d=qs1d, qsten=zeros, dt=1.0, odt=1.0)
    re_qc, re_qi, re_qs = tempo_native.effective_radius_tensor(
        temp=t_lay.transpose(0, 1).contiguous(),
        l_qc=cloud["l_qc"],
        nc=cloud["nc"],
        ilamc=cloud["ilamc"],
        l_qi=ice["l_qi"],
        ilami=ice["ilami"],
        l_qs=snow["l_qs"],
        rs=snow["rs"],
    )
    effr_liq = torch.clamp(torch.clamp_max(re_qc, RE_QC_MAX), min=RE_QC_MIN) * 1.0e6
    effr_ice = torch.clamp(torch.clamp_max(re_qi, RE_QI_MAX), min=RE_QI_MIN) * 1.0e6
    effr_snow = torch.clamp(torch.clamp_max(re_qs, RE_QS_MAX), min=RE_QS_MIN) * 1.0e6
    return (
        effr_liq.transpose(0, 1).contiguous(),
        effr_ice.transpose(0, 1).contiguous(),
        effr_snow.transpose(0, 1).contiguous(),
    )


def run_rrtmgp_cloud_mp(
    state: Mapping[str, torch.Tensor],
    pre: Mapping[str, torch.Tensor],
    config: RadiationConfig,
    *,
    tables: RrtmgpTableBundle,
    scales: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Port ``GFS_rrtmgp_cloud_mp_run`` for the Thompson/TEMPO microphysics branch.

    ``imp_physics`` other than Thompson (8), GFDL (11) or TEMPO (88) is the
    source's ``else`` error; GFDL and Thompson are not ported
    (Thompson needs ``cmp_reff_Thompson``) and raise as well.

    ``scales`` holds trainable 0-d tensor scales by name (an absent name is no op): ``reliq_conv`` and
    ``reice_conv`` multiply the SAMF cloud radii ``RELIQ_DEF`` and ``REICE_DEF``, ``alpha0`` the grid-scale
    Xu-Randall ``alpha0`` (not the SAMF one, whose cloud fraction is output only), and ``nt_c_land`` and
    ``nt_c_ocean`` the TEMPO cloud numbers of ``cmp_reff_tempo``.
    """
    scales = scales or {}

    if config.imp_physics not in (IMP_PHYSICS_THOMPSON, IMP_PHYSICS_GFDL, IMP_PHYSICS_TEMPO):
        raise RadiationConfigError("ERROR: GFS_rrtmgp_cloud_mp has no cloud coupling for this MP choice")
    if config.imp_physics != IMP_PHYSICS_TEMPO:
        raise RadiationConfigError(
            f"imp_physics={config.imp_physics}: only TEMPO (imp_physics={IMP_PHYSICS_TEMPO}) is supported"
        )
    p_lev = pre["p_lev"]
    p_lay = pre["p_lay"]
    t_lay = pre["t_lay"]
    qs_lay = pre["qs_lay"]
    q_lay = pre["q_lay"]
    relhum = pre["relhum"]
    gq0 = state["gq0"]
    cnvw = state["cnvw"]
    nlay, ncol = p_lay.shape
    p_hpa = p_lay * 0.01
    delta_p_hpa = torch.abs(p_lev[1:] - p_lev[:-1]) * 0.01

    # cloud_mp_SAMF (alpha0 = 200); points without convective water keep their prior values
    clouds_prev = state["clouds_prev"]
    cnv_active = cnvw > 0.0
    tem0 = 1.0e5 / CON_G
    tem1 = torch.clamp(torch.clamp_max((CON_TTP - t_lay) * 0.05, 1.0), min=0.0)
    clwc = torch.clamp_min(cnvw, 0.0) * tem0 * delta_p_hpa
    cnv_iwp = clwc * tem1
    cnv_lwp = clwc - cnv_iwp
    cnv_frac = cld_frac_xu_randall(p_hpa, qs_lay, relhum, cnvw, 200.0, cond_cfrac_on_rh=False)
    cld_cnv_lwp = torch.where(cnv_active, cnv_lwp, state["cld_cnv_lwp_prev"])
    cld_cnv_iwp = torch.where(cnv_active, cnv_iwp, state["cld_cnv_iwp_prev"])
    cnv_reliq = torch.full_like(cnvw, RELIQ_DEF)
    cnv_reice = torch.full_like(cnvw, REICE_DEF)
    if "reliq_conv" in scales:
        cnv_reliq = cnv_reliq * scales["reliq_conv"]
    if "reice_conv" in scales:
        cnv_reice = cnv_reice * scales["reice_conv"]
    cld_cnv_reliq = torch.where(cnv_active, cnv_reliq, state["cld_cnv_reliq_prev"])
    cld_cnv_reice = torch.where(cnv_active, cnv_reice, state["cld_cnv_reice_prev"])
    cld_cnv_frac = torch.where(cnv_active, cnv_frac, state["cld_cnv_frac_prev"])

    # cmp_reff_TEMPO
    effr_liq, effr_ice, effr_snow = cmp_reff_tempo(
        q_lay=q_lay,
        p_lay=p_lay,
        t_lay=t_lay,
        qc=_tracer(gq0, config.ntcw),
        qi=_tracer(gq0, config.ntiw),
        qs=_tracer(gq0, config.ntsw),
        ni=_tracer(gq0, config.ntinc),
        lsmask=state["slmsk"],
        nt_c_land_scale=scales["nt_c_land"] if "nt_c_land" in scales else None,
        nt_c_ocean_scale=scales["nt_c_ocean"] if "nt_c_ocean" in scales else None,
    )

    # cloud_mp_thompson (alpha0 = 100, or 200 with lmfdeep2; cond_cfrac_onRH present)
    alpha0 = 2000.0
    if config.lmfshal:
        alpha0 = 200.0 if config.lmfdeep2 else 100.0
    qc = _tracer(gq0, config.ntcw)
    qi = _tracer(gq0, config.ntiw)
    qr = _tracer(gq0, config.ntrw)
    qsn = _tracer(gq0, config.ntsw)
    lwp = torch.clamp_min(qc * tem0 * delta_p_hpa, 0.0)
    iwp = torch.clamp_min(qi * tem0 * delta_p_hpa, 0.0)
    rwp = torch.clamp_min(qr * tem0 * delta_p_hpa, 0.0)
    swp = torch.clamp_min(qsn * tem0 * delta_p_hpa, 0.0)
    cld_mr = qc + qi + qr + qsn
    frac = cld_frac_xu_randall(p_hpa, qs_lay, relhum, cld_mr, alpha0, cond_cfrac_on_rh=True,
                               alpha_scale=scales["alpha0"] if "alpha0" in scales else None)
    top = (torch.arange(nlay, device=p_lay.device) == nlay - 1).unsqueeze(1)  # no host scalar write (graph capture)
    zero = torch.zeros_like(lwp)
    cld_lwp = torch.where(top, zero, lwp)
    cld_iwp = torch.where(top, zero, iwp)
    cld_rwp = torch.where(top, zero, rwp)
    cld_swp = torch.where(top, zero, swp)
    cld_frac = torch.where(top, zero, frac)

    lwp_ex = torch.zeros_like(state["slmsk"])
    iwp_ex = torch.zeros_like(lwp_ex)
    lwp_fc = torch.zeros_like(lwp_ex)
    iwp_fc = torch.zeros_like(lwp_ex)
    for ilay in range(nlay - 1):
        lwp_ex = lwp_ex + cld_lwp[ilay]
        iwp_ex = iwp_ex + cld_iwp[ilay] + cld_swp[ilay]
        in_range = (cld_frac[ilay] >= 0.001) & (cld_frac[ilay] < 1.0 - 1.0e-8)
        lwp_fc = torch.where(in_range, lwp_fc + cld_lwp[ilay], lwp_fc)
        iwp_fc = torch.where(in_range, iwp_fc + cld_iwp[ilay] + cld_swp[ilay], iwp_fc)
    lwp_fc = lwp_fc * 1.0e-3
    iwp_fc = iwp_fc * 1.0e-3
    lwp_ex = lwp_ex * 1.0e-3
    iwp_ex = iwp_ex * 1.0e-3

    # unconditional RRTMGP LUT clamps (rrtmgp_lw_cloud_optics radliq/radice bounds)
    meta = _table_metadata(tables)
    radliq_lwr, radliq_upr = meta["radliq_lwr"], meta["radliq_upr"]
    radice_lwr, radice_upr = meta["radice_lwr"], meta["radice_upr"]

    def clamp_liq(values: torch.Tensor) -> torch.Tensor:
        values = torch.where(values < radliq_lwr, torch.full_like(values, radliq_lwr), values)
        return torch.where(values > radliq_upr, torch.full_like(values, radliq_upr), values)

    def clamp_ice(values: torch.Tensor) -> torch.Tensor:
        values = torch.where(values < radice_lwr, torch.full_like(values, radice_lwr), values)
        return torch.where(values > radice_upr, torch.full_like(values, radice_upr), values)

    cld_reliq = clamp_liq(effr_liq)
    cld_reice = clamp_ice(effr_ice)
    if config.imfdeepcnv in (config.imfdeepcnv_samf, config.imfdeepcnv_gf):
        cld_cnv_reliq = clamp_liq(cld_cnv_reliq)
        cld_cnv_reice = clamp_ice(cld_cnv_reice)

    cldfra2d = torch.zeros_like(lwp_ex)
    for ilay in range(nlay - 1):
        cldfra2d = torch.maximum(cldfra2d, cld_frac[ilay])

    phy_f3d = state["phy_f3d_prev"].clone()
    phy_f3d[config.nleffr - 1] = effr_liq
    phy_f3d[config.nieffr - 1] = effr_ice
    phy_f3d[config.nseffr - 1] = effr_snow
    clouds = torch.stack(
        (
            cld_frac,
            cld_lwp,
            cld_reliq,
            cld_iwp,
            cld_reice,
            cld_rwp,
            clouds_prev[6],  # cld_rerain is not written by the Thompson/TEMPO branch
            cld_swp,
            effr_snow,
        ),
        dim=0,
    )
    return {
        "clouds": clouds,
        "cld_frac": cld_frac,
        "cld_lwp": cld_lwp,
        "cld_reliq": cld_reliq,
        "cld_iwp": cld_iwp,
        "cld_reice": cld_reice,
        "cld_rwp": cld_rwp,
        "cld_swp": cld_swp,
        "cld_resnow": effr_snow,
        "precip_frac": cld_frac,
        "cld_cnv_lwp": cld_cnv_lwp,
        "cld_cnv_iwp": cld_cnv_iwp,
        "cld_cnv_reliq": cld_cnv_reliq,
        "cld_cnv_reice": cld_cnv_reice,
        "cld_cnv_frac": cld_cnv_frac,
        "cld_pbl_lwp": state["cld_pbl_lwp_prev"],
        "cld_pbl_iwp": state["cld_pbl_iwp_prev"],
        "cld_pbl_reliq": state["cld_pbl_reliq_prev"],
        "cld_pbl_reice": state["cld_pbl_reice_prev"],
        "lwp_ex": lwp_ex,
        "iwp_ex": iwp_ex,
        "lwp_fc": lwp_fc,
        "iwp_fc": iwp_fc,
        "cldfra2d": cldfra2d,
        "phy_f3d": phy_f3d,
    }


# ---------------------------------------------------------------------------
# GFS_rrtmgp_cloud_overlap (iovr = iovr_convcld = maximum-random, Hogan length)
# ---------------------------------------------------------------------------
def run_rrtmgp_cloud_overlap(
    state: Mapping[str, torch.Tensor],
    cloud: Mapping[str, torch.Tensor],
    config: RadiationConfig,
    *,
    pre: Mapping[str, torch.Tensor] | None = None,
    decorr_scale: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """``GFS_rrtmgp_cloud_overlap_run`` (Hogan length; ``iovr`` 1 or 3, convective maximum-random).

    For ``iovr = iovr_dcorr`` (3), ``get_alpha_exper``: layer 1 (surface) 0, above it
    ``exp(-(deltaZc*0.001)/de_lgth)``; the precipitation parameter is the same array.
    ``decorr_scale`` (a 0-d tensor; None: no op) multiplies the Hogan length after its 0.6 km floor.
    """
    de_lgth = compute_hogan_decorrelation_length(state["xlat"], torch.full((), CON_PI, dtype=state["xlat"].dtype, device=state["xlat"].device))
    if decorr_scale is not None:
        de_lgth = de_lgth * decorr_scale
    zeros = torch.zeros_like(cloud["cld_frac"])
    overlap = zeros
    if config.iovr == 3:
        dzlay = pre["deltaZc"] * 0.001
        alpha = torch.exp(-dzlay / de_lgth.unsqueeze(0))
        overlap = torch.cat((zeros[:1], alpha[1:]), dim=0)
    return {
        "de_lgth": de_lgth,
        "cloud_overlap_param": overlap,
        "cnv_cloud_overlap_param": zeros,
        "precip_overlap_param": overlap,
    }


# ---------------------------------------------------------------------------
# gas optics (rte-rrtmgp v1.7 col_dry and level Planck source)
# ---------------------------------------------------------------------------
def _col_dry_v17(p_lev: torch.Tensor, vmr_h2o: torch.Tensor) -> torch.Tensor:
    delta_plev = torch.abs(p_lev[:-1] - p_lev[1:])
    fact = 1.0 / (1.0 + vmr_h2o)
    m_air = (M_DRY + M_H2O * vmr_h2o) * fact
    return 10.0 * delta_plev * AVOGADRO * fact / (1000.0 * m_air * 100.0 * GRAV)


def _vmr_stack(pre: Mapping[str, torch.Tensor], gas_names: tuple[str, ...]) -> torch.Tensor:
    layers = [torch.ones_like(pre["p_lay"])]
    for gas in gas_names:
        layers.append(pre[f"vmr_{gas}"])
    return torch.stack(layers, dim=0)


def _planck_by_gpt(totplnk: torch.Tensor, temp_ref: torch.Tensor, temperature: torch.Tensor,
                   bands: torch.Tensor) -> torch.Tensor:
    """Planck function by g-point, ``[ngpt, *temperature.shape]`` and contiguous.

    The interpolation runs by band (band-minor ``[*shape, nband]``), is moved band-major, then
    gathered to g-points along the leading axis (contiguous for the consumers): a pure selection.
    """
    # unbind/stack (not movedim + contiguous) keeps the adjoint of the band-minor interpolation
    # contiguous band-minor, so its band reductions run in the same order as before.
    by_band = torch.stack(_interp_planck_tensor(totplnk, temp_ref, temperature).unbind(-1), dim=0)
    return by_band.index_select(0, bands)


@dataclass(frozen=True)
class _LongwaveGasPreparation:
    col_gas: torch.Tensor
    plan: _GasInterpolationPlan | None  # None: each spectral block forms it (_longwave_absorption_v17)
    planck_by_band: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _longwave_gas_columns_tensor(pre, gas_names):
    vmr = _vmr_stack(pre, gas_names)
    return vmr * _col_dry_v17(pre["p_lev"], pre["vmr_h2o"]).unsqueeze(0)


def _longwave_planck_byband_tensor(totplnk, temp_ref, tlay, tlev, tsfc):
    sfc = _interp_planck_tensor(totplnk, temp_ref, tsfc)
    lay = torch.stack(_interp_planck_tensor(totplnk, temp_ref, tlay).unbind(-1), dim=0)
    lev = torch.stack(_interp_planck_tensor(totplnk, temp_ref, tlev).unbind(-1), dim=0)
    return sfc, lay, lev


def _longwave_surface_planck_tensor(totplnk, temp_ref, tsfc):
    """The surface Planck function by band ``[ncol, nband]`` (``_longwave_planck_byband_tensor``'s first)."""
    return _interp_planck_tensor(totplnk, temp_ref, tsfc)


def _prepare_longwave_gas_v17(table, pre, *, coordinates=None, region=None, major_weights=True, plan=True):
    """Live call-local preparation shared by spectral consumers, never a state cache. ``plan=False`` (spectral
    blocks, an inference plan, the band solve): no plan; each block's region forms it from ``coordinates`` and
    ``col_gas``; and only the surface Planck function (``planck_by_band`` holds None for the layer and level
    functions): the band solve forms each band's when it reaches the band (``_lw_band_inputs``)."""
    call = (lambda fn: fn) if region is None else region
    col_gas = call(_longwave_gas_columns_tensor)(pre, table.gas_names)
    plan = call(_build_interpolation_plan)(table, play=pre["p_lay"], tlay=pre["t_lay"],
                                          col_gas=col_gas, coordinates=coordinates,
                                          major_weights=major_weights) if plan else None
    planck = (call(_longwave_planck_byband_tensor)(table.totplnk, table.temp_ref, pre["t_lay"], pre["t_lev"], pre["tsfg"])
              if plan is not None else
              (call(_longwave_surface_planck_tensor)(table.totplnk, table.temp_ref, pre["tsfg"]), None, None))
    return _LongwaveGasPreparation(col_gas, plan, planck)


def _spectral_view(table, gpt_range):
    """The g-points ``gpt_range`` (first, end) of a LW or SW gas table: their band and flavor columns and the minor
    records clipped to them (offsets into the coefficient tables kept). The coefficient tables stay whole; the
    interpolations index them by ``gpt_range``."""
    start, end = gpt_range
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= table.ngpt:
        raise ValueError("invalid g-point range")
    records = {}
    for domain in ("lower", "upper"):
        clipped = []
        for first, last, gas, density, scaling, complement, flavor, offset in getattr(table, f"minor_records_{domain}"):
            left, right = max(first, start), min(last, end)
            if left < right:
                clipped.append((left - start, right - start, gas, density, scaling, complement,
                                flavor, offset + left - first))
        records[f"minor_records_{domain}"] = tuple(clipped)
    return replace(table, gpt_to_band=table.gpt_to_band[start:end],
                   gpoint_flavor=table.gpoint_flavor[:, start:end], **records)


def _flavor_view(table, band_flavors, *, flavors=None):
    """The table restricted to the flavors of ``band_flavors`` (a spectral block's bands), renumbered from 0 in table
    order, and ``band_flavors`` renumbered to them. G-point indices stay those of the whole table. A plan formed from
    the view holds the eta indices, weights and column mixes of those flavors only; each is formed as from the whole
    table (the same values). The g-point flavors and the minor records are valid for the bands' g-points only: the
    view serves those bands (the minor records of other g-points are left out). ``flavors``: the view's flavor table
    has that many rows, the last flavor repeated (rows no g-point reads), so the plans of all blocks have one shape."""
    used = sorted({flavor for band in band_flavors for flavor in band[2:]})
    number = {flavor: i for i, flavor in enumerate(used)}
    start, end = band_flavors[0][0], band_flavors[-1][1]
    records = {}
    for domain in ("lower", "upper"):
        kept = []
        for first, last, gas, density, scaling, complement, flavor, offset in getattr(table, f"minor_records_{domain}"):
            left, right = max(first, start), min(last, end)
            if left < right:
                if flavor not in number:
                    raise ValueError("a minor record's flavor is not a flavor of its band")
                kept.append((left, right, gas, density, scaling, complement, number[flavor], offset + left - first))
        records[f"minor_records_{domain}"] = tuple(kept)
    # Device operations only (no host-built index): each used flavor's new number is the count of used flavors
    # below it.
    renumbered = torch.zeros_like(table.gpoint_flavor)
    for flavor in used[:-1]:
        renumbered = renumbered + (table.gpoint_flavor > flavor).to(renumbered.dtype)
    rows = used + used[-1:] * (0 if flavors is None else flavors - len(used))
    view = replace(table, flavor=torch.stack([table.flavor[flavor] for flavor in rows]),
                   gpoint_flavor=renumbered, **records)
    return view, tuple((first, last, number[lower], number[upper]) for first, last, lower, upper in band_flavors)


_SPECTRAL_BLOCKS: dict[tuple, tuple] = {}


def _spectral_block_of(table, first: int, end: int, band_flavors=None, band_lims_gpt=None):
    """The ``SpectralBlock`` of the g-points ``first:end`` of ``table``, built once per table, block and inference
    mode (a derivative call cannot save tensors made in inference mode). With ``band_flavors`` also the block's
    flavor view (``_flavor_view``), padded to the most flavors of any spectral block of ``band_lims_gpt``, which the
    block's plan is formed from: (view or None, block)."""
    key = (id(table), first, end, torch.is_inference_mode_enabled())
    cached = _SPECTRAL_BLOCKS.get(key)
    if cached is not None and cached[0] is table:
        return cached[1]
    view = None
    if band_flavors is not None:
        def of(lo, hi):
            return tuple(band for band in band_flavors if lo <= band[0] and band[1] <= hi)

        flavors = max(len({flavor for band in of(lo, hi) for flavor in band[2:]})
                      for lo, hi, _ in _spectral_blocks(band_lims_gpt))
        view, _ = _flavor_view(table, of(first, end), flavors=flavors)
    value = (view, spectral_block(table, first, end, view=view))
    _SPECTRAL_BLOCKS[key] = (table, value)
    return value


def _longwave_block_absorption(table: ReducedGasOpticsTable, pre: Mapping[str, torch.Tensor], plan, col_gas,
                               block: SpectralBlock, *, fpress, inference) -> tuple[torch.Tensor, torch.Tensor]:
    """``_longwave_absorption_v17`` of a spectral block given as tensors (``SpectralBlock``; ``plan``: formed from
    the block's flavor view): the same major interpolation and minor-gas additions per g-point, so the same bits. No
    block-specific constant enters, so one compiled graph serves every block. Level-major when compiled without a
    derivative, as the absorption of the inference plan."""
    level_major = inference and torch.compiler.is_compiling()
    plan = replace(plan, flavor=block.gpoint_flavor)
    device = plan.itropo.device
    tau, pfrac = _interp3d_lw_major_planck_tensor(
        table.kmajor.to(device=device), table.planck_fraction.to(device=device), block.gpoint_flavor, plan.itropo,
        plan.jtemp, plan.jpress_arg, plan.jeta, plan.fmajor, plan.col_mix, fminor=plan.fminor, fpress=fpress,
        level_major=level_major, inference=inference, gpoints=block.gpoints)
    tau = _accumulate_minor_tau_slots(table, plan, block, play=pre["p_lay"], tlay=pre["t_lay"], col_gas=col_gas,
                                      initial_tau=tau, floor=0.0, level_major=level_major)
    return tau, pfrac


def _longwave_absorption_v17(table: ReducedGasOpticsTable, pre: Mapping[str, torch.Tensor],
                             *, coordinates=None, preparation=None, gpt_range=None,
                             band_flavors=None, part=None, inference) -> tuple[torch.Tensor, torch.Tensor]:
    """LW absorption optical depth (major plus minor gases, floored at 0) and Planck fraction by g-point.

    A preparation without major weights (``fmajor``: the inference plan) is interpolated level-major when this
    region is compiled, and band by band in eager (``_interp3d_lw_major_planck``); the minor gases then update the
    absorption in that layout. ``inference``: no derivative is formed (``_derivative_free``).

    Compiled level-major over the whole spectrum (``band_flavors`` given, no ``gpt_range``), each band forms its own
    major and minor absorption (the band's ``_longwave_spectral_view``: the same expressions and additions for each
    of its g-points) and the bands are joined once: the compiler writes each band into the two outputs. A
    whole-spectrum major sum, read by every band's minor-gas join, would be stored as a third spectral array beside
    the join and the Planck fraction (4.3 GiB each at 60 km).

    ``part`` ("tau" or "pfrac"): only that array is returned, the other is None; the compiled region then forms
    only that array (``longwave_gas_optics_v17``).

    A spectral block (``_lw_columns``): ``band_flavors`` lists the block's bands only and the arrays have the block's
    g-points. ``_lw_columns`` passes the block's flavor view (``_flavor_view``) and its plan, formed in a region of its
    own, so no plan is live between the blocks; a preparation without a plan has the plan formed here from
    ``coordinates``."""
    play, tlay, plev = pre["p_lay"], pre["t_lay"], pre["p_lev"]
    if preparation is not None and preparation.plan is None:
        preparation = replace(preparation, plan=_build_interpolation_plan(
            table, play=play, tlay=tlay, col_gas=preparation.col_gas, coordinates=coordinates, major_weights=False))
    # Level-major spectra are an inference form: a derivative's regions keep canonical layouts (radiation.py).
    level_major = (inference and preparation is not None and preparation.plan.fmajor is None
                   and torch.compiler.is_compiling())
    if level_major and gpt_range is None and band_flavors is not None:
        bands = [_longwave_absorption_v17(_spectral_view(table, (first, end)), pre, coordinates=coordinates,
                                          preparation=preparation, gpt_range=(first, end), inference=inference)
                 for first, end, _, _ in band_flavors]
        # level-major joins: [nlay, ngpt, ncol] buffers, returned as their [ngpt, nlay, ncol] views
        return tuple(torch.cat([band[i].transpose(0, 1) for band in bands], dim=1).transpose(0, 1)
                     if part != ("pfrac", "tau")[i] else None for i in (0, 1))
    if gpt_range is None and band_flavors is not None and (band_flavors[0][0], band_flavors[-1][1]) != (0, table.ngpt):
        gpt_range = (band_flavors[0][0], band_flavors[-1][1])  # a spectral block, eager
        table = _spectral_view(table, gpt_range)
    if preparation is None:
        vmr = _vmr_stack(pre, table.gas_names)
        col_dry = _col_dry_v17(plev, pre["vmr_h2o"])
        col_gas = vmr * col_dry.unsqueeze(0)
        del vmr
        plan, tau, pfrac = _build_plan_and_major(table, play=play, tlay=tlay, col_gas=col_gas,
                                                longwave=True, inference=inference, coordinates=coordinates)
    else:
        col_gas = preparation.col_gas
        plan = replace(preparation.plan, flavor=table.gpoint_flavor.to(device=play.device, dtype=torch.int64))
        tau, pfrac = _interp3d_lw_major_planck(table, plan, gpt_range=gpt_range, band_flavors=band_flavors,
                                               fpress=None if coordinates is None else coordinates[4],
                                               level_major=level_major, inference=inference)
    if part == "pfrac":
        return None, pfrac
    # clamp_min(tau, 0) inside the join: one spectral array fewer in the compiled region, in place in eager
    tau = _accumulate_minor_tau(
        table, plan, play=play, tlay=tlay, col_gas=col_gas, dtype=tau.dtype, device=tau.device,
        initial_tau=tau, floor=0.0, level_major=level_major, inference=inference,
    )
    del plan, col_gas
    return tau, None if part == "tau" else pfrac


def _longwave_sources_tensor(pfrac, totplnk, temp_ref, bands, tlay, tlev, tsfc, *, planck_by_band=None):
    if planck_by_band is None:
        sfc_planck = _interp_planck_tensor(totplnk, temp_ref, tsfc).index_select(1, bands).transpose(0, 1)
        lay_planck = _planck_by_gpt(totplnk, temp_ref, tlay, bands)
        lev_planck = _planck_by_gpt(totplnk, temp_ref, tlev, bands)
    else:
        sfc_planck = planck_by_band[0].index_select(1, bands).transpose(0, 1)
        lay_planck = planck_by_band[1].index_select(0, bands)
        lev_planck = planck_by_band[2].index_select(0, bands)
    sfc_source = pfrac[:, 0, :] * sfc_planck
    lay_source = pfrac * lay_planck
    nlay = tlay.shape[0]
    interior = torch.sqrt(pfrac[:, :-1, :] * pfrac[:, 1:, :]) * lev_planck[:, 1:nlay, :]
    lev_source = torch.cat(
        (pfrac[:, :1, :] * lev_planck[:, :1, :], interior, pfrac[:, nlay - 1 :, :] * lev_planck[:, nlay:, :]),
        dim=1,
    )
    del lev_planck, interior
    return {"lay_source": lay_source, "lev_source": lev_source, "sfc_source": sfc_source}


def _longwave_surface_source(pfrac_sfc, bands, sfc_planck):
    """``sfc_source`` of ``_longwave_sources_tensor`` from its operands only: the surface layer's Planck fraction
    (``pfrac[:, 0, :]``) and the surface table (``planck_by_band[0]``). A compiled region's layout normalization
    copies a strided view it is passed, so passing the whole tables would copy the layer and level tables this does
    not read."""
    return pfrac_sfc * sfc_planck.index_select(1, bands).transpose(0, 1)


def longwave_gas_optics_v17(table: ReducedGasOpticsTable, pre: Mapping[str, torch.Tensor],
                          *, coordinates=None, region=None, preparation=None, gpt_range=None,
                          sources=True, band_flavors=None, inference=False) -> dict[str, torch.Tensor]:
    """Gas optical depth ``tau`` and the layer, level and surface Planck sources by g-point.

    ``sources=False`` (needs ``preparation``) returns the Planck fraction ``pfrac`` and the surface source instead
    of the layer and level sources: the banded all-sky solve forms those per band from ``pfrac`` and the band Planck
    tables. ``band_flavors``: each band's g-points and flavor pair (``_table_metadata``), for the banded eager
    interpolation of an inference preparation; ``inference``: no derivative is formed (``_derivative_free``)."""
    if not sources and preparation is None:
        raise ValueError("sources=False returns the Planck fraction of a preparation: pass preparation")
    call = (lambda fn: fn) if region is None else region
    if gpt_range is not None:
        if preparation is None:
            preparation = _prepare_longwave_gas_v17(table, pre, coordinates=coordinates, region=region)
        table = _spectral_view(table, gpt_range)
    # Finish pfrac before Planck sources: otherwise fusion retains two full partial sums.
    def absorption(**part):
        return call(_longwave_absorption_v17)(table, pre, coordinates=coordinates, preparation=preparation,
                                              gpt_range=gpt_range, band_flavors=band_flavors, inference=inference,
                                              **part)

    if (region is not None and gpt_range is None and band_flavors is not None and preparation is not None
            and preparation.plan.fmajor is None):
        # The compiled band-by-band form (an inference preparation) as two regions, the Planck fraction, then the
        # absorption. In one region the compiler formed every band's Planck fraction after all bands' absorption,
        # and the corner weights of all bands were live together. At 60 km the two regions lower the peak above the
        # inputs from 13.29 to 9.00 GiB (the two outputs are 8.59 GiB).
        _, pfrac = absorption(part="pfrac")
        tau, _ = absorption(part="tau")
    else:
        tau, pfrac = absorption()
    gpt_bands = table.gpt_to_band.to(device=tau.device, dtype=torch.int64)
    if not sources:
        return {"tau": tau, "pfrac": pfrac,
                "sfc_source": call(_longwave_surface_source)(pfrac[:, 0, :], gpt_bands,
                                                                  preparation.planck_by_band[0])}
    planck_by_band = None if preparation is None else preparation.planck_by_band
    return {"tau": tau, **call(_longwave_sources_tensor)(
        pfrac, table.totplnk, table.temp_ref, gpt_bands, pre["t_lay"], pre["t_lev"], pre["tsfg"],
        planck_by_band=planck_by_band)}


@dataclass(frozen=True)
class _ShortwaveGasPreparation:
    col_gas: torch.Tensor
    col_dry: torch.Tensor
    plan: _GasInterpolationPlan | None  # None: each spectral block forms it (shortwave_gas_optics_v17)


def _shortwave_gas_columns_tensor(pre, gas_names):
    col_dry = _col_dry_v17(pre["p_lev"], pre["vmr_h2o"])
    return _vmr_stack(pre, gas_names) * col_dry.unsqueeze(0), col_dry


def _prepare_shortwave_gas_v17(table, pre, *, coordinates=None, region=None, major_weights=True, plan=True):
    """``plan``: as ``_prepare_longwave_gas_v17``."""
    call = (lambda fn: fn) if region is None else region
    col_gas, col_dry = call(_shortwave_gas_columns_tensor)(pre, table.gas_names)
    plan = call(_build_interpolation_plan)(table, play=pre["p_lay"], tlay=pre["t_lay"],
                                          col_gas=col_gas, coordinates=coordinates,
                                          major_weights=major_weights) if plan else None
    return _ShortwaveGasPreparation(col_gas, col_dry, plan)


def shortwave_gas_optics_v17(table: ReducedGasOpticsTable, pre: Mapping[str, torch.Tensor],
                           *, coordinates=None, preparation=None, level_major=False,
                           inference=False, gpt_range=None, block=None) -> dict[str, torch.Tensor]:
    """SW gas and Rayleigh optics (``g`` zero).

    ``gpt_range`` (first, end; a spectral block of ``_sw_daylit_columns``, needs ``preparation``): the optics of
    those g-points only. A preparation without a plan has the plan formed here from ``coordinates``. ``block``: those
    g-points given as tensors (``SpectralBlock``) in place of ``gpt_range``: the same values, and one compiled graph
    for every block.

    ``level_major`` (an inference preparation, no ``fmajor``, in a compiled region): the spectra are computed in
    level-major buffers and returned as ``[ngpt, nlay, ncol]`` transposed views. ``inference``: no derivative is
    formed (``_derivative_free``).

    The zero fields here, of the McICA cloud fields and of ``tau_safe`` stay full ``zeros_like`` /
    ``ones_like`` tensors: with scalar or broadcast zeros the whole-group compiled VJP missed eager
    (cnvw gradient 83 % off on 64 columns). The training forward and its saved
    activations are exact there; the compiled backward graph differs from an eager run of the same
    graph, independent of fusion size, buffer reuse, pattern passes and thread count (Inductor
    defect, cause not isolated).
    """
    play, tlay = pre["p_lay"], pre["t_lay"]
    if preparation is not None and preparation.plan is None:
        preparation = replace(preparation, plan=_build_interpolation_plan(
            table, play=play, tlay=tlay, col_gas=preparation.col_gas, coordinates=coordinates, major_weights=False))
    if gpt_range is not None or block is not None:
        if preparation is None:
            raise ValueError("a g-point range needs a preparation")
        if block is None:
            table = _spectral_view(table, gpt_range)
        flavor = table.gpoint_flavor if block is None else block.gpoint_flavor
        preparation = replace(preparation, plan=replace(
            preparation.plan, flavor=flavor.to(device=play.device, dtype=torch.int64)))
    gpoints = None if block is None else block.gpoints
    if preparation is None:
        if level_major:
            raise ValueError("level_major needs an inference preparation")
        col_gas, col_dry = _shortwave_gas_columns_tensor(pre, table.gas_names)
        plan, tau_abs, _ = _build_plan_and_major(table, play=play, tlay=tlay, col_gas=col_gas,
                                                 longwave=False, inference=inference, coordinates=coordinates)
    else:
        col_gas, col_dry, plan = preparation.col_gas, preparation.col_dry, preparation.plan
        tau_abs = _interp3d_all_gpoints(table.kmajor, table, plan, scale_by_col_mix=True,
                                        fpress=None if coordinates is None else coordinates[4],
                                        level_major=level_major, gpt_range=gpt_range, gpoints=gpoints)
    if block is None:
        tau_abs = _accumulate_minor_tau(
            table, plan, play=play, tlay=tlay, col_gas=col_gas, dtype=tau_abs.dtype, device=tau_abs.device,
            initial_tau=tau_abs, level_major=level_major, inference=inference,
        )
    else:
        tau_abs = _accumulate_minor_tau_slots(table, plan, block, play=play, tlay=tlay, col_gas=col_gas,
                                              initial_tau=tau_abs, level_major=level_major)
    _, _, tau, ssa, _ = _rayleigh_and_finalize_shortwave(
        table,
        plan,
        tau_abs=tau_abs,
        moist_plus_dry_column=col_gas[1] + col_dry,
        level_major=level_major,
        gpt_range=gpt_range,
        gpoints=gpoints,
    )
    return {"tau": tau, "ssa": ssa, "g": torch.zeros_like(tau)}


# ---------------------------------------------------------------------------
# rte-rrtmgp v1.7 solvers (bottom-up layout, top_at_1 = false)
# ---------------------------------------------------------------------------
def _lw_sources(fields: dict[str, torch.Tensor], trans: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``lw_source_noscat`` from ``fields`` (``lay_source``, ``lev_source``, ``tau_loc``), which it
    pops so each is released once read for the last time. ``lev_source``: the ``[ngpt, nlay + 1, ncol]`` level
    sources, or the pair of each layer's upper and lower level source (``_lw_band_transport``)."""

    tau_loc = fields.pop("tau_loc")
    big = tau_loc > LW_TAU_THRESH
    tau_safe = torch.where(big, tau_loc, torch.ones_like(tau_loc))  # keeps the unused branch finite for autograd
    fact_big = (1.0 - trans) / tau_safe - trans
    del tau_safe
    fact_small = tau_loc * (0.5 + tau_loc * (-1.0 / 3.0 + tau_loc * 1.0 / 8.0))
    del tau_loc
    fact = torch.where(big, fact_big, fact_small)
    del big, fact_big, fact_small
    one_minus = 1.0 - trans
    lay_source = fields.pop("lay_source")
    lev_source = fields.pop("lev_source")
    pair = lev_source if isinstance(lev_source, tuple) else None

    # Each read of the whole-column array slices it again: one slice per use keeps the derivative's backward
    # accumulation order (a shared slice regrouped the VJP sums, a round-off change).
    def upper():
        return lev_source[:, 1:, :] if pair is None else pair[0]

    def lower():
        return lev_source[:, :-1, :] if pair is None else pair[1]
    source_up = one_minus * upper() + 2.0 * fact * (lay_source - upper())
    source_dn = one_minus * lower() + 2.0 * fact * (lay_source - lower())
    return source_up, source_dn


def _lw_transport_optics(fields, *, level_major=False, level_first=False):
    """``level_first``: the per-layer fields are ``[nlay, ngpt, ncol]`` views (``_lw_band_transport``) and ``secant``
    is ``[ngpt, ncol]``; the returned arrays are the same in either case."""
    tau = fields.pop("tau")
    secant = fields.pop("secant")
    ssa = fields.pop("ssa", None)
    g = fields.pop("g", None)
    sec = secant.unsqueeze(1) if secant.ndim == 2 else secant
    del secant
    if level_first:
        sec = sec.transpose(0, 1)
    rescaled = ssa is not None
    if rescaled:
        wb = ssa * (1.0 - g) * 0.5
        del g
        scale_tau = 1.0 - ssa + wb
        del ssa
        cn = 0.4 * wb / scale_tau
        del wb
        tau_loc = tau * sec * scale_tau
        del scale_tau
        trans = torch.exp(-tau_loc)
    else:
        cn = None
        tau_loc = tau * sec
        trans = torch.exp(-tau_loc)
    del tau, sec
    fields["tau_loc"] = tau_loc
    del tau_loc
    source_up, source_dn = _lw_sources(fields, trans)
    # Pack each level once; all-sky optics otherwise stride over columns in every sweep. Level-first fields are
    # computed in that order already: a compiled region writes them level-major in its pointwise kernel instead of
    # forming the g-point-major arrays and copying them.
    packed = tuple(None if value is None else (value if level_first else value.transpose(0, 1)).contiguous()
                   for value in (trans, source_up, source_dn, cn))
    return packed if level_major else tuple(None if value is None else value.transpose(0, 1) for value in packed)


def _lw_down_levels(trans, source, downward):
    down = [None] * len(trans)
    for k in range(len(trans) - 1, -1, -1):
        downward = trans[k] * downward + source[k]
        down[k] = downward
    return tuple(down)


def _lw_up_levels(trans, source, upward):
    up = []
    for t, s in zip(trans, source):
        upward = t * upward + s
        up.append(upward)
    return tuple(up)


def _lw_scatter_up_levels(trans, source_up, source_dn, cn, down, upward, product, reflectivity):
    up = []
    for k in range(len(trans)):
        an = 1.0 - trans[k] * trans[k]
        reflectivity = reflectivity + ((product * cn[k]) * an) * product
        product = trans[k] * product
        adj = cn[k] * (an * down[k] - trans[k] * source_dn[k] - source_up[k])
        upward = trans[k] * upward + source_up[k] + adj
        up.append(upward)
    return tuple(up), product, reflectivity


def _lw_surface_feedback(sfc_emis, sfc_src, upward, downward, reflectivity):
    denominator = 1.0 - (1.0 - sfc_emis) * reflectivity
    torch_compat.assert_async((torch.isfinite(denominator) & (denominator > 0.0)).all(),
                              "invalid LW surface reflection feedback")
    return (sfc_emis * sfc_src + (1.0 - sfc_emis) * downward - upward) / denominator


def _lw_reflect_up_levels(trans, up, product, correction):
    result = []
    for t, value in zip(trans, up):
        product = t * product
        result.append(value + product * correction)
    return tuple(result), product


def _add_level_sums(previous, current):
    """The level sums of the bands so far plus those of one band, per direction and level (``previous + band``, the
    order in which ``_lw_solve_banded`` adds the bands); lists of ``[1, ncol]`` sums. A region of its own, so the
    sweep regions of the first band and of the others are one graph."""
    return tuple([p + x for p, x in zip(before, band)] for before, band in zip(previous, current))


def _lw_scatter_down_levels(trans, source_up, source_dn, cn, up, downward, *, scale=None, width=None, up_top=None):
    """With ``width`` (the banded inference solve: the widest band's g-point count): the lowest down level and each
    level's g-point sum (``_gpoint_sum`` of ``scale`` times the level) of the block's up and down levels, instead of
    the down levels. ``up_top``: the column's
    top up level, whose reductions (with ``downward``, the top down level) follow the block's."""
    top_down = downward
    down = [None] * len(trans)
    for k in range(len(trans) - 1, -1, -1):
        an = 1.0 - trans[k] * trans[k]
        adj = cn[k] * (an * up[k] - trans[k] * source_up[k] - source_dn[k])
        downward = trans[k] * downward + source_dn[k] + adj
        down[k] = downward
    if width is None:
        return tuple(down)
    return (down[0], *_level_sums(up, down, top_down, scale=scale, width=width, up_top=up_top))


def _level_sums(up, down, top_down, *, scale, width, up_top):
    """The g-point sums of a down sweep's block (``_lw_scatter_down_levels`` with ``width``): ``_gpoint_sum`` of
    ``scale`` times each up and down level, with the column's top level (``up_top``, ``top_down``) in the top block."""
    if up_top is not None:
        up, down = (*up, up_top), (*down, top_down)
    sums_up = tuple(_gpoint_sum(scale * x.unsqueeze(1), width) for x in up)
    sums_dn = tuple(_gpoint_sum(scale * x.unsqueeze(1), width) for x in down)
    return sums_up, sums_dn


def _lw_finish_levels(up, down, *, scale, band_lims_gpt):
    return (_sum_gpoints_by_band_then_bands(scale * torch.stack(up, dim=1), band_lims_gpt),
            _sum_gpoints_by_band_then_bands(scale * torch.stack(down, dim=1), band_lims_gpt))


def _lw_surface_emitted_power(sfc_emis, sfc_src, *, band_lims_gpt):
    return _sum_gpoints_by_band_then_bands(PI_RTE * sfc_emis * sfc_src, band_lims_gpt)


def _lw_response_reflectivity_levels(trans, cn, product, reflectivity):
    for t, c in zip(trans, cn):
        reflectivity = reflectivity + ((product * c) * (1.0 - t * t)) * product
        product = t * product
    return product, reflectivity


def _lw_response_up_levels(trans, upward):
    up = []
    for t in trans:
        upward = t * upward
        up.append(upward)
    return tuple(up)


def _lw_response_down_levels(trans, cn, up, downward, *, scale=None, width=None, up_top=None):
    """With ``width``: the lowest down level and the block's level sums, as ``_lw_scatter_down_levels``."""
    top_down = downward
    down = [None] * len(trans)
    for k in range(len(trans) - 1, -1, -1):
        downward = trans[k] * downward + (cn[k] * (1.0 - trans[k] * trans[k])) * up[k]
        down[k] = downward
    if width is None:
        return tuple(down)
    return (down[0], *_level_sums(up, down, top_down, scale=scale, width=width, up_top=up_top))


def _lw_surface_source_response(*, transport_optics, sfc_emis, sfc_src,
                                weight=1.0, region=None, band_lims_gpt=None,
                                level_axis=None, level_sums=None):
    """Derivative of the canonical frozen-optics fluxes under ``sfc_src * (1+a)``.

    Both flux directions include the same final-sweep surface reflection as ``_lw_solve``.
    This is an exact source-amplitude response, not a finite surface-temperature derivative:
    changing temperature also changes the normalized emission spectrum. Atmospheric sources
    and all transport coefficients stay fixed. The runtime uses explicit tensor recurrences,
    not an AD transform or a second radiative-transfer engine.

    ``level_sums`` (the banded inference solve, with a ``region`` and scattering): as ``_lw_solve``, the
    down sweep reduces each level of its block as it forms it, so neither the down levels nor a stacked copy of the
    levels are formed; it returns the per-level ``[1, ncol]`` sums. Same sums in the same order.
    """
    call = (lambda fn: fn) if region is None else region
    level_axis = (1 if region is None else 0) if level_axis is None else level_axis
    trans, _, _, cn = transport_optics
    width_free = _any_width if region is not None and band_lims_gpt is not None else (lambda values: values)
    trans = width_free(trans.unbind(level_axis))
    width_free((sfc_emis, sfc_src))
    nlay = len(trans)
    zero = torch.zeros_like(sfc_src)
    width_free((zero,))
    if cn is None:
        reflectivity = zero
    else:
        cn = width_free(cn.unbind(level_axis))
        product, reflectivity = torch.ones_like(sfc_src), zero
        width_free((product, reflectivity))
        for lo in range(0, nlay, _LEVEL_BLOCK):
            top = min(lo + _LEVEL_BLOCK, nlay)
            product, reflectivity = call(_lw_response_reflectivity_levels)(
                trans[lo:top], cn[lo:top], product, reflectivity)
            width_free((product, reflectivity))
    upward = call(_lw_surface_feedback)(sfc_emis, sfc_src, zero, zero, reflectivity)
    width_free((upward,))
    up = [upward] + [None] * nlay
    for lo in range(0, nlay, _LEVEL_BLOCK):
        top = min(lo + _LEVEL_BLOCK, nlay)
        up[lo + 1:top + 1] = width_free(call(_lw_response_up_levels)(trans[lo:top], up[lo]))
    if level_sums and region is not None and cn is not None:
        summed_up, summed_dn = [None] * (nlay + 1), [None] * (nlay + 1)
        downward = zero
        for top in range(nlay, 0, -_LEVEL_BLOCK):
            lo = max(top - _LEVEL_BLOCK, 0)
            last = top + 1 if top == nlay else top  # the top block also reduces the column's top level
            downward, summed_up[lo:last], summed_dn[lo:last] = call(_lw_response_down_levels)(
                trans[lo:top], cn[lo:top], tuple(up[lo:top]), downward, scale=PI_RTE * weight, width=level_sums,
                up_top=up[nlay] if top == nlay else None)
            width_free((downward,))
            up[lo:last] = [None] * (last - lo)
        return summed_up, summed_dn
    down = [zero] * (nlay + 1)
    if cn is not None:
        for top in range(nlay, 0, -_LEVEL_BLOCK):
            lo = max(top - _LEVEL_BLOCK, 0)
            down[lo:top] = width_free(call(_lw_response_down_levels)(trans[lo:top], cn[lo:top],
                                                                   tuple(up[lo:top]), down[top]))
    if band_lims_gpt is not None:
        return call(_lw_finish_levels)(tuple(up), tuple(down), scale=PI_RTE * weight,
                                        band_lims_gpt=band_lims_gpt)
    return PI_RTE * weight * torch.stack(up, dim=1), PI_RTE * weight * torch.stack(down, dim=1)


def _lw_solve(*, transport_optics, sfc_emis: torch.Tensor, sfc_src: torch.Tensor,
              weight: float = 1.0, region=None, band_lims_gpt=None,
              level_sums=None, level_axis=None):
    """Ordered longwave sweeps of ``transport_optics`` (``_lw_transport_optics``) with bounded live level outputs per
    compiled region.

    ``level_sums`` (the banded inference solve, with a ``region``: the widest band's g-point count): the scattering
    down sweep reduces each level of its block as it forms it (``_lw_scatter_down_levels``), so the down levels and the
    reduction regions are not written and read again; it returns the band's per-level ``[1, ncol]`` sums (a list per
    direction), so no band's level array is joined; ``_lw_solve_banded`` adds them to those of the bands before
    (``_add_level_sums``). Same sums in the same order. Its
    regions take the band's g-points as a dynamic axis (``_any_width``). ``level_axis``: the level axis of
    ``transport_optics`` (default: 0 with a ``region``, as ``_lw_transport_optics`` writes them then, else 1)."""
    call = (lambda fn: fn) if region is None else region
    level_axis = (1 if region is None else 0) if level_axis is None else level_axis
    trans, source_up, source_dn, cn = transport_optics
    nlay = trans.shape[level_axis]
    level_sums = level_sums if region is not None else None
    width_free = _any_width if level_sums else (lambda values: values)
    trans, source_up, source_dn = (width_free(x.unbind(level_axis)) for x in (trans, source_up, source_dn))
    zero = torch.zeros_like(sfc_src)
    dn = [None] * (nlay + 1)
    dn[nlay] = zero / (PI_RTE * weight)
    width_free((dn[nlay],))
    for top in range(nlay, 0, -_LEVEL_BLOCK):
        lo = max(top - _LEVEL_BLOCK, 0)
        dn[lo:top] = width_free(call(_lw_down_levels)(trans[lo:top], source_dn[lo:top], dn[top]))
    up = [None] * (nlay + 1)
    up[0] = dn[0] * (1.0 - sfc_emis) + sfc_emis * sfc_src
    width_free((up[0],))
    scale = PI_RTE * weight
    reduced_up, reduced_dn = [], []
    scattering = cn is not None
    if cn is None:
        finish_lo = 0
        for lo in range(0, nlay, _LEVEL_BLOCK):
            top = min(lo + _LEVEL_BLOCK, nlay)
            up[lo + 1:top + 1] = call(_lw_up_levels)(trans[lo:top], source_up[lo:top], up[lo])
            if band_lims_gpt is not None and (top - finish_lo >= 8 or top == nlay):
                uu, dd = call(_lw_finish_levels)(tuple(up[finish_lo:top]), tuple(dn[finish_lo:top]),
                    scale=scale, band_lims_gpt=band_lims_gpt)
                reduced_up.append(uu)
                reduced_dn.append(dd)
                up[finish_lo:top] = dn[finish_lo:top] = [None] * (top - finish_lo)
                finish_lo = top
                del uu, dd
    else:
        cn = width_free(cn.unbind(level_axis))
        top_down = dn[nlay]
        dn[0] = None
        product, reflectivity = torch.ones_like(sfc_src), torch.zeros_like(sfc_src)
        width_free((product, reflectivity))
        for lo in range(0, nlay, _LEVEL_BLOCK):
            top = min(lo + _LEVEL_BLOCK, nlay)
            values, product, reflectivity = call(_lw_scatter_up_levels)(trans[lo:top], source_up[lo:top],
                source_dn[lo:top], cn[lo:top], tuple(dn[lo + 1:top + 1]), up[lo], product, reflectivity)
            up[lo + 1:top + 1] = width_free(values)
            width_free((product, reflectivity))
            dn[lo + 1:top + 1] = [None] * (top - lo)
        # Close reflection against the final scattered downwelling flux, not the first sweep.
        # Only one level of the provisional down sweep survives each block.
        downward = top_down
        for top in range(nlay, 0, -_LEVEL_BLOCK):
            lo = max(top - _LEVEL_BLOCK, 0)
            downward = call(_lw_scatter_down_levels)(trans[lo:top], source_up[lo:top],
                source_dn[lo:top], cn[lo:top], tuple(up[lo:top]), downward)[0]
            width_free((downward,))
        width_free((sfc_emis, sfc_src))
        correction = call(_lw_surface_feedback)(sfc_emis, sfc_src, up[0], downward, reflectivity)
        width_free((correction,))
        up[0] = up[0] + correction
        product = torch.ones_like(sfc_src)
        width_free((product, up[0]))
        for lo in range(0, nlay, _LEVEL_BLOCK):
            top = min(lo + _LEVEL_BLOCK, nlay)
            values, product = call(_lw_reflect_up_levels)(trans[lo:top], tuple(up[lo + 1:top + 1]),
                                                         product, correction)
            up[lo + 1:top + 1] = width_free(values)
            width_free((product,))
        del product, reflectivity, correction, downward, values
        dn[nlay] = top_down
        del top_down
        finish_top = nlay
        if level_sums:
            summed_up, summed_dn = [None] * (nlay + 1), [None] * (nlay + 1)
            for top in range(nlay, 0, -_LEVEL_BLOCK):
                lo = max(top - _LEVEL_BLOCK, 0)
                last = top + 1 if top == nlay else top  # the top block also reduces the column's top level
                dn[lo], summed_up[lo:last], summed_dn[lo:last] = call(_lw_scatter_down_levels)(
                    trans[lo:top], source_up[lo:top], source_dn[lo:top], cn[lo:top], tuple(up[lo:top]), dn[top],
                    scale=scale, width=level_sums, up_top=up[nlay] if top == nlay else None)
                width_free((dn[lo],))
                up[lo:last] = [None] * (last - lo)
                dn[lo + 1:top + 1] = [None] * (top - lo)
            del cn, trans, source_up, source_dn
            return summed_up, summed_dn
        for top in range(nlay, 0, -_LEVEL_BLOCK):
            lo = max(top - _LEVEL_BLOCK, 0)
            dn[lo:top] = call(_lw_scatter_down_levels)(trans[lo:top], source_up[lo:top],
                source_dn[lo:top], cn[lo:top], tuple(up[lo:top]), dn[top])
            if band_lims_gpt is not None and (finish_top - lo >= 8 or lo == 0):
                # These levels have completed both sweeps; only the lowest down
                # value feeds the next block. Reduce before releasing spectra.
                uu, dd = call(_lw_finish_levels)(tuple(up[lo:finish_top]), tuple(dn[lo + 1:finish_top + 1]),
                    scale=scale, band_lims_gpt=band_lims_gpt)
                reduced_up.append(uu)
                reduced_dn.append(dd)
                up[lo:finish_top] = dn[lo + 1:finish_top + 1] = [None] * (finish_top - lo)
                finish_top = lo
                del uu, dd
        del cn
    del trans, source_up, source_dn
    if band_lims_gpt is not None:
        # The endpoints were excluded above because they carry the recurrence.
        if scattering:
            uu, dd = call(_lw_finish_levels)((up[nlay],), (dn[0],),
                scale=scale, band_lims_gpt=band_lims_gpt)
            return (torch.cat((*reversed(reduced_up), uu), dim=0),
                    torch.cat((dd, *reversed(reduced_dn)), dim=0))
        uu, dd = call(_lw_finish_levels)((up[nlay],), (dn[nlay],),
            scale=scale, band_lims_gpt=band_lims_gpt)
        return torch.cat((*reduced_up, uu), dim=0), torch.cat((*reduced_dn, dd), dim=0)
    stacked = torch.stack(up, dim=1)
    del up
    flux_up = scale * stacked
    stacked = torch.stack(dn, dim=1)
    del dn
    flux_dn = scale * stacked
    return flux_up, flux_dn


def _sw_layer_levels(tau_s, w0, g_s, mu0_s, positive, direct):
    # Tensor bounds: MPS scalar-clamp cache keys can collide for small bounds and zero.
    min_k = torch.full((), SW_MIN_K, dtype=tau_s.dtype, device=tau_s.device)
    zero = torch.zeros((), dtype=tau_s.dtype, device=tau_s.device)
    gamma1 = (8.0 - w0 * (5.0 + 3.0 * g_s)) * 0.25
    gamma2 = 3.0 * (w0 * (1.0 - g_s)) * 0.25
    k = torch.sqrt(torch.clamp_min((gamma1 - gamma2) * (gamma1 + gamma2), min_k))
    exp_minusktau = torch.exp(-tau_s * k)
    exp_minus2ktau = exp_minusktau * exp_minusktau
    layer_loss = -torch.expm1(-2.0 * tau_s * k)
    rt_term = 1.0 / (k * (1.0 + exp_minus2ktau) + gamma1 * layer_loss)
    rdif = rt_term * gamma2 * layer_loss
    tdif = rt_term * 2.0 * k * exp_minusktau
    k_mu = k * mu0_s
    gamma3 = (2.0 - 3.0 * mu0_s * g_s) * 0.25
    gamma4 = 1.0 - gamma3
    alpha1 = gamma1 * gamma4 + gamma2 * gamma3
    alpha2 = gamma1 * gamma3 + gamma2 * gamma4
    k_gamma3 = k * gamma3
    k_gamma4 = k * gamma4
    direct_depth = tau_s / mu0_s
    t_noscat = torch.exp(-direct_depth)
    delta = (1.0 - k_mu) * direct_depth
    near = delta.abs() < .01
    # The divided exponential has a regular value and derivative at k*mu0=1.
    small = torch.where(near, delta, 0.0)
    d2 = small * small
    d3, d4 = d2 * small, d2 * d2
    d5 = d4 * small
    series = 1.0 - small * .5 + d2 / 6.0 - d3 / 24.0 + d4 / 120.0 - d5 / 720.0
    safe_delta = torch.where(near, 1.0, delta.abs())
    divided_exp = torch.where(near, exp_minusktau * series,
        torch.where(delta >= 0.0, exp_minusktau, t_noscat) * (-torch.expm1(-delta.abs())) / safe_delta)
    rt_term = w0 * rt_term / (1.0 + k_mu)
    rdir = rt_term * (
        (alpha2 + k_gamma3) * layer_loss
        + 2.0 * (k_gamma3 - alpha2 * k_mu) * exp_minusktau * direct_depth * divided_exp
    )
    tdir = rt_term * (
        (1.0 + k_mu) * (alpha1 + k_gamma4) * direct_depth * divided_exp
        - (alpha1 - k_gamma4) * exp_minusktau * (-torch.expm1(-tau_s * k - direct_depth))
    )
    rdir = torch.clamp_min(torch.minimum(rdir, 1.0 - t_noscat), zero)
    tdir = torch.clamp_min(torch.minimum(tdir, 1.0 - t_noscat - rdir), zero)
    beam = [None] * (tau_s.shape[0] + 1)
    beam[-1] = direct
    transmission = t_noscat.unbind(0)
    for k in range(tau_s.shape[0] - 1, -1, -1):
        beam[k] = transmission[k] * beam[k + 1]
    dir_inc = torch.stack(beam[1:])
    return (rdif, tdif, torch.where(positive, rdir * dir_inc, 0.0),
            torch.where(positive, tdir * dir_inc, 0.0), tuple(beam[:-1]))


def _sw_adding_levels(rdif, tdif, src_up, src_dn, albedo, source, *, denoms=True):
    """Upward adding sweep of the shortwave solve: the albedo and source of each level and its denominator.

    ``denoms`` False (the banded inference solve): no denominators are returned and ``_sw_flux_levels`` forms them
    again from the same rdif and albedo. The inference solve recomputes them so that no per-level denominator array
    is held between the two sweeps; a differentiated solve keeps them, so the reverse pass does not differentiate
    the denominator twice."""
    aa, ss, dd = [], [], []
    for k in range(len(rdif)):
        denom = 1.0 / (1.0 - rdif[k] * albedo)
        next_albedo = rdif[k] + tdif[k] * tdif[k] * albedo * denom
        source = src_up[k] + tdif[k] * denom * (source + albedo * src_dn[k])
        albedo = next_albedo
        aa.append(albedo)
        ss.append(source)
        dd.append(denom)
    return (tuple(aa), tuple(ss), tuple(dd)) if denoms else (tuple(aa), tuple(ss))


def _sw_flux_levels(rdif, tdif, src_dn, denom, albedo, source, downward, direct, *, sums=None):
    """``sums`` (the banded inference solve: the widest band's g-point count): each level's g-point sum
    (``_gpoint_sum``) instead of its fluxes.
    ``denom`` None: each level's adding denominator formed here, the expression of ``_sw_adding_levels`` on the
    same rdif and albedo (the adding region then neither writes it nor this one reads it)."""
    dd, uu = [None] * len(rdif), [None] * len(rdif)
    for k in range(len(rdif) - 1, -1, -1):
        level_denom = 1.0 / (1.0 - rdif[k] * albedo[k]) if denom is None else denom[k]
        downward = (tdif[k] * downward + rdif[k] * source[k] + src_dn[k]) * level_denom
        dd[k] = downward + direct[k]
        uu[k] = downward * albedo[k] + source[k]
        if sums is not None:
            dd[k], uu[k] = _gpoint_sum(dd[k], sums), _gpoint_sum(uu[k], sums)
    return tuple(dd), tuple(uu), downward


def _gpoint_sum(flux, width):
    """The sequential sum over the leading g-point axis (``_band_sums`` of one band), for an axis of at most ``width``
    g-points: the sum steps through ``width`` rows of the axis padded with zeros and keeps its total past the axis,
    so the additions are those of ``_band_sums`` in its order. A band region thus traces the same graph for every
    band width (``_any_width``)."""
    count = flux.shape[0]
    padded = torch.nn.functional.pad(flux, (0, 0) * (flux.ndim - 1) + (0, width - count))
    inside = torch.arange(width, device=flux.device) < count
    total = padded[0]
    for igpt in range(1, width):
        total = torch.where(inside[igpt], total + padded[igpt], total)
    return total


def _any_width(values):
    """``values`` (tensors, None, or tuples of them), each tensor with its leading axis marked dynamic
    (``maybe_mark_dynamic``). The banded inference solves pass every tensor a band region reads whose leading axis is
    the band's g-points (or 1), so each region compiles one graph for all band widths: with the band widths
    static, the radiation inference check compiles 226 more graphs (11 LW and 8 SW widths) and takes about twice as
    long from a cold cache."""
    for x in values:
        if isinstance(x, tuple):
            _any_width(x)
        elif x is not None:
            torch._dynamo.maybe_mark_dynamic(x, 0)
    return values


def _sw_edge_sums(up_top, down_top, surface_direct, *, width):
    """The g-point sums (``_gpoint_sum``) of the top level's fluxes and of the surface direct flux."""
    return _gpoint_sum(up_top, width), _gpoint_sum(down_top, width), _gpoint_sum(surface_direct, width)


def _sw_solve(fields: dict[str, torch.Tensor], *, mu0: torch.Tensor, sfc_alb_dir: torch.Tensor,
              sfc_alb_dif: torch.Tensor, inc_flux: torch.Tensor, region=None,
              band_sums=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``sw_solver_2stream`` (v1.7) on ``fields`` (``tau``, ``ssa``, ``g``), which it pops: the layer
    optics and each layer's adding terms are released once used. Same arithmetic. Returns the up and total down
    fluxes at every level and the direct flux at the surface.

    ``band_sums`` (with a ``region``: the banded inference solve of one band, given the
    widest band's g-point count) returns the g-point sums of ``_sw_band_flux_sums`` instead of the fluxes: each
    level's sum is formed in the region that forms the level (``_sw_flux_levels``), so no level flux is written,
    stacked and read again. Its regions then take the band's g-points as a dynamic axis (``_any_width``)."""
    band_sums = band_sums if region is not None else None
    width_free = (lambda values: values) if band_sums is None else _any_width

    # ``band_optics`` (the banded inference solve): the inputs of one band's all-sky optics (``_sw_band_optics``),
    # which each layer chunk's region forms itself (``_sw_band_layer_levels``) instead of tau, ssa and g; the last
    # two are the per-column cloudy flag and the gas optics' level-major flag, passed as they are.
    band_optics = fields.pop("band_optics", None)
    tau, ssa, g = (None, None, None) if band_optics is not None else (fields.pop(n) for n in ("tau", "ssa", "g"))
    ngpt, nlay, ncol = (tau if band_optics is None else band_optics[0]).shape
    mu0_row = mu0.unsqueeze(0)
    mu0_s = torch.clamp_min(mu0_row, torch.full((), SW_MIN_MU0, dtype=mu0.dtype, device=mu0.device))
    rdif = [None] * nlay
    tdif = [None] * nlay
    src_up = [None] * nlay
    src_dn = [None] * nlay
    flux_dir = [None] * (nlay + 1)
    flux_dir[nlay] = inc_flux * mu0_row
    positive = mu0_row > 0.0
    call = (lambda fn: fn) if region is None else region
    # Layer optics do not depend on the direct beam: each chunk of layers is
    # evaluated at once, level-major and contiguous; only the beam recurrence loops.
    for top in range(nlay, 0, -_SW_LAYER_CHUNK):
        lo = max(top - _SW_LAYER_CHUNK, 0)
        if band_optics is None:
            layers = tuple(x[:, lo:top].transpose(0, 1).contiguous() for x in (tau, ssa, g))
            levels = call(_sw_layer_levels)
        else:  # the chunk's layers of the band's [ngpt or 1, nlay, ncol] inputs
            layers = (*width_free(tuple(None if x is None else tuple(a[:, lo:top] for a in x) if isinstance(x, tuple)
                                        else x[:, lo:top] for x in band_optics[:-2])), *band_optics[-2:])
            levels = call(_sw_band_layer_levels)
        rr, tt, su, sd, beam = levels(*layers, mu0_s, positive, *width_free((flux_dir[top],)))
        rdif[lo:top], tdif[lo:top] = width_free(rr.unbind(0)), width_free(tt.unbind(0))
        src_up[lo:top], src_dn[lo:top] = width_free(su.unbind(0)), width_free(sd.unbind(0))
        flux_dir[lo:top] = width_free(beam)
        del layers, rr, tt, su, sd, beam
    del tau, ssa, g, band_optics
    source_sfc = torch.where(positive, flux_dir[0] * sfc_alb_dir, torch.zeros_like(flux_dir[0]))
    # adding (bottom-up)
    albedo = [None] * (nlay + 1)
    src = [None] * (nlay + 1)
    denom_l = [None] * nlay
    albedo[0], src[0] = width_free((sfc_alb_dif, source_sfc))
    del source_sfc
    for lo in range(0, nlay, _LEVEL_BLOCK):
        top = min(lo + _LEVEL_BLOCK, nlay)
        added = call(_sw_adding_levels)(tuple(rdif[lo:top]), tuple(tdif[lo:top]),
            tuple(src_up[lo:top]), tuple(src_dn[lo:top]), albedo[lo], src[lo], denoms=band_sums is None)
        albedo[lo + 1:top + 1], src[lo + 1:top + 1] = width_free(added[0]), width_free(added[1])
        if band_sums is None:
            denom_l[lo:top] = added[2]
        src_up[lo:top] = [None] * (top - lo)
        del added
    flux_dn = [None] * (nlay + 1)
    flux_up = [None] * (nlay + 1)
    flux_dn[nlay] = torch.zeros_like(inc_flux)
    flux_up[nlay] = flux_dn[nlay] * albedo[nlay] + src[nlay]
    surface_direct = flux_dir[0].unsqueeze(1)
    downward = flux_dn[nlay]
    flux_dn[nlay] = downward + flux_dir[nlay]
    flux_dir[nlay] = None
    albedo[nlay] = src[nlay] = None
    if band_sums is not None:
        top_sums = call(_sw_edge_sums)(*width_free((flux_up[nlay], flux_dn[nlay], surface_direct)), width=band_sums)
        flux_up[nlay], flux_dn[nlay], surface_direct = top_sums
        del top_sums
    for top in range(nlay, 0, -_LEVEL_BLOCK):
        lo = max(top - _LEVEL_BLOCK, 0)
        args = (tuple(rdif[lo:top]), tuple(tdif[lo:top]), tuple(src_dn[lo:top]),
                None if band_sums is not None else tuple(denom_l[lo:top]), tuple(albedo[lo:top]),
                tuple(src[lo:top]))
        dd, uu, downward = call(_sw_flux_levels)(*args, *width_free((downward,)), tuple(flux_dir[lo:top]),
                                                 sums=band_sums)
        del flux_dir[lo:]  # read for the last time (levels lo and above)
        flux_dn[lo:top], flux_up[lo:top] = dd, uu
        for values in (rdif, tdif, src_dn, denom_l, albedo, src):
            values[lo:top] = [None] * (top - lo)
        del dd, uu
    if band_sums is not None:
        return torch.stack(flux_up), torch.stack(flux_dn), surface_direct
    up = torch.stack(flux_up, dim=1)
    del flux_up
    return up, torch.stack(flux_dn, dim=1), surface_direct


# ---------------------------------------------------------------------------
# rrtmgp_sw_main
# ---------------------------------------------------------------------------
def _sw_precip_byband(cld_frac, cld_rwp, cld_swp, cld_resnow, *, nband: int, band_axis: int = 0, band=None):
    """Precipitation optics by band ``[nband, nlay, ncol]`` (``band_axis`` 1: ``[nlay, nband, ncol]``); ``band`` (a
    one-element index tensor): that band only, ``[1, nlay, ncol]``, the same values as its row of the all-band
    arrays."""
    active = (cld_frac > FTINY).unsqueeze(band_axis)
    tau_rain = cld_rwp * SW_A0R
    snow_ok = (cld_swp > 0.0) & (cld_resnow > 10.0)
    # Scalar / tensor takes reciprocal-multiply; the source divides directly.
    tau_snow = torch.where(snow_ok,
        cld_swp * 1.09087 * (SW_A0S + torch.div(SW_A1S, 1.0315 * cld_resnow)),
        torch.zeros_like(cld_swp))
    dev, dt = cld_frac.device, cld_frac.dtype
    by_band = (-1, 1, 1) if band_axis == 0 else (1, -1, 1)

    def coefficient(values):
        values = static_tensor(values[:nband], dtype=dt, device=dev)
        return (values if band is None else values.index_select(0, band.to(dev))).reshape(by_band)
    b0r, b0s, b1s, c0r, c0s = (coefficient(values) for values in (SW_B0R, SW_B0S, SW_B1S, SW_C0R, SW_C0S))
    tr = tau_rain.unsqueeze(band_axis)
    ts = tau_snow.unsqueeze(band_axis)
    rs = cld_resnow.unsqueeze(band_axis)
    ssa_rain = tr * (1.0 - b0r)
    asy_rain = ssa_rain * c0r
    ssa_snow = ts * (1.0 - (b0s + b1s * 1.0315 * rs))
    asy_snow = ssa_snow * c0s
    tau_prec = torch.clamp_min(tr + ts, 1.0e-12)
    ssa_prec = torch.clamp_min(ssa_rain + ssa_snow, 1.0e-12)
    asy_prec = torch.clamp_min(asy_rain + asy_snow, 1.0e-12)
    asyw = asy_prec / torch.clamp_min(ssa_prec, 1.0e-12)
    ssaw = torch.clamp_max(ssa_prec / tau_prec, 1.0 - 0.000001)
    za1 = asyw * asyw
    za2 = ssaw * za1
    zeros = torch.zeros_like(tau_prec)
    return (
        torch.where(active, (1.0 - za2) * tau_prec, zeros),
        torch.where(active, (ssaw - za2) / (1.0 - za2), zeros),
        torch.where(active, asyw / (1.0 + asyw), zeros),
    )


def _column_cloudiness(cld_frac: torch.Tensor) -> torch.Tensor:
    zcf0 = torch.ones_like(cld_frac[0])
    for ilay in range(cld_frac.shape[0]):
        zcf0 = torch.minimum(zcf0, 1.0 - cld_frac[ilay])
    zcf0 = torch.where(zcf0 <= FTINY, torch.zeros_like(zcf0), zcf0)
    zcf0 = torch.where(zcf0 > ONEMINUS, torch.ones_like(zcf0), zcf0)
    return 1.0 - zcf0


def _cloud_optics_sum(cloud_fn, cloud, *, tables, rough, band_axis=0, radius_limits=None, band=None):
    """Grid-scale cloud optics plus SAMF and PBL sub-grid increments, by band (on ``band_axis``); ``band``: that band
    only (``compute_longwave_cloud_optics_byband``).

    Also returns the grid-scale optical depth by band (the ``cldtausw`` diagnostic reads it).
    """
    selected = {} if band is None else {"band": band}

    def optics(lwp, iwp, reliq, reice):
        if radius_limits is not None:
            # The shared cloud preparation uses LW bounds; SW tables can be narrower.
            reliq = torch.clamp(reliq, min=radius_limits[0], max=radius_limits[1])
            reice = torch.clamp(reice, min=radius_limits[2], max=radius_limits[3])
        return cloud_fn(lwp, iwp, reliq, reice, tables=tables, ice_roughness_index=rough, band_axis=band_axis,
                        **selected)

    tau, ssa, g = optics(cloud["cld_lwp"], cloud["cld_iwp"], cloud["cld_reliq"], cloud["cld_reice"])
    grid_tau = tau
    for prefix in ("cld_cnv", "cld_pbl"):
        t2, s2, g2 = optics(
            cloud[f"{prefix}_lwp"],
            cloud[f"{prefix}_iwp"],
            cloud[f"{prefix}_reliq"],
            cloud[f"{prefix}_reice"],
        )
        tau, ssa, g = _inc_2str(tau, ssa, g, t2, s2, g2)
    return tau, ssa, g, grid_tau


def _shortwave_cloud_optics_sum(cloud, *, tables, rough, band_axis=0, band=None):
    """``_cloud_optics_sum`` of the SW tables, with the grid, convective and PBL radii clamped to the SW table bounds.

    Physics change: upstream ``rrtmgp_sw_main`` passes the radii that ``GFS_rrtmgp_cloud_mp`` bounds by the LW
    tables to the SW cloud optics, whose tables can be narrower (liquid to 20 um against the LW 21.5 um); upstream
    then reports an out-of-bounds error and leaves that column without grid-cloud optics, an invalid result, while a
    lookup past the table would extrapolate. Here each SW lookup clamps the radii to the SW table bounds, as the
    Fortran reference does with the same change. It changes the SW cloud optics only
    where a radius lies outside the SW table; the cloud state and the LW radii are unchanged."""
    limits = tables.files["sw_cloud"].tensors
    return _cloud_optics_sum(compute_shortwave_cloud_optics_byband, cloud, tables=tables, rough=rough, band_axis=band_axis,
        radius_limits=tuple(limits[name] for name in ("radliq_lwr", "radliq_upr", "radice_lwr", "radice_upr")),
        band=band)


_SW_SOLAR_SOURCES: dict = {}


def _sw_solar_source(table: ReducedGasOpticsTable, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The SW g-point solar source and its sequential g-point sum, built once per table and device."""

    def build():
        base_src = compute_shortwave_solar_source(table, normalize_tsi=False).to(device=device)
        total = base_src[0]
        for igpt in range(1, table.ngpt):
            total = total + base_src[igpt]
        return base_src, total

    if torch.compiler.is_compiling():  # traced as graph constants; no cache lookup
        return build()
    # The reduced table is itself cached (reduce_gas_optics_table), so its id is stable.
    key = (id(table), torch.device(device), torch.is_inference_mode_enabled())
    if key not in _SW_SOLAR_SOURCES:
        _SW_SOLAR_SOURCES[key] = (table, *build())
    return _SW_SOLAR_SOURCES[key][1:]


_SW_CLOUD_FIELDS = tuple(
    f"{prefix}_{name}" for prefix in ("cld", "cld_cnv", "cld_pbl") for name in ("lwp", "iwp", "reliq", "reice")
) + ("cld_frac", "cld_rwp", "cld_swp", "cld_resnow")
_SW_OUTPUTS = ("fluxswUP_allsky", "fluxswDOWN_allsky", "fluxswUP_clrsky", "fluxswDOWN_clrsky",
               "scmpsw_nirbm", "scmpsw_nirdf", "scmpsw_visbm", "scmpsw_visdf", "scmpsw_uvbfc", "scmpsw_uvbf0")


def _spectral_blocks(band_lims_gpt) -> tuple[tuple[int, int, tuple[int, ...]], ...]:
    """Contiguous runs of whole bands with at most ``_SPECTRAL_BLOCK_GPOINTS`` g-points (a wider band is a block of
    its own), in band order: (first g-point, end g-point, band indices), 0-based. ``band_lims_gpt``: 1-based inclusive
    g-point limits of each band, as the tables give them; any band layout."""
    blocks, bands, first = [], [], None
    for band, (lo, hi) in enumerate(band_lims_gpt):
        lo, hi = int(lo) - 1, int(hi)
        if bands and hi - first > _SPECTRAL_BLOCK_GPOINTS:
            blocks.append((first, lo, tuple(bands)))
            bands = []
        if not bands:
            first = lo
        bands.append(band)
    if bands:
        blocks.append((first, int(band_lims_gpt[-1][1]), tuple(bands)))
    return tuple(blocks)


def _reverse_checkpoint(block, *args, region):
    """``block(*args)``; in reverse mode one non-reentrant checkpoint (the band loop runs eagerly; ``region`` only
    compiles its tensor islands, which the recompute calls again), so the backward
    keeps the block's inputs and outputs (accumulated fluxes) instead of its spectra and forms the spectra again.

    The banded solves form one spectral block (``_spectral_blocks``: at most ``_SPECTRAL_BLOCK_GPOINTS`` g-points) at
    a time, so a block's reverse graph holds that block's spectra only: radiation's saved bytes fall from the whole
    spectrum's to the block outputs. Forward values are
    the block's own; forward mode runs ``block`` directly (``checkpoint_if_enabled``)."""
    from mpas_pytorch.autodiff.checkpoint import checkpoint_if_enabled

    enabled = torch.is_grad_enabled() and not torch.compiler.is_compiling()
    return checkpoint_if_enabled(block, *args, enabled=enabled, use_reentrant=False)


def _sw_band_split(tables: RrtmgpTableBundle) -> tuple[int, int]:
    """Indices of the NIR/UV-VIS split band and of the UV-B band."""
    ibd = ibd_uv = None
    for iband, lower in enumerate(_table_metadata(tables)["sw_band_lower"]):
        if lower == NIR_UVVIS_BND[0]:
            ibd = iband
        elif not (lower < NIR_UVVIS_BND[0] or lower >= NIR_UVVIS_BND[1]):
            raise RadiationConfigError(f"unexpected SW band lower limit {lower}")
        if lower == UVB_BND_LOWER:
            ibd_uv = iband
    if ibd is None or ibd_uv is None:
        raise RadiationConfigError("SW band table lacks the NIR/UV-VIS or UV-B band")
    return ibd, ibd_uv


def _sw_band_optics(tau, ssa, g, aer, mask, c_tau, c_ssa, c_g, cloudy, level_major):
    """All-sky shortwave optics of one band's g-points (inference): the aerosol increment of the gas optics
    (``aer``: the band's ``tau, ssa, g``, or None for a zero increment), the McICA cloud increment, and the
    cloudy/clear column selection. The band values broadcast over the band's g-points; each element is the same
    expression as the whole-spectrum form of ``_sw_daylit_optics``.

    ``level_major``: the gas optics are transposed views of level-major buffers (the compiled inference gas optics,
    ``_sw_daylit_optics``); the band optics are then formed level-major too and returned as [ngpt, nlay, ncol] views:
    the same elements, and the solve's layer chunks are contiguous rows (no transposing copy per chunk in
    ``_sw_solve``)."""
    eps = torch.full((), _optics_eps(tau.dtype), dtype=tau.dtype, device=tau.device)
    zero = torch.zeros((), dtype=tau.dtype, device=tau.device)

    def lay(x):
        return x.transpose(0, 1) if level_major else x

    tau, ssa, g, mask, c_tau, c_ssa, c_g = (lay(x) for x in (tau, ssa, g, mask, c_tau, c_ssa, c_g))
    increment = (zero, zero, zero) if aer is None else tuple(lay(x) for x in aer)
    a_tau, a_ssa, a_g = _increment_shortwave_same_spectral_kernel(tau, ssa, g, *increment, eps)
    s_tau = torch.where(mask, c_tau, 0.0)
    s_ssa = torch.where(mask, c_ssa, 0.0)
    s_g = torch.where(mask, c_g, 0.0)
    all_tau, all_ssa, all_g = _increment_shortwave_same_spectral_kernel(a_tau, a_ssa, a_g, s_tau, s_ssa, s_g, eps)
    sel = cloudy.reshape(1, 1, -1)
    return {"tau": lay(torch.where(sel, all_tau, a_tau)), "ssa": lay(torch.where(sel, all_ssa, a_ssa)),
            "g": lay(torch.where(sel, all_g, a_g))}


def _sw_band_layer_levels(tau, ssa, g, aer, mask, c_tau, c_ssa, c_g, cloudy, level_major, mu0_s, positive, direct):
    """``_sw_layer_levels`` of one band's layer chunk from the inputs of its all-sky optics (``_sw_band_optics``,
    the chunk's layers): the optics are formed in the region that reads them, so tau, ssa and g are not written and
    read again. Same expressions per element."""
    optics = _sw_band_optics(tau, ssa, g, aer, mask, c_tau, c_ssa, c_g, cloudy, level_major)
    return _sw_layer_levels(*(optics[name].transpose(0, 1) for name in ("tau", "ssa", "g")), mu0_s, positive, direct)


def _sw_band_flux_sums(up, down, direct):
    """The band sums of ``_sw_daylit_outputs`` (``_band_sums``: sequential over the band's g-points) of one band's
    upward, downward and surface direct fluxes."""
    limits = [(1, up.shape[0])]
    return _band_sums(up, limits)[0], _band_sums(down, limits)[0], _band_sums(direct[:, :1], limits)[0]


def _sw_block_gas_optics(table, columns, *, coordinates, preparation, gpt_range=None, block=None, inference):
    """SW gas optical depth and single-scattering albedo of one spectral block (``_spectral_blocks``) for the band
    solve: ``shortwave_gas_optics_v17`` of the g-points ``gpt_range`` or ``block``, level-major when compiled. The gas
    asymmetry is zero and not returned."""
    gas = shortwave_gas_optics_v17(table, columns, coordinates=coordinates, preparation=preparation,
                                   level_major=inference and torch.compiler.is_compiling(), inference=inference,
                                   gpt_range=gpt_range, block=block)
    return gas["tau"], gas["ssa"]


# RRTMGP SW band b reads MERRA-2 aerosol band _SW_AEROSOL_BANDS[b] (merra2_sw_optics: the last aerosol band first).
_SW_AEROSOL_BANDS = (NBDSW - 1,) + tuple(range(NBDSW - 1))


def _sw_band_cloud_aerosol(columns, *, tables, config, band):
    """One band's cloud plus precipitation optics (``c_tau, c_ssa, c_g``) and, with aerosols, its MERRA-2 aerosol
    optics (``a_tau, a_ssa, a_g``), each ``[1, nlay, ncol]``: the same values as that band's rows of the all-band
    arrays (each element reads only its own band's table column and coefficients). ``band``: a one-element index
    tensor, so one compiled graph serves every band. The band solve forms each band's when it reaches the band
    (``_sw_solve_banded``); the aerosol preparation (mass path, humidity weights) is formed in each call from
    ``aer_nm``, so it is not live between bands either."""
    rough = config.nrghice - 1
    nband = reduce_gas_optics_table(tables.files["sw_gas"]).nband
    c_tau, c_ssa, c_g, _ = _shortwave_cloud_optics_sum(columns, tables=tables, rough=rough, band=band)
    p_tau, p_ssa, p_g = _sw_precip_byband(columns["cld_frac"], columns["cld_rwp"], columns["cld_swp"],
                                          columns["cld_resnow"], nband=nband, band=band)
    cloud = _inc_2str(c_tau, c_ssa, c_g, p_tau, p_ssa, p_g)
    del c_tau, c_ssa, c_g, p_tau, p_ssa, p_g
    if config.iaerflg == 0:
        return cloud
    aerosol_band = static_tensor(_SW_AEROSOL_BANDS, dtype=torch.int64, device=band.device).index_select(0, band)
    return (*cloud, *merra2_band_optics(config.merra2_optics, columns["aer_nm"], columns["p_lev"], columns["p_lay"],
                                        columns["tv_lay"], columns["relhum"], aerosol_band))


def _sw_solve_banded(parts, *, mask, cloudy, band_lims_gpt, mu0, sfc_alb_dir, sfc_alb_dif, inc_flux, region=None,
                     gas=None, band_optics):
    """The all-sky shortwave solve one band at a time, returning the band sums. In reverse mode each spectral block
    is one checkpoint (``_reverse_checkpoint``).

    ``parts`` are the whole-spectrum gas optics (or None) and the gas optics' layout (``level_major``) of
    ``_sw_daylit_optics``. Each
    band runs ``_sw_solve`` on the inputs of its optics (``_sw_band_optics``), which each layer chunk forms in its own
    region (``_sw_band_layer_levels``): only one band's layer terms and level fluxes are live, and no sweep rebuilds
    the layer terms. The band sums equal those of the whole-spectrum solve (the same sequential g-point sums per
    band).

    ``mask``: the McICA mask packed (``pack_gpoint_mask``); each band reads its own rows (``_band_mask_reader``).
    ``gas`` (first, end -> the gas ``tau`` and ``ssa`` of those g-points; ``_sw_daylit_columns``): the gas optics of
    each spectral block (``_spectral_blocks``) are formed when the loop reaches the block, so only one block's are
    live; ``parts["gas"]`` is then None. Without it the whole-spectrum gas optics of ``parts`` are read band by band.
    The gas asymmetry is zero: a stride-0 zero saves writing a filled array that every band's optics would read.

    ``band_optics`` (band -> its cloud ``tau, ssa, g`` and aerosol ``(tau, ssa, g)`` or None, each ``[1, nlay, ncol]``;
    ``_sw_daylit_columns``): each band's are formed when the loop reaches the band, so no all-band cloud or aerosol
    array is live through the solve."""
    if gas is None:
        tau, ssa, _ = parts["gas"]

        def gas(first, end):
            return tau[first:end], ssa[first:end]
    width = max(int(hi) - int(lo) + 1 for lo, hi in band_lims_gpt)
    band_mask = _band_mask_reader(mask, band_lims_gpt, device=mu0.device, region=region)
    up_b, dn_b, dir_b = [], [], []

    def block(first, end, bands):
        block_tau, block_ssa = gas(first, end)
        block_g = block_tau.new_zeros(()).expand(block_tau.shape)
        up, dn, direct = [], [], []
        for band in bands:
            lo, hi = band_lims_gpt[band]
            rows = slice(int(lo) - 1, int(hi))
            r = slice(int(lo) - 1 - first, int(hi) - first)  # the band's rows of its block's gas arrays
            b_tau, b_ssa, b_g, band_aer = band_optics(band)
            optics = {"band_optics": (block_tau[r], block_ssa[r], block_g[r], band_aer, band_mask(rows),
                                      b_tau, b_ssa, b_g, cloudy, parts["level_major"])}
            del b_tau, b_ssa, b_g, band_aer
            solved = _sw_solve(optics, mu0=mu0, sfc_alb_dir=sfc_alb_dir[rows], sfc_alb_dif=sfc_alb_dif[rows],
                               inc_flux=inc_flux[rows], region=region, band_sums=width)
            del optics
            # Compiled regions form the band sums with the levels (_sw_solve band_sums); eager solves sum the fluxes
            # here.
            u, d, s = solved if region is not None else _sw_band_flux_sums(*solved)
            del solved
            up.append(u)
            dn.append(d)
            direct.append(s)
        return up, dn, direct

    for first, end, bands in _spectral_blocks(band_lims_gpt):
        up, dn, direct = _reverse_checkpoint(block, first, end, bands, region=region)
        up_b.extend(up)
        dn_b.extend(dn)
        dir_b.extend(direct)
    return up_b, dn_b, dir_b


def _sw_cloud_mask(columns, *, ngpt, config, region=None, packed=False):
    """McICA cloud mask of ``_sw_daylit_optics`` (boolean ``[ngpt, nlay, ncol]``), drawn in its own region so
    the random-number work is not live during the gas optics."""
    cloudy = _column_cloudiness(columns["cld_frac"]) > EPS_PRE
    return mcica_cloud_mask(columns["icsdsw"], columns["cld_frac"], columns.get("cloud_overlap_param"), ngpt=ngpt,
                            iovr=config.iovr, region=region, column_cloudy=cloudy, packed=packed)


def _sw_daylit_optics(columns: dict[str, torch.Tensor], *, tables: RrtmgpTableBundle,
                      config: RadiationConfig, coordinates=None, preparation=None, banded, mask, inference):
    """Gas/cloud optics and McICA, before the ordered transport sweeps (``mask``: ``_sw_cloud_mask``).

    ``banded`` (no clear-sky heating) returns the parts the band solve combines band by band
    (``_sw_solve_banded``), without gas optics: the solve forms them per spectral block (``_sw_block_gas_optics``)."""
    table = reduce_gas_optics_table(tables.files["sw_gas"])
    gpt_to_band = table.gpt_to_band.to(device=columns["p_lay"].device, dtype=torch.int64)
    nband = table.nband
    rough = config.nrghice - 1
    col_day = columns["day"]
    nlay, ncol = columns["p_lay"].shape
    mu0 = torch.where(col_day, columns["coszen"], torch.ones_like(columns["coszen"]))
    zcf1 = _column_cloudiness(columns["cld_frac"])
    cloudy = zcf1 > EPS_PRE
    # Without clear-sky heating (``banded``, decided by the caller: no swhtr) returns the
    # gas optics and the band aerosol and cloud optics; the caller combines them band by band with the solve
    # (_sw_solve_banded), so no whole-spectrum all-sky optics exist. Its preparation has no major weights; compiled,
    # the gas optics are computed level-major (each layer's index and weight rows read once for all g-points).
    level_major = banded and inference and torch.compiler.is_compiling()
    if banded:
        # The cloud, precipitation and aerosol band optics are formed band by band when the solve reaches the band
        # (_sw_band_cloud_aerosol): the 14 bands' six arrays are never held together. Here only the band-11 grid-scale
        # optical depth of the cldtausw diagnostic. level_major: the layout of the block gas optics, which are
        # compiled exactly when this region is.
        band11 = static_tensor((10,), dtype=torch.int64, device=columns["p_lay"].device)
        grid_tau_band11 = _shortwave_cloud_optics_sum(columns, tables=tables, rough=rough, band=band11)[3][0]
        return None, {"gas": None, "level_major": level_major}, mu0, cloudy, grid_tau_band11
    gas = shortwave_gas_optics_v17(table, columns, coordinates=coordinates, preparation=preparation,
                                   inference=inference)
    c_tau, c_ssa, c_g, grid_tau = _shortwave_cloud_optics_sum(columns, tables=tables, rough=rough)
    grid_tau_band11 = grid_tau.select(0, 10)
    del grid_tau
    p_tau, p_ssa, p_g = _sw_precip_byband(columns["cld_frac"], columns["cld_rwp"], columns["cld_swp"],
                                          columns["cld_resnow"], nband=nband)
    c_tau, c_ssa, c_g = _inc_2str(c_tau, c_ssa, c_g, p_tau, p_ssa, p_g)
    del p_tau, p_ssa, p_g

    # G-point-sized fields are released as soon as they are dead (the solve's peak is otherwise
    # set by gas, aerosol, cloud and all-sky optics that are no longer read). The aerosol increment
    # precedes the McICA cloud fields so the gas fields die first; the two share no differentiable
    # operand, so the reverse pass is unchanged (gradients bitwise).
    if config.iaerflg != 0:
        # rrtmgp_aerosol_optics (setaer, MERRA-2) by band, incremented into the gas optics by band
        aer = merra2_sw_optics(config.merra2_optics, columns["aer_nm"], columns["p_lev"], columns["p_lay"],
                               columns["tv_lay"], columns["relhum"])
        a_tau, a_ssa, a_g = _inc_2str(gas.pop("tau"), gas.pop("ssa"), gas.pop("g"),
                                      *(_band_to_gpt(x, gpt_to_band) for x in aer))
        del aer
    else:
        # zero aerosol increment (iaerflg = 0 leaves aersw_* zero)
        zero = torch.zeros((), dtype=gas["tau"].dtype, device=gas["tau"].device)
        a_tau, a_ssa, a_g = _inc_2str(gas.pop("tau"), gas.pop("ssa"), gas.pop("g"), zero, zero, zero)
    del gas

    s_tau = torch.where(mask, _band_to_gpt(c_tau, gpt_to_band), torch.zeros_like(mask, dtype=c_tau.dtype))
    s_ssa = torch.where(mask, _band_to_gpt(c_ssa, gpt_to_band), torch.zeros_like(mask, dtype=c_tau.dtype))
    s_g = torch.where(mask, _band_to_gpt(c_g, gpt_to_band), torch.zeros_like(mask, dtype=c_tau.dtype))
    del mask, c_tau, c_ssa, c_g

    all_tau, all_ssa, all_g = _inc_2str(a_tau, a_ssa, a_g, s_tau, s_ssa, s_g)
    del s_tau, s_ssa, s_g
    if config.swhtr:
        clear = {"tau": a_tau, "ssa": a_ssa, "g": a_g}
        optics = {"tau": all_tau, "ssa": all_ssa, "g": all_g}
    else:
        # doSWclrsky false (rrtmgp_sw_main.F90:550): the clear-sky solve runs only for clear
        # columns. One column-local solve with all-sky optics in cloudy and clear-sky optics in
        # clear columns gives both, bitwise equal to the two solves where each is used.
        sel = cloudy.reshape(1, 1, ncol)
        optics = {}
        optics["tau"] = torch.where(sel, all_tau, a_tau)
        del all_tau, a_tau
        optics["ssa"] = torch.where(sel, all_ssa, a_ssa)
        del all_ssa, a_ssa
        optics["g"] = torch.where(sel, all_g, a_g)
        del all_g, a_g
        clear = None
    return clear, optics, mu0, cloudy, grid_tau_band11


def _column_gas_coordinates(columns, table, region, *, compact=False):
    """``compact``: inference index dtypes (``_interpolation_coordinates_tensor``)."""
    play = columns["p_lay"]
    call = _interpolation_coordinates_tensor if region is None else region(_interpolation_coordinates_tensor)
    return call(
        play, columns["t_lay"],
        table.temp_ref.to(device=play.device, dtype=play.dtype),
        table.press_ref.to(device=play.device, dtype=play.dtype),
        table.press_ref_trop.to(device=play.device, dtype=play.dtype),
        ntemp=table.ntemp, npres=table.npres, compact=compact,
    )


def _sw_daylit_columns(columns: dict[str, torch.Tensor], *, toa_gpt: torch.Tensor, tables: RrtmgpTableBundle,
                       config: RadiationConfig, region=None, inference) -> dict[str, torch.Tensor]:
    """The SW column work of the daylit columns; optional regions leave the ordered transport orchestration eager.

    Without clear-sky heating the banded forms run in every mode: band-by-band all-sky optics and solves, the same
    values with one band's spectra live (without them a full-batch call at high resolution does not fit in GPU
    memory), and in reverse mode one checkpoint per spectral block. ``inference`` (no derivative is formed,
    ``_derivative_free``) adds the forms that only a call without derivatives may take (in-place minor gases, reused
    index buffers)."""
    call = (lambda fn: fn) if region is None else region
    # Keep pressure logarithms and temperature coordinates outside spectral fusion.
    table = reduce_gas_optics_table(tables.files["sw_gas"])
    banded = not config.swhtr
    coordinates = _column_gas_coordinates(columns, table, region, compact=banded)
    # Inference (banded) forms each major weight from fminor and the pressure fraction (no plan fmajor), as the LW,
    # and its gas optics per spectral block in the band solve, each block's region forming its plan.
    preparation = _prepare_shortwave_gas_v17(table, columns, coordinates=coordinates, region=region,
                                             major_weights=not banded, plan=not banded)
    mask = _sw_cloud_mask(columns, ngpt=table.ngpt, config=config, region=region, packed=banded)
    clear, optics, mu0, cloudy, grid_tau = call(_sw_daylit_optics)(
        columns, tables=tables, config=config, coordinates=coordinates, preparation=preparation, banded=banded,
        mask=mask, inference=inference)
    if not banded:
        del coordinates, preparation
    solve = {"mu0": mu0, "sfc_alb_dir": columns["alb_dir"], "sfc_alb_dif": columns["alb_dif"],
             "inc_flux": toa_gpt.unsqueeze(1).expand(toa_gpt.shape[0], mu0.shape[0]), "region": region}
    clear_bands = None
    if clear is not None:
        clr_up, clr_dn, _ = _sw_solve(clear, **solve)
        clear_bands = call(_sw_clear_band_sums)(clr_up, clr_dn, tables=tables)
        del clr_up, clr_dn, clear
    if banded:
        # Bound by value: a reverse-mode block checkpoint calls ``gas`` again in backward, after the names are deleted.
        # Compiled, each block is given as tensors (``SpectralBlock``): one graph for all blocks. Eager calls keep the
        # record form: the slot form's gathers cost the eager reverse pass a fifth more CPU.
        meta = _table_metadata(tables)

        def gas(first, end, coordinates=coordinates, preparation=preparation):
            if region is None:
                return _sw_block_gas_optics(table, columns, coordinates=coordinates, preparation=preparation,
                                            gpt_range=(first, end), inference=inference)
            # The block's plan holds its bands' flavors only and is formed in a region of its own, as the LW blocks'
            # is: formed inside the gas-optics region, it was formed again in every table lookup.
            view, block = _spectral_block_of(table, first, end, meta["sw_band_flavors"], meta["sw_band_lims_gpt"])
            plan = call(_build_interpolation_plan)(view, play=columns["p_lay"], tlay=columns["t_lay"],
                                                   col_gas=preparation.col_gas, coordinates=coordinates,
                                                   major_weights=False)
            return call(_sw_block_gas_optics)(table, columns, coordinates=coordinates,
                                              preparation=replace(preparation, plan=plan), block=block,
                                              inference=inference)

        # Each band's cloud and aerosol optics are formed when the solve reaches the band (one region, the band an
        # index tensor); a reverse-mode block checkpoint forms its bands' again in backward.
        band_index = [static_tensor((b,), dtype=torch.int64, device=mu0.device) for b in range(table.nband)]

        def band_optics(band, columns=columns, band_index=band_index):
            optics = call(_sw_band_cloud_aerosol)(columns, tables=tables, config=config, band=band_index[band])
            return (*optics[:3], tuple(optics[3:]) if len(optics) > 3 else None)

        bands = _sw_solve_banded(optics, mask=mask, cloudy=cloudy, band_lims_gpt=_table_metadata(tables)["sw_band_lims_gpt"],
                                 mu0=mu0, sfc_alb_dir=solve["sfc_alb_dir"], sfc_alb_dif=solve["sfc_alb_dif"],
                                 inc_flux=solve["inc_flux"], region=region, gas=gas, band_optics=band_optics)
        del coordinates, preparation, gas, band_optics
    else:
        bands = call(_sw_spectral_band_sums)(*_sw_solve(optics, **solve), tables=tables)
    del mask, optics
    return call(_sw_daylit_outputs)(columns, *bands, clear_bands, mu0, cloudy, grid_tau, tables=tables, config=config)


def _sw_clear_band_sums(up, down, *, tables):
    limits = _table_metadata(tables)["sw_band_lims_gpt"]
    return _band_sums(up, limits), _band_sums(down, limits)


def _sw_spectral_band_sums(all_up, all_dn, all_dir, *, tables):
    """Band sums of whole-spectrum all-sky fluxes; only the surface direct flux is read (``_sw_daylit_outputs``)."""
    band_lims_gpt = _table_metadata(tables)["sw_band_lims_gpt"]
    return (_band_sums(all_up, band_lims_gpt), _band_sums(all_dn, band_lims_gpt),
            _band_sums(all_dir[:, :1], band_lims_gpt))


def _sw_daylit_outputs(columns, all_up_b, all_dn_b, all_dir_b, clear_bands, mu0, cloudy,
                       grid_tau_band11, *, tables, config):
    """Outputs from the all-sky band sums (``all_*_b``: one tensor per band; the surface direct flux of each)."""
    band_lims_gpt = _table_metadata(tables)["sw_band_lims_gpt"]
    nband = len(band_lims_gpt)
    ibd, ibd_uv = _sw_band_split(tables)
    col_day = columns["day"]
    if not config.swhtr:
        clr_up_b, clr_dn_b = all_up_b, all_dn_b
    else:
        clr_up_b, clr_dn_b = clear_bands

    def band_total(bands: list[torch.Tensor]) -> torch.Tensor:
        total = bands[0]
        for item in bands[1:]:
            total = total + item
        return total

    flux_clr_up = band_total(clr_up_b)
    flux_clr_dn = band_total(clr_dn_b)
    flux_all_up = torch.where(cloudy.unsqueeze(0), band_total(all_up_b), flux_clr_up)
    flux_all_dn = torch.where(cloudy.unsqueeze(0), band_total(all_dn_b), flux_clr_dn)

    def components(dir_bands, dif_bands):
        zero = torch.zeros_like(mu0)
        nirbm = nirdf = visbm = visdf = zero
        for iband in range(nband):
            fdir = dir_bands[iband]
            fdif = dif_bands[iband]
            if iband < ibd:
                nirbm = nirbm + fdir
                nirdf = nirdf + fdif
            elif iband == ibd:
                nirbm = nirbm + fdir * 0.5
                nirdf = nirdf + fdif * 0.5
                visbm = visbm + fdir * 0.5
                visdf = visdf + fdif * 0.5
            else:
                visbm = visbm + fdir
                visdf = visdf + fdif
        return nirbm, nirdf, visbm, visdf

    zero_sfc = [torch.zeros_like(mu0) for _ in range(nband)]
    clr_comp = components([b[0] for b in clr_dn_b], zero_sfc)
    all_comp = components([b[0] for b in all_dir_b], [all_dn_b[i][0] - all_dir_b[i][0] for i in range(nband)])
    uvbf0 = clr_dn_b[ibd_uv][0]
    uvbfc = torch.where(cloudy, all_dn_b[ibd_uv][0], uvbf0)
    comps = [torch.where(cloudy, a, c) for a, c in zip(all_comp, clr_comp)]

    if not config.swhtr:
        # Clear-sky outputs are written only for clear columns; cloudy columns keep their values.
        def clear_only(new: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
            return torch.where(cloudy if new.ndim == 1 else cloudy.unsqueeze(0), held, new)

        flux_clr_up = clear_only(flux_clr_up, columns["fluxswUP_clrsky"])
        flux_clr_dn = clear_only(flux_clr_dn, columns["fluxswDOWN_clrsky"])
        uvbf0 = clear_only(uvbf0, columns["scmpsw_uvbf0"])
    new = (flux_all_up, flux_all_dn, flux_clr_up, flux_clr_dn, *comps, uvbfc, uvbf0)
    out = {}
    for name, value in zip(_SW_OUTPUTS, new):
        out[name] = torch.where(col_day if value.ndim == 1 else col_day.unsqueeze(0), value, columns[name])
    out["cldtausw"] = torch.where((col_day & cloudy).unsqueeze(0), grid_tau_band11, columns["cldtausw"])
    return out


def run_rrtmgp_sw_main(
    state: Mapping[str, torch.Tensor],
    pre: Mapping[str, torch.Tensor],
    cloud: Mapping[str, torch.Tensor],
    config: RadiationConfig,
    *,
    tables: RrtmgpTableBundle,
    day_fraction: float = 1.0,
    day_multiple: int = 1,
    blocks=None,
    overlap: Mapping[str, torch.Tensor] | None = None,
    inference: bool = False,
) -> dict[str, torch.Tensor]:
    """Port ``rrtmgp_sw_main_run`` with ``rrtmgp_sw_phys_blksz = 1``.

    Night columns keep their prior interstitial values, as in Fortran where
    only ``idxday`` columns are written. As in Fortran, the column work (gas and cloud
    optics, McICA, the solves and the band sums) runs only on the daylit columns: they are
    gathered into a buffer of ``day_fraction`` of the columns (``ufs_physics_common.compaction``,
    region ``radiation.sw_day``). Every daylit column computes from its own values alone, so the
    result does not depend on the buffer; a buffer too small for the daylit columns sets the
    region's overflow bit. ``day_fraction`` 1.0 runs every column; ``day_multiple``: the buffer holds a multiple of
    this many columns (``compaction.capacity``). ``blocks(fn, columns, **kw)``,
    if given, runs ``_sw_daylit_columns`` over blocks of the buffer's columns (the host's column
    chunks); every column computes alone, so blocks do not change the result. ``inference``: no derivative is
    formed (``_derivative_free``).
    """

    table = reduce_gas_optics_table(tables.files["sw_gas"])
    gpt_to_band = table.gpt_to_band.to(device=pre["p_lay"].device, dtype=torch.int64)
    day = pre["day"]

    # TOA source: GFS rescales to solcon per column with a sequential g-point sum
    base_src, total = _sw_solar_source(table, day.device)
    toa_gpt = base_src * config.solcon / total

    # surface albedo by band
    sfcalb = state["sfcalb"]
    nir_dir, nir_dif, vis_dir, vis_dif = sfcalb[0], sfcalb[1], sfcalb[2], sfcalb[3]
    alb_dir_rows, alb_dif_rows = [], []
    for lower in _table_metadata(tables)["sw_band_lower"]:
        if lower < NIR_UVVIS_BND[0]:
            alb_dir_rows.append(nir_dir)
            alb_dif_rows.append(nir_dif)
        elif lower == NIR_UVVIS_BND[0]:
            alb_dir_rows.append(0.5 * (nir_dir + vis_dir))
            alb_dif_rows.append(0.5 * (nir_dif + vis_dif))
        else:
            alb_dir_rows.append(vis_dir)
            alb_dif_rows.append(vis_dif)
    _sw_band_split(tables)  # rejects an unexpected band layout
    alb_dir = _band_to_gpt(torch.stack(alb_dir_rows), gpt_to_band)
    alb_dif = _band_to_gpt(torch.stack(alb_dif_rows), gpt_to_band)

    columns = {name: pre[name] for name in ("day", "coszen", "p_lay", "t_lay", "p_lev")}
    columns.update({f"vmr_{gas}": pre[f"vmr_{gas}"] for gas in table.gas_names})
    columns.update({name: cloud[name] for name in _SW_CLOUD_FIELDS})
    columns.update(icsdsw=state["icsdsw"], alb_dir=alb_dir, alb_dif=alb_dif)
    columns.update(_optional_columns(pre, config, overlap))
    columns.update({name: state[f"{name}_prev"] for name in _SW_OUTPUTS})
    # Night columns (and every column of a call without daylight) get zero first.
    columns["cldtausw"] = torch.zeros_like(state["cldtausw_prev"])
    options = {"toa_gpt": toa_gpt, "tables": tables, "config": config, "inference": inference}

    def daylit(part: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if blocks is None:
            return _sw_daylit_columns(part, **options)
        return blocks(_sw_daylit_columns, part, **options)

    merged = run_compacted(daylit, columns, day, region="radiation.sw_day", fraction=day_fraction,
                           axes={name: value.ndim - 1 for name, value in columns.items()}, multiple=day_multiple)
    out = {name: merged[name] for name in _SW_OUTPUTS}
    # The source resets cldtausw once before the daylit block loop; a call without daylit columns keeps the inout value.
    out["cldtausw"] = torch.where(torch.any(day), merged["cldtausw"], state["cldtausw_prev"])
    out["sfc_alb_dir_gpt"] = alb_dir
    return out


def _optional_columns(pre, config, overlap) -> dict[str, torch.Tensor]:
    """Per-column inputs of the v17 options for the mains' column work (column on the last axis)."""
    out = {}
    if config.iovr == 3:
        out["cloud_overlap_param"] = overlap["cloud_overlap_param"]
    if config.iaerflg != 0:
        out.update({name: pre[name] for name in ("aer_nm", "tv_lay", "relhum")})
    return out


# ---------------------------------------------------------------------------
# rrtmgp_lw_main
# ---------------------------------------------------------------------------
_LW_PRE_FIELDS = ("p_lay", "t_lay", "t_lev", "p_lev", "tsfg")
_LW_CLOUD_FIELDS = tuple(
    f"{prefix}_{name}" for prefix in ("cld", "cld_cnv", "cld_pbl") for name in ("lwp", "iwp", "reliq", "reice")
) + ("cld_frac", "cld_rwp", "cld_swp", "cld_resnow")
_LW_OUTPUTS = ("fluxlwUP_allsky", "fluxlwDOWN_allsky", "fluxlwUP_clrsky", "fluxlwDOWN_clrsky")


def run_rrtmgp_lw_main(
    state: Mapping[str, torch.Tensor],
    pre: Mapping[str, torch.Tensor],
    cloud: Mapping[str, torch.Tensor],
    config: RadiationConfig,
    *,
    tables: RrtmgpTableBundle,
    blocks=None,
    overlap: Mapping[str, torch.Tensor] | None = None,
    inference: bool = False,
) -> dict[str, torch.Tensor]:
    """Port ``rrtmgp_lw_main_run`` (``doGP_lwscat``, one angle, ``rrtmgp_lw_phys_blksz = 1``).

    ``blocks(fn, columns, **kw)``, if given, runs the column work (``_lw_columns``) over blocks of
    the columns (the host's column chunks); every column computes alone, so blocks do not change
    the result. ``inference``: no derivative is formed (``_derivative_free``).
    """

    table = reduce_gas_optics_table(tables.files["lw_gas"])
    columns = {name: pre[name] for name in _LW_PRE_FIELDS}
    columns.update({f"vmr_{gas}": pre[f"vmr_{gas}"] for gas in table.gas_names})
    columns.update({name: cloud[name] for name in _LW_CLOUD_FIELDS})
    columns.update(icsdlw=state["icsdlw"], semis=state["semis"])
    columns.update(_optional_columns(pre, config, overlap))
    options = {"tables": tables, "config": config, "inference": inference}
    fluxes = _lw_columns(columns, **options) if blocks is None else blocks(_lw_columns, columns, **options)
    return {
        **fluxes,
        "fluxlwUP_radtime": fluxes["fluxlwUP_allsky"],
        "fluxlwDOWN_radtime": fluxes["fluxlwDOWN_allsky"],
        "cldtaulw": state["cldtaulw_prev"],
    }


def _lw_surface_emissivity(columns, *, ngpt):
    """The LW surface emissivity of each g-point ``[ngpt, ncol]`` (``semis``; 1 outside ``(EPS_PRE, 1]``)."""
    semis = columns["semis"]
    emis_col = torch.where((semis > EPS_PRE) & (semis <= 1.0), semis, torch.ones_like(semis))
    return emis_col.unsqueeze(0).expand(ngpt, emis_col.shape[0])


def _lw_aerosol_tau(columns, config, *, band_axis=0):
    """The MERRA-2 LW aerosol optical depth by band ``[nband, nlay, ncol]`` (``band_axis`` 1: ``[nlay, nband,
    ncol]``): the 1scl increment of the clear sky uses the extinction only."""
    return merra2_band_optics(config.merra2_optics, columns["aer_nm"], columns["p_lev"], columns["p_lay"],
                              columns["tv_lay"], columns["relhum"], tuple(range(NBDSW, NBDSW + NBDLW)),
                              tau_only=True, band_axis=band_axis)[0]


def _lw_column_optics(columns, tau, *, tables, config):
    """Clear-sky optical depth (gas plus aerosol, by g-point), surface emissivity, cloud band optics and the
    cloudy-column flag of the whole-column LW solve."""
    table = reduce_gas_optics_table(tables.files["lw_gas"])
    gpt_to_band = table.gpt_to_band.to(device=columns["p_lay"].device, dtype=torch.int64)
    sfc_emis = _lw_surface_emissivity(columns, ngpt=table.ngpt)
    clr_tau = tau
    if config.iaerflg != 0:  # iaerflg = 0: the 1scl aerosol increment adds a zero optical depth
        clr_tau = clr_tau + _band_to_gpt(_lw_aerosol_tau(columns, config), gpt_to_band)
    c_tau, c_ssa, c_g, cloudy = _lw_cloud_band_optics(columns, tables=tables, config=config)
    return clr_tau, sfc_emis, c_tau, c_ssa, c_g, cloudy


def _lw_cloud_band_optics(columns, *, tables, config, level_major=False, band=None):
    """Band cloud and precipitation optics of ``_lw_column_optics`` (``c_tau, c_ssa, c_g``) and the
    cloudy-column flag. They do not read the gas optics, so an inference caller forms them first,
    while no spectral array is live (``level_major``: the band arrays as ``_level_major_bands``). ``band`` (a
    one-element index tensor): that band's optics only, ``[1, nlay, ncol]``, the same values as its row of the
    all-band arrays; the band solve forms each band's when it reaches the band (``_lw_solve_banded``)."""
    cloud = columns
    ncol = columns["p_lay"].shape[1]
    zcf1 = _column_cloudiness(cloud["cld_frac"])
    cloudy = zcf1 > EPS_PRE
    rough = config.nrghice - 1
    level_major = level_major and band is None
    band_axis = 1 if level_major else 0  # level-major: computed [nlay, nband, ncol] (_level_major_bands)
    c_tau, c_ssa, c_g, _ = _cloud_optics_sum(compute_longwave_cloud_optics_byband, cloud, tables=tables, rough=rough,
                                             band_axis=band_axis, band=band)
    zero_band = torch.zeros_like(c_tau)
    cloudy_b = cloudy.reshape(1, 1, ncol)
    c_tau = torch.where(cloudy_b, c_tau, zero_band)
    c_ssa = torch.where(cloudy_b, c_ssa, zero_band)
    c_g = torch.where(cloudy_b, c_g, zero_band)
    active = cloud["cld_frac"] > EPS_PRE
    snow_ok = (cloud["cld_swp"] > 0.0) & (cloud["cld_resnow"] > 10.0)
    tau_rain = ABSRAIN * cloud["cld_rwp"]
    tau_snow = torch.where(snow_ok, ABSSNOW0 * 1.05756 * cloud["cld_swp"] / cloud["cld_resnow"], torch.zeros_like(tau_rain))
    p_tau = torch.where(active, tau_rain + tau_snow, torch.zeros_like(tau_rain)).unsqueeze(band_axis).expand(c_tau.shape)
    c_tau, c_ssa, c_g = _inc_2str(c_tau, c_ssa, c_g, p_tau, zero_band, zero_band)
    del p_tau, zero_band
    if level_major:
        c_tau, c_ssa, c_g = (_level_major_bands(x) for x in (c_tau, c_ssa, c_g))
    return c_tau, c_ssa, c_g, cloudy


def _lw_band_inputs(columns, *, tables, config, band):
    """One band's inputs to the band transport (``_lw_band_transport``): its cloud plus precipitation optics and the
    cloudy-column flag (``_lw_cloud_band_optics``), its layer and level Planck functions ``[1, nlay, ncol]``,
    ``[1, nlay + 1, ncol]`` (``_longwave_planck_byband_tensor``'s rows) and, with aerosols, its MERRA-2 optical
    depth ``[1, nlay, ncol]`` (``_lw_aerosol_tau``'s row). Each element reads only its own band's table column, so
    the values are those of the all-band arrays. ``band``: a one-element index tensor, so one compiled graph serves
    every band. The band solve forms each band's when it reaches the band, so no all-band array is live through the
    solve; the aerosol preparation (mass path, humidity weights) is formed in each call from ``aer_nm``."""
    c_tau, c_ssa, c_g, cloudy = _lw_cloud_band_optics(columns, tables=tables, config=config, band=band)
    table = reduce_gas_optics_table(tables.files["lw_gas"])
    totplnk = table.totplnk.index_select(1, band.to(table.totplnk.device))
    lay, lev = (_interp_planck_tensor(totplnk, table.temp_ref, columns[name]).movedim(-1, 0)
                for name in ("t_lay", "t_lev"))
    if config.iaerflg == 0:
        return c_tau, c_ssa, c_g, cloudy, lay, lev
    aerosol = merra2_band_optics(config.merra2_optics, columns["aer_nm"], columns["p_lev"], columns["p_lay"],
                                 columns["tv_lay"], columns["relhum"], band + NBDSW, tau_only=True)[0]
    return c_tau, c_ssa, c_g, cloudy, lay, lev, aerosol


def _lw_clear_secant(clr_tau, *, tables):
    table = reduce_gas_optics_table(tables.files["lw_gas"])
    gpt_to_band = table.gpt_to_band.to(device=clr_tau.device, dtype=torch.int64)
    col_tau = clr_tau[:, 0]
    for ilay in range(1, clr_tau.shape[1]):
        col_tau = col_tau + clr_tau[:, ilay]
    trans_total = torch.exp(-col_tau)
    fit = table.optimal_angle_fit.to(device=clr_tau.device, dtype=clr_tau.dtype).index_select(1, gpt_to_band)
    return fit[0].unsqueeze(1) * trans_total + fit[1].unsqueeze(1)


def _lw_allsky_fields(columns, clr_tau, c_tau, c_ssa, c_g, cloudy, *, tables, config):
    table = reduce_gas_optics_table(tables.files["lw_gas"])
    gpt_to_band = table.gpt_to_band.to(device=clr_tau.device, dtype=torch.int64)
    ngpt, nlay, ncol = clr_tau.shape
    cloud = columns
    mask = mcica_cloud_mask(columns["icsdlw"], cloud["cld_frac"], columns.get("cloud_overlap_param"), ngpt=ngpt,
                            iovr=config.iovr, column_cloudy=cloudy)
    s_tau = torch.where(mask, _band_to_gpt(c_tau, gpt_to_band), torch.zeros_like(mask, dtype=c_tau.dtype))
    s_ssa = torch.where(mask, _band_to_gpt(c_ssa, gpt_to_band), torch.zeros_like(mask, dtype=c_tau.dtype))
    s_g = torch.where(mask, _band_to_gpt(c_g, gpt_to_band), torch.zeros_like(mask, dtype=c_tau.dtype))
    del mask, c_tau, c_ssa, c_g
    # clouds (2str) incremented by clear sky (1scl): increment_2stream_by_1scalar
    fields = {"tau": s_tau + clr_tau}
    del clr_tau
    fields["ssa"] = s_tau * s_ssa / torch.clamp_min(fields["tau"], _optics_eps(fields["tau"].dtype))
    del s_tau, s_ssa
    fields["g"] = s_g
    del s_g
    fields["secant"] = fields["tau"].new_full((ngpt, ncol), GAUSS_DS_1)
    return fields


def _lw_clear_transport(clr_tau, lay_source, lev_source, *, tables, level_major=False):
    secant = _lw_clear_secant(clr_tau, tables=tables)
    fields = dict(tau=clr_tau, secant=secant, lay_source=lay_source, lev_source=lev_source)
    return _lw_transport_optics(fields, level_major=level_major)


def _lw_allsky_transport(columns, clr_tau, c_tau, c_ssa, c_g, cloudy, lay_source, lev_source,
                         *, tables, config, level_major=False):
    fields = _lw_allsky_fields(columns, clr_tau, c_tau, c_ssa, c_g, cloudy, tables=tables, config=config)
    fields.update(lay_source=lay_source, lev_source=lev_source)
    return _lw_transport_optics(fields, level_major=level_major)


def _derivative_free() -> bool:
    """No derivative is being formed: grad mode off, no forward-mode level, no functorch transform.

    ``run_radiation_group`` decides it once per call (``inference``) and passes it down: the inference forms
    (banded solves, in-place minor gases, reused index buffers) run only then."""
    return (not torch.is_grad_enabled() and not torch_compat.forward_ad_active()
            and torch_compat.functorch_level() is None)


def _lw_cloud_mask(columns, cloudy, *, ngpt, config, region=None):
    """McICA cloud mask of the band solve (``_lw_solve_banded``), packed (``pack_gpoint_mask``)."""
    return mcica_cloud_mask(columns["icsdlw"], columns["cld_frac"], columns.get("cloud_overlap_param"), ngpt=ngpt,
                            iovr=config.iovr, region=region, column_cloudy=cloudy, packed=True)


def _lw_band_transport(clr_tau, mask, c_tau, c_ssa, c_g, secant, pfrac, lay_planck, lev_planck, *, aerosol=None):
    """All-sky transport optics of one band's g-points for the whole column, from the inputs the full-column form
    starts from.

    ``clr_tau``, ``mask``, ``pfrac``: ``[ngpt, nlay, ncol]`` (the band's g-points); ``c_*``, ``lay_planck``,
    ``aerosol``: ``[1, nlay, ncol]``, the band's row, which every g-point of the band reads by broadcasting;
    ``lev_planck``: ``[1, nlay + 1, ncol]``. The all-sky fields and the layer and level sources are the elements of
    ``_lw_allsky_fields`` and ``_longwave_sources_tensor``; the transport is ``_lw_transport_optics`` itself, so the
    values equal the full-column form bit for bit. Returns ``trans, source_up, source_dn, cn`` as ``[ngpt, nlay, ncol]``
    views of level-major arrays that their pointwise kernel writes; the sweeps of ``_lw_solve`` read their level
    slices in place (``level_axis=1``).

    Every per-element expression runs on ``[nlay, ngpt, ncol]`` views of the inputs (the same operations on the same
    elements, so the same values), so a compiled region iterates level by level: each layer's band row is read once
    for all its g-points, and the arrays are written level-major (g-point-major arrays would need a copy).
    """
    if aerosol is not None:  # the band aerosol optical depth
        clr_tau = clr_tau + aerosol
    clr_tau, mask, pfrac = (x.transpose(0, 1) for x in (clr_tau, mask, pfrac))
    c_tau, c_ssa, c_g, lay_planck, lev = (x.transpose(0, 1) for x in (c_tau, c_ssa, c_g, lay_planck, lev_planck))
    nlay = clr_tau.shape[0]
    s_tau = torch.where(mask, c_tau, 0.0)
    s_ssa = torch.where(mask, c_ssa, 0.0)
    s_g = torch.where(mask, c_g, 0.0)
    del mask
    fields = {"tau": s_tau + clr_tau}
    fields["ssa"] = s_tau * s_ssa / torch.clamp_min(fields["tau"], _optics_eps(fields["tau"].dtype))
    del s_tau, s_ssa
    fields["g"] = s_g
    fields["secant"] = secant
    fields["lay_source"] = pfrac * lay_planck
    # Level sources (_longwave_sources_tensor): the bottom and top levels of the column take their one adjacent
    # layer, the others the geometric mean of the two. They are formed as the two [nlay, ngpt, ncol] arrays the layer
    # sources read (each layer's upper and lower level), in the layers' own index space: no level array is joined and
    # written (a cat kernel per band), and the
    # transport kernel forms each element from pfrac and the band's level Planck row. Same expression per level; the
    # padded rows are discarded by the where.
    # The square root's operand is 1 in the padded rows, not 0: the where discards those rows, but the reverse pass
    # still multiplies sqrt's derivative there (infinite at 0) by the zero cotangent, which gave NaN gradients.
    level = torch.arange(nlay, device=pfrac.device).view(nlay, 1, 1)
    bottom, top = level == 0, level == nlay - 1
    lower = torch.nn.functional.pad(pfrac[:-1], (0, 0, 0, 0, 1, 0))
    lev_dn = torch.where(bottom, pfrac * lev[:nlay], torch.sqrt(torch.where(bottom, 1.0, lower * pfrac)) * lev[:nlay])
    upper = torch.nn.functional.pad(pfrac[1:], (0, 0, 0, 0, 0, 1))
    lev_up = torch.where(top, pfrac * lev[1:], torch.sqrt(torch.where(top, 1.0, pfrac * upper)) * lev[1:])
    fields["lev_source"] = (lev_up, lev_dn)
    del lev, level
    return _lw_transport_optics(fields, level_first=True)


def _band_mask_reader(packed, band_lims_gpt, *, device, region):
    """``rows`` (a slice of g-points) -> the boolean rows of the packed McICA mask (``gpoint_mask_rows``), formed in a
    region of their own with the band's g-points as a dynamic axis, so one band's rows exist at a time."""
    gpoints = torch.arange(max(int(hi) for _, hi in band_lims_gpt), device=device)
    call = (lambda fn: fn) if region is None else region
    width_free = (lambda values: values) if region is None else _any_width
    return lambda rows: call(gpoint_mask_rows)(packed, *width_free((gpoints[rows],)))


def _lw_solve_banded(inputs, *, sfc_emis, sfc_src, region, band_lims_gpt, weight: float = 1.0, aerosol=None,
                     surface_response=False, gas=None, band_inputs=None, surfaces=None):
    """``_lw_solve`` of the all-sky transport one band at a time.

    ``inputs`` are the whole-spectrum fields the transport starts from (``_lw_band_transport``), the McICA mask packed
    (``pack_gpoint_mask``: each band reads its own rows, ``_band_mask_reader``); ``aerosol``: band
    aerosol optical depth ``[nband, nlay, ncol]``. Each band forms its transport once for the whole column and runs
    the three sweeps of ``_lw_solve`` on it: no sweep rebuilds the transport, and only one band's transport and level
    spectra are live. The fluxes are the band sums of ``_sum_gpoints_by_band_then_bands`` (sequential g-point sums
    per band), added over the bands in band order: the same sums in the same order, so the same values.

    ``gas`` (first, end -> the clear-sky optical depth, Planck fraction and surface source of those g-points;
    ``_lw_columns``): the gas optics of each spectral block (``_spectral_blocks``) are formed when the loop reaches
    the block, so only one block's are live; ``inputs`` then hold None for ``tau`` and ``pfrac``, and ``sfc_src`` is
    None. Without ``gas`` those whole-spectrum arrays are read band by band. ``band_inputs`` (band -> that band's cloud
    ``tau, ssa, g``, layer and level Planck functions and aerosol optical depth or None, ``_lw_band_inputs``)
    likewise forms them when the loop reaches the band; ``inputs`` then hold None for ``c_tau, c_ssa, c_g`` and the
    Planck functions, and ``aerosol`` is None. ``surfaces`` (a list): each block's surface source, as ``gas``
    returns it, is appended in block order.

    In reverse mode each spectral block is one checkpoint (``_reverse_checkpoint``): the backward keeps the block's
    accumulated fluxes, not its spectra, and forms them (gas and cloud optics included) again per block.
    """
    clr_tau, mask, c_tau, c_ssa, c_g, secant, pfrac, lay_planck, lev_planck = inputs
    if gas is None:
        def gas(first, end):
            return clr_tau[first:end], pfrac[first:end], sfc_src[first:end]
    # The band regions read coalesced band rows: band arrays that arrive band-innermost (a column stride of nband) are
    # copied column-innermost once (strided reads make the LW sweeps several times slower). The inference producers
    # write the cloud and aerosol band arrays level-major (_level_major_bands), which needs no copy.
    if band_inputs is None:
        c_tau, c_ssa, c_g, lay_planck, lev_planck = (_column_innermost(x)
                                                     for x in (c_tau, c_ssa, c_g, lay_planck, lev_planck))
        aerosol = None if aerosol is None else _column_innermost(aerosol)

        def band_inputs(band):
            b = slice(band, band + 1)
            return (c_tau[b], c_ssa[b], c_g[b], lay_planck[b], lev_planck[b],
                    None if aerosol is None else aerosol[b])
    call = (lambda fn: fn) if region is None else region
    # With a region, the band regions take the band's g-points as a dynamic axis (_any_width).
    width_free = (lambda values: values) if region is None else _any_width
    width = max(int(hi) - int(lo) + 1 for lo, hi in band_lims_gpt)
    band_mask = _band_mask_reader(mask, band_lims_gpt, device=secant.device, region=region)
    def block(first, end, bands, flux_up, flux_dn, response, sums):
        block_tau, block_pfrac, block_sfc = gas(first, end)
        for band in bands:
            lo, hi = band_lims_gpt[band]
            g = slice(int(lo) - 1, int(hi))
            r = slice(int(lo) - 1 - first, int(hi) - first)  # the band's rows of its block's gas arrays
            # The band's own rows of the band arrays, which its g-points (bands are contiguous) read by broadcasting:
            # the same values as a gather of row 0, without an index tensor.
            b_tau, b_ssa, b_g, b_lay, b_lev, b_aerosol = band_inputs(band)
            transport = call(_lw_band_transport)(*width_free((block_tau[r], band_mask(g))), b_tau, b_ssa, b_g,
                                                 *width_free((secant[g], block_pfrac[r])), b_lay, b_lev,
                                                 aerosol=b_aerosol)
            del b_tau, b_ssa, b_g, b_lay, b_lev, b_aerosol
            up, dn = _lw_solve(sfc_emis=sfc_emis[g], sfc_src=block_sfc[r], weight=weight, region=region,
                               band_lims_gpt=[(1, int(hi) - int(lo) + 1)], transport_optics=transport,
                               level_sums=width, level_axis=1)
            if surface_response:
                current = _lw_surface_source_response(transport_optics=transport, sfc_emis=sfc_emis[g],
                    sfc_src=block_sfc[r], weight=weight, region=region,
                    band_lims_gpt=[(1, int(hi) - int(lo) + 1)], level_axis=1,
                    level_sums=width)
                # Per-level sums (a list per direction; a region of their own) or band totals.
                response = (current if response is None
                            else call(_add_level_sums)(response, current) if isinstance(current[0], list)
                            else tuple(a + b for a, b in zip(response, current)))
            del transport
            if region is not None:
                sums = (up, dn) if sums is None else call(_add_level_sums)(sums, (up, dn))
            else:
                flux_up = up if flux_up is None else flux_up + up
                flux_dn = dn if flux_dn is None else flux_dn + dn
        return flux_up, flux_dn, response, sums, block_sfc

    flux_up = flux_dn = None
    response = None
    sums = None  # with a region: the per-level sums of the bands so far (``_lw_solve`` level_sums)
    for first, end, bands in _spectral_blocks(band_lims_gpt):
        flux_up, flux_dn, response, sums, block_sfc = _reverse_checkpoint(
            block, first, end, bands, flux_up, flux_dn, response, sums, region=region)
        if surfaces is not None:
            surfaces.append(block_sfc)
        del block_sfc
    if region is not None:
        flux_up, flux_dn = torch.cat(sums[0], dim=0), torch.cat(sums[1], dim=0)
        if isinstance(response, tuple) and isinstance(response[0], list):  # per-level sums (scattering transport)
            response = tuple(torch.cat(x, dim=0) for x in response)
    return (flux_up, flux_dn, *(response or ()))


def _lw_columns(columns: dict[str, torch.Tensor], *, tables: RrtmgpTableBundle,
                config: RadiationConfig, region=None, inference) -> dict[str, torch.Tensor]:
    """The LW column work; only bounded tensor regions enter the compiler.

    Without a clear-sky solve the banded forms run in every mode: the all-sky solve runs one band at a time
    (``_lw_solve_banded``), the same values with one band's transport and level spectra live (without them a
    full-batch call at high resolution does not fit in GPU memory), and in reverse mode each spectral block is one
    checkpoint, so the backward keeps no whole-spectrum array (the whole-spectrum transport saved about 17 MB per
    column, FP64). ``inference`` (no derivative is formed, ``_derivative_free``) adds the forms that only a call
    without derivatives may take (the eager per-band major interpolation, in-place minor gases)."""
    call = (lambda fn: fn) if region is None else region
    limits = _table_metadata(tables)["lw_band_lims_gpt"]
    table = reduce_gas_optics_table(tables.files["lw_gas"])
    banded = not config.lwhtr
    coordinates = _column_gas_coordinates(columns, table, region, compact=banded)
    # The banded forms take each major weight from fminor and the pressure fraction (no plan fmajor): the banded
    # eager interpolation per band, the compiled one inside its kernel. Banded, the gas optics are formed per spectral
    # block in the band solve, each block's region forming its plan: only the gas columns and coordinates stay live.
    preparation = _prepare_longwave_gas_v17(table, columns, coordinates=coordinates, region=region,
                                            major_weights=not banded, plan=not banded)
    planck_by_band = preparation.planck_by_band
    if banded:
        # The band aerosol is added per band in the solve, so no whole-spectrum clear-sky copy of tau is made.
        # Each band's cloud optics, Planck functions and aerosol optical depth are formed when the solve reaches the
        # band (_lw_band_inputs, one region, the band an index tensor): the 16 bands' arrays are never held together.
        # The first band's call also gives the cloudy-column flag of the McICA mask.
        device = columns["p_lay"].device
        band_index = [static_tensor((b,), dtype=torch.int64, device=device) for b in range(len(limits))]
        first_inputs = call(_lw_band_inputs)(columns, tables=tables, config=config, band=band_index[0])
        cloudy = first_inputs[3]
        # Under grad a block checkpoint forms its bands' inputs again in backward, so every call forms them
        # (the forward and the recompute save the same tensors); without a derivative the first band reuses these.
        first_inputs = [] if torch.is_grad_enabled() else [first_inputs]

        def band_inputs(band, columns=columns, tables=tables, config=config, band_index=band_index,
                        first_inputs=first_inputs):
            inputs = (first_inputs.pop() if band == 0 and first_inputs else
                      call(_lw_band_inputs)(columns, tables=tables, config=config, band=band_index[band]))
            return (*inputs[:3], *inputs[4:6], inputs[6] if len(inputs) > 6 else None)
        # Its twist and layer steps are regions of their own (mcica_cloud_mask), not one region over all layers.
        mask = _lw_cloud_mask(columns, cloudy, ngpt=table.ngpt, config=config, region=region)
        sfc_emis = _lw_surface_emissivity(columns, ngpt=table.ngpt)
        band_flavors = _table_metadata(tables)["lw_band_flavors"]
        gpt_bands = table.gpt_to_band.to(device=sfc_emis.device, dtype=torch.int64)
        surface = []

        # Bound by value: a reverse-mode block checkpoint calls ``gas`` again in backward, after the names are deleted.
        def gas(first, end, coordinates=coordinates, preparation=preparation, planck_by_band=planck_by_band):
            # Each block's plan holds its bands' flavors only (_flavor_view: 1 to 4 of the 10 LW flavors, and it
            # is formed in a region of its own, so it is stored once. Formed inside the absorption region, the small
            # plan was recomputed in every interpolation corner, and the compiler then stored each band's eight
            # Planck-fraction corners instead).
            # Compiled, the block is given as tensors (``SpectralBlock``) and its flavor view has the most flavors of
            # any block: one graph for the plans and one for the absorption of all blocks. Eager calls keep the
            # record forms (_longwave_absorption_v17), as the SW blocks do.
            if region is None:
                view, bands = _flavor_view(table, tuple(band for band in band_flavors
                                                        if first <= band[0] and band[1] <= end))
            else:
                view, block = _spectral_block_of(table, first, end, band_flavors, limits)
            plan = call(_build_interpolation_plan)(view, play=columns["p_lay"], tlay=columns["t_lay"],
                                                   col_gas=preparation.col_gas, coordinates=coordinates,
                                                   major_weights=False)
            if region is None:
                tau, pfrac = _longwave_absorption_v17(
                    view, columns, coordinates=coordinates, preparation=replace(preparation, plan=plan),
                    inference=inference, band_flavors=bands)
            else:
                tau, pfrac = call(_longwave_block_absorption)(table, columns, plan, preparation.col_gas, block,
                                                              fpress=None if coordinates is None else coordinates[4],
                                                              inference=inference)
            del plan
            # One product per element (the same bits in or out of a region); eager, so no graph per block width.
            return tau, pfrac, _longwave_surface_source(pfrac[:, 0, :], gpt_bands[first:end], planck_by_band[0])

        secant = sfc_emis.new_full((table.ngpt, sfc_emis.shape[1]), GAUSS_DS_1)
        inputs = (None, mask, None, None, None, secant, None, None, None)
        del mask, cloudy
        solved = _lw_solve_banded(
            inputs, sfc_emis=sfc_emis, sfc_src=None, region=region, band_lims_gpt=limits,
            surface_response=True, gas=gas, band_inputs=band_inputs, surfaces=surface)
        del inputs, coordinates, preparation, planck_by_band, gas, band_inputs
        flux_all_up, flux_all_dn, response_up, response_dn = solved
        emission = call(_lw_surface_emitted_power)(sfc_emis, torch.cat(surface), band_lims_gpt=limits)
        del surface
        return {**dict(zip(_LW_OUTPUTS, (flux_all_up, flux_all_dn, torch.zeros_like(flux_all_up),
                                         torch.zeros_like(flux_all_dn)))),
                "fluxlwUP_response": response_up, "fluxlwDOWN_response": response_dn,
                "lw_emission_radtime": emission}
    gas = longwave_gas_optics_v17(table, columns, coordinates=coordinates, preparation=preparation, region=region,
                                  band_flavors=_table_metadata(tables)["lw_band_flavors"], inference=inference)
    del coordinates, preparation, planck_by_band
    clr_tau, sfc_emis, c_tau, c_ssa, c_g, cloudy = call(_lw_column_optics)(
        columns, gas.pop("tau"), tables=tables, config=config)
    # Clear-sky fluxes are reduced before all-sky optics become live.
    if config.lwhtr:
        transport = call(_lw_clear_transport)(clr_tau, gas["lay_source"], gas["lev_source"],
            tables=tables, level_major=region is not None)
        flux_clr_up, flux_clr_dn = _lw_solve(
            sfc_emis=sfc_emis, sfc_src=gas["sfc_source"], region=region,
            band_lims_gpt=limits, transport_optics=transport)
        del transport
    transport = call(_lw_allsky_transport)(columns, clr_tau, c_tau, c_ssa, c_g, cloudy,
        gas.pop("lay_source"), gas.pop("lev_source"), tables=tables, config=config,
        level_major=region is not None)
    del clr_tau, c_tau, c_ssa, c_g, cloudy
    flux_all_up, flux_all_dn = _lw_solve(sfc_emis=sfc_emis, sfc_src=gas["sfc_source"],
        region=region, band_lims_gpt=limits, transport_optics=transport)
    response_up, response_dn = _lw_surface_source_response(sfc_emis=sfc_emis, sfc_src=gas["sfc_source"],
        region=region, band_lims_gpt=limits, transport_optics=transport)
    emission = call(_lw_surface_emitted_power)(sfc_emis, gas["sfc_source"], band_lims_gpt=limits)
    del transport, gas
    if not config.lwhtr:
        # doLWclrsky false (rrtmgp_lw_main.F90:495): no clear-sky solve.
        flux_clr_up = torch.zeros_like(flux_all_up)
        flux_clr_dn = torch.zeros_like(flux_all_dn)
    return {**dict(zip(_LW_OUTPUTS, (flux_all_up, flux_all_dn, flux_clr_up, flux_clr_dn))),
            "fluxlwUP_response": response_up, "fluxlwDOWN_response": response_dn,
            "lw_emission_radtime": emission}


# ---------------------------------------------------------------------------
# GFS_radiation_post
# ---------------------------------------------------------------------------
def run_radiation_post(
    state: Mapping[str, torch.Tensor],
    pre: Mapping[str, torch.Tensor],
    sw: Mapping[str, torch.Tensor],
    lw: Mapping[str, torch.Tensor],
    config: RadiationConfig,
) -> dict[str, torch.Tensor]:
    """Port ``GFS_radiation_post_run`` heating, flux copies and tendency step.

    The group applies ``GFS_radiation_diagnostics`` after this calculation.
    """

    p_lev = state["prsi"]
    day = pre["day"]
    # Fluxes have nlay+1 interfaces; the last interface bounds all heated layers.
    i_toa = p_lev.shape[0] - 1
    out: dict[str, torch.Tensor] = {}
    htrlwc = compute_heating_rate(lw["fluxlwUP_clrsky"], lw["fluxlwDOWN_clrsky"], p_lev) if config.lwhtr else state["lwhc_prev"]
    htrlw = compute_heating_rate(lw["fluxlwUP_allsky"], lw["fluxlwDOWN_allsky"], p_lev)
    out.update(
        lwhc=htrlwc,
        htrlw=htrlw,
        htrlwu=htrlw,
        topflw_upfxc=lw["fluxlwUP_allsky"][i_toa],
        topflw_upfx0=lw["fluxlwUP_clrsky"][i_toa],
        sfcflw_upfxc=lw["fluxlwUP_allsky"][0],
        sfcflw_upfx0=lw["fluxlwUP_clrsky"][0],
        sfcflw_dnfxc=lw["fluxlwDOWN_allsky"][0],
        sfcflw_dnfx0=lw["fluxlwDOWN_clrsky"][0],
        tsflw=pre["tsfa"],
        sfcdlw=lw["fluxlwDOWN_allsky"][0],
        sfculw=lw["fluxlwUP_allsky"][0],
    )
    day_row = day.unsqueeze(0)
    zeros = torch.zeros_like(htrlw)
    htrswc = (
        torch.where(day_row, compute_heating_rate(sw["fluxswUP_clrsky"], sw["fluxswDOWN_clrsky"], p_lev), zeros)
        if config.swhtr
        else state["swhc_prev"]
    )
    htrsw = torch.where(day_row, compute_heating_rate(sw["fluxswUP_allsky"], sw["fluxswDOWN_allsky"], p_lev), zeros)
    sfcalb = state["sfcalb"]
    topfsw_upfxc = sw["fluxswUP_allsky"][i_toa]
    topfsw_dnfxc = sw["fluxswDOWN_allsky"][i_toa]
    sfcfsw_upfxc = sw["fluxswUP_allsky"][0]
    sfcfsw_dnfxc = sw["fluxswDOWN_allsky"][0]
    out.update(
        swhc=htrswc,
        htrsw=htrsw,
        topfsw_upfxc=topfsw_upfxc,
        topfsw_upfx0=sw["fluxswUP_clrsky"][i_toa],
        topfsw_dnfxc=topfsw_dnfxc,
        sfcfsw_upfxc=sfcfsw_upfxc,
        sfcfsw_upfx0=sw["fluxswUP_clrsky"][0],
        sfcfsw_dnfxc=sfcfsw_dnfxc,
        sfcfsw_dnfx0=sw["fluxswDOWN_clrsky"][0],
        nirbmdi=sw["scmpsw_nirbm"],
        nirdfdi=sw["scmpsw_nirdf"],
        visbmdi=sw["scmpsw_visbm"],
        visdfdi=sw["scmpsw_visdf"],
        nirbmui=sw["scmpsw_nirbm"] * sfcalb[0],
        nirdfui=sw["scmpsw_nirdf"] * sfcalb[1],
        visbmui=sw["scmpsw_visbm"] * sfcalb[2],
        visdfui=sw["scmpsw_visdf"] * sfcalb[3],
        sfcnsw=sfcfsw_dnfxc - sfcfsw_upfxc,
        sfcdsw=sfcfsw_dnfxc,
    )
    out["total_albedo"] = torch.where(
        topfsw_dnfxc > 0.0, topfsw_upfxc / torch.where(topfsw_dnfxc > 0.0, topfsw_dnfxc, torch.ones_like(topfsw_dnfxc)), torch.zeros_like(topfsw_dnfxc)
    )

    # tendency application: ten_u/v/q are zero, ten_t is the heating rate
    gt0, gu0, gv0, gq0 = state["gt0"], state["gu0"], state["gv0"], state["gq0"]
    dtdt, dudt, dvdt, dqdt = state["dtdt_prev"], state["dudt_prev"], state["dvdt_prev"], state["dqdt_prev"]
    ten_zero = torch.zeros_like(htrlw)
    ten_q_zero = torch.zeros_like(gq0)
    delt = config.dtp
    for ten_t, option in ((htrlw, config.tend_opt_lwrad), (htrsw, config.tend_opt_swrad)):
        if option == 1:
            gt0 = gt0 + delt * ten_t
            gu0 = gu0 + delt * ten_zero
            gv0 = gv0 + delt * ten_zero
            gq0 = gq0 + delt * ten_q_zero
        elif option == 2:
            dtdt = dtdt + ten_t
            dudt = dudt + ten_zero
            dvdt = dvdt + ten_zero
            dqdt = dqdt + ten_q_zero
        elif option == 3:
            gt0 = gt0 + delt * (dtdt + ten_t)
            gu0 = gu0 + delt * (dudt + ten_zero)
            gv0 = gv0 + delt * (dvdt + ten_zero)
            gq0 = gq0 + delt * (dqdt + ten_q_zero)
            dtdt = torch.zeros_like(dtdt)
            dudt = torch.zeros_like(dudt)
            dvdt = torch.zeros_like(dvdt)
            dqdt = torch.zeros_like(dqdt)
        elif option != 4:
            raise RadiationConfigError("A tendency application control was outside of the acceptable range (1-4)")
    out.update(
        gt0=gt0, gu0=gu0, gv0=gv0, gq0=gq0, dtdt=dtdt, dudt=dudt, dvdt=dvdt, dqdt=dqdt,
        ten_t=htrsw, ten_u=ten_zero, ten_v=ten_zero, ten_q=ten_q_zero,
    )
    return out


# ---------------------------------------------------------------------------
# group driver
# ---------------------------------------------------------------------------
def _group_head(state: Mapping[str, torch.Tensor], config: RadiationConfig, bundle: RrtmgpTableBundle,
                scales: Mapping[str, torch.Tensor] | None = None, columns: torch.Tensor | None = None):
    """The group up to the mains: setup, pre, MERRA-2 aerosol, surface, cloud, overlap, diagnostics.

    ``columns``: the MERRA-2 climatology column of each state column (``run_radiation_group``).

    ``scales``: the trainable scales by name (``run_rrtmgp_cloud_mp``; ``decorr`` for the overlap), 0-d or
    1-element. A compiled region takes them as 1-element views (a 0-d CPU argument costs a guard host read per
    call); they act as 0-d tensors from here.
    """
    if scales is not None:
        scales = {name: value.reshape(()) for name, value in scales.items()}

    r1, slag, sdec, cdec = _solar_state(
        config.jdat, con_pi=CON_PI, device=state["prsl"].device
    )
    if config.isol == 2:  # sol_update: solc0 of the model year (annual table), solcon = solc0/r1**2
        year, _ = _data_year_index(config, config.solc0.shape[0], state["prsl"].device)
        solcon = config.solc0.index_select(0, year.reshape(1))[0] / (r1 * r1)
    else:
        solcon = torch.div(1366.0, r1 * r1)
    config = replace(config, solcon=solcon)
    pre = run_rrtmgp_pre(state, config, tables=bundle, solar=(slag, sdec, cdec))
    aerosol = {}
    if config.iaerflg != 0:
        # GFS_phys_time_vary aerinterpol (at fhour, on the timestep's Statein prsl) feeds aer_nm;
        # it is read only by this group, so it is formed here on radiation steps.
        aer_nm = merra2_aer_nm(config.merra2, state["prsl"], config.aer_jdat, columns)
        preparation = _aerosol_preparation(config.merra2_optics, aer_nm, pre["p_lev"], pre["p_lay"],
                                            pre["tv_lay"], pre["relhum"])
        aerodp, ext550 = merra2_aod550(config.merra2_optics, aer_nm, pre["p_lev"], pre["p_lay"],
                                       pre["tv_lay"], pre["relhum"], preparation=preparation)
        # The preparation (mass path, humidity weights) is not kept for the mains: held in ``pre``, it would be live
        # through the LW and SW solves; their band calls form
        # their own from ``aer_nm``.
        del preparation
        aerosol = {"aer_nm": aer_nm, "aerodp": aerodp, "ext550": ext550}
        pre = {**pre, "aer_nm": aer_nm}
    surface = radiation_surface(state, pre, config)
    state = {**state, **surface}
    cloud = run_rrtmgp_cloud_mp(state, pre, config, tables=bundle, scales=scales)
    overlap = run_rrtmgp_cloud_overlap(state, cloud, config, pre=pre,
                                       decorr_scale=scales["decorr"] if scales and "decorr" in scales else None)
    diagnostics = cloud_diagnostics(state, pre, cloud, config, overlap=overlap)
    setup = {k: v.to(dtype=state['prsl'].dtype, device=state['prsl'].device)
             for k, v in (('slag', slag), ('sdec', sdec), ('cdec', cdec), ('solcon', solcon))}
    return solcon, setup, pre, aerosol, surface, cloud, overlap, diagnostics


def _group_tail(state, pre, sw, lw, config, aerosol, diagnostics):
    """``GFS_radiation_post`` and the ``fluxr`` diagnostics."""

    post = run_radiation_post(state, pre, sw, lw, config)
    if aerosol:
        post["aerodp"], post["ext550"] = aerosol["aerodp"], aerosol["ext550"]
    post['fluxr'] = radiation_fluxr(state, pre, sw, lw, post, diagnostics, config)
    return post


def run_radiation_group(
    state: Mapping[str, torch.Tensor],
    config: RadiationConfig,
    *,
    tables: RrtmgpTableBundle,
    sw_day_fraction: float = 1.0,
    blocks=None,
    region=None,
    parameter_scales: Mapping[str, torch.Tensor] | None = None,
    columns: torch.Tensor | None = None,
    day_multiple: int = 1,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run the ported radiation group; returns the per-scheme output dictionaries.

    ``sw_day_fraction`` sizes the daylit column buffer of ``run_rrtmgp_sw_main``; ``blocks``
    runs the column work of both mains over column blocks (``run_rrtmgp_sw_main``). ``region(fn)``,
    if given, wraps the whole-mesh parts around the mains (``_group_head``, ``_group_tail``), e.g.
    as compiled regions when the host compiles the column blocks separately.
    ``parameter_scales``: trainable scales by name, 0-d or 1-element (``_group_head``); None or absent names: no op.
    ``columns``: the column of the configuration's per-column data (the MERRA-2 climatology) for each state column,
    when the host runs the group on other columns than the climatology's (its aligned columns); ``day_multiple``:
    ``run_rrtmgp_sw_main``.
    """

    config.require_supported()
    head, tail = (_group_head, _group_tail) if region is None else (region(_group_head), region(_group_tail))
    # The inference forms run only when no derivative is formed; decided once here and passed down.
    inference = _derivative_free()
    solcon, setup, pre, aerosol, surface, cloud, overlap, diagnostics = head(state, config, tables, parameter_scales,
                                                                             columns)
    config = replace(config, solcon=solcon)
    state = {**state, **surface}
    sw = run_rrtmgp_sw_main(state, pre, cloud, config, tables=tables, day_fraction=sw_day_fraction,
                            day_multiple=day_multiple, blocks=blocks, overlap=overlap, inference=inference)
    lw = run_rrtmgp_lw_main(state, pre, cloud, config, tables=tables, blocks=blocks, overlap=overlap,
                            inference=inference)
    post = tail(state, pre, sw, lw, config, aerosol, diagnostics)
    return {"setup": setup, "pre": pre, "surface": surface, "cloud_mp": cloud, "cloud_overlap": overlap,
            "diagnostics": diagnostics, "aerosol": aerosol, "sw": sw, "lw": lw, "post": post}


__all__ = [
    "RadiationConfig",
    "RadiationConfigError",
    "cld_frac_xu_randall",
    "cmp_reff_tempo",
    "coszmn_with_daily",
    "gfs_mersenne_twister_uniform",
    "longwave_gas_optics_v17",
    "gpoint_mask_rows",
    "mcica_cloud_mask",
    "pack_gpoint_mask",
    "run_radiation_group",
    "run_radiation_post",
    "run_rrtmgp_cloud_mp",
    "run_rrtmgp_cloud_overlap",
    "run_rrtmgp_lw_main",
    "run_rrtmgp_pre",
    "run_rrtmgp_sw_main",
    "shortwave_gas_optics_v17",
]
