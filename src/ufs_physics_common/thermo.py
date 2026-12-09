# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Thermodynamic helpers shared by the physics schemes."""

from __future__ import annotations

import functools
import math

CP_VAPOR = 1846.0
CP_LIQUID = 4185.5
CP_ICE = 2106.0
REFERENCE_TEMPERATURE = 273.16
VAPORIZATION_HEAT = 2.5e6
FUSION_HEAT = 333580.0


def water_heat_capacities(*, cp=1004.6, rd=287.05, rv=461.5):
    """Constant-kappa atmospheric water Cv; land storage keeps physical constants."""
    return (cp - rd) * (rv / rd), 0.0, 0.0


def water_internal_energies(temperature, *, cp=1004.6, rd=287.05, rv=461.5, l0=VAPORIZATION_HEAT,
                            lf=FUSION_HEAT, ttp=REFERENCE_TEMPERATURE):
    """Constant-kappa species energies per kg; condensates have zero heat capacity."""
    offset = temperature - ttp
    cv_vapor, cv_liquid, cv_ice = water_heat_capacities(cp=cp, rd=rd, rv=rv)
    return (cv_vapor * offset + l0 - rv * ttp,
            cv_liquid * offset, cv_ice * offset - lf)


def moist_heat_capacity(vapor, liquid, ice, *, cp=1004.6, rd=287.05, rv=461.5):
    """Constant-kappa mixture Cv per kg dry air, in the native EOS factorization."""
    return (cp - rd) * (1.0 + (rv / rd) * vapor)


def precipitation_enthalpy(liquid_flux, ice_flux, temperature,
                            *, lf=FUSION_HEAT, ttp=REFERENCE_TEMPERATURE):
    """Constant-kappa precipitation energy; only frozen mass carries reference heat."""
    return 0.0 * liquid_flux * (temperature - ttp) - lf * ice_flux


def precipitation_temperature(heat_flux, liquid_flux, ice_flux,
                              *, lf=FUSION_HEAT, ttp=REFERENCE_TEMPERATURE):
    """Map received enthalpy onto Noah's physical liquid/ice storage capacity."""
    import torch

    capacity_flux = CP_LIQUID * liquid_flux + CP_ICE * ice_flux
    wet = capacity_flux > 0.
    return ttp + torch.where(wet, (heat_flux + lf * ice_flux)
                            / torch.where(wet, capacity_flux, 1.), 0.)


def phase_latent_heat(l0, temperature, cp, rd, rv, ttp):
    """Vapour-minus-liquid internal energy in the constant-kappa atmosphere."""
    return l0 - rv * ttp + (cp - rd) * (rv / rd) * (temperature - ttp)


# funcphys gpvs grid: FPVS_POINTS temperatures from FPVS_XMIN to FPVS_XMAX (K).
FPVS_POINTS = 7501
FPVS_XMIN = 180.0
FPVS_XMAX = 330.0


@functools.lru_cache(maxsize=1)
def fpvs_table_values() -> tuple[float, ...]:
    """funcphys ``gpvs``: the ``fpvsx`` saturation vapour pressure (Pa) at each grid temperature.

    Over liquid at and above the triple point, over ice below it by 20 K or more, and linear in temperature
    between. Formed once with host float arithmetic and libm, as ``gpvs`` does: tensor pow and exp differ from
    libm at some points, and the table entries feed thresholds. The callers make a tensor in their working dtype.
    """
    ttp, psat, rv = 273.16, 610.78, 461.5
    cvap, cliq, csol, hvap, hfus = 1846.0, 4185.5, 2106.0, 2.5e6, 3.3358e5
    xponal = -(cvap - cliq) / rv
    xponbl = -(cvap - cliq) / rv + hvap / (rv * ttp)
    xponai = -(cvap - csol) / rv
    xponbi = -(cvap - csol) / rv + (hvap + hfus) / (rv * ttp)
    tice = ttp - 20.0
    xinc = (FPVS_XMAX - FPVS_XMIN) / (FPVS_POINTS - 1)

    def fpvsx(temperature: float) -> float:
        tr = ttp / temperature
        liquid = psat * (tr**xponal) * math.exp(xponbl * (1.0 - tr))
        if temperature >= ttp:
            return liquid
        ice = psat * (tr**xponai) * math.exp(xponbi * (1.0 - tr))
        if temperature < tice:
            return ice
        weight = (temperature - tice) / 20.0
        return weight * liquid + (1.0 - weight) * ice

    return tuple(fpvsx(FPVS_XMIN + index * xinc) for index in range(FPVS_POINTS))
