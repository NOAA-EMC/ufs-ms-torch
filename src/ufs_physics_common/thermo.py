# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Thermodynamic helpers shared by the physics schemes."""

from __future__ import annotations

import functools
import math


def phase_latent_heat(l0, temperature, cp, rd, rv, ttp):
    """Vapour-liquid latent heat at ``temperature`` in MPAS moist thermodynamics.

    ``l0 - rv*ttp + (cp - rd)*(rv/rd)*(temperature - ttp)``: the internal-energy latent heat at the triple point
    ``ttp`` (``l0`` is the scheme's reference latent heat), plus the vapour heat capacity at constant volume that
    one kappa for moist air implies, ``(cp - rd)*rv/rd``, times ``temperature - ttp``. Each caller keeps its own
    operand kinds (Python floats or 0-d tensors), so its operations and their rounding do not change.
    """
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
