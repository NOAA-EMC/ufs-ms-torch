"""Selected on-grid monthly chlorophyll, Manizza optics and boundary composition.

MOM_diabatic_aux.F90:set_pen_shortwave uses the same retained FMS monthly
interpolator as the runoff path. See SOURCE_NOTICE.md.
Translated from MOM6 and FMS (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .boundary_fluxes import apply_boundary_fluxes
from .opacity import manizza_optics, SHORTWAVE_NAMES
from .runoff import interpolate_runoff


def file_manizza_optics(records, record_times, record_valid, phase_seconds,
                        missing, mask, shortwave, controls):
    """Prepare physical chlorophyll/opacity/bands from twelve on-grid records.

    Supply decoded FP64 records (12,...,y,x), second-based noleap record times,
    fixed boolean file validity, a mapped scalar calendar phase, missing value,
    and the existing Manizza plane/control inputs. Both bracket records must
    be valid, including at a knot. Decode file metadata and map calendar dates
    outside this operation. The caller supplies the thermodynamic midpoint,
    not the forcing import epoch. Clock ticks, knots, validity transitions and
    nonpositive wet chlorophyll have no classical derivatives.
    Only the selected unrotated, unpacked, cyclic on-grid file path applies.
    """
    chlorophyll = interpolate_runoff(records, record_times, record_valid,
        phase_seconds, missing, torch.ones_like(phase_seconds))
    return {"chlorophyll": chlorophyll,
            **manizza_optics(chlorophyll, mask, shortwave, controls)}


def apply_file_boundary_fluxes(h, temperature, salinity, thermal, records,
        record_times, record_valid, phase_seconds, missing, mask, surface_pressure,
        tempxpme, dsv_dt, dsv_ds, controls, optical_controls, *, halo=4):
    """Return updated thermal/state/physical optics for the selected file path.

    Supply physical monthly records and the existing padded boundary inputs.
    Optical production is independent of h/T/S; the caller owns their preceding
    producers and the selected clock. This does not consume fluxes, post host
    diagnostics, execute PBL or advance an ocean interval.
    """
    p = (..., slice(halo, -halo), slice(halo, -halo))
    shortwave = {n: thermal['fields'][n][p] for n in SHORTWAVE_NAMES}
    optical = file_manizza_optics(records, record_times, record_valid,
        phase_seconds, missing, mask[p], shortwave, optical_controls)
    bands = pad(optical['bands'], (halo, halo, halo, halo))
    opacity = optical['opacity'].unsqueeze(-3).expand(
        *optical['opacity'].shape[:-2], h.shape[-3], *optical['opacity'].shape[-2:])
    opacity = pad(opacity, (halo, halo, halo, halo))
    updated, result = apply_boundary_fluxes(h, temperature, salinity, thermal,
        bands, opacity, mask, surface_pressure, tempxpme, dsv_dt, dsv_ds,
        controls, halo=halo)
    return updated, result, optical
