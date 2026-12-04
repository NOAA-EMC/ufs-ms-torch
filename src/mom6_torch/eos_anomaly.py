"""Accurate WRIGHT_FULL density anomaly for selected pressure integration.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/equation_of_state/MOM_EOS_Wright_full.F90:density_anomaly_elem_Wright_full.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from .regions import primal_region


@primal_region
def wright_full_density_anomaly(temperature, salinity, pressure, reference_density):
    """Return rho-rho_ref [kg/m3] using the source's cancellation-safe form.

    T/S/p have matching shapes. rho_ref broadcasts over those shapes.
    Units are degC, PSU, Pa and kg/m3. Prepare valid EOS inputs outside numerics.
    """
    if any(a.dtype != MODEL_DTYPE for a in (temperature, salinity, pressure, reference_density)):
        raise TypeError("The parity path requires float64 tensors")
    if temperature.shape != salinity.shape or temperature.shape != pressure.shape:
        raise ValueError("Density anomaly inputs must have matching shapes")
    if any(a.device != temperature.device for a in (salinity, pressure, reference_density)):
        raise ValueError("Density anomaly inputs must use the same device")
    if torch.broadcast_shapes(temperature.shape, reference_density.shape) != temperature.shape:
        raise ValueError("Reference density does not broadcast over EOS inputs")
    offset = 5.613770e8*(1.0-7.133718e-4*reference_density)-reference_density*1.609893e5
    alpha_ts = 2.724670e-7*temperature + -1.646582e-7*salinity
    alpha = 7.133718e-4+alpha_ts
    pressure_ts = pressure+(6.844158e5*salinity+temperature*(
        3.600337e6+(temperature*(-3.727194e4+1.660557e2*temperature)+ -8.389457e3*salinity)))
    lambda_ts = -1.664201e2*salinity+temperature*(
        8.427815e2+(temperature*(-6.931554+3.869318e-2*temperature)+ -2.765195*salinity))
    return (offset+(pressure_ts-reference_density*(pressure_ts*alpha+(5.613770e8*alpha_ts+lambda_ts))))/(
        (1.609893e5+lambda_ts)+alpha*(5.613770e8+pressure_ts))
