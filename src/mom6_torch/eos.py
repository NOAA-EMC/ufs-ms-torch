"""WRIGHT_FULL density for the selected HYCOM1 coordinate consumer.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/equation_of_state/MOM_EOS_Wright_full.F90, density_elem_Wright_full.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

from .precision import MODEL_DTYPE


def wright_full_density(temperature, salinity, pressure):
    """Return density [kg/m3] from potential temperature [degC], PSU and Pa.

    Inputs have matching shapes and devices. This selected path uses FP64,
    unit scaling of one, no reference-density subtraction and no output scale.
    Physical-domain checks belong outside the live numerical path.
    """
    if any(x.dtype != MODEL_DTYPE for x in (temperature, salinity, pressure)):
        raise TypeError("The parity path requires float64 tensors")
    if temperature.shape != salinity.shape or temperature.shape != pressure.shape:
        raise ValueError("Density inputs must have matching shapes")
    if temperature.device != salinity.device or temperature.device != pressure.device:
        raise ValueError("Density inputs must use the same device")
    alpha = 7.133718e-4 + (2.724670e-7 * temperature + -1.646582e-7 * salinity)
    p0 = 5.613770e8 + (6.844158e5 * salinity + temperature * (
        3.600337e6 + (temperature * (-3.727194e4 + 1.660557e2 * temperature)
                     + -8.389457e3 * salinity)))
    lam = 1.609893e5 + (-1.664201e2 * salinity + temperature * (
        8.427815e2 + (temperature * (-6.931554 + 3.869318e-2 * temperature)
                     + -2.765195 * salinity)))
    return (pressure + p0) / (lam + alpha * (pressure + p0))
