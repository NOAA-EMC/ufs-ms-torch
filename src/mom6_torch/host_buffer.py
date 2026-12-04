"""Synchronous CPU host boundary, not part of the differentiated ocean core.

Fortran owns (x,y,k) allocations. Torch sees the same order as (k,y,x).
Copy only the exclusive region before calling the canonical numerical operation.
The returned memoryview owns its density storage until the native caller releases it.
This prototype does not define NOAA's deployment ABI or a complete ocean adapter.
"""

import torch

from .eos import wright_full_density


def density_from_buffers(temperature, salinity, pressure, nx, ny, nz,
                         i0, j0, ni, nj, stagger, units):
    """Return an owned FP64 density buffer; never retain borrowed host storage."""
    if units != "degC,PSU,Pa,kg/m3":
        raise ValueError("Density host units must be degC,PSU,Pa,kg/m3")
    if stagger not in (0, 1, 2, 3):
        raise ValueError("Unknown center/edge1/edge2/corner stagger")
    if min(nx, ny, nz, ni, nj) <= 0 or min(i0, j0) < 0:
        raise ValueError("Invalid host buffer dimensions")
    if i0 + ni > nx or j0 + nj > ny:
        raise ValueError("Exclusive region exceeds host allocation")
    if any(view.nbytes != nx * ny * nz * 8 for view in (temperature, salinity, pressure)):
        raise ValueError("Host buffer byte count does not match its dimensions")
    state = tuple(torch.frombuffer(view, dtype=torch.float64).reshape(nz, ny, nx)[
        :, j0:j0 + nj, i0:i0 + ni].clone() for view in (temperature, salinity, pressure))
    density = wright_full_density(*state)
    # NumPy supplies the buffer protocol only. No NumPy numerical kernel runs here.
    return memoryview(density.contiguous().numpy())
