"""Compare a ufs-ms-torch history file with a Fortran history file of the same valid time.

    python ufs-fortran/compare.py TORCH_HISTORY FORTRAN_HISTORY

For u, w, theta and each tracer the script prints the number of values that differ and the largest
difference. It exits with 0 when every value is equal and with 1 otherwise.
"""
import sys

import netCDF4
import numpy as np

from mpas_pytorch.constants import UFS_CONSTANTS
from ufs_mpas_ccpp.native_case import TRACERS


def main(torch_path: str, fortran_path: str) -> int:
    with netCDF4.Dataset(torch_path) as t, netCDF4.Dataset(fortran_path) as f:
        scalars = t["scalars"][...].data
        # theta as the Fortran model writes it, from theta_m and qv.
        theta = t["theta_m"][...].data / (1.0 + UFS_CONSTANTS.RVORD * scalars[..., TRACERS.index("qv")])
        pairs = [("u", t["u"][...].data, f["u"][0].data), ("w", t["w"][...].data, f["w"][0].data),
                 ("theta", theta, f["theta"][0].data)]
        pairs += [(name, scalars[..., k], f[name][0].data) for k, name in enumerate(TRACERS)]
    differing = 0
    for name, a, b in pairs:
        n = int(np.count_nonzero(a != b))
        differing += n
        print(f"{name:8s} {n:9d} of {a.size:9d} values differ, largest difference {np.max(np.abs(a - b)):.3e}")
    print("identical" if differing == 0 else f"{differing} values differ")
    return 0 if differing == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
