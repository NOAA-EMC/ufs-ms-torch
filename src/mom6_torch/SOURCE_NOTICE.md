# Source notice for mom6_torch

The modules of this package translate, with modifications, Fortran routines of MOM6, the Modular Ocean
Model version 6, from NOAA-EMC/MOM6 commit `db16644cb43aefef5495f528474437499db06eb6` (the MOM6 pinned by
UFS Weather Model `f268a330a21b86a0f420197f7c57734cff04893a`), and selected routines of FMS release
`2025.04` (NOAA-GFDL/FMS `3ac30e9a50fe9e12ef038e7c0bcede0f11a24e86`): `runoff.py` (`time_interp`,
`time_interp_external2`, `get_cal_time`), `file_optics.py` (`check_if_valid`) and `halo.py`
(`mpp_domains_define`, `mpp_do_update`). MOM6 and FMS are licensed under the Apache License 2.0.

The docstring of each module names the translated source files and routines; line numbers refer to the
pinned sources. Each translation is modified: the numerics are PyTorch tensor operations, only the selected
configuration branches are implemented, and other branches are rejected.

The upstream notices and the Apache License 2.0 are in `NOTICE` at the root of the repository.
