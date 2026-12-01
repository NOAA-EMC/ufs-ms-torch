# ufs-fortran

The Fortran model that ufs-ms-torch matches: the UFS atmosphere with the MPAS dynamical core (`ufs_model`,
`APP=ATMMPAS`) running the CCPP suite `MPAS_GFS_v17_target`. It is built from public upstream commits plus the
patches in `patches/`, and it runs the cases in [`../cases`](../cases).

## Build

`build.sh` fetches each repository at a pinned commit (listed at its top), applies `patches/<repository>/*.patch`
with `git am`, and builds `ufs_model` with CMake:

```bash
ufs-fortran/build.sh SRC BUILD [cmake options]     # SRC: new source folder, BUILD: build folder
ufs-fortran/build.sh --fetch-only SRC              # sources and patches only
```

The compilers and libraries come from the environment, as for any UFS build: MPI, ESMF 8.8 or later, FMS 2024
(R4 and R8), NetCDF-C/Fortran, PnetCDF, PIO 2.5 or later, bacio, sp and w3emc. A spack-stack environment provides
them; otherwise set `CC`, `CXX`, `FC`, `CMAKE_PREFIX_PATH` and `ESMFMKFILE`, and pass `-DCMAKE_MODULE_PATH=<dir
with FindESMF.cmake>`. With a shared ESMF library, pass `-DUSE_ESMF_STATIC_LIBS=OFF`.

The model runs in double precision. To reproduce our results bit for bit with GNU compilers, build without fused
multiply-add: `FFLAGS=-ffp-contract=off`.

## Run a case

```bash
python scripts/case.py fetch cases/x1.163842-2024052100.toml case60 --all-aerosol-months
ufs-fortran/setup_run.sh case60 run60 SRC 6      # a 6 h forecast; the case files are linked
cd run60 && mpiexec -n 1 BUILD/ufs_model
```

`setup_run.sh` writes `model_configure`, `ufs.configure`, `streams.atmosphere`, the stream lists and the tracer
table, and a copy of the case `input.nml` with two changes for the Fortran setup: UFS blocks of 32 columns
(the case runs the mesh as one block) and the heating-rate outputs on (`swhtr`, `lwhtr`), which the RRTMGP setup
requires and which do not change the forecast. The aerosol setup needs all twelve monthly files, hence
`--all-aerosol-months` (about 7 GB more). The model writes `history.<time>.nc` at the end of the forecast.

The 60 km case needs about 35 GB of memory on one rank. A run on more ranks needs the MPAS graph partition file
`x1.<cells>.graph.info.part.<ranks>` in the run folder.

## What the patches change

| Patch | Change |
|---|---|
| `ufs-weather-model/0001` | MPAS application without stochastic physics; one-component driver; optional shared ESMF |
| `ufsatm/0001` | The suite, MPAS build and setup, surface and orography input |
| `ufsatm/0002` | One physics call per MPAS step: physics as Runge-Kutta forcing, heat applied as internal energy |
| `ccpp-physics/0001` | GFS v17 physics with TEMPO and RRTMGP on the MPAS host |
| `ccpp-physics/0002` | Water and energy closure of SAMF, TEMPO, Noah-MP and drag |
| `ccpp-physics/0003` | Radiation and drag edge cases: CO2 table index, shortwave radius bounds, aerosol pressure |
| `TEMPO/0001` | Heat of phase changes and sedimentation on a fixed mass and reference |
| `MPAS-Model/0001` | MPAS core without MPAS physics, for the CCPP host |

Each patch message lists its changes and the reasons. The physics changes correspond to "Changes from the GFS v17
physics" in the [main README](../README.md); the messages also list a few safeguards, for example the aerosol
optics pressure near a high model top. A Fortran forecast without the patches differs from ufs-ms-torch there.

## Tested

macOS (Apple silicon), GNU Fortran 15.3, OpenMPI 5, ESMF 8.9.1, PIO 2.6.9, FMS 2024.02, one MPI rank. Other
compilers and platforms are not tested yet.
