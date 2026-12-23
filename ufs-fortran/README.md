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
ufs-fortran/setup_run.sh case60 run60 SRC 6 1    # a 6 h forecast, history every hour; the case files are linked
cd run60 && mpiexec -n 1 BUILD/ufs_model
```

`setup_run.sh` writes `model_configure`, `ufs.configure`, `streams.atmosphere`, the stream lists and the tracer
table, and a copy of the case `input.nml` with the heating-rate outputs on (`swhtr`, `lwhtr`), which the RRTMGP
setup requires and which do not change the forecast. The copy keeps the case `blocksize`, one block per rank: the
Noah-MP canopy exchange needs all columns of the rank in one call. The aerosol setup needs all twelve monthly files, hence
`--all-aerosol-months` (about 7 GB more). The model writes `history.<time>.nc` every `OUTPUT_HOURS` hours (the
fifth argument; without it, once at the end of the forecast). The history holds the state at the end of a model
step, after microphysics, as the history of ufs-ms-torch does.

The 60 km case needs about 75 GB of memory on one rank. A run on more ranks needs the MPAS graph partition file
`x1.<cells>.graph.info.part.<ranks>` in the run folder.

## What the patches change

| Patch | Change |
|---|---|
| `ufs-weather-model/0001` | MPAS application without stochastic physics; one-component driver; optional shared ESMF |
| `ufsatm/0001` | The suite, MPAS build and setup, surface and orography input |
| `ufsatm/0002` | One physics call per MPAS step: physics as Runge-Kutta forcing, heat applied as internal energy |
| `ufsatm/0003` | History and restart written at the end of the model step, after microphysics, not before it |
| `ufsatm/0004` | Physics heat as thermal power for each Runge-Kutta stage; wind increment by virtual work; cold-start sea-ice profile; new land and radiation host state |
| `ufsatm/0005` | Work of lifting the water that the physics moves, taken from the layer heat |
| `ccpp-physics/0001` | GFS v17 physics with TEMPO and RRTMGP on the MPAS host |
| `ccpp-physics/0002` | Water and energy closure of SAMF, TEMPO and Noah-MP; non-negative tracers after the drag |
| `ccpp-physics/0003` | Radiation and drag edge cases: CO2 table index, shortwave radius bounds, aerosol pressure |
| `ccpp-physics/0004` | SAMF energy budget: vapour and condensate enthalpy, transport work, precipitation enthalpy |
| `ccpp-physics/0005` | Kinetic energy of SAMF momentum transport returned as heat |
| `ccpp-physics/0006` | SA-TKE-EDMF energy and water budgets |
| `ccpp-physics/0007` | Kinetic energy of the PBL momentum solve returned as heat |
| `ccpp-physics/0008` | PBL saturation vapour pressure capped at the layer pressure |
| `ccpp-physics/0009` | TEMPO dry density and precipitation enthalpy through the host |
| `ccpp-physics/0010` | Noah-MP energy and water budgets |
| `ccpp-physics/0011` | Sea-ice enthalpy |
| `ccpp-physics/0012` | Work of the orographic drag as heat; UGWP v1 units and boundary fluxes |
| `ccpp-physics/0013` | Held longwave coupled to land, water and sea ice; held radiation on the current layer mass |
| `ccpp-physics/0014` | 2015 ozone photochemistry floored at zero |
| `TEMPO/0001` | Heat of phase changes and sedimentation on a fixed mass and reference |
| `TEMPO/0002` | Water and energy of TEMPO transfers and sedimentation |
| `rte-rrtmgp/0001` | Longwave surface reflection, shortwave divided exponentials, interface heating rates |
| `MPAS-Model/0001` | MPAS core without MPAS physics, for the CCPP host |
| `MPAS-Model/0002` | Physics heat converted with the equation of state of each Runge-Kutta stage |
| `MPAS-Model/0003` | Kinetic energy of the momentum mixing returned as heat |

Each patch message lists its changes and the reasons. The physics changes correspond to "Changes from the GFS v17
physics" in the [main README](../README.md); the messages also list a few safeguards, for example the aerosol
optics pressure near a high model top. A Fortran forecast without the patches differs from ufs-ms-torch there.

## Comparing with ufs-ms-torch

On CPU in float64 the two models give identical history files: no value of `u`, `w`, `theta` or the ten tracers
differs. This needs three conditions:

1. The Fortran model is built without fused multiply-add (`FFLAGS=-ffp-contract=off`, above).
2. PyTorch evaluates float64 `exp`, `log` and `pow` with the system math library, as the Fortran model does
   (next section).
3. ufs-ms-torch runs on CPU in float64, with one thread and without `--compile`.

Run both models from one case folder, so that they have the same initial condition, mesh and time step, and
compare the history files of the same time:

```bash
ufs-fortran/setup_run.sh CASE run SRC 1
(cd run && mpiexec -n 1 BUILD/ufs_model)
python -m ufs_mpas_ccpp.forecast CASE out --hours 1 --output-hours 1 --device cpu --dtype f64 --threads 1
python ufs-fortran/compare.py out/history.<time>.nc run/history.<time>.nc
```

The Fortran history holds `theta` and each tracer by name; the ufs-ms-torch history holds the prognostic
`theta_m` and the tracers in `scalars`. `compare.py` forms `theta` as the Fortran model does,
`theta_m / (1 + rvord * qv)` with `rvord = 461.50 / 287.05`, prints for each field the number of values that
differ and the largest difference, and exits with 0 only if no value differs.

We checked this with release 0.4.1 on the 240 km mesh (x1.10242, initial condition 2024-05-21 00Z, one rank, macOS
arm64): no value differs at 1 h with time steps of 5, 12 and 20 minutes, or after each step of the 20-minute run. We
checked release 0.6.0 on the 60 km mesh (x1.163842, initial condition 2024-05-21 00Z, one rank, macOS arm64) and
release 0.6.1 on the 240 km mesh with a 20-minute step: no value differs at 1 h.

### A PyTorch that uses the system math library

This command prints `True` if the installed PyTorch gives the result of the system `exp` at 4096 test points:

```bash
python -c "from ufs_physics_common.compile_policy import eager_cpu_math_is_libm as f; print(f())"
```

The stock PyTorch wheel for macOS arm64 prints `False`: it computes these functions in float64 with the SLEEF
vector library, which can differ from the system library in the last bit. We have not checked the Linux wheels.
On macOS arm64, build PyTorch 2.15.0 with [`pytorch-2.15.0-libm.patch`](pytorch-2.15.0-libm.patch). The patch
removes SLEEF from the macOS arm64 build, and it makes the float64 vector `clamp` treat signed zeros as the scalar
`clamp` does. With `VENV` made by `scripts/install_env.sh VENV cpu` and `REPO` the ufs-ms-torch checkout:

```bash
git clone --depth 1 --branch v2.15.0 --recurse-submodules --shallow-submodules https://github.com/pytorch/pytorch.git
cd pytorch && git apply REPO/ufs-fortran/pytorch-2.15.0-libm.patch
VENV/bin/python -m pip install -r requirements-build.txt
PATH=VENV/bin:$PATH USE_CUDA=0 USE_DISTRIBUTED=1 BUILD_TEST=0 PYTORCH_BUILD_VERSION=2.15.0+libm PYTORCH_BUILD_NUMBER=0 \
  VENV/bin/python -m pip wheel --no-build-isolation --no-deps -w dist .
VENV/bin/python -m pip install --force-reinstall --no-deps dist/torch-2.15.0+libm-*.whl
```

On an Apple M3 Ultra with the Xcode command-line tools the build took 10 minutes with `MAX_JOBS=16`, and the check above then printed
`True`.

With the stock wheel the two models differ by round-off after one step, more at a few points where a microphysics
threshold amplifies it, and the differences then grow as round-off differences do in any forecast. The same case
with the stock CPU wheel of PyTorch 2.15.0 and a 20-minute step:

| Lead | `u` max difference | `theta` max difference | `theta` RMS difference |
|---|---|---|---|
| 20 min (one step) | 4.5e-12 m/s | 1.5e-6 K | 3.2e-9 K |
| 1 h | 8.4e-3 m/s | 1.7e-2 K | 5.4e-5 K |

## Tested

macOS (Apple silicon), GNU Fortran 15.3, OpenMPI 5, ESMF 8.9.1, PIO 2.6.9, FMS 2024.02, one MPI rank.

A user reports a clean build on Linux with spack-stack 1.9.3 (`ue-gcc-12.4.0`: GNU 12.4.0, OpenMPI 4.1.6, ESMF
8.8.0, FMS 2024.02, PIO 2.6.2), `FFLAGS=-ffp-contract=off` and `-DUSE_ESMF_STATIC_LIBS=OFF`. Where the MPI
compiler wrappers call an older system GCC, set `OMPI_CC=gcc OMPI_CXX=g++ OMPI_FC=gfortran` with the spack
compilers on `PATH`. Intel compilers and several ranks are not tested yet.
