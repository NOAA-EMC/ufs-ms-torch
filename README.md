# ufs-ms-torch

The MPAS-Atmosphere nonhydrostatic dynamical core coupled to the GFS v17 physics
suite of the Common Community Physics Package (CCPP), written in PyTorch.

The model reads the same runtime folder as the Fortran MPAS-in-UFS model. All
numerics are PyTorch tensor operations, so a forecast runs on CPU or GPU and can
be differentiated in reverse and forward mode.

| Package | Content |
|---|---|
| `mpas_pytorch` | MPAS-Atmosphere dynamics: split-explicit RK3 with acoustic substeps, scalar transport, mesh and I/O |
| `ufs_mpas_ccpp` | Physics-dynamics coupling, the GFS host interstitials, the forecast driver |
| `ufs_physics_common` | Shared numerical helpers |
| `rrtmgp_radiation_torch` | RRTMGP shortwave and longwave radiation |
| `tempo_torch` | TEMPO microphysics |
| `sa_tke_edmf_torch` | Scale-aware TKE-EDMF boundary layer |
| `sa_sas_deep_convection_torch`, `sa_sas_shallow_convection_torch` | Scale-aware SAS convection |
| `gfs_surface_layer_torch` | GFS surface layer |
| `noahmp_land_surface_torch` | Noah-MP land surface |
| `mom6_torch` | MOM6 ocean: the selected split dynamics, tracer transport, vertical mixing and ALE remapping of one coupling interval |

## Quick start: a real forecast from public inputs

[`cases/README.md`](cases/README.md) runs a global forecast from public inputs only, on one GPU or several:

1. Install: `scripts/install_env.sh ENV cu132` (PyTorch 2.15.0 and the pinned packages; `cpu` for CPU only).
2. Make the initial condition `IC` of any date from the public NOAA GFS analysis with
   [mpas-init](https://github.com/IC-Weather/mpas-init) and its prepared static file for the mesh.
3. Fetch the case: `ENV/bin/python scripts/case.py fetch cases/x1.163842-2024052100.toml RUN --ic IC`
   downloads the 60 km mesh, tables and fix files from their public sources and checks each SHA256;
   `verify` with the same arguments checks the folder again.
4. Run on one GPU, or with `torchrun` on several, and read the speed from the run record of each process.

Two cases are ready: 60 km (163,842 cells) and 24 km (1,024,002 cells). On one RTX PRO 6000 the 60 km case
runs at 3.28 s per forecast hour (0.33 s per step) in float32 after the first compile. That first compile takes
about 75 minutes, and about 8 minutes from a warm compile cache; `cases/README.md` shows how to keep the cache
and shorten it. For a forecast of a few hours, run without `--compile`.

## Ocean: MOM6

`mom6_torch` translates the MOM6 ocean model (NOAA-EMC/MOM6 `db16644c`, the version pinned by the UFS
Weather Model) for one selected configuration: split RK2 dynamics with the barotropic solver, tracer
advection and diffusion, MEKE, bottom drag, shear and ePBL mixing, frazil, HYCOM1/PPM ALE remapping,
restart carry and surface exports. Its functions run in float64 by default and support reverse- and
forward-mode AD. `mom6_torch.ocean_interval.advance_ocean_interval` and `continue_ocean_interval` advance
one coupling interval from MOM6 state and forcing tensors.
As for the atmosphere (see Status), bitwise agreement with the original Fortran routines, and between
the eager and compiled paths, needs PyTorch with the system math library for `exp`, `log` and `pow`;
with the stock wheels they differ by round-off.

This release has no ready-to-run ocean case or command-line driver, and the ocean is not coupled to
the atmosphere model. Options outside the selected configuration are rejected. The translated MOM6 and
FMS routines and their notices are listed in `src/mom6_torch/SOURCE_NOTICE.md` and `NOTICE`.

## Install

Python 3.11 or 3.12 and PyTorch 2.15.0:

```bash
scripts/install_env.sh ENV cu132    # or: python -m pip install .
```

The model uses a few PyTorch internals that change between releases, so it
supports PyTorch 2.15.0 only and refuses other versions at import.

## Run a forecast

```bash
python -m ufs_mpas_ccpp.forecast RUN_DIR OUT_DIR --hours 6 --output-hours 1
```

`RUN_DIR` is an MPAS-in-UFS runtime folder for a global mesh, quasi-uniform or
variable-resolution. It holds:

- `input.nml` and `namelist.atmosphere`;
- the initial conditions named in `input.nml` and the mesh, `x<refinement>.<cells>.grid.nc`;
- `noahmptable.tbl` and `global_o3prdlos.f77` from the GFS fix files;
- the four RRTMGP coefficient files listed in
  `rrtmgp_radiation_torch.tables.TABLE_FILES`, in `rrtmgp/` or in the folder
  itself (or set `RRTMGP_TABLE_DIR`);
- the TEMPO tables `freeze_water_data_tempo_v3`, `qr_acr_qg_data_tempo_v3`,
  `qr_acr_qs_data_tempo_v3` and `ccn_activate.bin` (or set `TEMPO_TABLE_DIR`).

Some options in the `gfs_physics_nml` group of `input.nml` read more files from
the folder:

| Option | Files |
|---|---|
| `isol = 2` | `solarconstant_noaa_an.txt` |
| `ico2 = 2` | `co2historicaldata_YYYY.txt` for the initial year and the next (an earlier year is used if one is missing) |
| `iaer = 1011` | `aeroclim.m01.nc`, the `aeroclim.mMM.nc` months that bracket the 384 hours after the start (whatever the run length), and `optics_DU.dat`, `optics_SS.dat`, `optics_SU.dat`, `optics_BC.dat`, `optics_OC.dat` |
| `h2o_phys = .true.` | `global_h2oprdlos.f77` |
| `do_ugwp_v1 = .true.` and `do_ugwp_v0 = .false.` | `ugwp_limb_tau.nc` |

The GFS v17 target configuration sets all five.

### Supported physics options

The model implements one option set, the GFS v17 target configuration in the
`input.nml` of the cases in [`cases/`](cases/). Setup refuses other values with an
error that names the option, before any step runs. Start a new run folder from those
namelists. The options that most often differ in other run folders:

| Option (`gfs_physics_nml`) | Accepted |
|---|---|
| `imp_physics`, `satmedmf`, `imfdeepcnv`, `imfshalcnv` | 88 (TEMPO), `.true.`, 2, 2 |
| `lsm` | 2 (Noah-MP) |
| Noah-MP: `iopt_dveg`, `iopt_crs`, `iopt_btr`, `iopt_run`, `iopt_sfc`, `iopt_frz`, `iopt_inf`, `iopt_rad`, `iopt_alb`, `iopt_snf`, `iopt_tbot`, `iopt_stc`, `iopt_trs`, `iopt_diag` | 4, 2, 1, 1, 3 or 4, 1, 1, 3, 1, 4, 2, 3, 2, 2 |
| `ialb`, `iems` | 2, 2 |
| `nstf_name` | 2, 1, 0, 0, 0 |
| `rrtmgp_sw_phys_blksz`, `rrtmgp_lw_phys_blksz` | 1, 1 |
| `sw_file_clouds` | `rrtmgp-cloud-optics-coeffs-reordered-sw.nc` or `rrtmgp-cloud-optics-coeffs-sw.nc` (the reordered table under either name) |
| Gravity-wave drag | `gwd_opt` = 2 or 22 with `do_gwd_opt_psl = .true.`, and either UGWP v1 with the GSL drag suite (`do_ugwp_v1`, any of `do_gsl_drag_ls_bl/ss/tofd`) or UGWP v0 with PSL small-scale and form drag (`do_ugwp_v0`, `do_gsl_drag_ls_bl = .false.`). `gwd_opt = 3` is not implemented. |
| `ldiag_ugwp` | `.false.` |
| `fhzero_array`, `fhzero` | one bucket length for the whole forecast: `fhzero_array` when its first entry is positive, else `fhzero` |

In `namelist.atmosphere`, `config_len_disp` may be left unset: the model then uses
the `nominalMinDc` of the initial conditions, as MPAS does.

The initial conditions must hold the surface and orographic drag fields that
[mpas-init](https://github.com/IC-Weather/mpas-init) writes (`ufs_sfc_*`, `gwd_*`, and the
small-scale `var2dss`, `oa*ss`, `ol*ss`), and no tracer may be negative beyond roundoff.
A plain `init_atmosphere` file lacks those fields, and its water vapour can hold small
negative values.

The forecast writes `history.<time>.nc` with the prognostic fields and
`diag.<time>.nc` with surface diagnostics at each output time, with the cells
and edges in MPAS mesh order. Options: `--device cuda`, `--dtype f32`,
`--compile` and `--threads N`.

## Several processes

Start one process per GPU or CPU rank with `torchrun` and add
`--no-step-graphs`. By default the mesh is split by spatial bisection. To use a
METIS partition, give the MPAS `graph.info.part.N` file for N ranks:

```bash
torchrun --nproc_per_node 4 -m ufs_mpas_ccpp.forecast RUN_DIR OUT_DIR --hours 6 \
    --no-step-graphs --partition MESH.graph.info.part.4
```

Each rank writes its own cells to `OUT_DIR/rankNNNNN/`, with `global_cell_id`
and `global_edge_id` to place them on the mesh.

From Python, `ufs_mpas_ccpp.forecast.run_forecast` runs the same forecast.
`ufs_mpas_ccpp.native_case.build_native_case` returns the model state and
arguments for `ufs_mpas_ccpp.initialize_cold_cycle` and
`ufs_mpas_ccpp.run_coupled_interval`, which you can call under
`torch.enable_grad()` or a `torch.autograd.forward_ad` dual level.

## Parameter scales

Selected tuning parameters of the dynamics and the physics can be scaled by a
0-d floating tensor `s`, so that `s = 1` gives the unchanged model and
derivatives with respect to `s` follow from autograd. Dynamics scales go in
`config["parameter_scales"]` of the MPAS configuration (`arguments["config"]` in
a coupled run), keyed by the names in
`mpas_pytorch.config_defaults.PARAMETER_SCALE_KEYS`. Physics scales are one
dictionary, keyed by the names in `ufs_mpas_ccpp.parameters.PHYSICS_PARAMETERS`,
passed as `parameter_scales` in both `arguments["physics_arguments"]` and
`arguments["microphysics_arguments"]`.

## Changes from the GFS v17 physics

The physics follows the GFS v17 CCPP code except in the places below. Each
change closes the water or energy budget of the coupled model, or avoids an
invalid table lookup, and each can change results relative to GFS v17. A
comment at each site in the code describes the upstream behaviour, the reason
and the effect.

Coupling

- The temperature change of each physics scheme is applied as MPAS internal
  energy on the mass the physics saw, instead of setting the MPAS temperature to
  the GFS temperature, so the dynamics keeps the heat each scheme supplies.

Convection (SAMF)

- A water reconciliation after deep and shallow convection makes each column's
  water change match its convective rain, with the matching latent heat. A large
  correction stops the run.
- Detrained condensate that freezes releases its heat of fusion.
- Rain that evaporates adds exactly its water to the vapour and cools the air by
  the latent heat at the temperature at the start of the physics step.
- At the plume launch levels, the water exchange removed from the column uses
  the humidity the plume was launched with, so the column water is conserved.

Microphysics (TEMPO)

- Phase changes heat or cool the air with the MPAS latent heats and the mass at
  the start of the physics step, including freezing and melting of falling
  hydrometeors.
- Freezing and deposition use the MPAS heats of fusion and sublimation.
- The sedimentation reconstruction resets a negative upper face value, so
  falling mass is conserved.
- Melting and freezing act only on amounts above the scheme's presence
  threshold, so round-off remnants do not change number or heat.
- Cloud water that settles to the ground counts as surface precipitation.

Land (Noah-MP)

- The moisture flux to the atmosphere is the water Noah-MP removes from the land
  (canopy evaporation, transpiration and direct evaporation), not the latent
  heat divided by one heat of vaporization.
- Water lost in the soil-water solve without a physical flux is reported as a
  separate budget term and is not added to runoff.

Radiation (RRTMGP)

- Cloud particle radii are bounded by the shortwave table limits before the
  shortwave lookup, so no column is left without cloud optics.
- The latitude index of the CO2 table is bounded at both ends, so a polar column
  reads the first table row.

## Fortran model

[`ufs-fortran/`](ufs-fortran/README.md) builds the matching Fortran model: the UFS atmosphere with the MPAS
dynamical core, from pinned public upstream commits plus patches that hold the changes above. It runs the same
cases.

## Status

CPU in float64 is the reference configuration. There ufs-ms-torch and the Fortran
model of `ufs-fortran/` give identical history files when PyTorch uses the system math
library for `exp`, `log` and `pow`; with the stock wheels they differ by round-off, and
the differences grow as round-off differences do (`ufs-fortran/README.md`). GPU and
float32 runs work; their accuracy against the Fortran model is not yet established. Limited-area
configurations with lateral boundary conditions are not supported.

## Tests

```bash
python -m pip install ".[test]"
python -m pytest
```

The tests need no input data. Continuous integration runs them, with a lint
check, on Python 3.11 and 3.12 for every push and pull request.

## License

PolyForm Noncommercial 1.0.0 with the additional permissions in
`PERMISSIONS.md`. Noncommercial use, and use by the noncommercial organizations
that the license names (government, educational, research and charitable
organizations, among others), is permitted. A company may do work on the
software under a contract with such an organization, for that organization only
(`PERMISSIONS.md` section 2). Any other commercial use needs a license from IC
Weather LLC. Portions modified from MPAS, CCPP physics, TEMPO and RTE+RRTMGP
keep their original terms; see `NOTICE`. By submitting a contribution, you agree
to the terms in `CLA.md`. The organization that hosts this repository does not
own the software and cannot change its license; see `PERMISSIONS.md` section 5.
