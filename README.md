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

Two cases are ready: 60 km (163,842 cells) and 24 km (1,024,002 cells). Their namelists set the gravity-wave drag
strength (`cdmbgwd(1:2)`, `knob_ugwp_tauamp`) for the mean cell spacing of each mesh, interpolated from the
resolution table of the UFS global workflow.

With release 0.3.0, one RTX PRO 6000 ran the 60 km case at 3.28 s per forecast hour (0.33 s per step) in float32
after the first compile, which took about 75 minutes, or about 8 minutes from a warm compile cache. The physics
added since then has not been timed. `--compile-store DIR` keeps the compiled model for later forecasts (see
[Run many forecasts](#run-many-forecasts)).
For a forecast of a few hours, run without `--compile`.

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
and edges in MPAS mesh order. Options: `--device cuda` or `--device xpu`,
`--dtype f32`, `--compile` and `--threads N`.

## Run many forecasts

Compiling the model takes much longer than a short forecast. Give a folder to keep the result:

```bash
python -m ufs_mpas_ccpp.forecast RUN_DIR OUT_DIR --hours 24 --device cuda --dtype f32 \
    --compile --compile-store STORE
```

The first forecast compiles and fills `STORE`. Later forecasts load from it, also from other initial
conditions and start dates, if the mesh, the namelists, the precision, the hardware and the PyTorch version
are the same. After a change to the source, only the regions that run the changed code compile again.
`OUT_DIR/regions.json` counts the regions that were loaded and compiled. The store works with one process.

## Several processes

Start one process per GPU or CPU rank with `torchrun`, or with `mpiexec`: the
ranks of Cray PALS (PMI or PMIx), MPICH (PMI) and Open MPI are taken from their
environment when `MASTER_ADDR` and `MASTER_PORT` name the first host and a free
port (under PALS with PMIx, also set `WORLD_SIZE` to the rank count). By default the mesh is split by spatial bisection. To use
a METIS partition, give the MPAS `graph.info.part.N` file for N ranks:

```bash
torchrun --nproc_per_node 4 -m ufs_mpas_ccpp.forecast RUN_DIR OUT_DIR --hours 6 \
    --partition MESH.graph.info.part.4
```

Each rank reads only its own part of the run folder. Each rank writes its own
cells to `OUT_DIR/rankNNNNN/`, with `global_cell_id` and `global_edge_id` to
place them on the mesh.

On Intel GPUs, give `--device xpu` with PyTorch 2.15.0 built for XPU, and start
one rank per GPU tile; the ranks communicate with XCCL.
[`scripts/aurora/job.pbs`](scripts/aurora/job.pbs) runs a forecast this way on
ALCF Aurora (12 ranks per node); set the project in its `#PBS -A` line first.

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

The physics follows the GFS v17 CCPP code except in the places below. These changes are on by default, and the
Fortran model in [`ufs-fortran/`](ufs-fortran/README.md) carries the same changes as patches. Most of them close
the water or energy budget of the coupled model; the others avoid an invalid table lookup or value. Each can
change results relative to GFS v17. Comments at the changed code describe the upstream behaviour, the reason and
the effect.

**Coupling**

- The heat of each physics scheme reaches MPAS as internal energy on the mass the physics saw, instead of by
  setting the MPAS temperature to the GFS temperature. It arrives as an energy rate that each Runge-Kutta stage
  converts with its current Exner function, and it includes the energy change that the new vapour amount causes
  at fixed theta_m, so the dynamics reaches the temperature that the physics heat implies.
- Physics wind changes reach the MPAS edge winds through the transpose of the MPAS cell-wind reconstruction,
  weighted by the kinetic-energy mass of the moist air at the start of the physics step, instead of an average of
  the two neighbouring cells. The kinetic energy the edges gain then equals the work the physics does on the cell
  winds.
- The commit to MPAS keeps the dry-air mass of each layer, so the water that the physics adds to or removes from a
  layer changes its mass. The work of lifting that water is taken from the layer's heat, and water that evaporates
  at the surface enters with the potential energy of the surface.
- Radiative heating held between radiation calls is scaled to the current layer mass, so each layer keeps
  absorbing the same energy while its mass changes.
- Between radiation calls, the held longwave profile is updated with the actual emission of each surface (land,
  sea ice and open water) through a fixed-optics surface response, and its atmospheric emission is scaled with the
  lowest-layer air temperature. The change in atmospheric heating is applied before the PBL, the PBL uses the
  updated longwave heating rate, and NSST and sea ice receive the downward flux of the same solution.
- Precipitation brings the land its energy in the atmosphere's thermodynamics, where condensate carries no
  sensible heat: frozen precipitation carries only the heat of fusion it lacks. Noah-MP therefore receives rain
  and snow at 273.16 K instead of at the air temperature.
- Noah-MP gives the atmosphere the heat that its water vapour carries (from the canopy, the ground and glaciers,
  including the heat of the water it came from), and the PBL uses it as the surface vapour heat over land.

**Dynamics**

- The kinetic energy that the MPAS momentum mixing (second- and fourth-order horizontal, and vertical) removes
  returns as heat, in the first of the two cells beside each edge (`cellsOnEdge(1)`). Standalone MPAS is
  unchanged.

**Convection (SAMF)**

- A water reconciliation after deep and shallow convection makes each column's water change match its convective
  rain, with the matching latent heat. A large correction stops the run.
- Detrained condensate that freezes releases its heat of fusion. Rain that evaporates adds exactly its water to
  the vapour and cools the air by the latent heat at the temperature at the start of the physics step.
- At the plume launch levels, the water and tracer exchange removed from the column uses the humidity and tracer
  values the plume was launched with, so the column water is conserved.
- The latent heat of the environmental vapour transport uses the limited vapour flux that the scheme applies, not
  the centred flux. Vapour moved by the environmental return flow, by the deep and shallow plumes (including the
  shallow-plume launch face) and by positivity borrowing carries the heat content of the air it comes from.
- Water that the plumes and the environment move up or down, and convective rain that falls through the column,
  turn their potential-energy change into heat in the layers they cross. The kinetic energy that convective
  momentum transport removes returns as local heat.
- Feedback and positivity borrowing act on the pressure mass at the start of the physics step, and convective TKE
  transport is applied per dry-air mass.

**Boundary layer (SA-TKE-EDMF)**

- The kinetic energy that the implicit momentum diffusion removes returns as local friction heat. The cases set
  `dspheat = .false.`, because the TKE dissipation heat would return the same energy a second time. TKE shear
  production equals the work of the implicit momentum flux. With `dspheat` on, the dissipation heat is the mean
  over the predictor substeps instead of the last substep's rate.
- Dissipation cannot consume TKE below the background floor. Where the TKE cannot supply the stable buoyancy
  flux, the heat and tracer diffusivity is reduced to what it can supply. TKE is stored per dry-air mass.
- Surface heat, water and momentum fluxes are applied on the pressure-layer mass that the diffusion solve uses,
  not on the geometric depth of the lowest layer. The reported surface stress is the stress applied to the
  solved wind.
- Vapour moved by eddy diffusion, by the updraft and downdraft mass fluxes and from the surface carries its heat
  content into the heat equation. Negative condensate that is filled from vapour releases its latent heat at the
  temperature at the start of the physics step.
- The saturation vapour pressure is capped at the layer pressure, as the radiation cloud schemes cap it, so the
  saturation humidity stays finite near the stratopause.

**Gravity-wave drag**

- The orographic drags of the GSL drag suite (large-scale, blocking, small-scale and turbulent form drag) return
  the finite work of their combined forces on the wind as heat.
- UGWP v1 non-stationary waves that are reflected in the column deposit no momentum. The viscous heating of the
  wave eddy diffusion is the kinetic energy that each finite diffusion step removes.
- At the UGWP v1 launch layer, the wave heating is converted to K/s and the eddy diffusivity from W/kg to m2/s, as
  above it. The wave eddy diffusion has no flux through the edges of the diffused layers, so it conserves momentum
  and heat, and the buoyancy frequency and shear use the spacing between layer centres.

**Microphysics (TEMPO)**

- Phase changes heat or cool the air with the MPAS latent heats (fusion and sublimation for freezing and
  deposition) and the mass at the start of the physics step, including freezing and melting of falling
  hydrometeors. Melting and freezing act only on amounts above the scheme's presence threshold, so round-off
  remnants do not change number or heat.
- Cloud-water condensation and evaporation solve the phase equilibrium at constant volume with the MPAS energy
  and equation of state, within the water present, instead of three Newton steps on the scheme's approximate
  saturation equation at fixed pressure.
- The process rates use the MPAS temperature and pressure, and the dry-air density stays at the value of the
  host layer mass during the step.
- Sedimentation returns the gravitational work of the falling mass as heat, and the reconstruction resets a
  negative upper face value, so falling mass is conserved.
- Cloud water settles in substeps within its Courant limit, and cloud water that reaches the ground counts as
  surface precipitation. Values at the scheme's presence floor do not count as cloud water in settling,
  condensation or evaporation.
- The surface receives all fallout of every step, including trace amounts. Rain-snow collection is limited as
  one event. After each rain and graupel sedimentation substep, the scheme's checks no longer delete trace mass
  or put the presence floor back into the falling mass.
- Snow at the surface no longer includes ice: rain, ice, snow and graupel are separate amounts, and the total is
  their sum.

**Land (Noah-MP)**

- The moisture flux to the atmosphere is the water Noah-MP removes from the land (canopy evaporation,
  transpiration and direct evaporation), not the latent heat divided by one heat of vaporization.
- Noah-MP uses the atmosphere's heats of vaporization, sublimation and fusion and the same heat capacities of
  liquid water and ice.
- The frozen fraction of precipitation is the frozen amount divided by the total precipitation, convective rain
  included.
- Precipitation that the canopy intercepts exchanges heat with the canopy, and drip exchanges heat with the
  ground once. As in Noah-MP, each of these heat fluxes is limited to 20 W m-2 for stability; heat beyond the
  limit is not passed on.
- The canopy stores heat in its biomass and intercepted water from its temperature at the start of the step.
  Canopy water melts or freezes from that stored heat, root water arrives with its heat, and evaporation,
  transpiration and dew are solved with the canopy heat inside the water available. Plant biomass that snow
  buries keeps its heat and exchanges it with the snow layer that contains it.
- Rain and frost bring their heat into the snow, and melting and freezing inside the snow use the snow's own
  heat. Combining and dividing snow layers keep their heat, thin snow shares heat with the top soil layer, and
  snow that drains completely keeps its water and heat. Trace snow and trace canopy water are kept, not deleted.
- Soil water carries its heat when it flows between layers, infiltrates, enters or leaves the aquifer (which now
  has a temperature) or goes to the roots. Liquid flows and root uptake are limited to the liquid available.
- When the top soil layer's liquid cannot supply soil evaporation, its ice supplies it and the heat of fusion is
  taken from the soil. On frozen ground, when the top layer's ice cannot supply the evaporation, its liquid
  supplies the rest and the unused heat of fusion returns to the soil. Where rooted liquid cannot supply
  transpiration, rooted ice melts in place.
- On glaciers, precipitation, melting and freezing, percolation, sublimation and frost carry their heat.
  Sublimation is limited to the ice in the top layer.
- Outside glaciers, the surface-exchange similarity functions have no minimum temperature contrast. The stable
  branch is solved iteratively, the unstable branch uses the Paulson functions, and the below-canopy stability
  reaches the exact neutral limit.
- The ground-to-canopy-air resistance has the scheme's own division guard as a floor, so it stays finite at very
  small roughness.
- Water lost in the soil-water solve without a physical flux is reported as a separate budget diagnostic;
  runoff is unchanged.

**Sea ice**

- The ice surface temperature is solved with the full longwave emission and with the downward longwave that
  responds to that emission.
- Sublimation is explicit, shared with the PBL and limited to the snow and ice present. It removes snow first and
  then ice with their heat, and frost deposits as snow.
- Melt heat goes through the snow and ice layers in turn, each with its own heat content. Snow flooded below the
  waterline becomes ice after melting, with its heat, and ice that melts away leaves its snow. Heat left over
  after all the ice has melted is not applied, as this release has no ocean model.
- Sea ice advances once per physics step; the second surface pass repeats only the surface layer and NSST.
- At a cold start, the ice interior temperatures come from steady conduction through the snow and ice, and the
  grid-box skin temperature comes from the tile temperatures that the first surface call uses.

**Radiation (RRTMGP)**

- Cloud particle radii are bounded by the shortwave table limits before the shortwave lookup, so no column is
  left without cloud optics.
- The latitude index of the CO2 table is bounded at both ends, so a polar column reads the first table row.
- In the longwave solve with scattering, surface reflection is closed against the final downward flux.
- The shortwave two-stream direct-beam terms use their exact limit where k*mu0 is near 1, instead of a
  substituted epsilon.
- The top-of-atmosphere flux diagnostics (outgoing longwave, total albedo) are taken at the top interface of the
  model.

**Ozone**

- The 2015 ozone photochemistry update is floored at zero.

## Fortran model

[`ufs-fortran/`](ufs-fortran/README.md) builds the matching Fortran model: the UFS atmosphere with the MPAS
dynamical core, from pinned public upstream commits plus patches that hold the changes above. It runs the same
cases.

## Status

CPU in float64 is the reference configuration. There ufs-ms-torch and the Fortran
model of `ufs-fortran/` give identical history files when PyTorch uses the system math
library for `exp`, `log` and `pow`; with the stock wheels they differ by round-off, and
the differences grow as round-off differences do (`ufs-fortran/README.md`). GPU runs
(CUDA and Intel XPU) and float32 runs work; their accuracy against the Fortran model is
not yet established. Limited-area configurations with lateral boundary conditions are
not supported.

## Tests

```bash
python -m pip install ".[test]"
python -m pytest
```

The tests need no input data. Continuous integration runs them, with a lint
check, on Python 3.11 and 3.12 for every pull request and every push to `main`.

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
