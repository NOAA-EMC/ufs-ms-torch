# Experiment cases

Each case is one TOML manifest here: the mesh, the start time, the physics suite and every file the forecast reads,
with its size and SHA256. A host stores each file under its SHA256, so files shared by several cases (tables,
aerosol months) are stored and downloaded once.

| Case | Mesh | Cells | Step (s) / acoustic substeps | Download | Tested hardware |
|---|---|---|---|---|---|
| `x1.163842-2024052100` | 60 km quasi-uniform | 163,842 | 360 / 4 | 3.2 GiB | one RTX PRO 6000 (96 GB): see below |
| `x1.1024002-2024052100` | 24 km quasi-uniform | 1,024,002 | 144 / 4 | 4.3 GiB | not yet run on GPUs |

The download does not include the initial condition, which you make yourself (step 2). Both cases run the
`MPAS_GFS_v17_target` suite. The step is about 6 x the mesh spacing in km, the MPAS convention, with 4 acoustic
substeps.

## 1. Install

Python 3.11 or 3.12 on Linux with an NVIDIA driver for CUDA 13 (driver 580 or later):

```bash
PYTHON=python3.12 scripts/install_env.sh ENV cu132     # cpu for a CPU-only environment
```

The script installs PyTorch 2.15.0 for the given build, the other packages at the versions pinned in
`requirements.lock.txt`, and the model packages of this checkout.

## 2. Make an initial condition

[mpas-init](https://github.com/IC-Weather/mpas-init) builds the initial condition from two public NOAA GFS analysis
files. Clone it and install it in the same environment (the `grib` extra installs ecCodes). Its GFS command reads
the mapping files in the clone's `examples/gfs/`, so run it in the clone:

```bash
git clone --branch v0.1.0 https://github.com/IC-Weather/mpas-init
ENV/bin/pip install "./mpas-init[grib]"
```

The static fields of a mesh (terrain, land use, soil, gravity-wave drag) do not depend on the date. Download the
prepared file for the mesh, `x1.163842.ufs-ms.static.nc4` (175 MB) or `x1.1024002.ufs-ms.static.nc4` (1.07 GB),
with the `SHA256SUMS` file of the mpas-init release, and check it:

```bash
R=https://github.com/IC-Weather/mpas-init/releases/download/v0.1.0
curl -fLO $R/x1.163842.ufs-ms.static.nc4 -fLO $R/SHA256SUMS
shasum -a 256 --ignore-missing -c SHA256SUMS
```

Then download the analysis (`gfs.tHHz.pgrb2.0p25.f000` and `gfs.tHHz.sfcanl.nc` from
`s3://noaa-gfs-bdp-pds/gfs.YYYYMMDD/HH/atmos/`, no account needed) and run the command in mpas-init's
`examples/gfs/README.md` with `--static` set to the downloaded file. The command follows the WPS and MPAS
`init_atmosphere` steps that made the cases' own initial conditions.

Measured on an Apple M3 Ultra, one numerical thread, 2024-05-21 00Z:

| Mesh | Static preparation (only for a new mesh) | Initial condition | Output |
|---|---|---|---|
| x1.163842 (60 km) | 666 s, 4.4 GB peak memory | 971 s, 17.8 GB peak memory | 4.09 GB |
| x1.1024002 (24 km) | 2,566 s, 13.5 GB peak memory | 5,772 s, 60.3 GB peak memory | 25.6 GB |

The 24 km initial condition needs a machine with more than 64 GB of memory. Initial conditions from mpas-init are
not bitwise equal to the cases' own: their terrain comes from a different static preparation, so fields differ
where the terrain differs.

## 3. Fetch the case

```bash
IC=gfs.20251101.00Z.x1.163842.ufs-ms.init.nc
ENV/bin/python scripts/case.py fetch cases/x1.163842-2024052100.toml RUN --ic $IC
ENV/bin/python scripts/case.py verify cases/x1.163842-2024052100.toml RUN --ic $IC
```

Each file in a manifest names its public source, pinned to one version: the GFS fix files on NOAA's open-data
bucket, the TEMPO tables of the UFS regression inputs, `noahmptable.tbl`, `ugwp_limb_tau.nc` and the shortwave
cloud optics at fixed commits of their upstream repositories, and the mesh from the MPAS mesh archive at UCAR. The
two namelists are in `cases/<case>/`. `fetch` downloads the files in parallel, keeps a file only if its SHA256
matches the manifest and skips files that are already present and correct, so you can repeat an interrupted fetch.

`RUN` then holds the mesh, tables and namelists of the case, the initial condition (linked, not copied), the
namelists set to its file name and start time, and the aerosol months and CO2 years that the date needs, from
`cases/dated-inputs.toml` (every month and year that NOAA publishes, each with its SHA256). `verify --ic` checks all
of these. The manifests also list the initial condition that the cases were made with; it has no public source, so
`fetch` without `--ic` stops and names it as missing.

A host that stores each file under its SHA256 can serve a whole case instead: `--base-url URL` downloads
`URL/<sha256>`, and `--urls FILE` takes one `<sha256> <url>` line per file.

## 4. Run

Compiled, in float32, on one GPU (CUDA step graphs are on by default):

```bash
ENV/bin/python -m ufs_mpas_ccpp.forecast RUN OUT --hours 24 --output-hours 1 --device cuda --dtype f32 \
    --compile --compile-store $HOME/ufs-store
```

On several GPUs, one process per GPU:

```bash
export TORCHINDUCTOR_CACHE_DIR=$HOME/inductor-cache   # keep it: a later start of the same code compiles faster
ENV/bin/torchrun --nproc_per_node 4 -m ufs_mpas_ccpp.forecast RUN OUT --hours 24 --output-hours 1 \
    --device cuda --dtype f32 --compile --distributed-timeout 3600
```

Rank 0 reads and partitions the whole case before the other ranks get their parts. At 24 km this takes about
270 s on an Apple M-series CPU and more than 300 s, the default `--distributed-timeout`, on a 4 x A100 cloud node;
cold compile times also differ between ranks. Keep the longer timeout for meshes of this size.

On macOS, give torchrun a static rendezvous on the loopback address (`--rdzv_backend static --master_addr
127.0.0.1 --master_port PORT`); the default rendezvous can stall on the host name.

The first start compiles the model for the GPU, mesh and precision. On one GPU the compile store keeps the
result: a later forecast of the same configuration, also from another initial condition, loads it. Rank 0 prints
one line per output time with the wall time since the start.

Several processes cannot use the store yet; they use the compile cache, which is valid for the same code,
PyTorch build, GPU model, mesh and precision. Put `TORCHINDUCTOR_CACHE_DIR` on a file system that outlives the
job: the default, `torchinductor_$USER` in the temporary directory, is often cleared on batch nodes, and every
job then compiles from the beginning. Most of a cold compile is the tuning of GPU kernel launch shapes.
`TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=0` turns that tuning off. The results stay the same, the first compile
is much shorter, and later steps take about 4 % longer: ten steps of the 60 km case in float32 took 4.69 s
instead of 4.53 s. For a forecast of a few hours, run without `--compile`.

On a CPU, the 60 km case needs about 90 GB of host memory (peak 84 GiB on an Apple M3 Ultra); use a GPU for
anything longer than a check.

## 5. Output

- `history.<time>.nc`: the prognostic state; `diag.<time>.nc`: surface and pressure-level diagnostics.
  Several processes write `OUT/rankNNNNN/` each, with `global_cell_id` and `global_edge_id`.
- `run-<start>.json` per process: the command, options, package versions, device, status, wall time, peak host
  and GPU memory, and the wall time and GPU memory peak at each output time.

## Measured: 60 km on one RTX PRO 6000

FP32, compiled, CUDA step graphs, torch 2.15.0+cu132, the 24 h command above with a compile cache in place of
the store (`run-*.json` of the runs). Install, fetch and memory are from runs of 2026-11-21; compile and step
times are from a later run with the present compile cache:

| | Cold compile cache | Warm compile cache |
|---|---|---|
| Install / fetch and verify | 76 s / 132 s | |
| First output (load, tracing, compile) | 3,326 s | 312 s |
| Radiation step compiled (second output) | 1,210 s | 150 s |
| Then, per forecast hour (10 steps of 360 s, one with radiation, hourly output included) | 3.28 s | 3.28 s |
| Peak GPU memory allocated / host memory | 48.0 GiB / 32.3 GiB | 48.0 GiB / 32.3 GiB |

Pressure-level output (every 6 h) marks a level unavailable where the pressure of a column crosses it more than once.
At large steps over the 47 m lowest layer the model makes a few near-surface pressure inversions (at this step 5 to
28 of the 163,842 columns per hour); such a level has no unique value.

## What is not claimed

Float32 on GPU is compared with no reference in physical units; GPU runs are not bitwise equal to CPU runs.
CPU runs repeat bit for bit. On one RTX PRO 6000 at 60 km, GPU runs repeat bit for bit: the dycore after 1 h,
between passes and between processes; the compiled physics with the dycore not compiled after 1 h, between passes;
and the whole model after 10 steps, from a cold and from a warm compile cache. Longer forecasts, other GPUs and
several GPUs are not checked.
