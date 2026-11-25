# Experiment cases

Each case is one TOML manifest here: the mesh, the start time, the physics suite and every file the forecast reads,
with its size and SHA256. A host stores each file under its SHA256, so files shared by several cases (tables,
aerosol months) are stored and downloaded once.

| Case | Mesh | Cells | Step (s) / acoustic substeps | Download | Tested hardware |
|---|---|---|---|---|---|
| `x1.163842-2024052100` | 60 km quasi-uniform | 163,842 | 360 / 4 | 5.24 GiB | one RTX PRO 6000 (96 GB): see below |
| `x1.1024002-2024052100` | 24 km quasi-uniform | 1,024,002 | 144 / 4 | 8.55 GiB | not yet measured |

Both cases run the `MPAS_GFS_v17_target` suite. The step is about 6 x the mesh spacing in km, the MPAS
convention, with 4 acoustic substeps.

## 1. Install

Python 3.11 or 3.12 on Linux with an NVIDIA driver for CUDA 13 (driver 580 or later):

```bash
PYTHON=python3.12 scripts/install_env.sh ENV cu132     # cpu for a CPU-only environment
```

The script installs PyTorch 2.15.0 for the given build, the other packages at the versions pinned in
`requirements.lock.txt`, and the model packages of this checkout.

## 2. Fetch a case

```bash
ENV/bin/python scripts/case.py fetch cases/x1.163842-2024052100.toml RUN
ENV/bin/python scripts/case.py verify cases/x1.163842-2024052100.toml RUN
```

Each file in a manifest names its public source, pinned to one version: the GFS fix files on NOAA's open-data
bucket, the TEMPO tables of the UFS regression inputs, `noahmptable.tbl`, `ugwp_limb_tau.nc` and the shortwave
cloud optics at fixed commits of their upstream repositories, and the mesh from the MPAS mesh archive at UCAR. The
two namelists are in `cases/<case>/`. `fetch` downloads every file in parallel, writes it only if its SHA256
matches the manifest and skips files that are already present and correct, so an interrupted fetch can be repeated.

The initial condition has no public source. Make it from the GFS analysis of any date (section 2a) and give it to
`fetch`, which then makes the run folder for that date:

```bash
ENV/bin/python scripts/case.py fetch cases/x1.163842-2024052100.toml RUN --ic gfs.20251101.00Z.x1.163842.ufs-ms.init.nc
```

`RUN` then holds the mesh, tables and namelists of the case, the initial condition (linked, not copied), the namelists
set to its file name and start time, and the aerosol months and CO2 years that the date needs, from
`cases/dated-inputs.toml` (every month and year that NOAA publishes, each with its SHA256). Without `--ic`, `fetch`
lists the manifest's own initial condition as missing and returns 1. A host that stores each file under its SHA256
can serve a whole case instead: `--base-url URL` downloads `URL/<sha256>`, and `--urls FILE` takes one
`<sha256> <url>` line per file.

## 2a. Make an initial condition

[mpas-init](https://github.com/IC-Weather/mpas-init) builds the initial condition from two public NOAA GFS analysis
files. Clone it and install it in the same environment (PyTorch 2.15 is in its supported range; the `grib` extra
installs ecCodes). Its GFS command reads the mapping files in the clone's `examples/gfs/`, so run it in the clone:

```bash
git clone --branch v0.1.0 https://github.com/IC-Weather/mpas-init
ENV/bin/pip install "./mpas-init[grib]"
```

The mesh's static fields (terrain, land use, soil, gravity-wave drag) do not depend on the date. Download the prepared
file for the mesh, `x1.163842.ufs-ms.static.nc4` (175 MB) or `x1.1024002.ufs-ms.static.nc4` (1.07 GB), and the
`SHA256SUMS` file from the mpas-init release, and check the SHA256:

```bash
R=https://github.com/IC-Weather/mpas-init/releases/download/v0.1.0
curl -fLO $R/x1.163842.ufs-ms.static.nc4 -fLO $R/SHA256SUMS
shasum -a 256 --ignore-missing -c SHA256SUMS
```

Then download the analysis
(`gfs.tHHz.pgrb2.0p25.f000` and `gfs.tHHz.sfcanl.nc` from `s3://noaa-gfs-bdp-pds/gfs.YYYYMMDD/HH/atmos/`, no account
needed) and run the command in mpas-init's `examples/gfs/README.md` with `--static` set to that file. The command
copies the conventions of the WPS and MPAS `init_atmosphere` chain that made the cases' own initial conditions.

Measured on an Apple M3 Ultra, one numerical thread, 2024-05-21 00Z:

| Mesh | Static preparation (only for a new mesh) | Initial condition | Output |
|---|---|---|---|
| x1.163842 (60 km) | 666 s, 4.4 GB peak memory | 971 s, 17.8 GB peak memory | 4.09 GB |
| x1.1024002 (24 km) | 2,566 s, 13.5 GB peak memory | 5,772 s, 60.3 GB peak memory | 25.6 GB |

The 24 km initial condition needs a machine with more than 64 GB of memory. A 1 h float64 CPU forecast of
`x1.163842-2024052100` from the 60 km initial condition runs to completion with finite values in all output fields. On CPU the 60 km case needs about 90 GB
of host memory (peak RSS 84 GiB on an Apple M3 Ultra); use a GPU for anything longer than a check.
Initial conditions from mpas-init are not bitwise equal to the cases' own: terrain comes from a different static
preparation, so fields differ where the terrain differs.

## 3. Run

Compiled, in float32, on one GPU (CUDA step graphs are on by default with one process):

```bash
export TORCHINDUCTOR_CACHE_DIR=$HOME/inductor-cache   # keep it: a later start of the same code compiles faster
ENV/bin/python -m ufs_mpas_ccpp.forecast RUN OUT --hours 24 --output-hours 1 --device cuda --dtype f32 --compile
```

On several GPUs, one process per GPU (step graphs are not available across processes):

```bash
ENV/bin/torchrun --nproc_per_node 4 -m ufs_mpas_ccpp.forecast RUN OUT --hours 24 --output-hours 1 \
    --device cuda --dtype f32 --compile --no-step-graphs --distributed-timeout 3600
```

Rank 0 reads and partitions the whole case before the other ranks get their parts. At 24 km this takes about
270 s on an Apple M-series CPU and more than 300 s, the default `--distributed-timeout`, on a 4 x A100 cloud node;
cold compile times also differ between ranks. Keep the longer timeout for meshes of this size.

On macOS, give torchrun a static rendezvous on the loopback address (`--rdzv_backend static --master_addr
127.0.0.1 --master_port PORT`); the default rendezvous can stall on the host name.

The first start compiles the model for the GPU, mesh and precision; the persistent cache shortens later starts of
the same code. Rank 0 prints one line per output time with the wall time since the start.

## 4. Scaling test

Run the same case on 1, 2, 4, ... GPUs, each into its own output folder, with the commands of section 3. Use
`--hours 6` or longer: the first two output times include the compilation, so the speed comes from the later
ones. Each run writes `run-<start>.json` (on several GPUs, one per rank in `OUT/rankNNNNN/`). This prints the
wall seconds per forecast hour after the second output time, and the peak memory:

```bash
ENV/bin/python - OUT <<'EOF'
import json, sys, pathlib
for path in sorted(pathlib.Path(sys.argv[1]).glob("**/run-*.json")):
    r = json.loads(path.read_text()); o = r["outputs"][1:]
    rate = (o[-1]["wall_seconds"] - o[0]["wall_seconds"]) / (o[-1]["lead_hours"] - o[0]["lead_hours"])
    print(path.parent.name or ".", r["status"], f"{rate:.3f} s per forecast hour",
          f"GPU peak {r.get('device_peak_allocated_bytes', 0) / 2**30:.1f} GiB",
          f"host peak {r['host_peak_rss_bytes'] / 2**30:.1f} GiB")
EOF
```

Keep `TORCHINDUCTOR_CACHE_DIR` between the runs on one machine. Report the GPU model, the GPU count, the
interconnect, and the `versions` entry of the record with the result.

## 5. Output

- `history.<time>.nc`: the prognostic state; `diag.<time>.nc`: surface and pressure-level diagnostics.
  Several processes write `OUT/rankNNNNN/` each, with `global_cell_id` and `global_edge_id`.
- `run-<start>.json` per process: the command, options, package versions, device, status, wall time, peak host
  and GPU memory, and the wall time and GPU memory peak at each output time.

## Measured: 60 km on one RTX PRO 6000

FP32, compiled, CUDA step graphs, PyTorch 2.15.0+cu132, the 24 h command of section 3, `x1.163842-2024052100`:

| | Cold compile cache | Warm compile cache |
|---|---|---|
| Install / fetch and verify | 76 s / 132 s | |
| First step (load, tracing, compile) | 3,326 s | 312 s |
| First radiation step (the radiation compiles) | 1,210 s | 150 s |
| Then, per forecast hour (10 steps of 360 s, one with radiation, hourly output) | 3.28 s | 3.28 s |
| Peak GPU memory allocated / host memory | 48.0 GiB / 32.3 GiB | 48.0 GiB / 32.3 GiB |

That is about 0.33 s per model step. The times were measured with the model code of this release before its
last memory changes; these change the compiled warm-up, not the step.

Pressure-level output (every 6 h) marks a level unavailable where a column's pressure crosses it more than once.
At large steps over the 47 m lowest layer the model makes a few near-surface pressure inversions (at this
step 5 to 28 of the 163,842 columns per hour); such a level has no unique value.

## What is not claimed

Float32 on GPU is compared with no reference in physical units; GPU runs are not bitwise equal to CPU runs.
CPU runs repeat bit for bit. GPU runs repeat bit for bit at 60 km on one RTX PRO 6000: dycore after 1 h,
between passes and between processes (167 of 167 fields); compiled schemes with the dycore uncompiled after 1 h,
between passes (167 of 167); the whole model after 10 steps, cold against warm process (610 of 610).
Longer forecasts, other GPUs and several GPUs are not checked. The 24 km case has not run on GPUs yet.
