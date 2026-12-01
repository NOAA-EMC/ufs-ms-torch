"""Experiment cases: a manifest per case, and the runtime folder fetched from it.

    python scripts/case.py export RUN_DIR CASE_ID MANIFEST [--production-diagnostics]
    python scripts/case.py fetch MANIFEST DEST [--base-url URL | --urls FILE] [--jobs 8] [--ic IC] [--all-aerosol-months]
    python scripts/case.py verify MANIFEST DEST [--ic IC]

A manifest (TOML) names the case and lists every file the forecast reads (``native_case.runtime_inputs``) by its
path in the runtime folder, size and SHA256. A file can name its public source: ``url`` (with ``member``, the file
inside that ``.tar.gz``) or ``local``, a path beside the manifest (the namelists). Without options, fetch takes each
file from its source. Hosts store each file under its SHA256, so one copy serves every case that shares it:
``--base-url URL`` downloads ``URL/<sha256>`` instead; ``--urls FILE`` takes one ``<sha256> <url>`` line per file
(for signed URLs), and files it does not list come from their own source. Fetch checks every file, writes it under its path only when the hash matches, and skips files
already present with the right hash. A file with no source (an initial condition made for the case) must be put in
place by the user; fetch lists such files and returns 1. ``--ic IC`` makes a run folder for another date instead:
the case's mesh, tables and namelists, ``IC`` linked into it, the namelists set to its name and start time, and the
aerosol months and CO2 years that date needs, from ``cases/dated-inputs.toml``. ``verify`` checks every file
against its SHA256; with ``--ic IC``, it checks the folder that ``fetch --ic IC`` made. ``--all-aerosol-months``
also fetches the aerosol months the date does not need: the Fortran model (``ufs-fortran/``) requires all twelve.

``--production-diagnostics`` publishes the run folder's ``input.nml`` with the GFS production diagnostics
(``ufs_mpas_ccpp.native_case.PERFORMANCE_PHYSICS``: no 3-D tendency diagnostics, no clear-sky heating rates),
written beside the manifest as ``CASE_ID/input.nml``. The prognostic fields are the same; the 3-D tendency arrays
otherwise take a large share of GPU memory.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import tomllib

# Run folders made for the Fortran model name the reordered SW cloud optics as the Fortran reads it.
FORTRAN_NAMES = {"rrtmgp-cloud-optics-coeffs-reordered-sw.nc": "rrtmgp-cloud-optics-coeffs-sw.nc"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def export(run_dir: Path, case_id: str, manifest: Path, *, production_diagnostics: bool = False) -> None:
    import f90nml
    from netCDF4 import Dataset
    from ufs_mpas_ccpp.native_case import TABLE_FILES, runtime_inputs

    if manifest.exists():
        raise FileExistsError(manifest)
    namelist = None
    if production_diagnostics:
        from ufs_mpas_ccpp.native_case import PERFORMANCE_PHYSICS

        nml = f90nml.read(run_dir / "input.nml")
        nml["gfs_physics_nml"].update(PERFORMANCE_PHYSICS)
        namelist = manifest.parent / case_id / "input.nml"
        if namelist.exists():
            raise FileExistsError(namelist)
        namelist.parent.mkdir(parents=True)
        nml.write(namelist)
    rrtmgp = {name for _, name, _ in TABLE_FILES.values()}
    entries = {}  # by path in the case folder: one file can serve several roles (a CO2 year's fallback)
    for role, path in runtime_inputs(run_dir).items():
        if path.name in rrtmgp:  # the case layout keeps the tables in rrtmgp/ under the names the model reads
            source, dest = run_dir / FORTRAN_NAMES.get(path.name, path.name), f"rrtmgp/{path.name}"
            if not source.is_file():
                source = path
        else:
            source, dest = (namelist, "input.nml") if role == "input.nml" and namelist else (path, path.name)
        if not source.is_file():
            raise FileNotFoundError(f"{role}: {source}")
        if dest in entries:
            entries[dest] = (*entries[dest][:3], f"{entries[dest][3]}; {role}")
        else:
            entries[dest] = (dest, source.stat().st_size, sha256(source), role)
    entries = list(entries.values())
    files = runtime_inputs(run_dir)
    with Dataset(files["initial conditions"]) as data:
        start, cells = data.config_start_time, len(data.dimensions["nCells"])
    nml = f90nml.read(namelist or files["input.nml"])
    lines = ["[case]", f'id = "{case_id}"', f'mesh = "{files["mesh"].name.removesuffix(".grid.nc")}"',
             f"cells = {cells}", f'start = "{start}"', f'suite = "{nml["atmos_model_nml"]["ccpp_suite"]}"',
             f'dt_seconds = {float(nml["mpas_nhyd_model"]["mpas_dt"]):g}', ""]
    for dest, size, digest, role in sorted(entries):
        lines += ["[[file]]", f'path = "{dest}"', f"bytes = {size}", f'sha256 = "{digest}"', f'role = "{role}"', ""]
    manifest.write_text("\n".join(lines))
    print(f"{manifest}: {len(entries)} files, {sum(e[1] for e in entries) / 2**30:.2f} GiB")


def load(manifest: Path) -> dict:
    case = tomllib.loads(manifest.read_text())
    paths = [f["path"] for f in case["file"]]
    if len(set(paths)) != len(paths) or any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
        raise ValueError(f"{manifest}: file paths must be unique and relative")
    return case


def _download(url: str, member: str | None, stream) -> None:
    with urllib.request.urlopen(url, timeout=120) as response:
        if member is None:
            shutil.copyfileobj(response, stream, 1 << 24)
            return
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for item in archive:
                if item.name.removeprefix("./") == member:
                    shutil.copyfileobj(archive.extractfile(item), stream, 1 << 24)
                    return
    raise FileNotFoundError(f"{url} has no {member}")


DATED = Path(__file__).resolve().parents[1] / "cases" / "dated-inputs.toml"  # every aerosol month and CO2 year


def _dated(name: str) -> bool:
    return name.startswith(("aeroclim.m", "co2historicaldata_"))


# The namelist entries that ``fetch --ic`` sets: the initial condition's file name and its start time.
NAMELISTS = {"input.nml": ("atmos_model_nml", "ic_filename"), "namelist.atmosphere": ("nhyd_model", "config_start_time")}


def _start(ic: Path) -> str:
    from netCDF4 import Dataset

    with Dataset(ic) as data:
        return data.config_start_time


def _set_namelists(source: Path, dest: Path, ic_name: str, start: str) -> None:
    """Write the namelists of ``source`` into ``dest`` with ``ic_name`` and ``start`` set."""
    import f90nml

    for (name, (group, key)), value in zip(NAMELISTS.items(), (ic_name, start)):
        patched = dest / f"{name}.new"
        f90nml.patch(str(source / name), {group: {key: value}}, str(patched))
        patched.replace(dest / name)


def _dated_files(dest: Path) -> list[dict]:
    """The entries of ``cases/dated-inputs.toml`` that the namelists in ``dest`` need."""
    from ufs_mpas_ccpp.native_case import runtime_inputs

    pool = {f["path"]: f for f in load(DATED)["file"]}
    names = {path.name for path in runtime_inputs(dest).values() if _dated(path.name)}
    for name in sorted(names - pool.keys()):  # a CO2 year after the last published one: the model takes the latest
        if not name.startswith("co2historicaldata_"):
            raise KeyError(f"{DATED.name} has no {name}")
        year = int(name.removeprefix("co2historicaldata_").removesuffix(".txt"))
        names.remove(name)
        names.add(max(p for p in pool if p.startswith("co2historicaldata_") and int(p[18:22]) <= year))
    return [pool[name] for name in sorted(names)]


def aerosol_months() -> list[dict]:
    """The twelve aerosol climatology months of ``cases/dated-inputs.toml``."""
    return [f for f in load(DATED)["file"] if f["path"].startswith("aeroclim.m")]


def fetch(manifest: Path, dest: Path, *, base_url: str | None, urls: Path | None, jobs: int,
          ic: Path | None = None, all_aerosol_months: bool = False) -> int:
    """Fetch the case into ``dest``; with ``ic``, a run folder for that initial condition and its date instead."""
    case = load(manifest)
    if ic is not None:
        case["file"] = [f for f in case["file"] if f["role"] != "initial conditions" and not _dated(f["path"])]
    table = {}
    if urls is not None:
        for line in urls.read_text().splitlines():
            if line.strip():
                digest, url = line.split(maxsplit=1)
                table[digest] = url.strip()

    def source(entry):
        if entry["sha256"] in table:
            return {"url": table[entry["sha256"]]}
        if base_url is not None:
            return {"url": f"{base_url.rstrip('/')}/{entry['sha256']}"}
        own = {key: entry[key] for key in ("url", "member", "local") if key in entry}
        if urls is not None and not own:
            raise KeyError(f"no URL for {entry['path']} ({entry['sha256']})")
        return own

    def one(entry):
        target = dest / entry["path"]
        if target.is_file() and target.stat().st_size == entry["bytes"] and sha256(target) == entry["sha256"]:
            return entry["path"], "present"
        origin = source(entry)
        if not origin:
            return entry["path"], "missing"
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if "url" in origin:
            with open(partial, "wb") as stream:
                _download(origin["url"], origin.get("member"), stream)
        else:
            shutil.copyfile(manifest.parent / origin["local"], partial)
        got = sha256(partial)
        if got != entry["sha256"] or partial.stat().st_size != entry["bytes"]:
            partial.unlink()
            raise ValueError(f"{entry['path']}: SHA256 {got} differs from the manifest")
        partial.replace(target)
        return entry["path"], "fetched"

    total = sum(f["bytes"] for f in case["file"])
    print(f"{case['case']['id']}: {len(case['file'])} files, {total / 2**30:.2f} GiB into {dest}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    need = sum(f["bytes"] for f in case["file"]
               if not ((dest / f["path"]).is_file() and (dest / f["path"]).stat().st_size == f["bytes"]))
    if shutil.disk_usage(dest).free < need:
        raise OSError(f"less free space than the files still to fetch need ({need / 2**30:.2f} GiB)")
    missing = []

    def run(entries):
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            for path, state in pool.map(one, entries):
                print(f"  {state}: {path}", flush=True)
                if state == "missing":
                    missing.append(path)

    run(case["file"])
    if ic is not None and not missing:
        link = dest / ic.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(ic.resolve())
        _set_namelists(dest, dest, ic.name, _start(ic))
        run(_dated_files(dest))
    if all_aerosol_months and not missing:
        run(aerosol_months())
    if missing:
        print(f"no source for {', '.join(missing)}: put the file in {dest} (see cases/README.md)", flush=True)
    return 1 if missing else 0


def verify(manifest: Path, dest: Path, ic: Path | None = None) -> int:
    """Check each file in ``dest`` against its SHA256; with ``ic``, the folder ``fetch --ic`` made for it: the case's
    namelists with only the initial condition's name and start time changed, and the date's aerosol and CO2 files."""
    case = load(manifest)
    files = case["file"]
    bad = []
    if ic is not None:
        import f90nml

        files = [f for f in files if f["role"] != "initial conditions" and not _dated(f["path"])
                 and f["path"] not in NAMELISTS] + _dated_files(dest)
        own = next(f["path"] for f in case["file"] if f["role"] == "initial conditions")
        with tempfile.TemporaryDirectory() as folder:
            _set_namelists(dest, Path(folder), own, case["case"]["start"])
            bad += [name for name in NAMELISTS
                    if sha256(Path(folder) / name) != next(f["sha256"] for f in case["file"] if f["path"] == name)]
        values = [f90nml.read(dest / name)[group][key] for name, (group, key) in NAMELISTS.items()]
        if (dest / ic.name).resolve() != ic.resolve() or values != [ic.name, _start(ic)]:
            bad.append(ic.name)
    bad += [f["path"] for f in files if not (dest / f["path"]).is_file() or sha256(dest / f["path"]) != f["sha256"]]
    for path in bad:
        print(f"missing or changed: {path}")
    return 1 if bad else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("run_dir", type=Path)
    e.add_argument("case_id")
    e.add_argument("manifest", type=Path)
    e.add_argument("--production-diagnostics", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("manifest", type=Path)
    f.add_argument("dest", type=Path)
    source = f.add_mutually_exclusive_group()
    source.add_argument("--base-url")
    source.add_argument("--urls", type=Path)
    f.add_argument("--jobs", type=int, default=8)
    f.add_argument("--ic", type=Path, help="initial condition for another date: a run folder for it (linked, not copied)")
    f.add_argument("--all-aerosol-months", action="store_true", help="all twelve aerosol months, as ufs-fortran needs")
    v = sub.add_parser("verify")
    v.add_argument("manifest", type=Path)
    v.add_argument("dest", type=Path)
    v.add_argument("--ic", type=Path, help="the initial condition given to fetch --ic")
    options = parser.parse_args(argv)
    if options.command == "export":
        export(options.run_dir, options.case_id, options.manifest, production_diagnostics=options.production_diagnostics)
    elif options.command == "fetch":
        return fetch(options.manifest, options.dest, base_url=options.base_url, urls=options.urls, jobs=options.jobs,
                     ic=options.ic, all_aerosol_months=options.all_aerosol_months)
    else:
        return verify(options.manifest, options.dest, options.ic)
    return 0


if __name__ == "__main__":
    sys.exit(main())
