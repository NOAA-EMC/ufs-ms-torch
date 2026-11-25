"""Experiment cases: a manifest per case, and the runtime folder fetched from it.

    python scripts/case.py export RUN_DIR CASE_ID MANIFEST [--production-diagnostics]
    python scripts/case.py fetch MANIFEST DEST [--base-url URL | --urls FILE] [--jobs 8] [--ic IC]
    python scripts/case.py verify MANIFEST DEST

A manifest (TOML) names the case and lists every file the forecast reads (``native_case.runtime_inputs``) by its
path in the runtime folder, size and SHA256. A file can name its public source: ``url`` (with ``member``, the file
inside that ``.tar.gz``) or ``local``, a path beside the manifest (the namelists). Without options, fetch takes each
file from its source. Hosts store each file under its SHA256, so one copy serves every case that shares it:
``--base-url URL`` downloads ``URL/<sha256>`` instead; ``--urls FILE`` takes one ``<sha256> <url>`` line per file
(for signed URLs), and files it does not list come from their own source. Fetch checks every file, writes it under its path only when the hash matches, and skips files
already present with the right hash. A file with no source (an initial condition made for the case) must be put in
place by the user; fetch lists such files and returns 1. ``--ic IC`` makes a run folder for another date instead:
the case's mesh, tables and namelists, ``IC`` linked into it, the namelists set to its name and start time, and the
aerosol months and CO2 years that date needs, from ``cases/dated-inputs.toml``.

``--production-diagnostics`` publishes the run folder's ``input.nml`` with the GFS production diagnostics
(``scripts.native_coupled_case.PERFORMANCE_PHYSICS``: no 3-D tendency diagnostics, no clear-sky heating rates),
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
        from scripts.native_coupled_case import PERFORMANCE_PHYSICS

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


def _for_initial_condition(dest: Path, ic: Path) -> None:
    """Point the case namelists in ``dest`` at ``ic`` (linked there) and its start time."""
    import f90nml
    from netCDF4 import Dataset

    with Dataset(ic) as data:
        start = data.config_start_time
    link = dest / ic.name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(ic.resolve())
    for name, patch in (("input.nml", {"atmos_model_nml": {"ic_filename": ic.name}}),
                        ("namelist.atmosphere", {"nhyd_model": {"config_start_time": start}})):
        template = dest / name
        patched = dest / f"{name}.new"
        f90nml.patch(str(template), patch, str(patched))
        patched.replace(template)


def fetch(manifest: Path, dest: Path, *, base_url: str | None, urls: Path | None, jobs: int,
          ic: Path | None = None) -> int:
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
    if shutil.disk_usage(dest).free < total:
        raise OSError(f"less free space than the case needs ({total / 2**30:.2f} GiB)")
    missing = []

    def run(entries):
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            for path, state in pool.map(one, entries):
                print(f"  {state}: {path}", flush=True)
                if state == "missing":
                    missing.append(path)

    run(case["file"])
    if ic is not None and not missing:
        from ufs_mpas_ccpp.native_case import runtime_inputs

        _for_initial_condition(dest, ic)
        pool = {f["path"]: f for f in load(DATED)["file"]}
        names = {path.name for path in runtime_inputs(dest).values() if _dated(path.name)}
        for name in sorted(names - pool.keys()):  # a CO2 year after the last published one: the model takes the latest
            if not name.startswith("co2historicaldata_"):
                raise KeyError(f"{DATED.name} has no {name}")
            year = int(name.removeprefix("co2historicaldata_").removesuffix(".txt"))
            names.remove(name)
            names.add(max(p for p in pool if p.startswith("co2historicaldata_") and int(p[18:22]) <= year))
        run([pool[name] for name in sorted(names)])
    if missing:
        print(f"no source for {', '.join(missing)}: put the file in {dest} (see cases/README.md)", flush=True)
    return 1 if missing else 0


def verify(manifest: Path, dest: Path) -> int:
    bad = [f["path"] for f in load(manifest)["file"]
           if not (dest / f["path"]).is_file() or sha256(dest / f["path"]) != f["sha256"]]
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
    v = sub.add_parser("verify")
    v.add_argument("manifest", type=Path)
    v.add_argument("dest", type=Path)
    options = parser.parse_args(argv)
    if options.command == "export":
        export(options.run_dir, options.case_id, options.manifest, production_diagnostics=options.production_diagnostics)
    elif options.command == "fetch":
        return fetch(options.manifest, options.dest, base_url=options.base_url, urls=options.urls, jobs=options.jobs,
                     ic=options.ic)
    else:
        return verify(options.manifest, options.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
