# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compile once, then run many forecasts: compiled regions kept in a folder between processes.

A store holds one folder for each configuration (``identity``: toolchain and device, mesh, precision, physics
configuration, compile options, thread count), and in it parts: region variants, their compiled kernels and tuned launch
configurations. Every compiled region is made through ``mpas_pytorch.region_compile`` with a key that is the same in
every process of one code. A call runs the first stored variant whose guards accept it; otherwise the region compiles,
and the new variant is published. After a source edit only the regions that run the edited code compile again: their
keys change, and a variant is checked against the source it was compiled from (``variants.stale``).

A part appears under its final name by a rename, so another process sees a whole part or none, and forecasts of one
configuration may share a store while they run.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from ..read_ahead import read_ahead
from . import kernels, tuning, variants

PUBLISH_SECONDS = 60.0  # compile time after which a run publishes what it has
CONFIGURATION = "configuration.json"  # the identity that names a configuration's folder
MANIFEST = "regions.json"
# Namelist entries that differ between forecasts of one configuration and reach no compiled code.
RUN_ENTRIES = {"input.nml": {("atmos_model_nml", "ic_filename")},
               "namelist.atmosphere": {("nhyd_model", "config_start_time"), ("nhyd_model", "config_run_duration"),
                                       ("nhyd_model", "config_stop_time")}}


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def runtime_description(arguments: Mapping[str, Any]) -> dict:
    """The plain values of the cycle's configuration and physics arguments by path, and the place of each tensor (a
    compiled region reads its values live)."""
    import dataclasses

    out = {}

    def walk(value, path):
        if isinstance(value, torch.Tensor):
            out[path] = "tensor"
        elif value is None or isinstance(value, (bool, int, float, str)):
            out[path] = value
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                if not str(key).startswith("_") and key != "config_start_time":
                    walk(value[key], f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                walk(item, f"{path}[{i}]")
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                walk(getattr(value, field.name), f"{path}.{field.name}")
        else:
            out[path] = type(value).__qualname__

    walk(arguments["config"], "config")
    walk(arguments["physics_arguments"], "physics")
    return out


def identity(case: Path, arguments: Mapping[str, Any], *, device, dtype, schemes, dycore: bool) -> dict:
    """What must be equal for one run's compiled regions to serve another. ``schemes`` and ``dycore``: the run's compile
    options. The model's source is not part of it: each variant is checked against its own."""
    import f90nml
    from ufs_physics_common import compaction

    from ..native_case import _ic_and_grid

    namelists = {name: {group: {key: value for key, value in values.items() if (group, key) not in run_entries}
                        for group, values in f90nml.read(case / name).todict().items()}
                 for name, run_entries in RUN_ENTRIES.items()}
    _, mesh, grid_file = _ic_and_grid(case, f90nml.read(case / "input.nml"))
    with grid_file.open("rb") as stream:
        mesh_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {**tuning.toolchain_key(device), "threads": torch.get_num_threads(),
            "schemes": schemes if isinstance(schemes, bool) else sorted(schemes), "dycore": bool(dycore),
            "dtype": str(dtype).removeprefix("torch."), "mesh": mesh, "mesh_sha256": mesh_sha256,
            "namelists_sha256": _sha256(namelists), "runtime_sha256": _sha256(runtime_description(arguments)),
            "overflow_bits": dict(compaction._bits)}  # constants of the compiled graphs


class Store:
    """The parts of one configuration under ``root``."""

    def __init__(self, root: str | Path, identity: dict):
        root, identity = Path(root), json.loads(json.dumps(identity, sort_keys=True))
        self.folder = root / _sha256(identity)
        if not self.folder.is_dir():
            _announce(root, identity)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._write(CONFIGURATION, identity)
        self._read: set[str] = set()  # the parts looked at, and this process's own
        self._seen: set[tuple[str, str]] = set()  # (key, sha256) of every variant found or published
        self._kernels: set[str] = set()  # archive names of the kernels the store holds
        self._tuned: set[str] = set()
        self._tuning_read = 0  # tuning entries of this process already looked at
        self._pending: list[tuple[Path, dict]] = []
        self._seconds = 0.0

    def _write(self, name: str, value: Any) -> None:
        if not (self.folder / name).is_file():
            work = self.folder / f".{name}-{os.getpid()}"
            work.write_text(json.dumps(value, indent=1))
            work.replace(self.folder / name)

    def value(self, name: str, key: Any, compute: Callable[[], Any]) -> Any:
        """The JSON value of ``compute()``, kept under ``name`` and ``key`` (all it depends on, its code included)."""
        file = f"{name}-{_sha256(key)[:24]}.json"
        if not (self.folder / file).is_file():
            self._write(file, compute())
        return json.loads((self.folder / file).read_text())

    def new_variants(self) -> list[dict]:
        """The variants published since the last call, each with its ``path``; their kernels and tuned configurations
        are installed in this process. A kernel keeps the choice of its oldest part."""
        names = sorted(name for name in os.listdir(self.folder) if name.startswith("part-") and name not in self._read)
        if not names:
            return []
        first, parts = not self._read, [self.folder / name for name in names]
        self._read.update(names)
        if first:  # the run does not wait for it
            read_ahead((file for part in reversed(parts) for file in (*sorted((part / "regions").iterdir()),
                                                                     part / kernels.ARCHIVE)), wait=False)
        kernels.install_kernels(parts)
        found = []
        for part in parts:
            self._kernels.update(kernels.kernel_index(str(part)))
            if (part / "tuning.bin").is_file():
                new = [a for a in tuning.entries((part / "tuning.bin").read_bytes()) if a.key not in self._tuned]
                tuning.give(new)
                self._tuned.update(a.key for a in new)
            for record in json.loads((part / MANIFEST).read_text()):
                if (record["key"], record["sha256"]) not in self._seen:
                    self._seen.add((record["key"], record["sha256"]))
                    found.append({**record, "path": part / record["file"]})
        return found

    def add(self, record: dict) -> None:
        """A variant that this process compiled and has run once (its kernels are tuned)."""
        self._seen.add((record["key"], record["sha256"]))
        self._pending.append(record)
        self._seconds += record["compile_seconds"]
        if self._seconds >= PUBLISH_SECONDS:
            self.publish()

    def publish(self) -> None:
        """Write the pending variants, with the kernels and tuning made since the last part, as a part."""
        if not self._pending:
            return
        work = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.folder))
        (work / "regions").mkdir()
        records = []
        for index, record in enumerate(self._pending):
            path, file = record["path"], work / f"regions/{index}.bin"
            shutil.copyfile(path, file)
            if variants.state_path(path).is_file():
                shutil.copyfile(variants.state_path(path), variants.state_path(file))
            records.append({**{k: v for k, v in record.items() if k != "path"}, "file": f"regions/{index}.bin"})
        self._kernels.update(kernels.save_kernels(work, self._kernels))
        self._save_tuning(work)
        (work / MANIFEST).write_text(json.dumps(records))
        part = self.folder / f"part-{time.time_ns():020d}-{os.getpid()}"
        self._read.add(part.name)
        work.chmod(0o755)
        work.rename(part)
        self._pending, self._seconds = [], 0.0

    def _save_tuning(self, work: Path) -> None:
        from torch.compiler._cache import CacheArtifactManager

        seen = list(CacheArtifactManager._seen_artifacts)
        new = {a.key: a for a in seen[self._tuning_read:] if a.type() == "autotune" and a.key not in self._tuned}
        self._tuning_read = len(seen)
        if new:
            self._tuned.update(new)
            (work / "tuning.bin").write_bytes(tuning.merge(new.values()))


def _announce(root: Path, wanted: dict) -> None:
    """Say why a run of a new configuration finds nothing in a store that holds others: how the nearest one differs."""
    def differing(path: Path) -> list[str]:
        held = json.loads(path.read_text())
        return [f"{name} {held.get(name)!r} -> {wanted.get(name)!r}" for name in sorted(held.keys() | wanted.keys())
                if held.get(name) != wanted.get(name)]

    others = [differing(path) for path in root.glob(f"*/{CONFIGURATION}")]
    if others:
        print(f"compile store {root}: nothing for this configuration yet, every region compiles; the nearest one "
              f"differs in {'; '.join(text[:160] for text in min(others, key=len))}", flush=True)


class _Region:
    """One region's calls: the first variant, in the stored order, whose guards accept the call runs it. ``pending``
    variants are loaded as the calls need them, each bound to the live region's payload (``variants.closure_data``)."""

    def __init__(self, owner: "Regions", fn: Callable, key: str, compile_kwargs: dict, pending: list[dict]):
        self.owner, self.fn, self.key, self.compile_kwargs = owner, fn, key, compile_kwargs
        self.pending, self.variants = list(pending), []
        self.__wrapped__ = fn

    def __call__(self, *args, **kwargs):
        for variant in self.variants:
            if variant.guard_check(*args, **kwargs):
                return variant(*args, **kwargs)
        while self.pending:
            variant = self.owner.load(self, self.pending.pop(0))
            if variant is not None:
                self.variants.append(variant)
                if variant.guard_check(*args, **kwargs):
                    return variant(*args, **kwargs)
        return self.owner.miss(self, args, kwargs)


class Regions:
    """The compiler of a run with a store (``region_compile.install``). ``folder`` holds the variants it compiles until
    they are published."""

    def __init__(self, store: Store, folder: Path):
        self.store, self.folder = store, folder
        self.regions: dict[str, _Region] = {}
        self.known: dict[str, list[dict]] = {}  # every usable variant by region key
        self.loaded: set[str] = set()
        self.stale: dict[str, str] = {}
        self.compiled = 0
        self._look()

    def _look(self) -> set[str]:
        """Take the variants published since the last look; return their keys."""
        found = self.store.new_variants()
        for record in found:
            self.known.setdefault(record["key"], []).append(record)
            if record["key"] in self.regions:
                self.regions[record["key"]].pending.append(record)
        return {record["key"] for record in found}

    def compiler(self, fn: Callable, key: str, compile_kwargs: dict) -> Callable:
        region = self.regions.get(key)
        if region is None or region.fn is not fn:  # another function of the same key carries another payload
            region = self.regions[key] = _Region(self, fn, key, compile_kwargs, self.known.get(key, []))
        return region

    def load(self, region: _Region, record: dict) -> Callable | None:
        name = str(record["path"])
        reason = None if name in self.loaded else variants.stale(record)
        if reason is not None:
            self.stale[name] = f"{region.key}: {reason}"
            return None
        self.loaded.add(name)
        return variants.load_variant(record["path"], module=record["module"], fn=region.fn)

    def miss(self, region: _Region, args: tuple, kwargs: dict):
        if region.key in self._look():  # another process compiled this region meanwhile
            return region(*args, **kwargs)
        path = self.folder / f"{self.compiled}.bin"
        compiled, record = variants.save_variant(region.fn, region.compile_kwargs, args, kwargs, path)
        self.compiled += 1
        region.variants.append(compiled)
        record = {"key": region.key, "path": path, **record}
        self.known.setdefault(region.key, []).append(record)
        self.loaded.add(str(path))
        result = compiled(*args, **kwargs)
        self.store.add(record)
        return result

    def report(self) -> dict:
        """Variants taken from the store, compiled by this run, and not used because their source changed."""
        return {"from_store": len(self.loaded) - self.compiled, "compiled": self.compiled,
                "stale": sorted(self.stale.values())}


def _forget_regions() -> None:
    """Forget every compiled region of this process, so none made under one compiler is used under another."""
    from mpas_pytorch.dynamics import compile_utils
    from ufs_physics_common import compile_policy

    compile_policy.forget_regions()
    compile_utils._COMPILED_CACHE.clear()


@contextlib.contextmanager
def compiled_regions(root: str | Path, identity: dict, *, device: torch.device) -> Iterator[Regions]:
    """Take every region that the block compiles from the store at ``root``, and publish there what it lacks. Enter it
    under the run's grad mode, which compiled code guards."""
    from mpas_pytorch import region_compile
    from ufs_physics_common.compile_policy import install_exact_numerics

    install_exact_numerics()  # its compiler settings are part of every kernel's key
    tuning.rebase_static_autotuners()
    with contextlib.ExitStack() as stack:
        folder = stack.enter_context(kernels.own_caches())
        store = Store(root, identity)
        if device.type == "cuda":
            stack.enter_context(kernels.ready_ahead(store.folder / "asked-kernels.json"))
        (folder / "regions").mkdir()
        regions = Regions(store, folder / "regions")
        _forget_regions()
        previous = region_compile.install(regions.compiler)
        try:
            yield regions
        finally:
            region_compile.install(previous)
            _forget_regions()
            store.publish()  # a run that failed keeps what it finished compiling


def yearly_sw_daylit_fraction(state, arguments: Mapping[str, Any], store: Store) -> float:
    """The shortwave daylit capacity over a whole year of the case's mesh, so the compiled radiation serves any start
    date and forecast length."""
    from mpas_pytorch.io_schema import mesh_digest
    from mpas_pytorch.region_compile import code_digest

    from ..radiation import sw_daylit_bound

    date = arguments["initial_date"].clone()
    date[1], date[2], date[4], date[5], date[6] = 1, 1, 0, 0, 0
    grid, clock, radiation = arguments["grid"], arguments["clock_control"], arguments["radiation_config"]
    key = mesh_digest({
        "code": code_digest(sw_daylit_bound), "date": date, "step_index": int(state.step_index),
        "dtp": float(arguments["physics_arguments"]["dtp"]), "config_dt": float(arguments["config"]["config_dt"]),
        "fhswr": float(radiation.fhswr), "dtf": float(radiation.dtf),
        **{name: float(clock[name]) for name in ("nsswr", "nhfrad", "initial_hour")},
        **{name: getattr(grid, name) for name in ("xlon", "sinlat", "coslat")}})
    return store.value("sw-daylit", key, lambda: sw_daylit_bound(
        state, duration_seconds=366 * 86400, **{**arguments, "initial_date": date}))
