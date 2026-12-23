# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The compiled kernels of a run with a compile store: archived with the store's parts, and installed from them.

Inductor and Triton look for compiled kernels in cache folders. A run with a store uses cache folders of its own
(``own_caches``), so what it finds there is what it compiled or took from the store. Kernel keys hash the source and the
build options, not the folder, so a process that finds a kernel there does not compile it.
"""
from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import os
import tarfile
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

ARCHIVE = "kernels.tar"  # one file: a GPU run compiles thousands of kernels, which a parallel file system reads slowly
INDEX = "kernels.json"  # each archive member's data offset, size and modification time, by name
STORE_PARTS = "UFS_MPAS_STORE_PARTS"  # the parts in which ``triton_cache.StoreCache`` looks, also in compile workers
_OBJECTS = (".so", ".o")  # Inductor's C++ objects


@contextlib.contextmanager
def own_caches() -> Iterator[Path]:
    """Empty compiler cache folders for the block, under a temporary folder that is yielded and removed at the end."""
    from torch._inductor import async_compile

    with tempfile.TemporaryDirectory(prefix="ufs-ms-compile-", ignore_cleanup_errors=True) as folder:
        settings = {"TORCHINDUCTOR_CACHE_DIR": f"{folder}/inductor"}
        if importlib.util.find_spec("triton") is not None:
            settings.update(TRITON_CACHE_DIR=f"{folder}/triton", TRITON_CACHE_MANAGER=f"{__package__}.triton_cache:StoreCache")
        previous = {name: os.environ.get(name) for name in (*settings, STORE_PARTS)}
        os.environ.update(settings)
        async_compile.shutdown_compile_workers()  # they start again, with these settings, when Inductor needs them
        try:
            yield Path(folder)
        finally:
            async_compile.shutdown_compile_workers()
            for name, value in previous.items():
                os.environ.pop(name, None) if value is None else os.environ.__setitem__(name, value)


def cache_roots() -> dict[str, Path]:
    return {name: Path(os.environ[variable]) for name, variable in
            (("inductor", "TORCHINDUCTOR_CACHE_DIR"), ("triton", "TRITON_CACHE_DIR")) if variable in os.environ}


def save_kernels(folder: Path, known: set[str]) -> list[str]:
    """Archive the kernels of this process's caches that are not in ``known`` (archive names) into ``folder``."""
    index = {}
    with tarfile.open(folder / ARCHIVE, "w") as archive:
        for cache, root in cache_roots().items():
            for file in sorted(root.rglob("*")) if root.is_dir() else ():
                if not file.is_file() or file.name.endswith(".lock") or file.name.endswith(".part") or (
                        cache == "inductor" and (file.suffix not in _OBJECTS
                                                 or any(part.endswith(".dSYM") for part in file.parts))):
                    continue
                name = f"{cache}/{file.relative_to(root).as_posix()}"
                if name in known:
                    continue
                info = archive.gettarinfo(file, arcname=name)
                with file.open("rb") as stream:
                    archive.addfile(info, stream)
                # The archive's offset is now past the member's data, padded to whole blocks.
                padded = -(-info.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
                index[name] = [archive.offset - padded, info.size, info.mtime]
    (folder / INDEX).write_text(json.dumps(index))
    return list(index)


def install_kernels(parts: list[Path]) -> None:
    """Put the C++ objects of the new ``parts`` into this process's cache, and let Triton find their GPU kernels as it
    asks for them (``triton_cache.StoreCache``): a run uses a small share of the kernels that autotuning compiled."""
    roots = cache_roots()
    for part in parts:
        objects = [(name, entry) for name, entry in kernel_index(str(part)).items() if name.startswith("inductor/")]
        if objects:
            with (part / ARCHIVE).open("rb") as archive:
                for name, entry in objects:
                    _put(archive, roots["inductor"] / name.partition("/")[2], *entry)
    if "triton" in roots:
        os.environ[STORE_PARTS] = os.pathsep.join([*filter(None, [os.environ.get(STORE_PARTS)]), *map(str, parts)])


def install_triton_kernel(part: Path, root: Path, key: str) -> bool:
    """Put Triton kernel ``key`` (its cache folder's name) of ``part`` into Triton's cache; False if the part lacks it.
    The group file (``__grp__<kernel>.json``) lists the kernel's files by absolute path: it is put last, with the
    paths of the files beside it."""
    members = _triton_kernels(str(part)).get(key, ())
    if members:
        with (part / ARCHIVE).open("rb") as archive:
            for name, *entry in members:
                _put(archive, root / key / name, *entry, group=name.startswith("__grp__") and name.endswith(".json"))
    return bool(members)


def _put(archive, target: Path, offset: int, size: int, mtime: float, *, group: bool = False) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    archive.seek(offset)
    data = archive.read(size)
    if group:
        content = json.loads(data)
        content["child_paths"] = {file: str(target.parent / Path(child).name)
                                  for file, child in content["child_paths"].items()}
        data = json.dumps(content).encode()
    partial = target.with_name(f".{target.name}.{os.getpid()}.part")
    partial.write_bytes(data)
    os.utime(partial, (mtime, mtime))
    partial.replace(target)


@functools.cache
def kernel_index(part: str) -> dict:
    return json.loads((Path(part) / INDEX).read_text())


@functools.cache
def _triton_kernels(part: str) -> dict[str, list]:
    """The part's Triton kernels: each key's ``(file, offset, size, mtime)``, the group file last."""
    kernels: dict[str, list] = {}
    for name, entry in kernel_index(part).items():
        cache, _, relative = name.partition("/")
        if cache == "triton":
            key, _, file = relative.partition("/")
            kernels.setdefault(key, []).append((file, *entry))
    for members in kernels.values():
        members.sort(key=lambda member: member[0].startswith("__grp__"))
    return kernels


@contextlib.contextmanager
def ready_ahead(file: Path) -> Iterator[None]:
    """Give the Triton kernels listed in ``file`` (the last run's) to Inductor's workers now, by the call that a region
    makes itself when it loads, so the run does not wait for each one; list there those that the block asks for."""
    from torch._inductor.async_compile import AsyncCompile

    ask = AsyncCompile.triton
    asked: dict[tuple, None] = {}
    known = json.loads(file.read_text()) if file.is_file() else []
    leaving = threading.Event()

    @functools.wraps(ask)
    def triton(self, kernel_name, source_code, device_str="cuda"):
        asked[(kernel_name, source_code, device_str)] = None
        return ask(self, kernel_name, source_code, device_str)

    def prepare() -> None:
        AsyncCompile.wait_pool_ready()
        if not AsyncCompile.use_process_pool():  # no workers: each kernel is made where it is asked for
            return
        compiler = AsyncCompile()
        for kernel in known:
            if leaving.is_set():
                return
            if tuple(kernel) not in asked:
                ask(compiler, *kernel)

    AsyncCompile.triton = triton
    if known:
        threading.Thread(target=prepare, name="kernels-ahead", daemon=True).start()
    try:
        yield
    finally:
        leaving.set()
        AsyncCompile.triton = ask
        if asked and [list(kernel) for kernel in asked] != known:
            work = file.with_name(f".{file.name}-{os.getpid()}")
            work.write_text(json.dumps(list(asked)))
            work.replace(file)
