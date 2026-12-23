# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Files read whole into the operating system's file cache before their readers ask for pieces of them.

A first read in a new job is slow by its request count, not its bytes: a MERRA-2 month holds thousands of small
compressed chunks, and a compile store thousands of kernels. Whole blocks in several threads are much faster on a
parallel file system. Nothing here changes what a reader gets."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Iterable

BLOCK = 16 << 20
THREADS = 8


def read_ahead(paths: Iterable[str | Path], *, wait: bool = True) -> list[threading.Thread]:
    """Read ``paths`` in blocks from ``THREADS`` threads, in order; with ``wait=False`` the threads go on in the
    background and end with the process. A file that cannot be read is left to its reader, which reports it."""
    blocks: SimpleQueue = SimpleQueue()
    for path in dict.fromkeys(map(os.fspath, paths)):
        try:
            size = os.stat(path).st_size
        except OSError:
            continue
        for offset in range(0, size, BLOCK):
            blocks.put((path, offset))
    threads = [threading.Thread(target=_read, args=(blocks,), name="read-ahead", daemon=True) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    if wait:
        for thread in threads:
            thread.join()
    return threads


def _read(blocks: SimpleQueue) -> None:
    buffer = bytearray(BLOCK)
    while True:
        try:
            path, offset = blocks.get_nowait()
        except Empty:
            return
        try:
            with open(path, "rb", buffering=0) as file:
                file.seek(offset)
                file.readinto(buffer)
        except OSError:
            continue
