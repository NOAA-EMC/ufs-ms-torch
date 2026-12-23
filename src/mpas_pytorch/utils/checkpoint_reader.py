# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Read MPAS NetCDF files (grid, initial conditions, history) into tensors."""

import math
import os
import warnings
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Self, cast

import netCDF4 as nc
import numpy as np
import torch

from mpas_pytorch.constants import DTYPE
from mpas_pytorch.exceptions import MpasConfigError
from mpas_pytorch.precision import resolve_dtype

CONNECTIVITY_INDEX_VARS = frozenset(
    {
        "cellsOnEdge",
        "edgesOnCell",
        "verticesOnCell",
        "cellsOnCell",
        "verticesOnEdge",
        "edgesOnVertex",
        "cellsOnVertex",
        "edgesOnEdge",
        "advCellsForEdge",
        "kiteForCell",
        "nEdgesOnCell",
        "nEdgesOnEdge",
        "nAdvCellsForEdge",
    }
)


class CheckpointReader:
    """
    Context manager for reading MPAS checkpoint NetCDF files.

    Optionally transposes Fortran column-major arrays to row-major, and
    rejects missing or nonfinite values in the fields named for validation.

    Usage:
        with CheckpointReader('checkpoint.nc') as reader:
            data = reader.load_all()
    """

    def __init__(
        self,
        filepath: str,
        transpose: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = DTYPE,
    ):
        """
        Initialize checkpoint reader.

        Args:
            filepath: Path to NetCDF checkpoint file
            transpose: If True, transpose multi-dim arrays from column-major
                      to row-major. If False, preserve Fortran memory layout.
                      Default False to maintain exact ordering.
            device: Target device for loaded tensors. Defaults to CPU.

        Raises:
            FileNotFoundError: If checkpoint file does not exist
        """
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.filepath}")

        self.transpose = transpose
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.dtype = resolve_dtype(dtype)
        self._dataset: nc.Dataset | None = None

    def __enter__(self) -> Self:
        """Open NetCDF dataset."""
        self._dataset = nc.Dataset(self.filepath, "r")
        return self

    def __exit__(self, *args):
        """Close NetCDF dataset."""
        if self._dataset:
            self._dataset.close()
            self._dataset = None

    def _ensure_open(self) -> nc.Dataset:
        """Ensure dataset is open (for non-context usage)."""
        if self._dataset is None:
            raise RuntimeError(
                "Dataset not open. Use CheckpointReader as context manager:\n"
                "  with CheckpointReader(filepath) as reader:\n"
                "      data = reader.load_all()"
            )
        return self._dataset

    def _numpy_to_torch(
        self, data: np.ndarray, name: str, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """
        Convert NumPy array to PyTorch tensor with appropriate dtype.

        Args:
            data: NumPy array from NetCDF
            name: Variable name (for error reporting)

        Returns:
            PyTorch tensor with correct dtype
        """
        device = getattr(self, "device", torch.device("cpu"))

        # Determine target dtype
        if np.issubdtype(data.dtype, np.floating):
            # Allocate in the selected precision before device transfer (MPS
            # cannot allocate float64 even as an intermediate tensor).
            selected_dtype = (
                dtype if dtype is not None else getattr(self, "dtype", DTYPE)
            )
            tensor = torch.tensor(
                data, dtype=resolve_dtype(selected_dtype), device=device
            )
        elif np.issubdtype(data.dtype, np.integer):
            # Integer types
            if name in CONNECTIVITY_INDEX_VARS:
                tensor = torch.tensor(data, dtype=torch.int64, device=device)
            elif data.dtype == np.int32 or data.dtype.itemsize <= 4:
                tensor = torch.tensor(data, dtype=torch.int32, device=device)
            else:
                tensor = torch.tensor(data, dtype=torch.int64, device=device)
        else:
            # Fallback: preserve as-is and let PyTorch decide
            tensor = torch.from_numpy(data).to(device)

        # Optionally transpose multi-dimensional arrays
        # Fortran: column-major (dims stored as [nCells, nVertLevels])
        # PyTorch: row-major preference
        if self.transpose and tensor.ndim > 1:
            # Transpose ALL dimensions (reverse order)
            # e.g., (nCells, nVertLevels) -> (nVertLevels, nCells)
            perm = list(range(tensor.ndim - 1, -1, -1))
            tensor = tensor.permute(*perm).contiguous()

        return tensor

    @staticmethod
    def _is_string_dtype(dtype: np.dtype) -> bool:
        """Return True for NetCDF/string-like dtypes not representable as tensors."""
        kind = np.dtype(dtype).kind
        return kind in {"S", "U", "O", "V"}

    def load_all(
        self,
        dtype: torch.dtype | None = None,
        max_total_bytes: int | None = None,
        validated_fields: frozenset[str] = frozenset(),
        rows: Mapping[str, torch.Tensor] | None = None,
        names: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """
        Load all variables from checkpoint as PyTorch tensors.

        ``rows`` maps a dimension name (``nCells``) to the ascending zero-based rows to read along it: a
        variable with that dimension holds only those rows, in that order, read block by block.

        Args:
            dtype: Override dtype for floating-point variables (default: torch.float64)
            max_total_bytes: Maximum total bytes to load. If checkpoint exceeds this,
                             raises MemoryError. Default: None (no limit).

        Returns:
            Dictionary mapping variable names to tensors

        Raises:
            RuntimeError: If dataset is not open
            MemoryError: If max_total_bytes is set and checkpoint exceeds it
        """
        dataset = self._ensure_open()

        # Calculate total size before loading if memory limit is set
        if max_total_bytes is not None:
            total_bytes = sum(
                int(np.dtype(dataset.variables[name].dtype).itemsize)
                * int(dataset.variables[name].size)
                for name in dataset.variables
            )
            if total_bytes > max_total_bytes:
                raise MemoryError(
                    f"Checkpoint total size ({total_bytes / 1e9:.2f} GB) exceeds "
                    f"max_total_bytes ({max_total_bytes / 1e9:.2f} GB). "
                    f"Use load_variables() to load specific variables, or increase limit."
                )

        data = {}
        selected = {}
        for dimension, index in (rows or {}).items():
            index = np.asarray(torch.as_tensor(index, dtype=torch.int64))
            if index.ndim != 1 or (index.size and (index[0] < 0 or (np.diff(index) <= 0).any())):
                raise ValueError(f"rows of {dimension} must be ascending distinct indices")
            selected[dimension] = index
        wanted = [name for name in dataset.variables if names is None or name in names]
        read = _classic_rows(self.filepath, dataset, wanted, selected) if selected else {}
        for name in wanted:
            var = dataset.variables[name]
            axes = [axis for axis, dim in enumerate(var.dimensions) if dim in selected]
            if len(axes) > 1:
                raise ValueError(f"{name} has more than one selected dimension")
            if name in read:
                arr = read.pop(name)
            else:
                arr = _read_rows(var, axes[0], selected[var.dimensions[axes[0]]]) if axes else var[:]
            if name in validated_fields:
                self._validate_raw_array(arr, name, dtype=dtype)

            # Skip string metadata variables (e.g., netCDF char arrays).
            if self._is_string_dtype(arr.dtype):
                continue

            # Convert to tensor
            tensor = self._numpy_to_torch(arr, name, dtype=dtype)

            # Optional dtype override for float variables
            if dtype is not None and tensor.dtype.is_floating_point:
                tensor = tensor.to(dtype)

            data[name] = tensor

        return data

    def _validate_raw_array(
        self, data: np.ndarray, name: str, *, dtype: torch.dtype | None = None
    ) -> None:
        """Reject missing scientific inputs before tensor conversion erases masks."""
        if np.ma.getmaskarray(data).any() or (
            np.issubdtype(data.dtype, np.number)
            and not np.isfinite(np.asarray(data)).all()
        ):
            raise MpasConfigError(
                f"{self.filepath.name}: {name} contains missing or nonfinite values"
            )
        selected_dtype = dtype if dtype is not None else self.dtype
        if (
            resolve_dtype(selected_dtype) == torch.float32
            and np.issubdtype(data.dtype, np.floating)
            and np.any(np.abs(np.asarray(data)) > torch.finfo(torch.float32).max)
        ):
            raise MpasConfigError(
                f"{self.filepath.name}: {name} exceeds finite float32 range"
            )
        if (
            resolve_dtype(selected_dtype) == torch.float32
            and np.issubdtype(data.dtype, np.floating)
            and np.any(
                (np.abs(np.asarray(data)) > 0)
                & (np.abs(np.asarray(data)) < torch.finfo(torch.float32).tiny)
            )
        ):
            warnings.warn(
                f"{self.filepath.name}: {name} contains values below float32's normal range; "
                "accepted using native backend arithmetic (CPU may retain subnormals; "
                "MPS may flush them to zero). No cross-device exactness is claimed below this range.",
                RuntimeWarning,
                stacklevel=2,
            )

# Standalone functions for common operations


_CLASSIC_TYPES = {1: "i1", 2: "S1", 3: ">i2", 4: ">i4", 5: ">f4", 6: ">f8", 7: "u1", 8: ">u2", 9: ">u4", 10: ">i8",
                  11: ">u8"}
# Row reads in flight per process (_classic_rows): on a parallel file system several times faster than one at a time.
CLASSIC_READS_IN_FLIGHT = 16


def _classic_layout(path: Path) -> dict[str, tuple[int, tuple[str, ...], str]] | None:
    """{variable: (byte offset of its data, dimension names, big-endian dtype)} from the header of a classic-format
    netCDF file (CDF-1, CDF-2 or CDF-5), whose variables are stored contiguously and uncompressed; None for another
    format (netCDF-4/HDF5). A record variable's offset is that of its first record."""
    with open(path, "rb") as f:
        head = f.read(8)
        if head[:3] != b"CDF" or head[3] not in (1, 2, 5):
            return None
        version = head[3]
        f.seek(0)
        size = os.fstat(f.fileno()).st_size
        data = f.read(min(size, 1 << 20))
        wide = version == 5  # CDF-5: 64-bit counts
        pos = 4

        def need(n):
            nonlocal data
            while pos + n > len(data) and len(data) < size:
                f.seek(len(data))
                data += f.read(min(size - len(data), 1 << 20))

        def int32():
            nonlocal pos
            need(4)
            value = int.from_bytes(data[pos:pos + 4], "big", signed=True)
            pos += 4
            return value

        def count():  # NON_NEG: 32-bit, 64-bit in CDF-5
            nonlocal pos
            n = 8 if wide else 4
            need(n)
            value = int.from_bytes(data[pos:pos + n], "big", signed=True)
            pos += n
            return value

        def name():
            nonlocal pos
            n = count()
            need(n + 3)
            text = data[pos:pos + n].decode()
            pos += (n + 3) // 4 * 4
            return text

        def attributes():
            nonlocal pos
            int32()  # NC_ATTRIBUTE or ABSENT
            for _ in range(count()):
                name()
                kind = int32()
                n = count() * np.dtype(_CLASSIC_TYPES[kind]).itemsize
                need(n + 3)
                pos += (n + 3) // 4 * 4

        count()  # number of records
        int32()  # NC_DIMENSION or ABSENT
        dimensions = []
        for _ in range(count()):
            dimensions.append(name())
            count()
        attributes()
        int32()  # NC_VARIABLE or ABSENT
        layout = {}
        for _ in range(count()):
            variable = name()
            ids = [count() for _ in range(count())]
            attributes()
            kind = int32()
            count()  # vsize
            offset_bytes = 8 if version != 1 else 4  # OFFSET: 32-bit in CDF-1
            need(offset_bytes)
            begin = int.from_bytes(data[pos:pos + offset_bytes], "big", signed=True)
            pos += offset_bytes
            layout[variable] = (begin, tuple(dimensions[i] for i in ids), _CLASSIC_TYPES[kind])
        return layout


def _classic_rows(path: Path, dataset, names, selected: Mapping[str, np.ndarray]) -> dict[str, np.ma.MaskedArray]:
    """The row reads of ``load_all`` for the variables of a classic-format file that allow it, as ``_read_rows``
    returns them (same runs, values and netCDF4 masks), with ``CLASSIC_READS_IN_FLIGHT`` reads in flight: netCDF-C
    reads one request at a time, and a rank's rows of a large mesh are hundreds of requests per field, each waiting
    on the file system. A variable qualifies when its only selected dimension is the first one after leading
    dimensions of length 1 (one record) and it needs no scaling or valid-range masking; the others are read by
    ``_read_rows``. {} for a netCDF-4 file."""
    layout = _classic_layout(path)
    if layout is None:
        return {}
    plans = {}
    for name in names:
        var = dataset.variables[name]
        if name not in layout or var.dtype.kind not in "iuf" or {"scale_factor", "add_offset", "valid_min", "valid_max",
                                                                   "valid_range"} & set(var.ncattrs()):
            continue
        begin, dims, kind = layout[name]
        axes = [axis for axis, dim in enumerate(dims) if dim in selected]
        if len(axes) != 1 or any(var.shape[i] != 1 for i in range(axes[0])):
            continue
        axis, index = axes[0], selected[dims[axes[0]]]
        if index.size and index[-1] >= var.shape[axis]:
            raise ValueError(f"{name}: row {index[-1]} outside its {var.shape[axis]} rows")
        tail = var.shape[axis + 1:]
        row_bytes = np.dtype(kind).itemsize * math.prod(tail)
        gap = max(1, (1 << 20) // max(row_bytes, 1))  # the runs of _read_rows
        runs = np.split(index, np.flatnonzero(np.diff(index) > gap) + 1) if index.size else []
        plans[name] = (begin, kind, var.shape[:axis], tail, row_bytes, runs)
    if not plans:
        return {}
    from concurrent.futures import ThreadPoolExecutor

    descriptor = os.open(path, os.O_RDONLY)
    try:
        def read(job):
            name, k = job
            begin, kind, _, tail, row_bytes, runs = plans[name]
            run = runs[k]
            raw = os.pread(descriptor, int(run[-1] - run[0] + 1) * row_bytes, begin + int(run[0]) * row_bytes)
            return name, k, np.frombuffer(raw, dtype=kind).reshape(-1, *tail)[run - run[0]]

        parts = {name: [None] * len(plan[5]) for name, plan in plans.items()}
        with ThreadPoolExecutor(CLASSIC_READS_IN_FLIGHT) as pool:
            for name, k, value in pool.map(read, [(name, k) for name, plan in plans.items() for k in range(len(plan[5]))]):
                parts[name][k] = value
    finally:
        os.close(descriptor)
    out = {}
    for name, (_, kind, lead, tail, _, runs) in plans.items():
        var = dataset.variables[name]
        native = np.dtype(kind).newbyteorder("=")
        values = (np.concatenate(parts.pop(name)) if runs else np.zeros((0, *tail), dtype=kind)).astype(native)
        values = values.reshape(*lead, -1, *tail)
        out[name] = np.ma.MaskedArray(values, mask=_netcdf4_mask(var, values))
    return out


def _netcdf4_mask(var, values: np.ndarray) -> np.ndarray:
    """The mask netCDF4-python's automatic masking gives ``values`` of ``var`` (no scaling, no valid range): values
    equal to its ``missing_value`` or ``_FillValue``, else to the type's default fill value (not for bytes); NaN fill
    values mask NaNs."""
    attributes = set(var.ncattrs())
    fills = []
    if "missing_value" in attributes:
        fills += list(np.atleast_1d(var.getncattr("missing_value")))
    if "_FillValue" in attributes:
        fills.append(var.getncattr("_FillValue"))
    elif values.dtype.itemsize > 1:
        fills.append(nc.default_fillvals[values.dtype.str[1:]])
    mask = np.zeros(values.shape, dtype=bool)
    for fill in fills:
        fill = np.array(fill, dtype=values.dtype)
        mask |= np.isnan(values) if values.dtype.kind == "f" and np.isnan(fill) else values == fill
    return mask


def _read_rows(var, axis: int, index: np.ndarray, gap_bytes: int = 1 << 20):
    """``var[..., index, ...]`` along ``axis``, reading each run of wanted rows as one slice.

    Two runs join into one read when the rows between them hold less than ``gap_bytes`` of ``var``: one more request
    costs about as much as reading that many bytes. So a rank of a large mesh reads about its own rows; fixed blocks
    of 65,536 rows read far more on a large mesh, because a rank's rows touch many blocks."""
    if index.size and index[-1] >= var.shape[axis]:
        raise ValueError(f"{var.name}: row {index[-1]} outside its {var.shape[axis]} rows")
    row_bytes = np.dtype(var.dtype).itemsize * math.prod(n for i, n in enumerate(var.shape) if i != axis)
    gap = max(1, gap_bytes // max(row_bytes, 1))
    parts = []
    for run in np.split(index, np.flatnonzero(np.diff(index) > gap) + 1) if index.size else []:
        key = [slice(None)] * var.ndim
        key[axis] = slice(int(run[0]), int(run[-1]) + 1)
        parts.append(np.ma.take(var[tuple(key)], run - run[0], axis=axis))
    if not parts:
        shape = list(var.shape)
        shape[axis] = 0
        return np.ma.zeros(shape, dtype=var.dtype)
    return np.ma.concatenate(parts, axis=axis)


def load_checkpoint(
    filepath: str,
    transpose: bool = False,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_total_bytes: int | None = None,
    validated_fields: frozenset[str] = frozenset(),
    rows: Mapping[str, torch.Tensor] | None = None,
    names: Collection[str] | None = None,
) -> dict[str, Any]:
    """
    Load all variables from a checkpoint NetCDF file as torch tensors.

    Convenience function for one-shot loading without context manager.

    Args:
        filepath: Path to NetCDF checkpoint file
        transpose: If True, transpose multi-dim arrays from column-major to row-major
        device: Target device for loaded tensors. Defaults to CPU.
        dtype: Override dtype for floating-point variables (default: torch.float64)
        max_total_bytes: Maximum total bytes to load. If checkpoint exceeds this,
                         raises MemoryError. Default: None (no limit).

    Returns:
        Dictionary mapping variable names to PyTorch tensors

    Raises:
        MemoryError: If max_total_bytes is set and checkpoint exceeds it

    Example:
        data = load_checkpoint('checkpoint.nc')
        nCells = data['nCells'].item()
        zz = data['zz']  # Shape: (nCells, nVertLevels) or transposed
    """
    with CheckpointReader(
        filepath,
        transpose=transpose,
        device=device,
        dtype=resolve_dtype(dtype or DTYPE),
    ) as reader:
        return cast(
            dict[str, Any],
            reader.load_all(
                dtype=dtype,
                max_total_bytes=max_total_bytes,
                validated_fields=validated_fields,
                rows=rows,
                names=names,
            ),
        )


# One reader process of ``read_at_points``: the variables argv[2:] of the file argv[1] at the points on stdin, as
# float32 rows on stdout.
_POINT_READER = """
import sys
import numpy as np
from netCDF4 import Dataset
points = np.frombuffer(sys.stdin.buffer.read(), dtype=np.int64)
with Dataset(sys.argv[1]) as ds:
    ds.set_auto_maskandscale(False)
    for name in sys.argv[2:]:
        field = np.asarray(ds[name][0], dtype=np.float32)
        sys.stdout.buffer.write(field.reshape(field.shape[0], -1)[:, points].tobytes())
"""


def read_at_points(path: str | Path, names: Sequence[str], points: np.ndarray, readers: int = 4) -> list[np.ndarray]:
    """The first time level of each variable ``[time, level, ...]`` of ``path`` at the flat horizontal ``points``:
    float32 ``[level, point]``. ``readers`` processes share the variables: HDF5 decompresses a variable on one core,
    and netCDF is not thread-safe. They import only NumPy and netCDF4."""
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    flat = np.asarray(points, dtype=np.int64).tobytes()

    def read(first: int) -> np.ndarray:
        mine = names[first::readers]
        done = subprocess.run([sys.executable, "-c", _POINT_READER, str(path), *mine], input=flat, capture_output=True)
        if done.returncode:
            raise RuntimeError(f"{path}: reading {', '.join(mine)} failed: {done.stderr.decode(errors='replace')}")
        return np.frombuffer(done.stdout, dtype=np.float32).reshape(len(mine), -1, len(points))

    readers = min(readers, len(names))
    with ThreadPoolExecutor(readers) as pool:
        parts = list(pool.map(read, range(readers)))
    return [parts[i % readers][i // readers] for i in range(len(names))]
