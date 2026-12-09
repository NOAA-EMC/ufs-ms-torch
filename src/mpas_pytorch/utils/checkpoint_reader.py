# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Read MPAS NetCDF files (grid, initial conditions, history) into tensors."""

import warnings
from collections.abc import Collection, Mapping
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
        for name in dataset.variables:
            if names is not None and name not in names:
                continue
            var = dataset.variables[name]
            axes = [axis for axis, dim in enumerate(var.dimensions) if dim in selected]
            if len(axes) > 1:
                raise ValueError(f"{name} has more than one selected dimension")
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


def _read_rows(var, axis: int, index: np.ndarray, block: int = 1 << 16):
    """``var[..., index, ...]`` along ``axis``, reading only the blocks of ``block`` rows that hold an index."""
    if index.size and index[-1] >= var.shape[axis]:
        raise ValueError(f"{var.name}: row {index[-1]} outside its {var.shape[axis]} rows")
    parts = []
    for first in np.unique(index // block) * block:
        key = [slice(None)] * var.ndim
        key[axis] = slice(first, min(first + block, var.shape[axis]))
        wanted = index[(index >= first) & (index < first + block)] - first
        parts.append(np.ma.take(var[tuple(key)], wanted, axis=axis))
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
