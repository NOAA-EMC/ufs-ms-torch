# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Forecast driver: the operational runtime profile, ``run_forecast`` and its NetCDF output streams.

Command line (the ccpp packages and the coupling worktree on PYTHONPATH, see README)::

    python -m ufs_mpas_ccpp.forecast RUN_DIR OUT_DIR --hours 6 [--output-hours 1] [--device cuda]

``RUN_DIR`` is an MPAS-in-UFS runtime folder (see ``native_case``); a saved case file (``.pt``)
with the native state, mesh, configuration and cycle arguments also works. Every
``--output-hours`` the driver writes files into OUT_DIR, named by valid time:
- ``history.<valid>.nc``: the prognostic state, i.e. the dycore prognostics (``u``, ``w``, ``rw``,
  ``theta_m``, ``rho_zz``, ``scalars``) and every floating surface/land field of ``Sfcprop``;
- ``diag.<valid>.nc``: accumulated precipitation (forecast total ``totprcp``, ``cnvprcp`` and the
  fhzero bucket ``totprcpb``, ``cnvprcpb``, in m), ``t2m``, ``q2m``, ``u10m``, ``v10m``, surface
  pressure (Pa), OLR (``topflw_upfxc``, W m-2, from the last longwave call) and precipitable water
  (kg m-2, vapour mass of the physics column), plus grid-mean snow water equivalent
  (kg m-2) and snow depth (m). Snow stocks do not diagnose snowfall.
  Screen-level fields include source-owned 2 metre dewpoint (``dpt2m``, K).
  Mean sea-level pressure (Pa) uses unfiltered Shuell reduction of the current native lowest layer.
Every six forecast hours, diagnostics carry Z/T/U/V/q on 925/850/700/500/300/250/200/100/50 hPa.
These use current native pressure and sea-level height, with explicit unavailable-level masks.
``--no-history`` omits the full-state stream. Diagnostics include native cell IDs, coordinates and units.
Each file holds the rows a rank owns in ascending global cell and edge ID, whatever the owned order of the run
in memory: on one rank that is the MPAS mesh order, and distributed files also carry ``global_cell_id`` and
``global_edge_id``.
Values retain the state's working dtype (float64 or float32). The fields are staged to host memory
(pinned on CUDA, stream-ordered copies) and one background thread writes the files, so the next
interval runs while the previous one is written; the driver waits for the writer at the end and
re-raises its error (at the next output time, at the end, or attached to the driver's own error).
Files become visible only after a complete write. The driver refuses to overwrite an existing output
name and checks the planned names before cold initialization, on every distributed rank.
When the command ends, each rank writes ``run-<start UTC>.json`` into its output folder: the command, options,
package versions, device, rank, status, wall time and peak host (and CUDA) memory, and for each output time the
wall time since the start of the forecast call (after a device synchronization) and the CUDA peak so far. Rank 0
also prints one line per output time.

``operational_profile`` sets the runtime switches of a forecast: observers off, the shortwave
daylit bound of the run, step graphs on (CUDA graphs on GPU, the eager emulator on CPU; one
``StepGraphRunner`` for the whole forecast, so each step variant records once), no column chunk (every
scheme full batch over the owned columns, radiation included), and the exact compile policy
(whole-scheme compile off by default; on CPU float64 compiled equals eager bitwise). Overflowed compaction buffers rerun one rung up (``on_overflow="rerun"``).
With step graphs disabled, global and CPU-partitioned forecasts retain native-five phases across output times.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt_
import hashlib
import io
import json
import queue
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices
from mpas_pytorch.utils.atomic_output import atomic_output
from ufs_physics_common import compile_policy

from . import cycle, runtime_policy
from .precision import move_tree, prepare_case
from .dynamics import native_boundary_supported
from .cycle import (CoupledCycleState, initialize_cold_cycle, mark_cold_boundary, run_coupled_interval,
    start_native_coupled_phase, advance_native_coupled_phase,
    _native_coupled_output_fields)
from .radiation import sw_daylit_bound
from .step_graphs import StepGraphRunner, flatten_state

GRAVITY = 9.80665  # GFS con_g
SURFACE_SNOW = {
    "snow_water_equivalent": ("kg m-2", "surface_snow_amount", "Grid-cell mean surface snow water equivalent"),
    "snow_depth": ("m", "surface_snow_thickness", "Grid-cell mean surface snow depth"),
}
SCREEN_FIELDS = {
    "t2m": ("K", "air_temperature", "2 metre air temperature"),
    "q2m": ("kg kg-1", "specific_humidity", "2 metre specific humidity"),
    "dpt2m": ("K", "dew_point_temperature", "2 metre dewpoint temperature"),
}
SEA_LEVEL_PRESSURE = {
    "mean_sea_level_pressure": ("Pa", "air_pressure_at_mean_sea_level", "Unfiltered Shuell mean sea-level pressure"),
}
DIAGNOSTIC_UNITS = {
    "totprcp": "m", "cnvprcp": "m", "totprcpb": "m", "cnvprcpb": "m",
    "u10m": "m s-1", "v10m": "m s-1", "topflw_upfxc": "W m-2",
    "surface_pressure": "Pa", "precipitable_water": "kg m-2",
    **{name: metadata[0] for name, metadata in SCREEN_FIELDS.items()},
    **{name: metadata[0] for name, metadata in SURFACE_SNOW.items()},
    **{name: metadata[0] for name, metadata in SEA_LEVEL_PRESSURE.items()},
}
SURFACE_FLUXES = {
    "dswrf": "surface_downwelling_shortwave_flux_in_air",
    "uswrf": "surface_upwelling_shortwave_flux_in_air",
    "dlwrf": "surface_downwelling_longwave_flux_in_air",
    "ulwrf": "surface_upwelling_longwave_flux_in_air",
    "shtfl": "surface_upward_sensible_heat_flux",
    "lhtfl": "surface_upward_latent_heat_flux",
}
SURFACE_FLUX_SPEC = ",".join(SURFACE_FLUXES)
SURFACE_FLUX_SECONDS = 3600
PRESSURE_LEVEL_SECONDS = 21600
PRESSURE_LEVELS = (92500., 85000., 70000., 50000., 30000., 25000., 20000., 10000., 5000.)
PRESSURE_LEVEL_SPEC = ",".join(str(int(level)) for level in PRESSURE_LEVELS)
_LEGACY_PRESSURE_LEVELS = (85000., 50000., 25000.)
PRESSURE_LEVEL_MISSING = -9999.
PRESSURE_LEVEL_UNITS = {
    "geopotential_height": "m", "air_temperature": "K", "eastward_wind": "m s-1",
    "northward_wind": "m s-1", "specific_humidity": "kg kg-1",
}
PRESSURE_LEVEL_FIELDS = frozenset(PRESSURE_LEVEL_UNITS) | {"pressure_level", "pressure_level_valid"}
IDENTITY_KEYS = frozenset({"input_sha256", "mesh_sha256", "config_sha256", "mesh_name"})
# The HDF5 library under netCDF4 is not thread-safe (concurrent files crash it): the stream writer thread
# and the driver's reads take this lock. The schemes read their NetCDF tables at their first call (step 1),
# before the first output, and nothing else in the forecast loop opens NetCDF.
_NETCDF_LOCK = threading.Lock()


def retarget(obj: Any, device: torch.device, memo: dict | None = None) -> Any:
    """``obj`` (a case or any nested part of it) with every tensor on ``device``; aliases kept."""
    return move_tree(obj, device=device, memo=memo)


def _storages(obj: Any, found: set[int] | None = None, seen: set[int] | None = None) -> set[int]:
    """Storage addresses of every tensor in ``obj`` (nested mappings, sequences and dataclasses)."""
    found = set() if found is None else found
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return found
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        found.add(obj.untyped_storage().data_ptr())
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            _storages(getattr(obj, field.name), found, seen)
    elif isinstance(obj, Mapping):
        for value in obj.values():
            _storages(value, found, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _storages(value, found, seen)
    return found


def operational_profile(state: CoupledCycleState, *, duration_seconds: int, arguments: Mapping[str, Any],
                        scheme_compile: bool | Iterable[str] = False) -> dict[str, Any]:
    """Set the forecast's runtime switches (module docstring); return the previous values."""
    share = sw_daylit_bound(state, duration_seconds=duration_seconds, **arguments)
    return {
        "cycle_observers": runtime_policy.set_cycle_observers(False),
        "step_graphs": runtime_policy.set_step_graphs(True),
        "sw_daylit_fraction": runtime_policy.set_sw_daylit_fraction(share),
        "scheme_compile": runtime_policy.set_scheme_compile(scheme_compile),
        "column_chunk": runtime_policy.set_column_chunk(None),  # every scheme full batch, radiation included
    }


def _initial_date(arguments: Mapping[str, Any]) -> dt_.datetime:
    # NCEP idat: year, month, day, time zone, hour, minute, second, millisecond (host output metadata)
    year, month, day, _zone, hour, minute, second, _ms = (int(v) for v in arguments["initial_date"].tolist())
    return dt_.datetime(year, month, day, hour, minute, second)


def history_fields(state: CoupledCycleState) -> dict[str, torch.Tensor]:
    native = state.native_state
    fields = {name: native[name] for name in ("u", "w", "rw", "theta_m", "rho_zz", "scalars")}
    sfcprop = state.prefix.sfcprop
    for field in dataclasses.fields(sfcprop):
        value = getattr(sfcprop, field.name)
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            fields[f"sfc_{field.name}"] = value
    return fields


def diagnostic_fields(state: CoupledCycleState) -> dict[str, torch.Tensor]:
    intdiag, sfcprop, statein = state.prefix.carry.intdiag, state.prefix.sfcprop, state.statein
    ncol = statein.prsi.shape[0]
    with torch.no_grad():
        layer_mass = (statein.prsi[:, :-1] - statein.prsi[:, 1:]) / GRAVITY
        precipitable_water = (statein.qgrs[:, :, 0] * layer_mass).sum(dim=1)
    return {
        **{name: intdiag[name] for name in ("totprcp", "cnvprcp", "totprcpb", "cnvprcpb", "u10m", "v10m",
                                            "topflw_upfxc")},
        "t2m": sfcprop.t2m, "q2m": sfcprop.q2m,
        "surface_pressure": state.native_state["surface_pressure"][:ncol],
        "precipitable_water": precipitable_water,
        **surface_snow_fields(state),
        **surface_dewpoint_fields(state),
        **sea_level_pressure_fields(state),
    }


def sea_level_pressure_fields(state: CoupledCycleState) -> dict[str, torch.Tensor]:
    """Unfiltered UPP NGMSLP, using current native lowest-layer temperature and vapour.

    UPP upp_v8.2.0/NGMSLP.f and params.F define the reduction constants.
    Native zgrid is absolute height, not the physics column's AGL coordinate.
    As in INITPOST_GFS_NETCDF_PARA, heights stay unchanged; con_g sets FIS.
    The native temperature lives at the geometric layer midpoint.
    """
    native, n = state.native_state, state.statein.prsi.shape[0]
    theta, exner, scalars, z, ps = (native[name] for name in
        ("theta", "exner", "scalars", "zgrid", "surface_pressure"))
    if (n < 1 or theta.ndim != 2 or theta.shape[0] < n or theta.shape[1] < 1
        or exner.shape != theta.shape or scalars.ndim != 3 or scalars.shape[:2] != theta.shape
        or scalars.shape[2] < 1 or z.shape != (theta.shape[0], theta.shape[1] + 1)
        or ps.shape != (theta.shape[0],)):
        raise ValueError("sea-level pressure native extent differs")
    theta, exner, vapor = theta[:n, 0], exner[:n, 0], scalars[:n, 0, 0]
    zsfc, zmid, ps = z[:n, 0], .5 * (z[:n, 0] + z[:n, 1]), ps[:n]
    torch_compat.assert_async((torch.isfinite(theta) & (theta > 0.) & torch.isfinite(exner) & (exner > 0.)
        & torch.isfinite(vapor) & (vapor >= 0.) & torch.isfinite(ps) & (ps > 0.)
        & torch.isfinite(zsfc) & torch.isfinite(zmid) & (zmid > zsfc)).all(),
        "sea-level pressure invalid native operand")
    q = vapor / (1. + vapor)
    tvrt = theta * exner * (1. + .608 * q)
    rd, g, gamma = 287.04, 9.81, .0065
    gi = 1. / g
    taucr, const = rd * gi * 290.66, .005 * g / rd
    tausfc = (tvrt + (zmid - zsfc) * gamma) * rd * gi
    tausl = (tvrt + zmid * gamma) * rd * gi
    delta = tausfc - taucr
    corrected = torch.where(tausfc <= taucr, taucr, taucr - const * delta * delta)
    tausl = torch.where(tausl > taucr, corrected, tausl)
    tauavg = .5 * (tausl + tausfc)
    torch_compat.assert_async((torch.isfinite(tauavg) & (tauavg > 0.)).all(), "sea-level pressure invalid reduction")
    pressure = torch.where((zsfc * GRAVITY).abs() > 1., ps * torch.exp(zsfc / tauavg), ps)
    torch_compat.assert_async((torch.isfinite(pressure) & (pressure > 0.)).all(), "sea-level pressure invalid result")
    return {"mean_sea_level_pressure": pressure}


def _sea_level_pressure_metadata():
    units, standard, long_name = SEA_LEVEL_PRESSURE["mean_sea_level_pressure"]
    return dict(units=units, standard_name=standard, long_name=long_name,
                pressure_reduction="unfiltered Shuell", coordinates="latitude longitude",
                cell_methods="area: mean time: point")


def surface_dewpoint_fields(state: CoupledCycleState) -> dict[str, torch.Tensor]:
    """Read the surface post's final dewpoint; do not infer it from a later atmospheric state."""
    value = state.prefix.carry.intdiag["dpt2m"]
    if value.shape != (state.statein.prsi.shape[0],):
        raise ValueError("surface dewpoint extent differs")
    torch_compat.assert_async((torch.isfinite(value) & (value > 0.)).all(), "surface dewpoint invalid")
    return {"dpt2m": value}


def _screen_level_metadata(name):
    units, standard, long_name = SCREEN_FIELDS[name]
    return dict(units=units, standard_name=standard, long_name=long_name,
                coordinates="latitude longitude", height=2., height_units="m", cell_methods="area: mean time: point")


def surface_snow_fields(state: CoupledCycleState) -> dict[str, torch.Tensor]:
    """Read the source grid composites of snow (no second sum over land, ice and layers).

    weasd is mm liquid water (numerically kg m-2); snowd is mm physical depth.
    The surface composite already includes tile fractions and excludes canopy.
    """
    surface = state.prefix.sfcprop
    for name in ("weasd", "snowd"):
        value = getattr(surface, name)
        if value.shape != (state.statein.prsi.shape[0],):
            raise ValueError(f"surface snow extent differs: {name}")
        torch_compat.assert_async(torch.isfinite(value).all(), f"surface snow nonfinite: {name}")
        torch_compat.assert_async((value >= 0.).all(), f"surface snow negative: {name}")
    return {"snow_water_equivalent": surface.weasd, "snow_depth": surface.snowd / 1000.}


def _surface_snow_metadata(name):
    units, standard, long_name = SURFACE_SNOW[name]
    return dict(units=units, standard_name=standard, long_name=long_name,
                coordinates="latitude longitude", cell_methods="area: mean time: point")


def _surface_flux_interval(arguments, interval):
    """Admit aligned one-hour source integrals; an incomplete radiation bucket is refused."""
    dt = arguments["config"]["config_dt"]
    seconds = SURFACE_FLUX_SECONDS
    reset, clock, radiation = (arguments[name] for name in ("radiation_reset", "clock_control", "radiation_config"))
    if (seconds % dt or seconds // dt <= 1 or interval % seconds
        or any(reset[name] != seconds for name in ("fhswr", "fhlwr"))
        or reset["fhzero"] != 1. or reset["dtp"] != dt or reset["nszero"] != seconds // dt
        or any(clock[name] != seconds // dt for name in ("nsswr", "nslwr")) or clock["nhfrad"] != 0
        or radiation.fhswr != seconds or radiation.fhlwr != seconds or radiation.dtf != dt
        or not radiation.lssav or not arguments["prefix_control"].radiation.lssav
        or arguments["prefix_control"].radiation.dtf != dt
        or not arguments["physics_arguments"]["pbl_control"]["lssav"]):
        return None
    return seconds


def surface_flux_fields(state: CoupledCycleState) -> dict[str, torch.Tensor]:
    """Read source-owned hourly integrals without changing model or restart state.

    fluxr slots 4/3 contain SW down/up with the source's full-interval cosine
    weighting. LW and turbulent integrals include every physics timestep.
    """
    diag = state.prefix.carry.intdiag
    torch_compat.assert_async((state.sec > 0.) & (torch.remainder(state.sec, SURFACE_FLUX_SECONDS) == 0.),
                        "surface flux requires a complete hourly bucket")
    values = {"dswrf": diag["fluxr"][:, 3], "uswrf": diag["fluxr"][:, 2],
              "dlwrf": diag["dlwsfc"], "ulwrf": diag["ulwsfc"],
              "shtfl": diag["dtsfc"], "lhtfl": diag["dqsfc"]}
    for name, value in values.items():
        if value.shape != (state.statein.prsi.shape[0],):
            raise ValueError(f"surface flux extent differs: {name}")
        torch_compat.assert_async(torch.isfinite(value).all(), f"surface flux nonfinite: {name}")
        if name not in ("shtfl", "lhtfl"):
            torch_compat.assert_async((value >= 0.).all(), f"surface radiation flux negative: {name}")
    return {name: value / SURFACE_FLUX_SECONDS for name, value in values.items()}


def _surface_flux_metadata(name, attributes):
    end = dt_.datetime.fromisoformat(attributes["valid_time"])
    return dict(units="W m-2", standard_name=SURFACE_FLUXES[name], coordinates="latitude longitude",
                cell_methods="time: mean", averaging_start=(end - dt_.timedelta(seconds=SURFACE_FLUX_SECONDS)).isoformat(),
                averaging_end=end.isoformat())


def pressure_level_fields(native: Mapping[str, torch.Tensor], *, n_cells: int) -> dict[str, torch.Tensor]:
    """Interpolate the current native state in log pressure, without extrapolation.

    Heights use absolute native zgrid, not the physics column's above-ground height.
    Pressure uses the current perturbation plus base, not entry physics pressure.
    Winds are the native earth-relative reconstruction. Humidity is gas-specific.
    Each supported target requires one unique crossing; a target crossed more
    than once is unavailable. Unrelated inversions do not invalidate a local
    bracket or justify sorting the native column.
    Missing levels retain an explicit mask and a finite NetCDF fill value.
    """
    pressure = native["pressure_base"][:n_cells] + native["pressure_p"][:n_cells]
    if type(n_cells) is not int or n_cells < 1 or pressure.ndim != 2 or pressure.shape[0] != n_cells or pressure.shape[1] < 2:
        raise ValueError("pressure-level output requires nonempty native columns and two layers")
    shape = pressure.shape
    heights = native["zgrid"][:n_cells]
    if heights.shape != (n_cells, shape[1] + 1):
        raise ValueError("pressure-level height extent differs")
    vapor = native["scalars"][:n_cells, :, 0]
    fields = dict(geopotential_height=.5 * (heights[:, :-1] + heights[:, 1:]),
        air_temperature=native["theta"][:n_cells] * native["exner"][:n_cells],
        eastward_wind=native["uReconstructZonal"][:n_cells],
        northward_wind=native["uReconstructMeridional"][:n_cells],
        specific_humidity=vapor / (1. + vapor))
    for name, value in fields.items():
        if value.shape != shape or value.dtype != pressure.dtype or value.device != pressure.device:
            raise ValueError(f"pressure-level operand differs: {name}")
        torch_compat.assert_async(torch.isfinite(value).all(), f"pressure-level nonfinite {name}")
    surface = native["surface_pressure"][:n_cells, None]
    torch_compat.assert_async((torch.isfinite(pressure) & (pressure > 0.)).all()
        & (pressure[:, 0] > pressure[:, -1]).all(), "pressure-level invalid pressure range")
    torch_compat.assert_async(torch.isfinite(heights).all() & (heights[:, 1:] > heights[:, :-1]).all(),
                        "pressure-level invalid native height")
    torch_compat.assert_async((fields["air_temperature"] > 0.).all() & (vapor >= 0.).all()
        & torch.isfinite(surface).all() & (surface > 0.).all(), "pressure-level invalid physical operands")
    targets = pressure.new_tensor(PRESSURE_LEVELS)
    valid = ((targets <= pressure[:, :1]) & (targets >= pressure[:, -1:]) & (targets <= surface))
    exact = pressure[:, :, None] == targets
    below, above = pressure[:, :-1, None], pressure[:, 1:, None]
    crossing = ((below > targets) & (above < targets)) | ((below < targets) & (above > targets))
    # Count exact nodes once, not once per adjoining segment. Plateaus and
    # folded target surfaces are ambiguous and must not select an arbitrary root:
    # such a target is unavailable, as below ground. A near-surface pressure
    # inversion of the model (large steps over a thin lowest layer) makes them.
    count = exact.sum(dim=1) + crossing.sum(dim=1)
    torch_compat.assert_async((~valid | (count >= 1)).all(), "pressure-level target without a crossing")
    valid = valid & (count == 1)
    node = exact.to(torch.int64).argmax(dim=1)
    lower = torch.where(exact.any(dim=1), (node - 1).clamp(0, shape[1] - 2),
                        crossing.to(torch.int64).argmax(dim=1))
    upper = lower + 1
    logp = torch.log(pressure / 100000.)
    logtarget = torch.log(targets / 100000.)[None, :].expand(n_cells, -1)
    lowp, highp = logp.gather(1, lower), logp.gather(1, upper)
    torch_compat.assert_async((~valid | (lowp > highp)).all(), "pressure-level invalid target bracket")
    denominator = torch.where(valid, highp - lowp, -torch.ones_like(lowp))
    weight = (logtarget - lowp) / denominator
    result = {"pressure_level": targets, "pressure_level_valid": valid.to(torch.uint8)}
    for name, value in fields.items():
        low, high = value.gather(1, lower), value.gather(1, upper)
        result[name] = torch.where(valid, low + weight * (high - low), PRESSURE_LEVEL_MISSING)
    return result


def _pressure_level_metadata(name):
    if name in PRESSURE_LEVEL_UNITS:
        return {"units": PRESSURE_LEVEL_UNITS[name], "standard_name": name,
                "coordinates": "pressure_level latitude longitude", "ancillary_variables": "pressure_level_valid",
                "_FillValue": PRESSURE_LEVEL_MISSING}
    if name == "pressure_level":
        return {"units": "Pa", "standard_name": "air_pressure", "axis": "Z", "positive": "down"}
    return {"units": "1", "coordinates": "pressure_level latitude longitude",
            "flag_values": (0, 1), "flag_meanings": "unavailable valid"}


@dataclasses.dataclass(frozen=True)
class OutputOrder:
    """The owned rows a rank writes, in ascending global ID (``output_order``, built once at setup).

    ``cells`` and ``edges`` index the owned cell and edge rows; ``cell_ids`` and ``edge_ids`` are their 1-based
    global IDs in that order. ``labeled`` files (distributed runs) also carry the IDs as variables.
    """

    cells: torch.Tensor
    edges: torch.Tensor
    cell_ids: torch.Tensor
    edge_ids: torch.Tensor
    labeled: bool


def output_order(partition, *, labeled: bool = True, device: torch.device | str | None = None) -> OutputOrder | None:
    """The output row order of ``partition`` (None for an unpartitioned run, whose rows are already in mesh order).

    Host setup, once per forecast: the owned rows sorted by global ID, so every file is in global-ID order and one
    rank writes the MPAS mesh order. ``device`` places the row indices beside the fields they gather."""
    if partition is None:
        return None
    cells = partition.cells.global_ids[:partition.cells.owned_count]
    edges = partition.edges.global_ids[:partition.edges.owned_count]
    cell_rows, edge_rows = torch.argsort(cells), torch.argsort(edges)
    return OutputOrder(cell_rows.to(device), edge_rows.to(device), cells[cell_rows] + 1, edges[edge_rows] + 1,
                       labeled)


def output_fields(fields: Mapping[str, torch.Tensor], order: OutputOrder | None, *, n_cells: int | None = None,
                  n_edges: int | None = None) -> dict[str, torch.Tensor]:
    """The owned rows of ``fields`` in ascending global ID (``output_order``); without an order the first
    ``n_cells`` cell and ``n_edges`` edge rows (the padding row stays out). Labeled files also get the global IDs."""
    def rows(name, value):
        if not value.ndim or name == "pressure_level":
            return value
        if order is None:
            return value[:n_edges if name == "u" else n_cells]
        return value[order.edges if name == "u" else order.cells]

    out = {name: rows(name, value) for name, value in fields.items()}
    if order is not None and order.labeled:
        out.setdefault("global_cell_id", order.cell_ids)
        if "u" in fields:
            out.setdefault("global_edge_id", order.edge_ids)
    return out


def write_stream(path: Path, fields: Mapping[str, torch.Tensor], *, attributes: Mapping[str, Any]) -> None:
    """Write explicit native cell, edge, vertical and pressure-level axes."""
    import netCDF4

    with _NETCDF_LOCK, atomic_output(path, clobber=False) as temporary, netCDF4.Dataset(temporary, "w") as out:
        for key, value in attributes.items():
            out.setncattr(key, value)
        for name in ("nCells", "nEdges", "nVertLevels"):
            if name in attributes:
                out.createDimension(name, int(attributes[name]))
        if "nVertLevels" in attributes:
            out.createDimension("nVertLevelsP1", int(attributes["nVertLevels"]) + 1)
        for name, tensor in fields.items():
            if tensor.is_floating_point():
                torch_compat.assert_async(torch.isfinite(tensor).all(), f"{name}: nonfinite forecast output")
            if name in SURFACE_SNOW:
                torch_compat.assert_async((tensor >= 0.).all(), f"surface snow negative: {name}")
            if name == "dpt2m":
                torch_compat.assert_async((tensor > 0.).all(), "surface dewpoint invalid")
            if name in SEA_LEVEL_PRESSURE:
                torch_compat.assert_async((tensor > 0.).all(), "sea-level pressure invalid")
            array = tensor.cpu().numpy()  # host output boundary (no-grad forecast state)
            if name == "pressure_level":
                dims = ["pressure_level"]
            elif name in PRESSURE_LEVEL_FIELDS:
                dims = ["nCells", "pressure_level"]
            elif name in DIAGNOSTIC_UNITS or name in SURFACE_FLUXES:
                array = array.reshape(-1)
                dims = ["nCells"]
            else:
                first = "nEdges" if name in ("u", "global_edge_id") else "nCells"
                dims = [first] if array.ndim else []
                if name in ("u", "theta_m", "rho_zz", "scalars"):
                    dims += ["nVertLevels"]
                elif name in ("w", "rw"):
                    dims += ["nVertLevelsP1"]
                dims += [f"{name}_dim{axis}" for axis in range(len(dims), array.ndim)]
            for dim, size in zip(dims, array.shape):
                if dim not in out.dimensions:
                    out.createDimension(dim, size)
                if len(out.dimensions[dim]) != size:
                    raise ValueError(f"{name}: {dim} has {size} rows, expected {len(out.dimensions[dim])}")
            metadata = _pressure_level_metadata(name) if name in PRESSURE_LEVEL_FIELDS else {}
            fill = {"fill_value": metadata.pop("_FillValue")} if "_FillValue" in metadata else {}
            variable = out.createVariable(name, array.dtype, tuple(dims), **fill)
            for key, value in metadata.items():
                variable.setncattr(key, value)
            if name in SURFACE_FLUXES:
                variable.setncatts(_surface_flux_metadata(name, attributes))
            if name in DIAGNOSTIC_UNITS:
                variable.units = DIAGNOSTIC_UNITS[name]
                variable.coordinates = "latitude longitude"
                if name in SURFACE_SNOW:
                    variable.setncatts(_surface_snow_metadata(name))
                if name in SCREEN_FIELDS:
                    variable.setncatts(_screen_level_metadata(name))
                if name in SEA_LEVEL_PRESSURE:
                    variable.setncatts(_sea_level_pressure_metadata())
                if name in ("totprcp", "cnvprcp", "totprcpb", "cnvprcpb"):
                    variable.cell_methods = "time: sum"
                    variable.accumulation_start = attributes[
                        "bucket_start_time" if name.endswith("b") else "initial_time"]
                    variable.accumulation_end = attributes["valid_time"]
            elif name in ("latitude", "longitude"):
                variable.units = "degrees_north" if name == "latitude" else "degrees_east"
                variable.standard_name = name
            elif name in ("global_cell_id", "global_edge_id"):
                variable.units = "1"
            variable[...] = array


def _reuse_stream(path: Path, fields: Mapping[str, torch.Tensor], *, attributes: Mapping[str, Any]) -> None:
    """Replay an incomplete attempt without replacing any previously closed product."""
    import netCDF4

    if not (path.exists() or path.is_symlink()):
        write_stream(path, fields, attributes=attributes)
        return
    with _NETCDF_LOCK, netCDF4.Dataset(path) as data:
        if data.__dict__ != dict(attributes) or set(data.variables) != set(fields):
            raise ValueError(f"existing forecast product differs: {path}")
        for name, expected in fields.items():
            expected = expected.reshape(-1) if name in DIAGNOSTIC_UNITS or name in SURFACE_FLUXES else expected
            actual = torch.from_numpy(data[name][...].filled().copy())
            if (actual.dtype != expected.dtype or actual.shape != expected.shape
                or not torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))):
                raise ValueError(f"existing forecast product differs: {path}: {name}")


def _stream_attributes(common: Mapping[str, Any], elapsed: int, bucket_seconds: int) -> dict[str, Any]:
    start = dt_.datetime.fromisoformat(common["initial_time"])
    return {**common, "forecast_seconds": elapsed,
            "valid_time": (start + dt_.timedelta(seconds=elapsed)).isoformat(),
            "bucket_start_time": (start + dt_.timedelta(
                seconds=((elapsed - 1) // bucket_seconds) * bucket_seconds)).isoformat()}


def _diagnostic_product(state, *, arguments, sizes, order=None, elapsed=None, flux_seconds=None):
    fields = diagnostic_fields(state)
    if flux_seconds is not None:
        if flux_seconds != SURFACE_FLUX_SECONDS:
            raise ValueError("surface flux interval differs")
        fields.update(surface_flux_fields(state))
    if elapsed is not None and elapsed % PRESSURE_LEVEL_SECONDS == 0:
        fields.update(pressure_level_fields(state.native_state, n_cells=sizes["nCells"]))
    fields.update(global_cell_id=arguments["global_ids"], latitude=arguments["grid"].xlat_d,
                  longitude=arguments["grid"].xlon_d)
    diagnostics = output_fields(fields, order, n_cells=sizes["nCells"], n_edges=sizes["nEdges"])
    latitude = diagnostics["latitude"]
    torch_compat.assert_async((latitude.abs() <= 90 * (1 + torch.finfo(torch.float32).eps)).all(),
                        "latitude exceeds input-coordinate roundoff")
    diagnostics["latitude"] = latitude.clamp(-90, 90)  # Float32 IC radians can round the poles beyond +/-90 degrees.
    return diagnostics


def _cycle_products(output_dir: Path, *, attributes: Mapping[str, Any], total_seconds: int,
                    interval_seconds: int, bucket_seconds: int, allow_later: bool = False) -> list[dict[str, Any]]:
    """Inspect closed native diagnostics at the host I/O boundary before publication."""
    import netCDF4

    if not IDENTITY_KEYS <= attributes.keys():
        raise ValueError("forecast product lacks native input/mesh/config identities")
    pressure_interval = attributes.get("pressure_level_interval_seconds")
    if pressure_interval is not None and pressure_interval != PRESSURE_LEVEL_SECONDS:
        raise ValueError("forecast pressure-level interval differs")
    level_spec = attributes.get("pressure_levels_pa")
    if level_spec is not None and (level_spec != PRESSURE_LEVEL_SPEC or pressure_interval is None):
        raise ValueError("forecast pressure-level declaration differs")
    levels = PRESSURE_LEVELS if level_spec is not None else _LEGACY_PRESSURE_LEVELS
    flux_spec = attributes.get("surface_fluxes")
    if ((flux_spec is None and "surface_flux_average_seconds" in attributes)
        or flux_spec is not None and (flux_spec != SURFACE_FLUX_SPEC
            or attributes.get("surface_flux_average_seconds") != SURFACE_FLUX_SECONDS
            or interval_seconds % SURFACE_FLUX_SECONDS or bucket_seconds != SURFACE_FLUX_SECONDS)):
        raise ValueError("forecast surface-flux declaration differs")
    products = []
    for elapsed in range(interval_seconds, total_seconds + 1, interval_seconds):
        expected = _stream_attributes(attributes, elapsed, bucket_seconds)
        stamp = dt_.datetime.fromisoformat(expected["valid_time"]).strftime("%Y-%m-%d_%H.%M.%S")
        path = output_dir / f"diag.{stamp}.nc"
        upper_air = pressure_interval is not None and elapsed % pressure_interval == 0
        names = set(DIAGNOSTIC_UNITS) | {"global_cell_id", "latitude", "longitude"}
        if flux_spec is not None:
            names |= SURFACE_FLUXES.keys()
        if upper_air:
            names |= PRESSURE_LEVEL_FIELDS
        with _NETCDF_LOCK, netCDF4.Dataset(path) as data:
            if (data.__dict__ != expected or set(data.variables) != names
                or len(data.dimensions["nCells"]) != attributes["nCells"]):
                raise ValueError(f"forecast product contract differs: {path}")
            valid = None
            if upper_air:
                valid = torch.from_numpy(data["pressure_level_valid"][...].filled().copy())
                if (valid.dtype != torch.uint8 or valid.shape != (attributes["nCells"], len(levels))
                    or not ((valid == 0) | (valid == 1)).all()):
                    raise ValueError(f"forecast pressure-level validity differs: {path}")
                surface = torch.from_numpy(data["surface_pressure"][...].filled().copy())
                if (valid.bool() & (surface[:, None] < surface.new_tensor(levels))).any():
                    raise ValueError(f"forecast pressure-level below-ground mask differs: {path}")
            for name, variable in data.variables.items():
                array = variable[...]
                values = torch.from_numpy(array.filled().copy())
                dimensions = (("pressure_level",) if name == "pressure_level" else
                    ("nCells", "pressure_level") if name in PRESSURE_LEVEL_FIELDS else ("nCells",))
                mask = (torch.from_numpy(array.mask.copy()) if array.mask.shape else
                        torch.full_like(values, bool(array.mask), dtype=torch.bool))
                expected_mask = ~valid.bool() if name in PRESSURE_LEVEL_UNITS else torch.zeros_like(mask)
                if variable.dimensions != dimensions or not torch.equal(mask, expected_mask):
                    raise ValueError(f"forecast product shape or missing values: {path}: {name}")
                torch_compat.assert_async(torch.isfinite(values).all(), f"{path}: {name}: nonfinite forecast product")
                if name in PRESSURE_LEVEL_FIELDS:
                    wanted = _pressure_level_metadata(name)
                    if name == "pressure_level":
                        if not torch.equal(values, values.new_tensor(levels)):
                            raise ValueError(f"forecast pressure levels differ: {path}")
                    elif name in PRESSURE_LEVEL_UNITS and not (values[~valid.bool()] == PRESSURE_LEVEL_MISSING).all():
                        raise ValueError(f"forecast pressure-level fill differs: {path}: {name}")
                    if (name == "air_temperature" and (values[valid.bool()] <= 0.).any()
                        or name == "specific_humidity" and ((values[valid.bool()] < 0.) | (values[valid.bool()] >= 1.)).any()):
                        raise ValueError(f"forecast pressure-level physical values differ: {path}: {name}")
                    if name != "pressure_level_valid" and str(array.dtype) != attributes["working_dtype"].removeprefix("torch."):
                        raise ValueError(f"forecast product precision differs: {path}: {name}")
                elif name in DIAGNOSTIC_UNITS or name in SURFACE_FLUXES:
                    if name in SURFACE_FLUXES:
                        wanted = _surface_flux_metadata(name, expected)
                        if name not in ("shtfl", "lhtfl") and (values < 0.).any():
                            raise ValueError(f"forecast negative surface radiation: {path}: {name}")
                    else:
                        wanted = {"units": DIAGNOSTIC_UNITS[name], "coordinates": "latitude longitude"}
                    if name in SURFACE_SNOW:
                        wanted = _surface_snow_metadata(name)
                        if (values < 0.).any():
                            raise ValueError(f"forecast negative surface snow: {path}: {name}")
                    if name in SCREEN_FIELDS:
                        wanted = _screen_level_metadata(name)
                    if name in SEA_LEVEL_PRESSURE:
                        wanted = _sea_level_pressure_metadata()
                        if (values <= 0.).any():
                            raise ValueError(f"forecast invalid sea-level pressure: {path}")
                    if name == "dpt2m" and (values <= 0.).any():
                        raise ValueError(f"forecast invalid surface dewpoint: {path}: {name}")
                    if name in ("totprcp", "cnvprcp", "totprcpb", "cnvprcpb"):
                        wanted.update(cell_methods="time: sum", accumulation_end=expected["valid_time"],
                                      accumulation_start=expected[
                                          "bucket_start_time" if name.endswith("b") else "initial_time"])
                    if str(array.dtype) != attributes["working_dtype"].removeprefix("torch."):
                        raise ValueError(f"forecast product precision differs: {path}: {name}")
                elif name == "global_cell_id":
                    wanted = {"units": "1"}
                    if values.dtype not in (torch.int32, torch.int64) or not torch.equal(
                        values, torch.arange(1, attributes["nCells"] + 1, dtype=values.dtype)):
                        raise ValueError(f"forecast product cell IDs differ: {path}")
                else:
                    wanted = {"standard_name": name, "units": "degrees_north" if name == "latitude" else "degrees_east"}
                metadata = dict(variable.__dict__)
                if "flag_values" in metadata:
                    metadata["flag_values"] = tuple(metadata["flag_values"])
                if metadata != wanted:
                    raise ValueError(f"forecast product units or intervals differ: {path}: {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        products.append({"name": path.name, "valid_time": expected["valid_time"],
                         "forecast_seconds": elapsed, "sha256": digest, "bytes": path.stat().st_size})
    if not allow_later and ({path.name for path in output_dir.glob("diag.*.nc")} != {
        item["name"] for item in products} or any(output_dir.glob("history.*.nc"))):
        raise ValueError("forecast product inventory differs")
    return products


def _publish_complete_cycle(output_dir: Path, **contract) -> None:
    products = _cycle_products(output_dir, **contract)
    record = {"schema": "forecast-cycle-v1", **contract, "products": products}
    with atomic_output(output_dir / "COMPLETE.json", clobber=False) as temporary:
        temporary.write_text(json.dumps(record, indent=2) + "\n")


def validate_complete_cycle(output_dir: str | Path) -> dict[str, Any]:
    """Recheck a published cycle, including product identity, completeness and finite values."""
    output_dir = Path(output_dir)
    record = json.loads((output_dir / "COMPLETE.json").read_text())
    if set(record) != {"schema", "attributes", "total_seconds", "interval_seconds", "bucket_seconds", "products"}:
        raise ValueError("invalid complete-cycle record")
    contract = {key: value for key, value in record.items() if key not in ("schema", "products")}
    total, interval = contract["total_seconds"], contract["interval_seconds"]
    if total <= 0 or interval <= 0 or total % interval or interval % contract["attributes"]["config_dt"]:
        raise ValueError("invalid complete-cycle duration or output interval")
    if record["schema"] != "forecast-cycle-v1" or _cycle_products(output_dir, **contract) != record["products"]:
        raise ValueError("complete-cycle product identity differs")
    return record


class StreamWriter:
    """Writes output streams from one background thread (``write_stream`` per file, in submit order).

    ``submit`` stages the fields to host memory first (pinned and non-blocking on CUDA and XPU, with an event
    the writer waits for), so the caller may advance the state at once. At most one staged file waits
    while another is written. A write error is kept and raised by the next ``submit`` or by ``close``.
    """

    def __init__(self, device: torch.device, write: Any = None, *, name: str = "forecast-stream-writer"):
        self._pinned = devices.is_accelerator(device)
        self._device = devices.indexed(device)
        self._write = write_stream if write is None else write
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._closed = False
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if self.error is not None:
                    continue  # after an error the remaining files are dropped; close() raises it
                path, fields, attributes, event = item
                try:
                    if event is not None:
                        event.synchronize()
                    self._write(path, fields, attributes=attributes)
                except BaseException as error:  # handed to the driver thread
                    self.error = error
            finally:
                self._queue.task_done()

    def raise_error(self) -> None:
        if self.error is not None:
            raise RuntimeError("forecast output writer failed") from self.error

    def submit(self, path: Path, fields: Mapping[str, torch.Tensor], *, attributes: Mapping[str, Any]) -> None:
        self.raise_error()
        if self._closed:
            raise RuntimeError("forecast output writer is closed")
        if self._pinned and any(value.device.type == self._device.type and value.device != self._device
                                for value in fields.values()):
            raise ValueError("forecast output fields must use the writer's accelerator device")
        staged = {name: torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=self._pinned)
                  .copy_(value, non_blocking=self._pinned) for name, value in fields.items()}
        event = None
        if self._pinned:
            event = devices.module(self._device).Event()
            event.record(devices.current_stream(self._device))
        self._queue.put((path, staged, dict(attributes), event))

    def submit_bytes(self, path: Path, snapshot: bytes, *, attributes: Mapping[str, Any]) -> None:
        """Queue an already immutable snapshot without retaining live model tensors."""
        self.raise_error()
        if self._closed:
            raise RuntimeError("forecast output writer is closed")
        if type(snapshot) is not bytes:
            raise TypeError("forecast output snapshot must be immutable bytes")
        self._queue.put((path, snapshot, dict(attributes), None))

    def close(self, *, raise_error: bool = True) -> None:
        """Wait for the queued files; raise the writer's error unless ``raise_error`` is false."""
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join()
        if raise_error:
            self.raise_error()

    def flush(self) -> None:
        """Finish output through a checkpoint boundary before making that checkpoint usable."""
        self._queue.join()
        self.raise_error()


def _write_checkpoint(path: Path, snapshot: bytes, *, attributes: Mapping[str, Any]) -> None:
    """Install owner-admitted bytes without entering the accelerator from the I/O thread."""
    with atomic_output(path, clobber=False) as temporary:
        temporary.write_bytes(snapshot)
        with temporary.open("rb") as written:
            if hashlib.file_digest(written, "sha256").digest() != hashlib.sha256(snapshot).digest():
                raise ValueError("coupled checkpoint file differs from the admitted snapshot")
    for obsolete in sorted(path.parent.glob("restart.*.pt"))[:-2]:
        obsolete.unlink()


def read_stream(path: Path) -> dict[str, torch.Tensor]:
    import netCDF4

    with _NETCDF_LOCK, netCDF4.Dataset(path) as data:
        return {name: torch.from_numpy(variable[...].data.copy()) for name, variable in data.variables.items()}


def _prepare_output(output_dir: Path, *, start: dt_.datetime, total: int, interval: int,
                    parallel: bool, setup_group=None, history: bool = True, completed: int = 0,
                    reuse_existing: bool = False) -> None:
    """Reject collisions before model work; propagate rank-local filesystem errors to every rank."""
    error = None
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        complete = output_dir / "COMPLETE.json"
        if complete.exists() or complete.is_symlink():
            raise FileExistsError(f"forecast cycle is already complete: {complete}")
        for elapsed in range(completed + interval, total + 1, interval):
            stamp = (start + dt_.timedelta(seconds=elapsed)).strftime("%Y-%m-%d_%H.%M.%S")
            for stream in (("history", "diag") if history else ("diag",)):
                path = output_dir / f"{stream}.{stamp}.nc"
                if not reuse_existing and (path.exists() or path.is_symlink()):
                    raise FileExistsError(f"forecast output already exists: {path}")
    except OSError as caught:
        error = caught
    if parallel:
        import torch.distributed as dist

        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, str(error) if error else None, group=setup_group)
        if any(item is not None for item in errors):
            details = "; ".join(f"rank {rank}: {item}" for rank, item in enumerate(errors) if item is not None)
            raise OSError(f"distributed forecast output setup failed: {details}") from error
    elif error is not None:
        raise error


def run_forecast(case: Mapping[str, Any] | str | Path, output_dir: str | Path, *, hours: float,
                 output_hours: float = 1.0, device: str = "cpu", scheme_compile: bool | Iterable[str] = False,
                 dycore_compile: bool = False, step_graphs: bool = True,
                 dtype: torch.dtype | str | None = None, setup_group=None,
                 partition_path: str | Path | None = None, owned_order: str = "hilbert", history: bool = True,
                 checkpoint_hours: float | None = None, resume: str | Path | None = None,
                 resume_latest: bool = False, complete_cycle: bool = False, on_output=None,
                 compile_store: str | Path | None = None) -> CoupledCycleState:
    """Run ``case`` to the absolute ``hours`` lead, with optional full coupled restart.

    ``on_output(lead_seconds)``, if given, is called after the files of each output time are submitted.

    Write diagnostics every ``output_hours`` and full history unless ``history=False``.
    ``checkpoint_hours`` retains two verified checkpoints; ``resume`` skips cold initialization.
    With ``complete_cycle=True``, an end checkpoint can finalize existing verified products without integration.

    Every step runs every scheme full batch over the owned columns (``operational_profile``); no memory
    plan applies to the forward. ``step_graphs=False`` uses ordinary intervals without graph-pool memory;
    compilation of physics and dycore stays independent.
    ``compile_store`` is a folder that keeps the compiled regions (``compile.store``): the first forecast of a
    configuration compiles into it, and later ones, from any initial condition, load from it. It needs a case folder,
    a compiled run and one rank. The output folder's ``regions.json`` counts what was loaded and compiled.
    ``partition_path`` (a ``graph.info.part.N`` file, N = world size) sets the cell owners when this call
    loads the case; one rank checks a ``part.1`` file. ``owned_order="hilbert"`` (the default) orders the owned rows
    of every entity in memory along a Hilbert curve of their centres (``mpas_pytorch.distributed.partition``), so
    neighbouring cells sit close in memory: on one rank the case is renumbered once at setup. ``"global"`` keeps the
    mesh order in memory. Either way every file holds the owned rows in ascending global ID (``output_order``): one
    rank writes the same files in both orders, and distributed files carry the global cell and edge IDs."""
    target = torch.device(device)
    runtime_policy.use_expandable_segments(target)  # before the first device allocation
    import torch.distributed as dist
    from .distributed import load_distributed_case

    owned = not isinstance(case, Mapping)
    parallel = dist.is_initialized() and dist.get_world_size() > 1
    if compile_store is not None:
        if parallel:
            raise ValueError("a compile store supports one rank")
        if not owned:
            raise ValueError("a compile store needs a case folder")
        if not (scheme_compile or dycore_compile):
            raise ValueError("a compile store needs scheme_compile or dycore_compile")
        case_folder = Path(case)
    if complete_cycle and (parallel or history):
        raise ValueError("complete-cycle publication requires one rank and --no-history")
    if complete_cycle and owned_order != "global":
        raise ValueError("complete-cycle publication requires global owned order")
    if partition_path is not None and not owned:
        raise ValueError("partition_path applies only when run_forecast loads the case")
    renumbered = None
    if owned and parallel:
        case = load_distributed_case(case, dtype=dtype, device=target, setup_group=setup_group,
                                     partition_path=partition_path, owned_order=owned_order)
    else:
        if owned:
            from .case_io import load_cpu_case
            case = load_cpu_case(case)
        if owned_order != "global" and not parallel:  # one rank: renumber the rows once at setup
            from mpas_pytorch.distributed.partition import build_mesh_partition
            from .distributed import partition_coupled_case

            case = prepare_case(case, dtype=dtype)
            owners = torch.zeros(int(case["mesh"]["nCells"]), dtype=torch.int64)
            renumbered = build_mesh_partition(case["mesh"], owners, rank=0, world_size=1, owned_order=owned_order)
            case = partition_coupled_case(case, [renumbered], 0)
        case = prepare_case(case, dtype=dtype, device=target)
        if partition_path is not None:  # one rank: the file must give every cell to rank 0
            from mpas_pytorch.distributed.partition import cell_owners
            cell_owners(case["mesh"], 1, partition_path)
        owned = owned or target.type != "cpu"
    native, mesh, config = case["native"], case["mesh"], case["config"]
    exchanger = config.get("_halo_exchanger")
    if parallel and exchanger is None:
        raise ValueError("distributed mapping cases must already have a spatial halo exchanger")
    if parallel and dist.get_backend() != devices.distributed_backend(target):
        raise ValueError("the numerical backend must match CPU/Gloo, CUDA/NCCL or XPU/XCCL")
    if exchanger is not None and (not parallel or exchanger.transport.device != native["u"].device):
        raise ValueError("the halo exchanger must match the active process group and case device")
    partition = exchanger.partition if exchanger is not None else renumbered
    order = output_order(partition, labeled=parallel, device=native["u"].device)
    arguments = case["arguments"]
    if not arguments["physics_arguments"]["surface_post_control"].lssav:
        raise ValueError("source surface dewpoint requires enabled surface diagnostics")
    identity = dict(case.get("identity", {}))
    if complete_cycle and not IDENTITY_KEYS <= identity.keys():
        raise ValueError("complete-cycle publication requires native input/mesh/config identities")
    if dycore_compile:
        config = runtime_policy.with_dycore_compile(config)
        arguments = {**arguments, "config": config}
    dt = int(config["config_dt"])
    total, interval = int(round(hours * 3600)), int(round(output_hours * 3600))
    if total <= 0 or interval <= 0 or total % interval or interval % dt:
        raise ValueError("hours and output_hours must be whole positive multiples of the timestep")
    checkpoint_interval = None if checkpoint_hours is None else int(round(checkpoint_hours * 3600))
    if checkpoint_interval is not None and (checkpoint_interval <= 0 or checkpoint_interval % interval):
        raise ValueError("checkpoint_hours must be a whole positive multiple of output_hours")
    if resume is not None and resume_latest:
        raise ValueError("resume and resume_latest are mutually exclusive")
    if (resume is not None or resume_latest or checkpoint_interval is not None) and parallel:
        raise ValueError("forecast checkpoints require one-rank execution")
    output_dir = Path(output_dir)
    if parallel:
        output_dir /= f"rank{partition.rank:05d}"
    start = _initial_date(arguments)
    restored = None
    if resume_latest:
        from scripts.coupled_restart import read_latest_coupled_restart

        resume, restored = read_latest_coupled_restart(
            output_dir / ".checkpoints", arguments=arguments, total_seconds=total,
            interval_seconds=interval)
    if resume is not None:
        from scripts.coupled_restart import read_coupled_restart

        if restored is None:
            restored = read_coupled_restart(resume, arguments=arguments)
    completed = 0 if restored is None else (restored.step_index - 1) * dt
    if completed > total or completed % interval or (completed == total and not complete_cycle):
        raise ValueError("restart must precede the requested forecast end (or finalize a complete cycle) "
                         "and lie on an output boundary")
    _prepare_output(output_dir, start=start, total=total, interval=interval, parallel=parallel,
                    setup_group=exchanger.setup_group if parallel else None, history=history, completed=completed,
                    reuse_existing=complete_cycle and (resume is not None or resume_latest))
    sizes = {"nCells": int(arguments["n_cells_global"]), "nEdges": int(native["u"].shape[0]) - 1,
             "nVertLevels": int(native["theta_m"].shape[1])}
    if parallel:
        sizes.update(nCells=partition.cells.owned_count, nEdges=partition.edges.owned_count,
                     nCellsGlobal=partition.cells.global_count, nEdgesGlobal=partition.edges.global_count,
                     rank=partition.rank, world_size=dist.get_world_size())
    common = {"initial_time": start.isoformat(), "forecast_reference_time": start.isoformat(),
              "working_dtype": str(native["u"].dtype), "config_dt": dt,
              "config_dynamics_split_steps": config["config_dynamics_split_steps"],
              "config_number_of_sub_steps": config["config_number_of_sub_steps"],
              "pressure_level_interval_seconds": PRESSURE_LEVEL_SECONDS,
              "pressure_levels_pa": PRESSURE_LEVEL_SPEC, **identity, **sizes}
    flux_seconds = _surface_flux_interval(arguments, interval)
    if flux_seconds is not None:
        common.update(surface_fluxes=SURFACE_FLUX_SPEC, surface_flux_average_seconds=flux_seconds)
    bucket_seconds = arguments["radiation_reset"]["nszero"] * dt
    contract = dict(attributes=common, total_seconds=total, interval_seconds=interval, bucket_seconds=bucket_seconds)
    if completed == total:
        cycle.require_finite_state(restored)
        torch_compat.assert_async(restored.sec == completed, "forecast clock differs from completed steps")
        attributes = _stream_attributes(common, completed, bucket_seconds)
        stamp = (start + dt_.timedelta(seconds=completed)).strftime("%Y-%m-%d_%H.%M.%S")
        _cycle_products(output_dir, **contract)
        _reuse_stream(output_dir / f"diag.{stamp}.nc",
                      _diagnostic_product(restored, arguments=arguments, sizes=sizes, elapsed=completed,
                                          flux_seconds=flux_seconds), attributes=attributes)
        _publish_complete_cycle(output_dir, **contract)
        return restored
    if complete_cycle and completed:
        _cycle_products(output_dir, **{**contract, "total_seconds": completed}, allow_later=True)
    previous = {}
    previous_asserts = compile_policy.set_compiled_asserts(True)
    if scheme_compile or dycore_compile:
        from .compile.tuning import rebase_static_autotuners

        rebase_static_autotuners()
    try:
        with torch.no_grad(), contextlib.ExitStack() as stack:
            regions = None
            if compile_store is not None:
                from .compile import store

                regions = stack.enter_context(store.compiled_regions(compile_store, store.identity(
                    case_folder, arguments, device=target, dtype=native["u"].dtype, schemes=scheme_compile,
                    dycore=dycore_compile), device=target))
            state = restored
            if state is None:
                state = initialize_cold_cycle(native, mesh, config=config, **case["cold_arguments"]).state
                mark_cold_boundary(state.native_state, mesh=mesh, config=config, dt=float(dt))
            restored = None
            if owned:  # the initial fields and cold-start operands are not read again (10.5 GiB at x1.163842)
                native = case = None
            previous = operational_profile(state, duration_seconds=total - completed, arguments=arguments,
                                           scheme_compile=scheme_compile)
            runtime_policy.prime_tempo_forecast(
                ranks=dist.get_world_size() if parallel else 1, dt=dt, device=target.type,
                compiled=runtime_policy.scheme_compile_selected("apply_tempo"), stored=regions is not None)
            if regions is not None:
                runtime_policy.set_sw_daylit_fraction(store.yearly_sw_daylit_fraction(state, arguments, regions.store))
            runtime_policy.set_step_graphs(step_graphs)
            # One runner: each step variant records once per forecast. The cold state's own tensors are handed
            # over; those sharing storage with what the driver still holds (the caller's case, mesh,
            # configuration and cycle arguments) are copied before their first write. The driver keeps no
            # reference to the cold state while the runner advances it (``handed``), so the tensors its first
            # step replaces are freed before any graph is recorded.
            runner = None
            if step_graphs:
                held = _storages((case, native, mesh, config, arguments))
                runner = StepGraphRunner(donated=[v for v in flatten_state(state)[0].values()
                                                  if isinstance(v, torch.Tensor)
                                                  and v.untyped_storage().data_ptr() not in held], **arguments)
                stack.callback(runner.close)  # no recorded graph outlives its forecast
            native_phases = (total - completed > dt and runner is None and native_boundary_supported(config, device))
            handed, state = [state], None
            writer = StreamWriter(target, write=_reuse_stream if complete_cycle and (
                resume is not None or resume_latest) else None)
            writers = [writer]
            try:
                checkpoint_writer = None
                if checkpoint_interval is not None:
                    checkpoint_writer = StreamWriter(target, write=_write_checkpoint, name="forecast-checkpoint-writer")
                    writers.append(checkpoint_writer)

                def emit(state):
                    if checkpoint_writer is not None:
                        checkpoint_writer.raise_error()
                    elapsed = (state.step_index - 1) * dt
                    valid = start + dt_.timedelta(seconds=elapsed)
                    if complete_cycle:
                        cycle.require_finite_state(state)
                        torch_compat.assert_async(state.sec == elapsed, "forecast clock differs from completed steps")
                    attributes = _stream_attributes(common, elapsed, bucket_seconds)
                    stamp = valid.strftime("%Y-%m-%d_%H.%M.%S")
                    if history:
                        writer.submit(output_dir / f"history.{stamp}.nc", output_fields(history_fields(state), order,
                                      n_cells=sizes["nCells"], n_edges=sizes["nEdges"]), attributes=attributes)
                    diagnostics = _diagnostic_product(state, arguments=arguments, sizes=sizes,
                                                      order=order, elapsed=elapsed, flux_seconds=flux_seconds)
                    writer.submit(output_dir / f"diag.{stamp}.nc", diagnostics, attributes=attributes)
                    if checkpoint_interval is not None and elapsed % checkpoint_interval == 0:
                        from scripts.coupled_restart import read_coupled_restart, serialize_coupled_restart

                        writer.flush()
                        # Bound snapshot memory and preserve ordered verification before the next capture.
                        checkpoint_writer.flush()
                        folder = output_dir / ".checkpoints"
                        folder.mkdir(exist_ok=True)
                        checkpoint = folder / f"restart.{elapsed:09d}.pt"
                        snapshot = serialize_coupled_restart(state, arguments=arguments)
                        # MPS admission and model kernels must not contend for the GIL and stream.
                        verified = read_coupled_restart(io.BytesIO(snapshot), arguments=arguments)
                        del verified
                        checkpoint_writer.submit_bytes(checkpoint, snapshot, attributes={})
                    if on_output is not None:
                        on_output(elapsed)

                if native_phases:
                    initial = handed.pop()
                    phase = start_native_coupled_phase(initial, **arguments)
                    passive_outputs = _native_coupled_output_fields(initial, phase, mesh=mesh)
                    initial = None
                    for elapsed in range(completed + dt, total - dt, dt):
                        phase = advance_native_coupled_phase(phase,
                            on_completed_cycle=emit if elapsed % interval == 0 else None,
                            _output_fields=passive_outputs, **arguments)
                    state = cycle._run_coupled_operation(phase,
                        {**arguments, "_output_fields": passive_outputs,
                         "_on_completed_cycle": emit if (total - dt) % interval == 0 else None},
                        on_overflow="rerun", operator=cycle._finish_native_coupled_interval,
                        state_of=cycle._completed_cycle_state).state
                    phase = None
                    emit(state)
                else:
                    for elapsed in range(completed + interval, total + 1, interval):
                        if runner is not None:
                            state = runner.advance(handed.pop() if handed else state, duration_seconds=interval)
                        else:
                            state = run_coupled_interval(handed.pop() if handed else state, duration_seconds=interval,
                                                         on_overflow="rerun", **arguments).state
                        emit(state)
            except BaseException as error:
                for output in writers:
                    output.close(raise_error=False)
                    if output.error is not None and output.error is not error.__cause__:
                        error.add_note(f"the forecast output writer also failed: {output.error!r}")
                raise
            else:
                for output in writers:
                    output.close(raise_error=False)
                for output in writers:
                    output.raise_error()
                if regions is not None:
                    (output_dir / "regions.json").write_text(json.dumps(regions.report(), indent=1) + "\n")
                if complete_cycle:
                    _publish_complete_cycle(output_dir, **contract)
    finally:
        compile_policy.set_compiled_asserts(previous_asserts)
        if previous:
            runtime_policy.set_cycle_observers(previous["cycle_observers"])
            runtime_policy.set_step_graphs(previous["step_graphs"])
            runtime_policy.set_sw_daylit_fraction(previous["sw_daylit_fraction"])
            runtime_policy.set_scheme_compile(previous["scheme_compile"])
            runtime_policy.set_column_chunk(previous["column_chunk"])
    return state


def _versions() -> dict[str, str | None]:
    import importlib.metadata as metadata
    import platform

    names = metadata.packages_distributions().get(__package__, [])
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "xpu": getattr(torch.version, "xpu", None),
            **{name: metadata.version(name) for name in names}}


def _peak_memory(device: torch.device) -> dict[str, int]:
    import resource
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    peak = {"host_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024}
    if devices.is_accelerator(device):
        peak["device_peak_allocated_bytes"] = devices.module(device).max_memory_allocated(device)
    return peak


def write_run_record(folder: Path, record: Mapping[str, Any]) -> Path | None:
    """``run-<start>.json`` in ``folder`` (the rank's output folder), if the folder exists; an existing file raises."""
    if not folder.is_dir():
        return None
    path = folder / f"run-{record['started'].replace(':', '').replace('-', '')}.json"
    with atomic_output(path, clobber=False) as temporary:
        temporary.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path


def command_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case")
    parser.add_argument("output_dir")
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--output-hours", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("f64", "f32", "float64", "float32"), default="f64")
    parser.add_argument("--distributed-timeout", type=int, default=300, help="process-group timeout in seconds")
    parser.add_argument("--partition", type=Path, help="MPAS graph.info.part.N cell owners (default: spatial bisection)")
    parser.add_argument("--owned-order", choices=("global", "hilbert"), default="hilbert",
                        help="order of each rank's owned rows in memory (hilbert: along a Hilbert curve); output files "
                             "hold the owned rows in ascending global ID either way")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--scheme-compile", action="store_true")
    parser.add_argument("--radiation-compile", action="store_true",
                        help="compile radiation only; leave the other physics schemes eager")
    parser.add_argument("--dycore-compile", action="store_true")
    parser.add_argument("--compile", action="store_true", help="compile both physics and dycore regions")
    parser.add_argument("--compile-store", type=Path, metavar="DIR",
                        help="keep the compiled regions in DIR: the first forecast of a configuration compiles, later "
                             "ones load (one rank)")
    parser.add_argument("--no-step-graphs", dest="step_graphs", action="store_false",
                        help="run ordinary intervals without CUDA graph capture")
    parser.add_argument("--no-history", dest="history", action="store_false",
                        help="write diagnostics without the full-state history stream")
    return parser


def main(argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None,
         run_options: tuple[str, ...] = ()) -> None:
    """Run the forecast command; ``run_options`` names options of ``parser`` passed on to ``run_forecast``."""
    parser = parser or command_parser()
    options = parser.parse_args(argv)
    if options.radiation_compile and (options.scheme_compile or options.compile):
        parser.error("--radiation-compile conflicts with --scheme-compile and --compile")
    if options.compile_store is not None and not (options.radiation_compile or options.scheme_compile
                                                  or options.dycore_compile or options.compile):
        parser.error("--compile-store needs --compile or another compile option")
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if options.threads:
        torch.set_num_threads(options.threads)
    from .distributed import forecast_processes

    import platform
    import sys
    import time
    import torch.distributed as dist

    with forecast_processes(options.device, timeout_seconds=options.distributed_timeout) as (device, setup_group):
        rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        target = torch.device(device)
        record = {"started": dt_.datetime.now(dt_.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "command": [sys.executable, "-m", __name__, *(sys.argv[1:] if argv is None else argv)],
                  "options": vars(options), "versions": _versions(), "rank": rank, "world_size": world,
                  "device": str(target), "host": platform.platform(),
                  "device_name": devices.device_name(target) or platform.processor()}
        clock = time.perf_counter()
        record["outputs"] = []

        def progress(lead_seconds):  # the device finishes the step first: one synchronization per output time
            if devices.is_accelerator(target):
                devices.synchronize(target)
            entry = {"lead_hours": lead_seconds / 3600, "wall_seconds": round(time.perf_counter() - clock, 3)}
            if devices.is_accelerator(target):
                entry["device_peak_allocated_bytes"] = devices.module(target).max_memory_allocated(target)
                entry["device_reserved_bytes"] = devices.module(target).memory_reserved(target)
            record["outputs"].append(entry)
            if rank == 0:
                print(f"lead {entry['lead_hours']:g} h written at {entry['wall_seconds']:.1f} s", flush=True)

        try:
            run_forecast(options.case, options.output_dir, hours=options.hours, output_hours=options.output_hours,
                         device=device, dtype=options.dtype, setup_group=setup_group,
                         scheme_compile=(("run_native_radiation",) if options.radiation_compile else
                                         options.scheme_compile or options.compile),
                         dycore_compile=options.dycore_compile or options.compile, step_graphs=options.step_graphs,
                         partition_path=options.partition, owned_order=options.owned_order, history=options.history,
                         on_output=progress, compile_store=options.compile_store,
                         **{name: getattr(options, name) for name in run_options})
            record["status"] = "complete"
        except BaseException as error:
            record["status"] = f"failed: {type(error).__name__}: {error}"
            raise
        finally:  # each rank writes its own record: no collective after a failure
            from .step_graphs import COUNTS

            record.update(wall_seconds=round(time.perf_counter() - clock, 3), step_graph_counts=dict(COUNTS),
                          **_peak_memory(target))
            folder = Path(options.output_dir) / (f"rank{rank:05d}" if world > 1 else "")
            try:
                write_run_record(folder, record)
            except OSError as error:
                print(f"Run record not written: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
