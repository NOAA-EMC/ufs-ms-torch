# Copyright (c) 2026 IC Weather LLC. Licensed under LICENSE and PERMISSIONS.md.
# Portions are modified from the sources listed in NOTICE, under their terms.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Noah-MP land-surface driver (``noahmpdrv_run``) in PyTorch.

The driver follows the Fortran call order, delegates the land physics to
``land_body``, and raises ``NotImplementedError`` for Noah-MP options that are
not ported.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import torch
from gfs_surface_layer_torch.driver import stability as surface_stability
from mpas_pytorch import _torch_compat as torch_compat
from mpas_pytorch import devices
from ufs_physics_common.precision import wide_dtype, working_power
from .thermo import static_tensor

from .land_body import (
    CON_HFUS,
    _active_land_selection,
    _combine_land_snow_heat,
    _fortran_nint,
    _ground_precip_after_interception,
    _fresh_snow_density,
    _has_column,
    _snow_node_phase_heat,
    _thin_snow_phase_heat,
    land_body_hij_after_canopy,
    land_body_hij_before_canopy,
    state_from_case_after_g,
)
from .land_energy import (
    NOAHMP_GRAV,
    _pow4,
    _sfcdif4_impl,
    gfs_stability,
    load_land_energy_tables,
    remap_canopy_biomass_heat,
    vege_flux_opt_sfc3_begin,
    vege_flux_opt_sfc3_finish,
)
from .thermo import fpvs_table_like, fpvs_from_table
from ufs_physics_common.thermo import CP_ICE, CP_LIQUID, FUSION_HEAT, VAPORIZATION_HEAT, precipitation_temperature
from .snow_layers import (
    combo_temperature as _combo_temperature,
)
from .tables import (
    PACKAGE_TABLE_VARIANT,
    NoahMpTableBundle,
    noahmp_table_bundle,
)


SMOOTH_TENSOR_OVERRIDE_KEY = "_smooth_tensor_overrides"
PREPARED_TENSOR_COLUMNS_KEY = "_prepared_tensor_columns"
PREPARED_METADATA_KEY = "_prepared_metadata"


class NoahMpProductionOutput(NamedTuple):
    """Flat outputs of one production driver call."""

    O__errflg: torch.Tensor
    O__tskin: torch.Tensor
    O__hflx: torch.Tensor
    O__evap: torch.Tensor
    O__ep: torch.Tensor
    O__runoff: torch.Tensor
    O__qsurf: torch.Tensor
    O__smc: torch.Tensor
    O__stc: torch.Tensor


PRODUCTION_OUTPUT_FIELDS = NoahMpProductionOutput._fields


CON_G = 9.80665
CON_HVAP = 2.5000e6
CON_CP = 1004.6
CON_EPS = 287.05 / 461.50
CON_EPSM1 = CON_EPS - 1.0
CON_FVIRT = 461.50 / 287.05 - 1.0
CON_RD = 287.05
NOAHMP_CPAIR = 1004.64
NOAHMP_RAIR = 287.04
NOAHMP_SB = 5.67e-8
NOAHMP_TFRZ = 273.16
# Glacier source owns hfus; host con_hfus is a different constant.
NOAHMP_GLACIER_HFUS = FUSION_HEAT
NOAHMP_HSUB = VAPORIZATION_HEAT + FUSION_HEAT
PENMAN_LSUBF = 3.335e5
PENMAN_A23M4 = 17.2693882 * (273.16 - 35.86)
PENMAN_A4 = 35.86


def load_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """A shallow copy of the case mapping, for the driver to extend."""
    # {**case}, not dict(case): Dynamo traces dict(mapping) by wrapping every nested value, here each
    # per-column entry of "columns" (with a guard on each), so a compiled call traced O(ncol) Python
    # values. The unpacked copy keeps them unrealized.
    return {**case}


def _first_leaf(value: Any) -> Any:
    while isinstance(value, list) and value:
        value = value[0]
    return value


def _column_dtype(value: Any) -> torch.dtype:
    leaf = _first_leaf(value)
    if isinstance(leaf, bool):
        return torch.bool
    if isinstance(leaf, int):
        return torch.int64
    return torch.float64


def _physical_grid_metadata(columns: list[Mapping[str, Any]], tables: NoahMpTableBundle) -> dict[str, Any]:
    dry_flag_iter_indices = [
        index for index, column in enumerate(columns)
        if bool(column.get("dry", False)) and bool(column.get("flag_iter", False))
    ]
    active_land_indices = [
        int(index) for index in dry_flag_iter_indices
        if int(float(columns[int(index)].get("vegtype", 0))) != int(tables.isice)
    ]
    active_land_snowxy_round_below_minus2 = any(
        round(float(columns[index].get("snowxy", 0.0))) < -2
        for index in active_land_indices
    )
    inactive_vegtypes = {int(tables.isice), int(tables.isbarren), int(tables.iswater), int(tables.isurban), 31, 32, 33}
    has_active_canopy_source = any(
        int(float(columns[index].get("vegtype", 0))) not in inactive_vegtypes
        and float(columns[index].get("shdmax", 0.0)) > 0.0
        for index in active_land_indices
    )
    return {
        "dry_flag_iter_indices": dry_flag_iter_indices,
        "active_land_indices": active_land_indices,
        "active_land_indices_cover_all_columns": len(active_land_indices) == len(columns)
        and all(index == position for position, index in enumerate(active_land_indices)),
        "active_land_snowxy_round_below_minus2": active_land_snowxy_round_below_minus2,
        "has_active_canopy_source": has_active_canopy_source,
        "snowxy_all_minus2": all(float(column.get("snowxy", 0.0)) == -2.0 for column in columns),
    }


def prepare_noahmp_land_surface_case(case: Mapping[str, Any], *, device: torch.device, table_variant: str = PACKAGE_TABLE_VARIANT, bound: Mapping[str, torch.Tensor] | None = None) -> dict[str, Any]:
    """``bound`` device columns stand in for the host lists of the same name, without a host copy."""
    case_data = load_case(case)
    if "_coupled_live_column_names" in case_data:
        raise ValueError("coupled Noah-MP grid metadata requires live coupling inputs")
    columns = list(case_data["columns"])
    tables = noahmp_table_bundle(device=device, table_variant=table_variant)
    bound = {} if bound is None else bound
    prepared = {
        name: bound[name] if name in bound else torch.as_tensor(
            [column[name] for column in columns],
            device=device,
            dtype=_column_dtype(columns[0][name]),
        )
        for name in columns[0]
    }
    prepared = (
        {**prepared, "snow_levels": bound["snow_levels"] if "snow_levels" in bound else _fortran_nint(prepared["snowxy"])}
        if "snowxy" in prepared
        else prepared
    )
    metadata = _physical_grid_metadata(columns, tables)
    # Device and name-set forms for compiled calls (see _active_land_selection and _has_column).
    metadata["active_land_index_tensor"] = torch.as_tensor(metadata["active_land_indices"], device=device, dtype=torch.int64)
    metadata["column_names"] = frozenset(columns[0]) if columns else frozenset()
    return {**case_data, PREPARED_TENSOR_COLUMNS_KEY: prepared, PREPARED_METADATA_KEY: metadata,
            "_prepared_fpvs_table": fpvs_table_like(prepared["t1"])}


def _tensor(values: Any, *, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    return torch.as_tensor(values, device=device, dtype=wide_dtype(device) if dtype is None else dtype)


def _int_tensor(values: Any, *, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, device=device, dtype=torch.int64)


def _device_matches(actual: torch.device, requested: torch.device) -> bool:
    if actual.type != requested.type:
        return False
    if devices.is_accelerator(requested) and requested.index is None:
        return devices.available(requested) and actual.index == devices.indexed(requested).index
    return actual.index == requested.index


def _to_device_dtype(value: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if value.dtype == dtype and _device_matches(value.device, device):
        return value
    return value.to(device=device, dtype=dtype)


def _column(case_data: Mapping[str, Any], name: str) -> list[Any]:
    return [column[name] for column in case_data["columns"]]


def _case_real(case_data: Mapping[str, Any], device: str | torch.device | None = None) -> torch.dtype:
    """The working dtype of a case: its live temperature column's (the coupled state), else float64 (float32 on
    MPS, which has no float64: ``ufs_physics_common.precision.wide_dtype`` of ``device``)."""
    for key in (SMOOTH_TENSOR_OVERRIDE_KEY, PREPARED_TENSOR_COLUMNS_KEY):
        group = case_data.get(key)
        value = group.get("t1") if isinstance(group, Mapping) else None
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.dtype
    return torch.float64 if device is None else wide_dtype(device)


def _smooth_override_tensor(
    case_data: Mapping[str, Any],
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor | None:
    overrides = case_data.get(SMOOTH_TENSOR_OVERRIDE_KEY)
    if not isinstance(overrides, Mapping) or name not in overrides:
        return None
    value = overrides[name]
    if isinstance(value, torch.Tensor):
        return _to_device_dtype(value, device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def _prepared_column_tensor(
    case_data: Mapping[str, Any],
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    prepared = case_data.get(PREPARED_TENSOR_COLUMNS_KEY)
    if not isinstance(prepared, Mapping) or name not in prepared:
        return None
    value = prepared[name]
    if isinstance(value, torch.Tensor):
        return _to_device_dtype(value, device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def _col_tensor(case_data: Mapping[str, Any], name: str, *, device: torch.device) -> torch.Tensor:
    real = _case_real(case_data, device)
    override = _smooth_override_tensor(case_data, name, device=device, dtype=real)
    if override is not None:
        return override
    prepared = _prepared_column_tensor(case_data, name, device=device, dtype=real)
    if prepared is not None:
        return prepared
    return _tensor(_column(case_data, name), device=device, dtype=real)


def _col_int(case_data: Mapping[str, Any], name: str, *, device: torch.device) -> torch.Tensor:
    prepared = _prepared_column_tensor(case_data, name, device=device, dtype=torch.int64)
    if prepared is not None:
        return prepared
    return _int_tensor(_column(case_data, name), device=device)


def _mat_tensor(case_data: Mapping[str, Any], name: str, *, device: torch.device) -> torch.Tensor:
    real = _case_real(case_data, device)
    override = _smooth_override_tensor(case_data, name, device=device, dtype=real)
    if override is not None:
        return override
    prepared = _prepared_column_tensor(case_data, name, device=device, dtype=real)
    if prepared is not None:
        return prepared
    return _tensor(_column(case_data, name), device=device, dtype=real)


def _replace_column_tuple(columns: tuple[torch.Tensor, ...], index: int, values: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(values if pos == int(index) else column for pos, column in enumerate(columns))


def _columns_to_matrix(columns: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.stack(columns, dim=1)


def _masked_denominator(denom: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, denom, torch.ones_like(denom))


def _limit_q_and_qsat(case_data: Mapping[str, Any], *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    q1 = _col_tensor(case_data, "q1", device=device)
    temperature = _col_tensor(case_data, "t1", device=device)
    pressure = _optional_column(case_data, "prsl1", _col_tensor(case_data, "ps", device=device) * 0.995, device=device)
    table = case_data.get("_prepared_fpvs_table")
    if table is None:
        table = fpvs_table_like(temperature)
    vapor = fpvs_from_table(temperature, table)
    qsat = torch.clamp(CON_EPS * vapor / (pressure + CON_EPSM1 * vapor), min=1.0e-8)
    return torch.minimum(torch.clamp(q1, min=1.0e-8), qsat), qsat


def _optional_column(case_data: Mapping[str, Any], name: str, default: torch.Tensor, *, device: torch.device) -> torch.Tensor:
    if _has_column(case_data, name) or name in case_data.get(SMOOTH_TENSOR_OVERRIDE_KEY, {}):
        return _col_tensor(case_data, name, device=device)
    return default


def _initial_vertical_state(case_data: Mapping[str, Any], *, device: torch.device) -> dict[str, torch.Tensor]:
    im = int(case_data["dimensions"]["im"])
    t1 = _col_tensor(case_data, "t1", device=device)
    snowxy = _col_tensor(case_data, "snowxy", device=device)
    weasd = _col_tensor(case_data, "weasd", device=device)
    zero = t1 * 0.0
    snow_depth = _col_tensor(case_data, "snwdph", device=device) * 0.001
    snow_depth = torch.where((weasd != 0.0) & (snow_depth == 0.0), 10.0 * weasd / 1000.0, snow_depth)
    stc_soil = _mat_tensor(case_data, "stc", device=device)
    snow_temperature = _optional_column(case_data, "tsnoxy", torch.stack((t1, t1, t1), dim=1), device=device)
    temperature_snow_soil = torch.cat((snow_temperature, stc_soil), dim=1)
    snow_level_ice = torch.where((snowxy < 0.0)[:, None], (weasd / 3.0)[:, None].expand(im, 3), 0.0)
    snow_level_liquid = snow_level_ice * 0.0
    snow_level_ice = _optional_column(case_data, "snicexy", snow_level_ice, device=device)
    snow_level_liquid = _optional_column(case_data, "snliqxy", snow_level_liquid, device=device)
    prepared_snow_levels = _prepared_column_tensor(case_data, "snow_levels", device=device, dtype=torch.int64)
    snow_levels = prepared_snow_levels if prepared_snow_levels is not None else _fortran_nint(snowxy)
    snow_level_start = snow_levels + 1
    snow_fraction_active = torch.column_stack(
        (
            snow_level_start <= -2,
            snow_level_start <= -1,
            snow_level_start <= 0,
        )
    )
    snow_fraction_denom = snow_level_ice + snow_level_liquid
    snow_fraction_denom = torch.where(
        snow_fraction_active & (snow_level_ice > 0.0), snow_fraction_denom, 1.0
    )
    snow_fraction = torch.where(
        snow_level_ice > 0.0,
        snow_level_ice / snow_fraction_denom,
        0.0,
    )
    frac_old = torch.where(snow_fraction_active, snow_fraction, 0.0)
    return {
        "snow_depth": snow_depth,
        "snow_water_equiv": weasd,
        "temperature_snow_soil": temperature_snow_soil,
        "interface_depth": _optional_column(case_data, "zsnsoxy", torch.column_stack(
            (
                zero - 0.03,
                zero - 0.07,
                zero - 0.12,
                zero - 0.10,
                zero - 0.40,
                zero - 1.00,
                zero - 2.00,
            )
        ), device=device),
        "snow_level_ice": snow_level_ice,
        "snow_level_liquid": snow_level_liquid,
        "snow_ice_frac_old": frac_old,
        "snow_levels": snow_levels,
    }


def _active_dzsnso(interface_depth: torch.Tensor, snow_levels: torch.Tensor) -> torch.Tensor:
    row_index = torch.arange(interface_depth.shape[1], device=interface_depth.device, dtype=torch.int64)
    fortran_index = row_index - 2
    start = (snow_levels + 1)[:, None]
    active = (start <= fortran_index[None, :]) & (fortran_index[None, :] < 5)
    top_layer = start == fortran_index[None, :]
    thickness = -torch.diff(interface_depth, dim=1, prepend=interface_depth[:, :1] * 0.0)
    value = torch.where(top_layer, -interface_depth, thickness)
    return torch.where(active, value, 0.0)


def _phenology(case_data: Mapping[str, Any], tables: NoahMpTableBundle, snow_depth: torch.Tensor, *, device: torch.device, effective: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    opts = case_data["driver_options"]
    vegtype = _col_int(case_data, "vegtype", device=device)
    veg_index = vegtype - 1
    dveg = int(opts.get("idveg", 4))
    # The calendar in the clock dtype (float64; float32 on MPS, ufs_mpas_ccpp.clock).
    real = wide_dtype(device)
    yearlen = torch.as_tensor(opts["iyrlen"], dtype=real, device=device)
    julian = torch.as_tensor(opts["julian"], dtype=real, device=device)
    lat = _col_tensor(case_data, "xlatin", device=device)
    half_year = (torch.full_like(yearlen,.5) * yearlen if real == torch.float32 else 0.5 * yearlen)
    day = torch.where(lat >= 0.0, julian, torch.remainder(lat * 0.0 + julian + half_year, yearlen))
    t_month = 12.0 * day / yearlen
    it1 = torch.trunc(t_month + 0.5).to(torch.int64)
    it2 = it1 + 1
    # The source sets the weights from the unwrapped month (it1 = 0 before mid-January) and wraps after.
    wt1 = (it1.to(t_month.dtype) + 0.5) - t_month
    wt2 = 1.0 - wt1
    it1 = torch.where(it1 < 1, 12, it1)
    it2 = torch.where(it2 > 12, torch.ones_like(it2), it2)
    if dveg in {1, 3, 4}:
        lai = wt1 * tables.laim[veg_index, it1 - 1] + wt2 * tables.laim[veg_index, it2 - 1]
        sai = wt1 * tables.saim[veg_index, it1 - 1] + wt2 * tables.saim[veg_index, it2 - 1]
    else:
        lai = _col_tensor(case_data, "xlaixy", device=device)
        sai = _col_tensor(case_data, "xsaixy", device=device)
    if dveg in {7, 8, 9}:
        sai = torch.where(lai < 0.05, 0.0, torch.clamp(0.1 * lai, min=0.05))
    sai = torch.where(sai < 0.05, 0.0, sai)
    lai = torch.where((lai < 0.05) | (sai == 0.0), 0.0, lai)
    barren = (vegtype == tables.isbarren) | (vegtype == tables.isice) | (vegtype == tables.iswater) | (vegtype == tables.isurban)
    lai = torch.where(barren, 0.0, lai)
    sai = torch.where(barren, 0.0, sai)
    if not effective:
        return lai, sai
    hvt = tables.hvt[veg_index]
    hvb = tables.hvb[veg_index]
    db = torch.minimum(torch.clamp(snow_depth - hvb, min=0.0), hvt - hvb)
    fb = db / torch.clamp(hvt - hvb, min=1.0e-6)
    snowhc = hvt * torch.exp(-snow_depth / 0.2)
    short_canopy = (hvt > 0.0) & (hvt <= 1.0)
    partial_burial = short_canopy & (snow_depth < snowhc)
    fb_short = torch.where(partial_burial,
        snow_depth / torch.where(partial_burial, snowhc, 1.0), torch.ones_like(snow_depth))
    fb = torch.where(short_canopy, fb_short, fb)
    elai = lai * (1.0 - fb)
    esai = sai * (1.0 - fb)
    esai = torch.where(esai < 0.05, 0.0, esai)
    elai = torch.where((elai < 0.05) | (esai == 0.0), 0.0, elai)
    return elai, esai


def _canopy_heat_geometry(case_data: Mapping[str, Any], tables: NoahMpTableBundle, *, device: torch.device) -> dict[str, Any]:
    """Remap material before interception, so precipitation uses the remapped donor."""
    vertical = _initial_vertical_state(case_data, device=device)
    snow_depth = torch.where(vertical["snow_water_equiv"] > 0., vertical["snow_depth"], 0.)
    leaf = _col_tensor(case_data, "tvxy", device=device)
    vegtype = _col_int(case_data, "vegtype", device=device)
    idx = vegtype - 1
    energy_tables = load_land_energy_tables(device=device, dtype=leaf.dtype, table_variant=tables.table_variant)
    lai, sai = _phenology(case_data, tables, snow_depth, device=device, effective=False)
    elai, esai = _phenology(case_data, tables, snow_depth, device=device)
    fraction = torch.clamp(_col_tensor(case_data, "shdmax", device=device), min=.05)
    fraction = torch.where((lai+sai > 0.) & (vegtype != tables.isbarren) & (vegtype != tables.isurban), fraction, 0.)
    cbiom = energy_tables.cbiom[idx]
    full_capacity = fraction*cbiom*torch.clamp(lai+sai, max=6.)*4188000.
    exposed = fraction*cbiom*torch.clamp(elai+esai, max=6.)*4188000.
    buried = full_capacity-exposed
    old = _optional_column(case_data, "canopy_heat_capacityxy", torch.full_like(
        vertical["temperature_snow_soil"][:, :2], -1.), device=device)
    cold = (old == -1.).all(1)
    torch_compat.assert_async((cold | (torch.isfinite(old).all(1) & (old >= 0.).all(1))).all(),
        "invalid canopy biomass heat capacity")
    old = torch.where(cold[:, None], torch.stack((exposed, buried), 1), old)
    # Select the native snow cell containing the centroid of the covered plant.
    hvt, hvb = tables.hvt[idx], tables.hvb[idx]
    short = (hvt > 0.) & (hvt <= 1.)
    plant_top = torch.where(short, hvt*torch.exp(-snow_depth/.2), hvt)
    plant_bottom = torch.where(short, 0., hvb)
    centroid_depth = snow_depth-.5*(plant_bottom+torch.minimum(plant_top, snow_depth))
    rows = torch.arange(4, device=device, dtype=torch.int64)[None, :]
    contains = (rows >= (vertical["snow_levels"]+3)[:, None]) & (
        -vertical["interface_depth"][:, :4] >= centroid_depth[:, None])
    layer = torch.where(contains, rows, 3).amin(1)
    snow_temperature = vertical["temperature_snow_soil"].gather(1, layer[:, None]).squeeze(1)
    old_buried = _optional_column(case_data, "tburxy", snow_temperature, device=device)
    old_buried = torch.where(cold, snow_temperature, old_buried)
    torch_compat.assert_async((torch.isfinite(old_buried) & (old_buried > 0.)).all(),
        "invalid buried biomass temperature")
    water_capacity = (_col_tensor(case_data, "canliqxy", device=device)*CP_LIQUID
        + _col_tensor(case_data, "canicexy", device=device)*CP_ICE)
    leaf, buried_temperature, calendar = remap_canopy_biomass_heat(
        old[:, 0], old[:, 1], exposed, buried, water_capacity, leaf, old_buried)
    overrides = {**case_data.get(SMOOTH_TENSOR_OVERRIDE_KEY, {}), "tvxy": leaf,
        "canopy_heat_capacityxy": torch.stack((exposed, buried), 1), "tburxy": buried_temperature}
    return {**case_data, SMOOTH_TENSOR_OVERRIDE_KEY: overrides,
        "_canopy_buried_layer": layer, "_canopy_calendar_heat": calendar}


def _compute_g_fields(case_data: Mapping[str, Any], tables: NoahMpTableBundle, *, device: torch.device) -> dict[str, torch.Tensor]:
    case_data["driver_options"]  # required input
    t1 = _col_tensor(case_data, "t1", device=device)
    ps = _col_tensor(case_data, "ps", device=device)
    prsl1 = _optional_column(case_data, "prsl1", ps * 0.995, device=device)
    qair, _ = _limit_q_and_qsat(case_data, device=device)
    eair = qair * prsl1 / (CON_EPS - CON_EPSM1 * qair)
    rhoair = (prsl1 + CON_EPSM1 * eair) / (NOAHMP_RAIR * t1)
    swdown = torch.where(_col_tensor(case_data, "xcoszin", device=device) <= 0.0, 0.0, _col_tensor(case_data, "dswsfc", device=device))
    rainn = _col_tensor(case_data, "rainn_mp", device=device)
    prcp_frozen = _col_tensor(case_data, "snow_mp", device=device) + _col_tensor(case_data, "graupel_mp", device=device) + _col_tensor(case_data, "ice_mp", device=device)
    prcp = _col_tensor(case_data, "rainc_mp", device=device) + rainn
    frozen_input = (rainn > 0.0) & (prcp_frozen > 0.0)
    safe_total = torch.where(frozen_input, prcp, 1.0)
    fpice = torch.where(frozen_input, torch.clamp(prcp_frozen / safe_total, max=1.0), 0.0)
    rain = prcp * (1.0 - fpice)
    snow = prcp * fpice
    vertical = _initial_vertical_state(case_data, device=device)
    elai, esai = _phenology(case_data, tables, vertical["snow_depth"], device=device)
    vegtype = _col_int(case_data, "vegtype", device=device)
    fveg = torch.clamp(_col_tensor(case_data, "shdmax", device=device), min=0.05)
    fveg = torch.where((vegtype == tables.isbarren) | (vegtype == tables.isurban) | (elai + esai <= 0.0), 0.0, fveg)
    indices, active_land_indices_cover_all = _active_land_selection(case_data, tables, device=device)
    bdfall = _fresh_snow_density(case_data, t1, device=device)
    zero_g = t1 * 0.0
    if indices is not None:
        (qrain_ground, qsnow_ground, canliq, canice, snow_depth_rate_ground,
         fwet_after_g, pahv, pahg, pahb) = _ground_precip_after_interception(
            case_data,
            tables,
            indices=indices,
            indices_cover_all=active_land_indices_cover_all,
            fveg=fveg if active_land_indices_cover_all else fveg[indices],
            elai=elai if active_land_indices_cover_all else elai[indices],
            esai=esai if active_land_indices_cover_all else esai[indices],
            device=device,
            dtype=t1.dtype,
            return_heat=True,
            bdfall=bdfall,
        )
        if active_land_indices_cover_all:
            cmc = canliq + canice
            canopy_liquid_after_g_all = canliq
            canopy_ice_after_g_all = canice
            qrain_ground_all = qrain_ground
            qsnow_ground_all = qsnow_ground
            snow_depth_rate_ground_all = snow_depth_rate_ground
            fwet_after_g_all = fwet_after_g
            pahv_all, pahg_all, pahb_all = pahv, pahg, pahb
        else:
            cmc = zero_g.scatter(0, indices, canliq + canice)
            canopy_liquid_after_g_all = zero_g.scatter(0, indices, canliq)
            canopy_ice_after_g_all = zero_g.scatter(0, indices, canice)
            qrain_ground_all = zero_g.scatter(0, indices, qrain_ground)
            qsnow_ground_all = zero_g.scatter(0, indices, qsnow_ground)
            snow_depth_rate_ground_all = zero_g.scatter(0, indices, snow_depth_rate_ground)
            fwet_after_g_all = zero_g.scatter(0, indices, fwet_after_g)
            pahv_all = zero_g.scatter(0, indices, pahv)
            pahg_all = zero_g.scatter(0, indices, pahg)
            pahb_all = zero_g.scatter(0, indices, pahb)
    else:
        cmc = zero_g
        canopy_liquid_after_g_all = zero_g
        canopy_ice_after_g_all = zero_g
        qrain_ground_all = zero_g
        qsnow_ground_all = zero_g
        snow_depth_rate_ground_all = zero_g
        fwet_after_g_all = zero_g
        pahv_all, pahg_all, pahb_all = zero_g, zero_g, zero_g
    dz = _active_dzsnso(vertical["interface_depth"], vertical["snow_levels"])
    return {
        "thair": t1,
        "qair": qair,
        "eair": eair,
        "rhoair": rhoair,
        "swdown": swdown,
        "rain": rain,
        "snow": snow,
        "fpice": fpice,
        "fveg": fveg,
        "elai": elai,
        "esai": esai,
        "cmc": cmc,
        "pahv": pahv_all,
        "pahg": pahg_all,
        "pahb": pahb_all,
        "dzsnso": dz,
        "_snow_depth": vertical["snow_depth"],
        "_snow_water_equiv": vertical["snow_water_equiv"],
        "_snow_levels": vertical["snow_levels"],
        "_temperature_snow_soil": vertical["temperature_snow_soil"],
        "_interface_depth": vertical["interface_depth"],
        "_snow_level_ice": vertical["snow_level_ice"],
        "_snow_level_liquid": vertical["snow_level_liquid"],
        "_snow_ice_frac_old": vertical["snow_ice_frac_old"],
        "_qrain_ground": qrain_ground_all,
        "_qsnow_ground": qsnow_ground_all,
        "_canopy_liquid_after_g": canopy_liquid_after_g_all,
        "_canopy_ice_after_g": canopy_ice_after_g_all,
        "_snow_depth_rate_ground": snow_depth_rate_ground_all,
        "_fwet_after_g": fwet_after_g_all,
        "_bdfall": bdfall,
    }


def _esat_glacier(t_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    esw = 100.0 * (6.107799961 + t_c * (0.4436518521 + t_c * (0.01428945805 + t_c * (0.0002650648471 + t_c * (0.000003031240396 + t_c * (0.00000002034080948 + t_c * 0.00000000006136820929))))))
    esi = 100.0 * (6.109177956 + t_c * (0.5034698970 + t_c * (0.01886013408 + t_c * (0.0004176223716 + t_c * (0.000005824720280 + t_c * (0.00000004838803174 + t_c * 0.0000000001838826904))))))
    desw = 100.0 * (0.4438099984 + t_c * (0.02857002636 + t_c * (0.0007938054040 + t_c * (0.00001215215065 + t_c * (0.0000001036561403 + t_c * (0.0000000003532421810 - t_c * 0.0000000000007090244804))))))
    desi = 100.0 * (0.5030305237 + t_c * (0.03773255020 + t_c * (0.001267995369 + t_c * (0.00002477563108 + t_c * (0.0000003005693132 + t_c * (0.000000002158542548 + t_c * 0.000000000007131097725))))))
    return esw, esi, desw, desi


def _snow_albedo_bats(
    cosz: torch.Tensor,
    *,
    fage: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # albedo_glacier zeroes both albedos and calls snowalb_bats_glacier only for cosz > 0. At cosz = -0.25 the
    # unguarded divisor is zero, and 0 * inf in the night shortwave products made the whole column NaN.
    day = cosz > 0.0
    cosz_day = torch.where(day, cosz, 1.0)
    cf1 = torch.div(1.0 + 0.5, 1.0 + 4.0 * cosz_day) - 0.5
    fzen = torch.clamp(cf1, min=0.0)
    if fage is None:
        albsni = torch.column_stack((cosz * 0.0 + 0.95, cosz * 0.0 + 0.65))
    else:
        albsni = torch.column_stack((0.95 * (1.0 - 0.2 * fage), 0.65 * (1.0 - 0.5 * fage)))
    albsnd = torch.column_stack((albsni[:, 0] + 0.4 * fzen * (1.0 - albsni[:, 0]), albsni[:, 1] + 0.4 * fzen * (1.0 - albsni[:, 1])))
    day = day[:, None]
    return torch.where(day, albsnd, 0.0), torch.where(day, albsni, 0.0)


def _selected_glacier_snow_age(
    *,
    dt: float,
    tg: torch.Tensor,
    sneqvo: torch.Tensor,
    sneqv: torch.Tensor,
    tauss: torch.Tensor,
    return_age: bool = False,
) -> torch.Tensor:
    """Return the BATS snow-age fraction (``snow_age``)."""

    dela0 = 1.0e-6 * dt
    arg = 5.0e3 * (1.0 / NOAHMP_TFRZ - 1.0 / tg)
    tage = torch.exp(arg) + torch.exp(torch.minimum(arg * 10.0, torch.zeros_like(arg))) + 0.3
    dels = torch.clamp(sneqv - sneqvo, min=0.0)  # SWEMX is 1 mm.
    aged = torch.clamp((tauss + dela0 * tage) * (1.0 - dels), min=0.0)
    aged = torch.where((sneqv <= 0.0) | (sneqv > 800.0), torch.zeros_like(aged), aged)
    return aged if return_age else aged / (aged + 1.0)


def _glacier_tsnosoi_step(
    *,
    stc: torch.Tensor,
    zsnso: torch.Tensor,
    dzsnso: torch.Tensor,
    df: torch.Tensor,
    hcpct: torch.Tensor,
    ssoil: torch.Tensor,
    snowh: torch.Tensor,
    tbot: torch.Tensor,
    snow_levels: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Port the ``tsnosoi_glacier`` heat solve for rows -2:4."""

    top = snow_levels + 1
    zbot = snowh * 0.0 - 8.0 - snowh
    zero = stc[:, 0] * 0.0
    # Coefficients and timestep scaling are independent across vertical rows.
    # Thomas elimination and back substitution below preserve source order.
    levels = torch.arange(-2, 5, device=stc.device, dtype=snow_levels.dtype)
    active_rows = top[:, None] <= levels[None, :]
    top_rows = top[:, None] == levels[None, :]
    mid_rows = active_rows[:, 1:6] & (top[:, None] < levels[None, 1:6])
    zero_col = zero[:, None]
    zero_six = zero_col.expand(-1, 6)
    zero_five = zero_col.expand(-1, 5)

    temp_top = -zsnso[:, 1:]
    denom_top = -zsnso[:, :-1] * hcpct[:, :-1]
    denom_top_safe = _masked_denominator(denom_top, top_rows[:, :-1])
    ddz_top = 2.0 / temp_top
    dtsdz_top = 2.0 * (stc[:, :-1] - stc[:, 1:]) / temp_top
    ddz_top_active = torch.where(top_rows[:, :-1], ddz_top, zero_six)
    dtsdz_top_active = torch.where(top_rows[:, :-1], dtsdz_top, zero_six)

    temp_mid = zsnso[:, :-2] - zsnso[:, 2:]
    denom_mid = (zsnso[:, :-2] - zsnso[:, 1:-1]) * hcpct[:, 1:-1]
    denom_mid_safe = _masked_denominator(denom_mid, mid_rows)
    ddz_mid = 2.0 / temp_mid
    dtsdz_mid = 2.0 * (stc[:, 1:-1] - stc[:, 2:]) / temp_mid
    ddz = torch.cat((ddz_top_active[:, :1],
                     torch.where(mid_rows, ddz_mid, ddz_top_active[:, 1:]),
                     zero_col), dim=1)
    dtsdz = torch.cat((dtsdz_top_active[:, :1],
                       torch.where(mid_rows, dtsdz_mid, dtsdz_top_active[:, 1:]),
                       zero_col), dim=1)

    ci_top = -df[:, :-1] * ddz[:, :-1] / denom_top_safe
    ci_top_active = torch.where(top_rows[:, :-1], ci_top, zero_six)
    bi_top_active = torch.where(top_rows[:, :-1], -ci_top, zero_six)
    eflux_top = df[:, :-1] * dtsdz_top - ssoil[:, None]
    rhsts_top_active = torch.where(top_rows[:, :-1], eflux_top / (-denom_top_safe), zero_six)
    ai_mid = -df[:, :-2] * ddz[:, :-2] / denom_mid_safe
    ci_mid = -df[:, 1:-1] * ddz[:, 1:-1] / denom_mid_safe
    eflux_mid = df[:, 1:-1] * dtsdz[:, 1:-1] - df[:, :-2] * dtsdz[:, :-2]

    is_bot = active_rows[:, 6]
    denom_bot = (zsnso[:, 5] - zsnso[:, 6]) * hcpct[:, 6]
    denom_bot_safe = _masked_denominator(denom_bot, is_bot)
    bottom_grad = (stc[:, 6] - tbot) / (0.5 * (zsnso[:, 5] + zsnso[:, 6]) - zbot)
    botflx = -df[:, 6] * bottom_grad
    eflux_bot = -botflx - df[:, 5] * dtsdz[:, 5]
    ai_bot = -df[:, 5] * ddz[:, 5] / denom_bot_safe
    ai = torch.cat((zero_col, torch.where(mid_rows, ai_mid, zero_five),
                    torch.where(is_bot, ai_bot, zero)[:, None]), dim=1)
    ci = torch.cat((ci_top_active[:, :1],
                    torch.where(mid_rows, ci_mid, ci_top_active[:, 1:]), zero_col), dim=1)
    bi = torch.cat((bi_top_active[:, :1],
                    torch.where(mid_rows, -(ai_mid + ci_mid), bi_top_active[:, 1:]),
                    torch.where(is_bot, -ai_bot, zero)[:, None]), dim=1)
    rhsts = torch.cat((rhsts_top_active[:, :1],
                       torch.where(mid_rows, eflux_mid / (-denom_mid_safe), rhsts_top_active[:, 1:]),
                       torch.where(is_bot, eflux_bot / (-denom_bot_safe), zero)[:, None]), dim=1)
    rhsts = torch.where(active_rows, rhsts * dt, rhsts)
    ai = torch.where(active_rows, ai * dt, ai)
    bi = torch.where(active_rows, 1.0 + bi * dt, bi)
    ci = torch.where(active_rows, ci * dt, ci)
    rhstsin_cols = tuple(rhsts.unbind(dim=1))
    ai_cols = tuple(ai.unbind(dim=1))
    bi_cols = tuple(bi.unbind(dim=1))
    ci_cols = tuple(ci.unbind(dim=1))
    ciin_cols = _replace_column_tuple(ci_cols, 6, zero)
    ciin = _columns_to_matrix(ciin_cols)
    bi_safe = _masked_denominator(bi, top_rows)
    p_cols = tuple(torch.where(top_rows, -ciin / bi_safe, ci).unbind(dim=1))
    delta_cols = tuple(torch.where(top_rows, rhsts / bi_safe, rhsts).unbind(dim=1))
    for iz in range(-1, 5):
        row = iz + 2
        mask = top < iz
        denom = bi_cols[row] + ai_cols[row] * p_cols[row - 1]
        denom_safe = _masked_denominator(denom, mask)
        # rosr12_glacier multiplies each numerator by the rounded reciprocal.
        inverse = 1.0 / denom_safe
        p_cols = _replace_column_tuple(p_cols, row, torch.where(mask, -ciin_cols[row] * inverse, p_cols[row]))
        delta_cols = _replace_column_tuple(
            delta_cols,
            row,
            torch.where(mask, (rhstsin_cols[row] - ai_cols[row] * delta_cols[row - 1]) * inverse, delta_cols[row]),
        )
    p_cols = _replace_column_tuple(p_cols, 6, delta_cols[6])
    for iz in range(3, -3, -1):
        row = iz + 2
        mask = top <= iz
        p_cols = _replace_column_tuple(p_cols, row, torch.where(mask, p_cols[row] * p_cols[row + 1] + delta_cols[row], p_cols[row]))

    return torch.where(active_rows, stc + _columns_to_matrix(p_cols), stc)

_glacier_tsnosoi_step_impl = _glacier_tsnosoi_step


def _glacier_tsnosoi_step(
    *,
    stc: torch.Tensor,
    zsnso: torch.Tensor,
    dzsnso: torch.Tensor,
    df: torch.Tensor,
    hcpct: torch.Tensor,
    ssoil: torch.Tensor,
    snowh: torch.Tensor,
    tbot: torch.Tensor,
    snow_levels: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    return _glacier_tsnosoi_step_impl(stc=stc, zsnso=zsnso, dzsnso=dzsnso, df=df, hcpct=hcpct, ssoil=ssoil, snowh=snowh, tbot=tbot, snow_levels=snow_levels, dt=dt)


def _glacier_combo_temperature(**kwargs):
    return _combo_temperature(
        **kwargs, freezing_temperature=NOAHMP_TFRZ, latent_heat=NOAHMP_GLACIER_HFUS,
    )


def _glacier_divide_snow_layers(
    *,
    stc: torch.Tensor,
    dzsnso: torch.Tensor,
    snice: torch.Tensor,
    snliq: torch.Tensor,
    snow_levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ordered source divide_glacier on fixed three-slot snow packs.

    Packing is essential: new layers are local slots 1:3 in Fortran, then
    written to the new global snow indices after the layer count changes.
    """
    count = -snow_levels
    slots = torch.arange(3, device=stc.device, dtype=torch.int64)[None, :]
    indices = torch.clamp(3 - count[:, None] + slots, max=2)
    live = slots < count[:, None]
    dz_pack = torch.where(live, dzsnso[:, :3].gather(1, indices), 0.0)
    ice_pack = torch.where(live, snice.gather(1, indices), 0.0)
    liq_pack = torch.where(live, snliq.gather(1, indices), 0.0)
    temp_pack = torch.where(live, stc[:, :3].gather(1, indices), 0.0)
    dz1, dz2, dz3 = dz_pack.unbind(1)
    ice1, ice2, ice3 = ice_pack.unbind(1)
    liq1, liq2, liq3 = liq_pack.unbind(1)
    t1, t2, t3 = temp_pack.unbind(1)

    split_one = (count == 1) & (dz1 > 0.05)
    dz1 = torch.where(split_one, dz1 / 2.0, dz1)
    ice1 = torch.where(split_one, ice1 / 2.0, ice1)
    liq1 = torch.where(split_one, liq1 / 2.0, liq1)
    dz2 = torch.where(split_one, dz1, dz2)
    ice2 = torch.where(split_one, ice1, ice2)
    liq2 = torch.where(split_one, liq1, liq2)
    t2 = torch.where(split_one, t1, t2)
    count = torch.where(split_one, 2, count)

    trim_top = (count > 1) & (dz1 > 0.05)
    # Inactive branches receive finite positive mass, before their division.
    safe_dz1 = torch.where(trim_top, dz1, 1.0)
    drr = torch.where(trim_top, dz1 - 0.05, 0.0)
    proportion = drr / safe_dz1
    rem_ice, rem_liq = proportion * ice1, proportion * liq1
    kept = 0.05 / safe_dz1
    combined = _glacier_combo_temperature(
        dz=dz2, wliq=liq2, wice=torch.where(trim_top, ice2, 1.0), temp=t2,
        dz2=drr, wliq2=rem_liq, wice2=rem_ice, temp2=t1)
    dz1 = torch.where(trim_top, 0.05, dz1)
    ice1 = torch.where(trim_top, kept * ice1, ice1)
    liq1 = torch.where(trim_top, kept * liq1, liq1)
    dz2 = torch.where(trim_top, combined[0], dz2)
    liq2 = torch.where(trim_top, combined[1], liq2)
    ice2 = torch.where(trim_top, combined[2], ice2)
    t2 = torch.where(trim_top, combined[3], t2)

    split_second = trim_top & (count <= 2) & (dz2 > 0.20)
    dtdz = (t1 - t2) / torch.where(split_second, (dz1 + dz2) / 2.0, 1.0)
    dz2 = torch.where(split_second, dz2 / 2.0, dz2)
    ice2 = torch.where(split_second, ice2 / 2.0, ice2)
    liq2 = torch.where(split_second, liq2 / 2.0, liq2)
    dz3 = torch.where(split_second, dz2, dz3)
    ice3 = torch.where(split_second, ice2, ice3)
    liq3 = torch.where(split_second, liq2, liq3)
    lower = t2 - dtdz * dz2 / 2.0
    freeze_limit = lower >= NOAHMP_TFRZ
    t3 = torch.where(split_second, torch.where(freeze_limit, t2, lower), t3)
    t2 = torch.where(split_second & ~freeze_limit, t2 + dtdz * dz2 / 2.0, t2)
    count = torch.where(split_second, 3, count)

    trim_second = (count > 2) & (dz2 > 0.20)
    safe_dz2 = torch.where(trim_second, dz2, 1.0)
    drr = torch.where(trim_second, dz2 - 0.20, 0.0)
    proportion = drr / safe_dz2
    rem_ice, rem_liq = proportion * ice2, proportion * liq2
    kept = 0.20 / safe_dz2
    combined = _glacier_combo_temperature(
        dz=dz3, wliq=liq3, wice=torch.where(trim_second, ice3, 1.0), temp=t3,
        dz2=drr, wliq2=rem_liq, wice2=rem_ice, temp2=t2)
    dz2 = torch.where(trim_second, 0.20, dz2)
    ice2 = torch.where(trim_second, kept * ice2, ice2)
    liq2 = torch.where(trim_second, kept * liq2, liq2)
    dz3 = torch.where(trim_second, combined[0], dz3)
    liq3 = torch.where(trim_second, combined[1], liq3)
    ice3 = torch.where(trim_second, combined[2], ice3)
    t3 = torch.where(trim_second, combined[3], t3)

    new_top = 3 - count[:, None]
    unpack = torch.clamp(slots - new_top, min=0)
    live = slots >= new_top
    def restore(original, columns):
        packed = torch.stack(columns, dim=1)
        return torch.where(live, packed.gather(1, unpack), original[:, :3])
    return (
        torch.cat((restore(stc, (t1, t2, t3)), stc[:, 3:]), dim=1),
        torch.cat((restore(dzsnso, (dz1, dz2, dz3)), dzsnso[:, 3:]), dim=1),
        restore(snice, (ice1, ice2, ice3)),
        restore(snliq, (liq1, liq2, liq3)), -count,
    )


def _glacier_phasechange_snow_opt2(
    *, stc: torch.Tensor, snice: torch.Tensor, snliq: torch.Tensor, snow_levels: torch.Tensor, snowh: torch.Tensor, sneqv: torch.Tensor, fact: torch.Tensor, dt: float,
):
    """Source opt_gla=2 snow phase change, retaining the ordered melt sum."""
    rows = torch.arange(3, device=stc.device)[None, :]
    live = rows >= (snow_levels + 3)[:, None]
    temp = stc[:, :3]
    ice, liq = snice, snliq
    mass = ice + liq
    imelt = torch.where(live & (ice > 0.0) & (temp >= NOAHMP_TFRZ), 1,
        torch.where(live & (liq > 0.0) & (temp < NOAHMP_TFRZ), 2, 0))
    phase = imelt > 0
    safe_fact = torch.where(phase, fact[:, :3], 1.0)
    hm = torch.where(phase, (temp - NOAHMP_TFRZ) / safe_fact, 0.0)
    temp = torch.where(phase, NOAHMP_TFRZ, temp)
    cancel = ((imelt == 1) & (hm < 0.0)) | ((imelt == 2) & (hm > 0.0))
    hm = torch.where(cancel, 0.0, hm)
    imelt = torch.where(cancel, 0, imelt)
    xm = hm * dt / NOAHMP_GLACIER_HFUS

    thin = (snow_levels == 0) & (sneqv > 0.0) & (stc[:, 3] >= NOAHMP_TFRZ)
    thin_fact = torch.where(thin, fact[:, 3], 1.0)
    thin_hm = (stc[:, 3] - NOAHMP_TFRZ) / thin_fact
    thin_xm = thin_hm * dt / NOAHMP_GLACIER_HFUS
    remaining = torch.clamp(sneqv - thin_xm, min=0.0)
    thin_heat = thin_hm - NOAHMP_GLACIER_HFUS * (sneqv - remaining) / dt
    soil_top = torch.where(thin,
        NOAHMP_TFRZ + torch.where(thin_heat > 0.0, thin_fact * thin_heat, 0.0),
        stc[:, 3])
    thin_depth = torch.clamp(remaining / torch.where(thin, sneqv, 1.0) * snowh, min=0.0)
    snowh = torch.where(thin, thin_depth, snowh)
    ponding = torch.where(thin, sneqv - remaining, 0.0)
    qmelt = torch.where(thin, torch.clamp(sneqv - remaining, min=0.0) / dt, 0.0)
    sneqv = torch.where(thin, remaining, sneqv)

    apply = (imelt > 0) & (torch.abs(hm) > 0.0)
    new_ice = torch.where(xm > 0.0, torch.clamp(ice - xm, min=0.0),
        torch.where(xm < 0.0, torch.minimum(mass, ice - xm), ice))
    heat = hm - NOAHMP_GLACIER_HFUS * (ice - new_ice) / dt
    new_liq = torch.clamp(mass - new_ice, min=0.0)
    residual = apply & (torch.abs(heat) > 0.0)
    phase_capacity = CP_ICE*new_ice + CP_LIQUID*new_liq
    phase_capacity = torch.where(residual & (phase_capacity > 0.), phase_capacity, 1.)
    temp = torch.where(residual, temp + dt*heat/phase_capacity, temp)
    temp = torch.where(residual & (new_liq * new_ice > 0.0), NOAHMP_TFRZ, temp)
    for row in range(3):
        qmelt = qmelt + torch.where(apply[:, row], torch.clamp(ice[:, row] - new_ice[:, row], min=0.0) / dt, 0.0)
    ice = torch.where(apply, new_ice, ice)
    liq = torch.where(apply, new_liq, liq)
    out_stc = torch.cat((temp, soil_top[:, None], stc[:, 4:]), dim=1)
    imelt = torch.cat((imelt, torch.zeros_like(stc[:, 3:], dtype=torch.int64)), dim=1)
    return out_stc, ice, liq, snowh, sneqv, imelt, ponding, qmelt

def _glacier_combine_snow_layers(**kwargs):
    depth = kwargs["dzsnso"][:,3]
    capacity = 1.e6*(.8194+.1309*.5*depth)*depth
    return _combine_land_snow_heat(
        soil_heat_capacity=capacity, **kwargs,
        freezing_temperature=NOAHMP_TFRZ, latent_heat=NOAHMP_GLACIER_HFUS,
    )[:11]


def _glacier_compact_snow_layers(*, stc: torch.Tensor, dzsnso: torch.Tensor, snice: torch.Tensor, snliq: torch.Tensor, snow_levels: torch.Tensor, imelt: torch.Tensor, ficeold: torch.Tensor, dt):
    top = snow_levels + 3
    dz_cols = list(dzsnso.unbind(1))
    burden = torch.zeros_like(snice[:, 0])
    for row in range(3):
        live = row >= top
        ice, liq, dz = snice[:, row], snliq[:, row], dz_cols[row]
        safe_dz = torch.where(live & (dz != 0.0), dz, 1.0)
        void = 1.0 - (ice / 917.0 + liq / 1000.0) / safe_dz
        compact = live & (void > .001) & (ice > .1)
        work_ice = torch.where(compact, ice, 1.0)
        work_liq = torch.where(compact, liq, 0.0)
        work_dz = torch.where(compact, dz, 1.0)
        work_temp = torch.where(compact, stc[:, row], NOAHMP_TFRZ)
        wx = work_ice + work_liq
        fice = work_ice / wx
        bi = work_ice / work_dz
        td = torch.clamp(NOAHMP_TFRZ - work_temp, min=0.0)
        ddz1 = -2.5e-6 * torch.exp(-.04 * td)
        ddz1 = torch.where(bi > 100., ddz1 * torch.exp(-46.e-3 * torch.clamp(bi-100., min=0.0)), ddz1)
        ddz1 = torch.where(work_liq > .01 * work_dz, ddz1 * 2., ddz1)
        ddz2 = -(burden + .5 * wx) * torch.exp(-.08 * td - .021 * bi) / 1.8e6
        ddz3 = -torch.clamp((ficeold[:, row] - fice) / torch.clamp(ficeold[:, row], min=1.e-6), min=0.0) / dt
        ddz3 = torch.where(imelt[:, row] == 1, ddz3, 0.0)
        change = torch.clamp((ddz1 + ddz2 + ddz3) * dt, min=-.5)
        updated = work_dz * (1.0 + change)
        updated = torch.minimum(torch.maximum(updated, wx / 500.), wx / 50.)
        dz_cols[row] = torch.where(compact, updated, dz)
        burden = burden + torch.where(live, ice + liq, 0.0)
    return torch.stack(dz_cols, dim=1)


def _glacier_precipitation_transfer(
    *, stc: torch.Tensor, dzsnso: torch.Tensor, snice: torch.Tensor, snliq: torch.Tensor,
    snow_levels: torch.Tensor, snowh: torch.Tensor, sneqv: torch.Tensor,
    qsnow: torch.Tensor, qrain: torch.Tensor, snowhin: torch.Tensor,
    sfctmp: torch.Tensor, dt: float,
):
    """Deposit physical donor enthalpy with its mass before glacier snow remapping."""
    rows = torch.arange(3, device=stc.device)[None, :]
    wet = (qsnow + qrain) > 0.
    layered = (snow_levels < 0) & wet
    top = rows == (snow_levels + 3)[:, None]
    deposited_ice = qsnow * dt
    deposited_liquid = qrain * dt
    capacity = CP_ICE * deposited_ice + CP_LIQUID * deposited_liquid
    ice, liquid, temperature = _snow_node_phase_heat(
        snice + torch.where(top, deposited_ice[:, None], 0.),
        snliq + torch.where(top, deposited_liquid[:, None], 0.), stc[:, :3],
        torch.where(top, capacity[:, None] * (sfctmp[:, None] - stc[:, :3]), 0.))
    selected = layered[:, None] & top
    snice = torch.where(selected, ice, snice)
    snliq = torch.where(selected, liquid, snliq)
    snow_temperature = torch.where(selected, temperature, stc[:, :3])
    snow_dz = torch.where(selected, dzsnso[:, :3] + snowhin[:, None]*dt, dzsnso[:, :3])

    thin = (snow_levels == 0) & wet
    total_ice = sneqv + deposited_ice
    soil_capacity = 1.e6*(.8194+.1309*.5*dzsnso[:, 3])*dzsnso[:, 3]
    remaining, ponded, soil_temperature = _thin_snow_phase_heat(
        soil_capacity, total_ice, stc[:, 3],
        capacity*(sfctmp-stc[:, 3]), liquid=deposited_liquid)
    phase_mass = total_ice - remaining
    new_depth = snowh + snowhin*dt
    melt_fraction = remaining / torch.where(total_ice > 0., total_ice, 1.)
    new_depth = torch.where(phase_mass > 0., new_depth*melt_fraction,
        new_depth-phase_mass/917.)
    snowh = torch.where(thin, new_depth, snowh)
    sneqv = torch.where(thin, remaining, sneqv)
    create = thin & (snowh >= .025) & (sneqv > 0.)
    new_node = create[:, None] & (rows == 2)
    snow_temperature = torch.where(new_node, soil_temperature[:, None], snow_temperature)
    snow_dz = torch.where(new_node, snowh[:, None], snow_dz)
    snice = torch.where(new_node, sneqv[:, None], snice)
    snliq = torch.where(new_node, 0., snliq)
    snow_levels = torch.where(create, -1, snow_levels)
    snowh = torch.where(create, 0., snowh)
    stc = torch.cat((snow_temperature,
        torch.where(thin, soil_temperature, stc[:, 3])[:, None], stc[:, 4:]), 1)
    dzsnso = torch.cat((snow_dz, dzsnso[:, 3:]), 1)
    return stc,dzsnso,snice,snliq,snow_levels,snowh,sneqv,torch.where(thin,ponded,0.)


def _glacier_percolate_snow(*, stc, dzsnso, snice, snliq, snow_levels, dt):
    """Drain layered glacier snow and retain its exported liquid enthalpy."""
    rows = torch.arange(3, device=stc.device)[None, :]
    active = rows >= (snow_levels + 3)[:, None]
    safe_dz = torch.where(active & (dzsnso[:, :3] != 0.), dzsnso[:, :3], 1.)
    vol_ice = torch.clamp(snice / (safe_dz * 917.), max=1.)
    epore = 1. - vol_ice
    vol_liq = torch.minimum(epore, snliq / (safe_dz * 1000.))
    qin = torch.zeros_like(stc[:, 0])
    liq_cols = list(snliq.unbind(1))
    ice_cols = list(snice.unbind(1))
    temperatures = list(stc[:, :3].unbind(1))
    donor_temperature = temperatures[0]
    for row in range(3):
        water = liq_cols[row] + qin
        receives = active[:, row] & (qin > 0.)
        transfer_heat = CP_LIQUID*qin*(donor_temperature-temperatures[row])
        ice, liquid, temperature = _snow_node_phase_heat(
            ice_cols[row], water, temperatures[row], transfer_heat)
        ice_cols[row] = torch.where(receives, ice, ice_cols[row])
        water = torch.where(receives, liquid, water)
        temperatures[row] = torch.where(receives, temperature, temperatures[row])
        own_ice = torch.clamp(ice_cols[row]/(safe_dz[:, row]*917.), max=1.)
        own_pore = 1.-own_ice
        own_liquid = torch.minimum(own_pore, water/(safe_dz[:, row]*1000.))
        qout = torch.clamp((own_liquid - .03 * own_pore) * dzsnso[:, row], min=0.)
        if row < 2:
            blocked = (own_pore < .05) | (epore[:, row+1] < .05)
            capacity = (1. - vol_ice[:, row+1] - vol_liq[:, row+1]) * dzsnso[:, row+1]
            qout = torch.where(blocked, 0., torch.minimum(qout, capacity.clamp_min(0.)))
        qout = torch.where(active[:, row], torch.minimum(qout * 1000., water), 0.)
        liq_cols[row] = torch.where(active[:, row], water - qout, liq_cols[row])
        qin = torch.where(active[:, row], qout, qin)
        donor_temperature = torch.where(active[:, row], temperatures[row], donor_temperature)
    stc = torch.cat((torch.stack(temperatures, 1), stc[:, 3:]), 1)
    return (stc, torch.stack(ice_cols, 1), torch.stack(liq_cols, 1),
            qin/dt, qin/dt*CP_LIQUID*(donor_temperature-NOAHMP_TFRZ))


def _glacier_snow_vapor(
    *, stc: torch.Tensor, snice: torch.Tensor, snow_levels: torch.Tensor,
    qsnsub: torch.Tensor, qsnfro: torch.Tensor, fsh: torch.Tensor, dt: float,
):
    """Transfer finite top-layer ice with its known condensed donor enthalpy."""
    top = torch.clamp(snow_levels + 3, max=2)
    live = snow_levels < 0
    ice = torch.where(live, snice.gather(1, top[:, None]).squeeze(1), 0.)
    temperature = torch.where(live, stc.gather(1, top[:, None]).squeeze(1), NOAHMP_TFRZ)
    available = torch.clamp(ice, min=0.)
    removed = torch.minimum(qsnsub * dt, available)
    sublimation = torch.where(live, torch.where(qsnsub * dt > available, available / dt, qsnsub), 0.)
    frost = torch.where(live, qsnfro, 0.)
    fsh = fsh + ((qsnsub - sublimation) - (qsnfro - frost)) * NOAHMP_HSUB
    mass = sublimation - frost
    heat = mass * (CP_ICE * (temperature - NOAHMP_TFRZ) - NOAHMP_GLACIER_HFUS)
    selected = live[:, None] & (torch.arange(3, device=snice.device)[None, :] == top[:, None])
    snice = torch.where(selected, snice - removed[:, None] + frost[:, None] * dt, snice)
    return snice, sublimation, frost, fsh, heat


def _glacier_reset_heat(*, stc, snice, snliq, snow_levels, sneqv):
    """Enthalpy of the prescribed ice additions and liquid/ice removals, in J/m2."""
    temp2 = torch.where(stc[:,2] < 100., stc[:,3], stc[:,2])
    temp1 = torch.where(stc[:,1] < 100., temp2, stc[:,1])
    temp0 = torch.where(stc[:,0] < 100., temp1, stc[:,0])
    prescribed = (15.,60.,525.)
    heat = torch.zeros_like(sneqv)
    for row,temperature in enumerate((temp0,temp1,temp2)):
        active = row >= snow_levels+3
        old_ice = torch.where(active,snice[:,row],0.)
        old_liquid = torch.where(active,snliq[:,row],0.)
        old_temperature = torch.where(active,stc[:,row],NOAHMP_TFRZ)
        heat = heat+(prescribed[row]-old_ice)*(CP_ICE*(temperature-NOAHMP_TFRZ)-NOAHMP_GLACIER_HFUS)
        heat = heat+CP_ICE*old_ice*(temperature-old_temperature)
        heat = heat-CP_LIQUID*old_liquid*(old_temperature-NOAHMP_TFRZ)
    heat = heat-torch.where(snow_levels==0,
        sneqv*(CP_ICE*(stc[:,3]-NOAHMP_TFRZ)-NOAHMP_GLACIER_HFUS),0.)
    return heat


def _glacier_snowwater_opt2(
    *, stc: torch.Tensor, dzsnso: torch.Tensor, snice: torch.Tensor, snliq: torch.Tensor, snow_levels: torch.Tensor, snowh: torch.Tensor, sneqv: torch.Tensor,
    qsnow: torch.Tensor, snowhin: torch.Tensor, sfctmp: torch.Tensor, qsnsub: torch.Tensor, qsnfro: torch.Tensor, qrain: torch.Tensor, imelt: torch.Tensor, ficeold: torch.Tensor, fsh: torch.Tensor, dt: float,
):
    """Package snowwater_glacier opt_gla2 with three fixed tensor snow slots."""
    zero = torch.zeros_like(snowh)
    sh2o = torch.zeros_like(stc[:, 3:])
    sice = torch.ones_like(sh2o)
    ponding1, ponding2 = zero, zero
    stc,dzsnso,snice,snliq,snow_levels,snowh,sneqv,precipitation_runoff = _glacier_precipitation_transfer(
        stc=stc,dzsnso=dzsnso,snice=snice,snliq=snliq,snow_levels=snow_levels,
        snowh=snowh,sneqv=sneqv,qsnow=qsnow,qrain=qrain,snowhin=snowhin,sfctmp=sfctmp,dt=dt)
    runoff_heat = precipitation_runoff/dt*CP_LIQUID*(stc[:,3]-NOAHMP_TFRZ)
    rows = torch.arange(3, device=stc.device)[None, :]
    dzsnso = _glacier_compact_snow_layers(stc=stc, dzsnso=dzsnso,
        snice=snice, snliq=snliq, snow_levels=snow_levels, imelt=imelt,
        ficeold=ficeold, dt=dt)
    stc, dzsnso, snice, snliq, snow_levels, snowh, sneqv, sh2o, sice, ponding1, ponding2 = _glacier_combine_snow_layers(
        stc=stc, dzsnso=dzsnso, snice=snice, snliq=snliq, snow_levels=snow_levels,
        snowh=snowh, sneqv=sneqv, sh2o=sh2o, sice=sice, ponding1=ponding1, ponding2=ponding2)
    runoff_heat = runoff_heat+(ponding1+ponding2)/dt*CP_LIQUID*(stc[:,3]-NOAHMP_TFRZ)
    stc, dzsnso, snice, snliq, snow_levels = _glacier_divide_snow_layers(
        stc=stc, dzsnso=dzsnso, snice=snice, snliq=snliq, snow_levels=snow_levels)

    # snowh2o_glacier: source changes surface fluxes if no layered snow remains.
    no_mass = sneqv == 0.0
    shallow = (snow_levels == 0) & (sneqv > 0.0)
    stop_exchange = no_mass | shallow
    fsh = torch.where(stop_exchange, fsh - (qsnfro - qsnsub) * NOAHMP_HSUB, fsh)
    qsnfro = torch.where(stop_exchange, 0.0, qsnfro)
    qsnsub = torch.where(stop_exchange, 0.0, qsnsub)
    gone = (snowh <= 1.e-8) | (sneqv <= 1.e-6)
    snowh = torch.where(gone, 0.0, snowh)
    sneqv = torch.where(gone, 0.0, sneqv)
    top = snow_levels + 3
    live = snow_levels < 0
    snice,qsnsub,qsnfro,fsh,vapor_condensed_heat = _glacier_snow_vapor(
        stc=stc,snice=snice,snow_levels=snow_levels,
        qsnsub=qsnsub,qsnfro=qsnfro,fsh=fsh,dt=dt)
    top_ice = snice.gather(1, torch.clamp(top, max=2)[:, None])[:, 0]
    remove = live & (top_ice < 1.e-6)
    combined = _glacier_combine_snow_layers(stc=stc, dzsnso=dzsnso,
        snice=snice, snliq=snliq, snow_levels=snow_levels, snowh=snowh,
        sneqv=sneqv, sh2o=sh2o, sice=sice, ponding1=ponding1, ponding2=ponding2)
    originals = (stc,dzsnso,snice,snliq,snow_levels,snowh,sneqv,sh2o,sice,ponding1,ponding2)
    state = tuple(torch.where(remove[:, None] if old.ndim == 2 else remove, new, old) for old,new in zip(originals,combined))
    newly_ponded = torch.where(remove,combined[9]+combined[10]-ponding1-ponding2,0.)
    runoff_heat = runoff_heat+newly_ponded/dt*CP_LIQUID*(state[0][:,3]-NOAHMP_TFRZ)
    stc,dzsnso,snice,snliq,snow_levels,snowh,sneqv,sh2o,sice,ponding1,ponding2 = state
    top = snow_levels + 3
    active = rows >= top[:, None]
    stc,snice,snliq,qsnbot,drainage_heat = _glacier_percolate_snow(
        stc=stc,dzsnso=dzsnso,snice=snice,snliq=snliq,snow_levels=snow_levels,dt=dt)
    runoff_heat = runoff_heat+drainage_heat
    qsnbot = qsnbot + precipitation_runoff / dt

    # snowh2o_glacier synchronizes aggregate SWE after the layer fluxes.
    exchanged_sneqv = zero
    for row in range(3):
        exchanged_sneqv = exchanged_sneqv + torch.where(active[:, row], snice[:, row], 0.0)
        exchanged_sneqv = exchanged_sneqv + torch.where(active[:, row], snliq[:, row], 0.0)
    sneqv = torch.where(snow_levels < 0, exchanged_sneqv, sneqv)
    glacier_reset_water_source = (zero + 600.) - sneqv
    glacier_reset_heat_source = _glacier_reset_heat(
        stc=stc,snice=snice,snliq=snliq,snow_levels=snow_levels,sneqv=sneqv)/dt

    # Source opt_gla2 resets the reservoir after water exchange, but keeps temperature.
    temp2 = torch.where(stc[:, 2] < 100., stc[:, 3], stc[:, 2])
    temp1 = torch.where(stc[:, 1] < 100., temp2, stc[:, 1])
    temp0 = torch.where(stc[:, 0] < 100., temp1, stc[:, 0])
    stc = torch.cat((torch.stack((temp0,temp1,temp2),dim=1),stc[:,3:]),dim=1)
    snice = torch.stack((zero+15.,zero+60.,zero+525.),dim=1)
    snliq = torch.zeros_like(snice)
    # snowwater_glacier forms signed soil thicknesses, then adds depths in order.
    zsoil = (zero-.1, zero-.4, zero-1., zero-2.)
    signed_dz = (zero-.05, zero-.2, zero-1.75, zsoil[0],
                 *(zsoil[i] - zsoil[i-1] for i in range(1, 4)))
    depths = [signed_dz[0]]
    for thickness in signed_dz[1:]:
        depths.append(depths[-1] + thickness)
    dzsnso = torch.stack(tuple(-thickness for thickness in signed_dz), dim=1)
    zsnso = torch.stack(depths, dim=1)
    snow_levels = torch.full_like(snow_levels,-3)
    return stc,dzsnso,snice,snliq,snow_levels,zero+2.,zero+600.,zsnso,qsnbot,zero,ponding1,ponding2,fsh,qsnsub,qsnfro,glacier_reset_water_source,vapor_condensed_heat,runoff_heat,glacier_reset_heat_source

_glacier_snowwater_opt2_impl = _glacier_snowwater_opt2


def _glacier_snowwater_opt2(**kwargs: torch.Tensor | float) -> tuple[torch.Tensor, ...]:
    return _glacier_snowwater_opt2_impl(**kwargs)


def _glacier_flux(
    case_data: Mapping[str, Any],
    *,
    device: torch.device,
    table_variant: str = PACKAGE_TABLE_VARIANT,
) -> dict[str, torch.Tensor]:
    im = int(case_data["dimensions"]["im"])
    dt = float(case_data["driver_options"]["delt"])
    t1 = _col_tensor(case_data, "t1", device=device)
    qair, _ = _limit_q_and_qsat(case_data, device=device)
    ps = _col_tensor(case_data, "ps", device=device)
    prsl1 = _optional_column(case_data, "prsl1", ps * 0.995, device=device)
    prslk1 = _optional_column(case_data, "prslk1", working_power(prsl1 / 100000.0, 0.2854), device=device)
    prslki = _optional_column(case_data, "prslki", 1.0 / prslk1, device=device)
    eair = qair * prsl1 / (CON_EPS - CON_EPSM1 * qair)
    rhoair = (prsl1 + CON_EPSM1 * eair) / (NOAHMP_RAIR * t1)
    swdown = torch.where(_col_tensor(case_data, "xcoszin", device=device) <= 0.0, 0.0, _col_tensor(case_data, "dswsfc", device=device))
    solad = torch.column_stack((swdown * 0.35, swdown * 0.35))
    solai = torch.column_stack((swdown * 0.15, swdown * 0.15))
    albsnd, albsni = _snow_albedo_bats(
        _col_tensor(case_data, "xcoszin", device=device),
        fage=None,
    )
    sag = (solad * (1.0 - albsnd) + solai * (1.0 - albsni)).sum(dim=1)
    fsr = (solad * albsnd + solai * albsni).sum(dim=1)
    fsa = sag
    vertical = _initial_vertical_state(case_data, device=device)
    zsnso = vertical["interface_depth"]
    top_row = vertical["snow_levels"] + 3
    rows = torch.arange(7, device=device)[None, :]
    prev_z = torch.cat((torch.zeros_like(zsnso[:, :1]), zsnso[:, :-1]), dim=1)
    dz = torch.where(rows == top_row[:, None], -zsnso, prev_z - zsnso)
    snice = vertical["snow_level_ice"]
    snliq = vertical["snow_level_liquid"]
    stc = vertical["temperature_snow_soil"]
    _mat_tensor(case_data, "smc", device=device)  # required inputs
    _mat_tensor(case_data, "slc", device=device)
    zero = t1 * 0.0
    snow_active = torch.arange(3, device=device)[None, :] >= top_row[:, None]
    snow_dz = torch.where(snow_active, dz[:, :3], 1.0)
    snicev = torch.clamp(snice / (snow_dz * 917.0), max=1.0)
    snliqv = torch.minimum(1.0 - snicev, snliq / (snow_dz * 1000.0))
    snow_conductivity = torch.full_like(snice, 0.35)
    snow_df = torch.where(snow_active, snow_conductivity, 0.0)
    snow_hcpct = torch.where(snow_active, (CP_ICE*917.) * snicev + (CP_LIQUID*1000.) * snliqv, 0.0)
    df_cols = (*snow_df.unbind(1), zero, zero, zero, zero)
    hcpct_cols = (*snow_hcpct.unbind(1), zero, zero, zero, zero)
    for soil in range(4):
        row = soil + 3
        # glacier thermoprop: zmid = 0.5*dzsnso(iz), then + dzsnso(iz2) for iz2 = 1..iz-1, in order
        # (torch.sum would add in a vector-width dependent order, a compiled sum in another).
        zmid = 0.5 * dz[:, row]
        for upper in range(3, row):
            zmid = zmid + dz[:, upper]
        hcpct_cols = _replace_column_tuple(hcpct_cols, row, 1.0e6 * (0.8194 + 0.1309 * zmid))
        df_cols = _replace_column_tuple(df_cols, row, 0.32333 + 0.10073 * zmid)
    snowh = vertical["snow_depth"]
    no_layer = vertical["snow_levels"] == 0
    surface_df = torch.where(no_layer,
        (df_cols[3] * dz[:, 3] + .35 * snowh) / (snowh + dz[:, 3]),
        (df_cols[3] * dz[:, 3] + df_cols[2] * dz[:, 2]) / (dz[:, 2] + dz[:, 3]))
    df_cols = _replace_column_tuple(df_cols, 3, surface_df)
    df = _columns_to_matrix(df_cols)
    hcpct = _columns_to_matrix(hcpct_cols)
    snowh = vertical["snow_depth"]
    z0m = t1 * 0.0 + 0.002
    wind_mag = torch.sqrt(_col_tensor(case_data, "u1", device=device) ** 2 + _col_tensor(case_data, "v1", device=device) ** 2)
    ur = torch.clamp(wind_mag, min=1.0)
    zref = _col_tensor(case_data, "zf", device=device)
    z0h = z0m * torch.exp(-0.1 * 0.4 * 258.2 * torch.sqrt((ur * 0.4 / torch.log(zref / z0m)) * z0m))
    gamma = NOAHMP_CPAIR * prsl1 / (CON_EPS * NOAHMP_HSUB)
    top = top_row[:, None]
    cgh = 2.0 * df.gather(1, top)[:, 0] / dz.gather(1, top)[:, 0]
    top_stc = stc.gather(1, top)[:, 0]
    tg = _optional_column(case_data, "tgxy", _col_tensor(case_data, "tskin", device=device), device=device)
    ch = _col_tensor(case_data, "ch", device=device)
    cm = _col_tensor(case_data, "cm", device=device)
    fh2 = zero
    fv = zero
    previous = None
    for _ in range(2):
        tvsi = tg * (1.0 + 0.61 * torch.clamp(qair, min=1.0e-8))
        # The glacier source uses sfc_diff.stability, not Noah-MP's canopy inversion.
        exchange = surface_stability(
            z1=_col_tensor(case_data, "zf", device=device),
            tv1=t1 * (1.0 + 0.61 * torch.clamp(qair, min=1.0e-8)),
            thv1=t1 * prslki * (1.0 + 0.61 * torch.clamp(qair, min=1.0e-8)),
            wind=ur,
            z0max=z0m,
            ztmax=z0h,
            tvs=tvsi,
            thsfc_loc=True,
            zvfun=zero,
            gdx=torch.sqrt(_col_tensor(case_data, "garea", device=device)),
            gravity=NOAHMP_GRAV,
        )
        fh2, cm, ch, fv = (exchange[name] for name in ("fh2", "cm", "ch", "ustar"))
        rahb = torch.clamp(1.0 / (ch * ur), min=1.0)
        t_c = torch.clamp(tg - NOAHMP_TFRZ, min=-50.0, max=50.0)
        esw, esi, desw, desi = _esat_glacier(t_c)
        esi = torch.where(t_c > 0.0, esw, esi)
        desi = torch.where(t_c > 0.0, desw, desi)
        csh = rhoair * NOAHMP_CPAIR / rahb
        cev = torch.where(snowh > 0.0, rhoair * NOAHMP_CPAIR / gamma / (1.0 + rahb), 0.0)
        irb = 0.98 * NOAHMP_SB * _pow4(tg) - 0.98 * _col_tensor(case_data, "dlwflx", device=device)
        shb = csh * (tg - t1)
        evb = cev * (esi - eair)
        ghb = cgh * (tg - top_stc)
        dtg = (sag - irb - shb - evb - ghb) / (4.0 * 0.98 * NOAHMP_SB * tg.pow(3) + csh + cev * desi + cgh)
        irb = irb + 4.0 * 0.98 * NOAHMP_SB * tg.pow(3) * dtg
        shb = shb + csh * dtg
        evb = evb + cev * desi * dtg
        ghb = ghb + cgh * dtg
        tg = tg + dtg
        if previous is not None:
            tg, irb, shb, evb, ghb, fh2, cm, ch, fv = tuple(
                torch.where(ur < 2.0, current, old)
                for current, old in zip((tg, irb, shb, evb, ghb, fh2, cm, ch, fv), previous, strict=True)
            )
        previous = (tg, irb, shb, evb, ghb, fh2, cm, ch, fv)
    t_c = torch.clamp(tg - NOAHMP_TFRZ, min=-50.0, max=50.0)
    esw, esi, _desw, _desi = _esat_glacier(t_c)
    esi = torch.where(t_c > 0.0, esw, esi)
    qsfc = CON_EPS * esi / (prsl1 + CON_EPSM1 * esi)
    ehb2 = fv * 0.4 / fh2
    ehb2_safe = torch.where(ehb2 < 1.0e-5, 1.0, ehb2)  # benign divisor in the unselected branch (finite backward)
    t2m = torch.where(ehb2 < 1.0e-5, tg, tg - shb / (rhoair * NOAHMP_CPAIR) / ehb2_safe)
    q2e = torch.where(ehb2 < 1.0e-5, qsfc, qsfc - evb / (NOAHMP_HSUB * rhoair) * (1.0 / ehb2_safe + 1.0))
    fire = _col_tensor(case_data, "dlwflx", device=device) + irb
    trad = working_power((fire - (1.0 - 0.98) * _col_tensor(case_data, "dlwflx", device=device)) / (0.98 * NOAHMP_SB), 0.25)
    stc = _glacier_tsnosoi_step(
        stc=stc,
        zsnso=zsnso,
        dzsnso=dz,
        df=df,
        hcpct=hcpct,
        ssoil=ghb,
        snowh=snowh,
        tbot=torch.clamp(_col_tensor(case_data, "tg3", device=device), max=263.15),
        snow_levels=vertical["snow_levels"],
        dt=dt,
    )
    source_sneqv = vertical["snow_water_equiv"]
    imelt_out = torch.zeros_like(stc, dtype=torch.int64)
    ponding = zero
    active_rows = rows >= top_row[:, None]
    fact = dt / torch.where(active_rows, hcpct * dz, 1.0)
    stc,snice,snliq,snowh,source_sneqv,imelt_out,ponding,_ = _glacier_phasechange_snow_opt2(
        stc=stc,snice=snice,snliq=snliq,snow_levels=vertical["snow_levels"],
        snowh=snowh,sneqv=source_sneqv,fact=fact,dt=dt)
    sfctmp = t1
    precip = 1000.0 * _col_tensor(case_data, "tprcp", device=device) / dt
    fpice = torch.where(
        sfctmp > NOAHMP_TFRZ + 2.5,
        0.0,
        torch.where(
            sfctmp <= NOAHMP_TFRZ + 0.5,
            1.0,
            torch.where(sfctmp <= NOAHMP_TFRZ + 2.0, 1.0 - (-54.632 + 0.2 * sfctmp), 0.6),
        ),
    )
    if _has_column(case_data, "precipitation_heat_flux"):
        if int(case_data["driver_options"]["iopt_snf"]) not in {4, 5}:
            raise ValueError("explicit glacier precipitation enthalpy requires supplied liquid/ice phases")
        precip = (_col_tensor(case_data, "rainc_mp", device=device)
            + _col_tensor(case_data, "rainn_mp", device=device))
        frozen = (_col_tensor(case_data, "snow_mp", device=device)
            + _col_tensor(case_data, "graupel_mp", device=device)
            + _col_tensor(case_data, "ice_mp", device=device))
        torch_compat.assert_async(((precip >= 0.) & (frozen >= 0.) & (frozen <= precip)).all(),
            "invalid glacier precipitation phase mass")
        fpice = torch.where(precip > 0., frozen/torch.where(precip > 0., precip, 1.), 0.)
        heat = _col_tensor(case_data, "precipitation_heat_flux", device=device)
        sfctmp = precipitation_temperature(heat, precip*(1.-fpice), precip*fpice)
        torch_compat.assert_async((torch.isfinite(heat) & torch.isfinite(sfctmp) & (sfctmp > 0.)
            & ((precip > 0.) | (heat == 0.))).all(), "invalid paired glacier precipitation mass/enthalpy")
    qsnow = precip * fpice
    bdfall = torch.clamp(67.92 + 51.25 * torch.exp((t1 - NOAHMP_TFRZ) / 2.59), max=120.0)
    qsnsub = torch.clamp(evb / NOAHMP_HSUB, min=0.0)
    qsnfro = torch.abs(torch.clamp(evb / NOAHMP_HSUB, max=0.0))
    esnow = qsnsub * 2.83e6
    phase_runoff_heat = ponding/dt*CP_LIQUID*(stc[:,3]-NOAHMP_TFRZ)
    stc,_,snice,snliq,snow_levels_out,snowh,source_sneqv,zsnso_reset,qsnbot,runsub,ponding1,ponding2,shb,qsnsub,qsnfro,glacier_reset_water_source,vapor_condensed_heat,runoff_heat,glacier_reset_heat_source = _glacier_snowwater_opt2(
        stc=stc,dzsnso=dz,snice=snice,snliq=snliq,snow_levels=vertical["snow_levels"],
        snowh=snowh,sneqv=source_sneqv,qsnow=qsnow,snowhin=qsnow/bdfall,
        sfctmp=sfctmp,qsnsub=qsnsub,qsnfro=qsnfro,qrain=precip*(1.0-fpice),
        imelt=imelt_out,ficeold=vertical["snow_ice_frac_old"],fsh=shb,dt=dt)
    runoff_heat = runoff_heat+phase_runoff_heat
    evb = (qsnsub - qsnfro) * NOAHMP_HSUB
    runsrf = (ponding + ponding1 + ponding2) / dt + qsnbot
    smc_final = torch.column_stack((zero + 1.0, zero + 1.0, zero + 1.0, zero + 1.0))
    sh2o_final = zero[:, None].expand(im, 4)
    outputs = {
        "isnow": snow_levels_out,
        "swdown": swdown,
        "fsa": fsa,
        "fsr": fsr,
        "fira": irb,
        "fsh": shb,
        "fgev": evb,
        "land_vapor_heat_flux": evb + vapor_condensed_heat,
        "land_vapor_flux": qsnsub - qsnfro,
        "ssoil": ghb,
        "trad": trad,
        "edir": qsnsub - qsnfro,
        "runsrf": runsrf,
        "runsub": runsub,
        "sag": sag,
        "albedo": torch.where(swdown != 0.0, fsr / torch.where(swdown != 0.0, swdown, 1.0), -999.9),
        "qsnbot": qsnbot,
        "ponding": ponding,
        "ponding1": ponding1,
        "ponding2": ponding2,
        "t2m": t2m,
        "q2e": q2e,
        "qsfc": qsfc,
        "surface_temperature": tg,
        "z0h_total": z0h,
        "emissi": t1 * 0.0 + 0.98,
        "fpice": fpice,
        "ch2b": ehb2,
        "esnow": esnow,
        "imelt": imelt_out.to(dtype=smc_final.dtype),
        "smc": smc_final,
        "sh2o": sh2o_final,
        "stc": stc,
        "zsnso": zsnso_reset,
        "snice": snice,
        "snliq": snliq,
        "_snowh": snowh,
        "_sneqv": source_sneqv,
        "_glacier_reset_water_source": glacier_reset_water_source,
        "_albd": albsnd,
        "_albi": albsni,
        "_qsnow": qsnow,
        "_exchange_heat_total": torch.clamp(ch * ur, max=1.0),
    }
    outputs.update(_glacier_reset_heat_source=glacier_reset_heat_source,
        _glacier_runoff_heat_flux=runoff_heat)
    return outputs


def _compute_l(
    case_data: Mapping[str, Any],
    tail: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    table_variant: str = PACKAGE_TABLE_VARIANT,
) -> dict[str, torch.Tensor]:
    t1 = _col_tensor(case_data, "t1", device=device)
    q1 = _col_tensor(case_data, "q1", device=device)
    qforcing, _ = _limit_q_and_qsat(case_data, device=device)
    ps = _col_tensor(case_data, "ps", device=device)
    prsl1 = _optional_column(case_data, "prsl1", ps * 0.995, device=device)
    prslki = _optional_column(case_data, "prslki", 1.0 / working_power(prsl1 / 100000.0, 0.2854), device=device)
    virtual_temperature_for_density = t1 * (1.0 + CON_FVIRT * torch.clamp(q1, min=1.0e-8))
    virtfac_raw = 1.0 + CON_FVIRT * torch.clamp(q1, min=1.0e-8)
    zf = _col_tensor(case_data, "zf", device=device)
    z0max = torch.minimum(torch.clamp(tail["z0_total"], min=1.0e-6), zf)
    ztmax = torch.clamp(tail["z0h_total"], min=1.0e-6)
    wind = _col_tensor(case_data, "wind", device=device)
    if int(case_data["driver_options"].get("iopt_sfc", 3)) == 4:
        initial_ustar = _prepared_column_tensor(case_data, "ustar1", device=device, dtype=t1.dtype)
        if initial_ustar is None:
            initial_ustar = torch.full_like(t1, 0.1)
        (
            _qsfc,
            ustar,
            cm_speed,
            _ch_speed,
            _ch2_speed,
            _cq2_speed,
            _rmol,
            rb,
            fm,
            fh,
            stress,
            fm10,
            fh2,
            exchange_wind,
            _flhc,
            _flqc,
        ) = _sfcdif4_impl(
            temperature_forcing=t1,
            prsl1=prsl1,
            ps=ps,
            pblh=_col_tensor(case_data, "pblh", device=device),
            garea=_col_tensor(case_data, "garea", device=device),
            u1=_col_tensor(case_data, "u1", device=device),
            v1=_col_tensor(case_data, "v1", device=device),
            qair=qforcing,
            tsk=tail["surface_temperature"],
            zlvl=zf,
            z0m=z0max,
            snowh=_col_tensor(case_data, "snwdph", device=device),
            hfx=tail["sensible_heat_total"],
            # As the exported evap (see _final_o_from_penman_flat_impl): GFS v17 passes evap / con_hvap here.
            qfx=tail["evaporation_total"],
            qsfc=tail["spec_humidity_surface"],
            ustar=initial_ustar,
        )
        cm = cm_speed / exchange_wind
        ch = tail["exchange_heat_total"]
    else:
        zvfun = None
        if "vegetation_fraction" in tail:
            squared = torch.clamp((z0max - 0.1) / 0.9, min=0.0, max=1.0) * torch.clamp(tail["vegetation_fraction"], min=0.1)
            positive = squared > 0.0
            # The clipped-zero region is constant; sqrt(0) has a singular slope.
            zvfun = torch.where(positive, torch.sqrt(torch.where(positive, squared, 1.0)), 0.0)
        rb, fm, fh, fm10, fh2, cm, ch, stress, ustar = gfs_stability(
            z1=zf,
            tv1=virtual_temperature_for_density,
            thv1=t1 * prslki * virtfac_raw,
            wind=wind,
            z0max=z0max,
            ztmax=ztmax,
            tvs=tail["surface_temperature"] * virtfac_raw,
            thsfc_loc=True,
            gravity=CON_G,
            zvfun=zvfun,
            gdx=torch.sqrt(_col_tensor(case_data, "garea", device=device)),
        )
    _ = qforcing
    density = prsl1 / (CON_RD * virtual_temperature_for_density)
    rah = torch.maximum(torch.ones_like(t1), 1.0 / (ch * wind))
    return {
        "rb1": rb,
        "fm1": fm,
        "fh1": fh,
        "fm101": fm10,
        "fh21": fh2,
        "cm": cm,
        "ch": ch,
        "stress1": stress,
        "ustar1": ustar,
        "rah_total": rah,
        "cah_total": density * CON_CP / rah,
    }


def _penman(case_data: Mapping[str, Any], tail: Mapping[str, torch.Tensor], l_fields: Mapping[str, torch.Tensor], *, device: torch.device) -> dict[str, torch.Tensor]:
    t1 = _col_tensor(case_data, "t1", device=device)
    ps = _col_tensor(case_data, "ps", device=device)
    prsl1 = _optional_column(case_data, "prsl1", ps * 0.995, device=device)
    prslki = _optional_column(case_data, "prslki", 1.0 / working_power(prsl1 / 100000.0, 0.2854), device=device)
    qforcing, qsat = _limit_q_and_qsat(case_data, device=device)
    potential_temperature = t1 * prslki
    virtual_temperature = t1 * (1.0 + 0.61 * qforcing)
    dqsdt = qsat * PENMAN_A23M4 / (t1 - PENMAN_A4).pow(2)
    precip = 1000.0 * _col_tensor(case_data, "tprcp", device=device) / float(case_data["driver_options"]["delt"])
    srflag = _col_tensor(case_data, "srflag", device=device)
    is_snowing = (precip > 0.0) & (srflag > 0.0)
    is_freeze_rain = (precip > 0.0) & (srflag <= 0.0) & (t1 <= 275.15)
    ch_noahmp = l_fields["ch"] * _col_tensor(case_data, "wind", device=device)
    delta = 2488.8 * dqsdt
    t24 = t1 * t1 * t1 * t1
    rr = t24 * 6.48e-8 / (prsl1 * ch_noahmp) + 1.0
    rho = prsl1 / (CON_RD * virtual_temperature)
    rch = rho * CON_CP * ch_noahmp
    rr = torch.where((~is_snowing) & (precip > 0.0), rr + 4185.5 * precip / rch, rr)
    rr = torch.where(is_snowing, rr + (2106.0 * srflag + 4185.5 * (1.0 - srflag)) * precip / rch, rr)
    fnet = tail["sw_absorbed_total"] + _col_tensor(case_data, "dlwflx", device=device) - tail["emissivity_total"] * 5.6704e-8 * t24 - tail["ground_heat_total"]
    fnet = torch.where(is_freeze_rain, fnet + PENMAN_LSUBF * precip, fnet)
    rad = fnet / rch + potential_temperature - t1
    latent = 2.501e6
    potential_evap = ((2488.8 * (qsat - qforcing)) * rr + rad * delta) / (delta + rr) * rch / latent
    return {
        "potential_temperature": potential_temperature,
        "virtual_temperature": virtual_temperature,
        "penman_radiation": tail["sw_absorbed_total"] + _col_tensor(case_data, "dlwflx", device=device),
        "dqsdt": dqsdt,
        "potential_evaporation": potential_evap,
        "is_snowing": is_snowing,
        "is_freeze_rain": is_freeze_rain,
    }


def _final_o_fields_from_penman(
    case_data: Mapping[str, Any],
    tail: Mapping[str, torch.Tensor],
    m_fields: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    table_variant: str = PACKAGE_TABLE_VARIANT,
) -> dict[str, torch.Tensor]:
    q1 = _col_tensor(case_data, "q1", device=device)
    t1 = _col_tensor(case_data, "t1", device=device)
    result = _final_o_from_penman_flat_impl(q1=q1, t1=t1, ps=_col_tensor(case_data, "ps", device=device), temperature_radiative=tail["temperature_radiative"], surface_temperature=tail["surface_temperature"], sensible_heat_total=tail["sensible_heat_total"], latent_heat_total=tail["latent_heat_total"], evaporation_total=tail["evaporation_total"], potential_evaporation=m_fields["potential_evaporation"], runoff_surface=tail["runoff_surface"], spec_humidity_surface=tail["spec_humidity_surface"], soil_moisture_vol=tail["soil_moisture_vol"], temperature_snow_soil=tail["temperature_snow_soil"], use_surface_temperature=False, prsl1_input=_optional_column(case_data, "prsl1", _col_tensor(case_data, "ps", device=device) * 0.995, device=device))
    return dict(zip(PRODUCTION_OUTPUT_FIELDS, result, strict=True))


def _final_o_from_penman_flat_impl(
    *,
    q1: torch.Tensor,
    t1: torch.Tensor,
    ps: torch.Tensor,
    temperature_radiative: torch.Tensor,
    surface_temperature: torch.Tensor,
    sensible_heat_total: torch.Tensor,
    latent_heat_total: torch.Tensor,
    evaporation_total: torch.Tensor,
    potential_evaporation: torch.Tensor,
    runoff_surface: torch.Tensor,
    spec_humidity_surface: torch.Tensor,
    soil_moisture_vol: torch.Tensor,
    temperature_snow_soil: torch.Tensor,
    use_surface_temperature: bool,
    prsl1_input: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Final driver outputs from flat tensor arguments, for eager and compiled calls."""

    prsl1 = ps * 0.995 if prsl1_input is None else prsl1_input
    virtual_temperature_for_density = t1 * (1.0 + CON_FVIRT * torch.clamp(q1, min=1.0e-8))
    density = prsl1 / (CON_RD * virtual_temperature_for_density)
    return (
        torch.zeros((), device=t1.device, dtype=torch.int64),
        surface_temperature if use_surface_temperature else temperature_radiative,
        sensible_heat_total / density / CON_CP,
        # Deliberate change from GFS v17 (noahmpdrv exports evap = latent heat / density / con_hvap): the
        # moisture flux is the water Noah-MP removes, (ecan + etran + edir) / density. One latent heat for every
        # phase misstates the water where it sublimates (snow, ice), so the atmosphere gained a different water
        # mass than the land lost; the exported evap now closes the coupled water budget.
        evaporation_total / density,
        potential_evaporation,
        runoff_surface,
        spec_humidity_surface,
        soil_moisture_vol,
        temperature_snow_soil[:, 3:7],
    )


NOAHMP_DRIVER_PLAN_KEY = "_noahmp_driver_plan"


def _physical_partitions(case_data: Mapping[str, Any], tables: NoahMpTableBundle, *, live_activity: bool = False) -> tuple[list[int], list[int]]:
    """Prepare selectors from the physical grid controls.

    Prepared control tensors must agree with their immutable host grid. Smooth
    forcing overrides are sliced separately and retain their autograd connection.
    """
    _check_grid_controls(case_data, _grid_controls(case_data, live_activity=live_activity), live_activity=live_activity)
    return _host_partitions(case_data, tables, live_activity=live_activity)


def _grid_controls(case_data: Mapping[str, Any], *, live_activity: bool,
                   device: torch.device | None = None, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    """The immutable host grid controls as device tensors (with the dry mask under live activity).

    Each is in its prepared tensor's dtype when the case has one, else in the column dtype (the
    check converts it to the prepared dtype then, as a direct conversion of the host values).
    """
    columns = case_data["columns"]
    prepared = case_data.get(PREPARED_TENSOR_COLUMNS_KEY, {})
    controls = {}
    for name in (("dry", "vegtype") if live_activity else ("vegtype", "dry", "flag_iter")):
        if name in prepared or device is not None:
            actual = prepared.get(name)
            real = actual.dtype if actual is not None else _column_dtype(columns[0][name])
            real = dtype if dtype is not None and real.is_floating_point else real
            where = actual.device if actual is not None else device
            controls[name] = static_tensor([column[name] for column in columns], device=where, dtype=real)
            if live_activity and name == "vegtype":
                controls["_dry"] = static_tensor([column["dry"] for column in columns], device=where, dtype=torch.bool)
    return controls


def _check_grid_controls(case_data: Mapping[str, Any], controls: Mapping[str, torch.Tensor], *, live_activity: bool) -> None:
    prepared = case_data.get(PREPARED_TENSOR_COLUMNS_KEY, {})
    for name in (("dry", "vegtype") if live_activity else ("vegtype", "dry", "flag_iter")):
        if name in prepared:
            valid = prepared[name] == controls[name].to(prepared[name].dtype)
            if live_activity and name == "vegtype":
                # UFS temporarily reclassifies sea ice; noahmpdrv skips dry=false cells.
                valid = valid | ~controls["_dry"]
            torch_compat.assert_async(torch.all(valid), "physical grid controls changed; reprepare Noah-MP inputs: " + name)


def _host_partitions(case_data: Mapping[str, Any], tables: NoahMpTableBundle, *, live_activity: bool) -> tuple[list[int], list[int]]:
    columns = case_data["columns"]
    options = case_data["driver_options"]
    if bool(options.get("cpllnd", False)) and bool(options.get("cpllnd2atm", False)):
        return [], []
    land, ice = [], []
    for index, column in enumerate(columns):
        if bool(column["dry"]) and (live_activity or bool(column["flag_iter"])):
            (ice if int(column["vegtype"]) == int(tables.isice) else land).append(index)
    return land, ice


def _partition_template(case_data: Mapping[str, Any], indices: list[int], *, device: torch.device, table_variant: str,
                        live_activity: bool, dtype: torch.dtype = torch.float64) -> tuple[dict[str, Any], torch.Tensor]:
    """The static part of ``_partition_case``: the subset prepared from the host columns alone.

    The live part (``_with_live_columns``) replaces its prepared tensors and smooth overrides.
    """
    selector = static_tensor(indices, device=device, dtype=torch.int64)
    subset = {
        **case_data,
        "columns": [dict(case_data["columns"][index]) for index in indices],
        "dimensions": {**case_data["dimensions"], "im": len(indices)},
    }
    for key in (PREPARED_TENSOR_COLUMNS_KEY, PREPARED_METADATA_KEY, SMOOTH_TENSOR_OVERRIDE_KEY, NOAHMP_DRIVER_PLAN_KEY):
        subset.pop(key, None)
    if live_activity:
        for column in subset["columns"]:
            column["flag_iter"] = True
    if "_coupled_live_column_names" in subset:
        tables = noahmp_table_bundle(device=device, table_variant=table_variant, dtype=dtype)
        metadata = _physical_grid_metadata(subset["columns"], tables)
        metadata["active_land_index_tensor"] = torch.as_tensor(
            metadata["active_land_indices"], device=device, dtype=torch.int64)
        metadata["column_names"] = subset["_coupled_live_column_names"]
        subset[PREPARED_METADATA_KEY] = metadata
        subset["_prepared_fpvs_table"] = fpvs_table_like(torch.empty(0, device=device, dtype=dtype))
    else:
        subset = prepare_noahmp_land_surface_case(subset, device=device, table_variant=table_variant)
    # Only what the partition changes: every other entry comes from the live case of each call.
    template = {key: subset[key] for key in ("columns", PREPARED_METADATA_KEY, "_prepared_fpvs_table") if key in subset}
    return template, selector


def _with_live_columns(template: Mapping[str, Any], case_data: Mapping[str, Any], selector: torch.Tensor, *,
                       live_activity: bool) -> dict[str, Any]:
    """The partition of the live case at ``selector``: ``_partition_case`` with the static template.

    The case's entries, the template's subset columns and metadata, the subset size, and the
    case's live prepared columns and smooth overrides at ``selector``.
    """
    if PREPARED_TENSOR_COLUMNS_KEY not in case_data:
        raise ValueError("the Noah-MP driver plan needs the case's prepared columns")
    ncol = len(case_data["columns"])

    def take(value):
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == ncol:
            return value.index_select(0, selector.to(value.device))
        return value

    prepared = case_data[PREPARED_TENSOR_COLUMNS_KEY]
    taken = {name: take(value) for name, value in prepared.items()}
    sliced = {PREPARED_TENSOR_COLUMNS_KEY: dict(taken)}
    if live_activity:
        sliced[PREPARED_TENSOR_COLUMNS_KEY]["flag_iter"] = torch.ones_like(taken["flag_iter"])
    if SMOOTH_TENSOR_OVERRIDE_KEY in case_data:
        # A smooth override that is the prepared column itself (the live host binding) is gathered once.
        sliced[SMOOTH_TENSOR_OVERRIDE_KEY] = {
            name: taken[name] if name in prepared and prepared[name] is value else take(value)
            for name, value in case_data[SMOOTH_TENSOR_OVERRIDE_KEY].items()
        }
    merged = {key: value for key, value in case_data.items()
              if key not in (PREPARED_TENSOR_COLUMNS_KEY, PREPARED_METADATA_KEY, NOAHMP_DRIVER_PLAN_KEY)}
    merged.update(template)
    merged["dimensions"] = {**case_data["dimensions"], "im": selector.numel()}
    merged.update(sliced)
    # The template's table (the same cached tensor) is an argument of a compiled region; a lookup in the module cache
    # here would be state the region reads (a stored region has no such cache).
    t1 = sliced[PREPARED_TENSOR_COLUMNS_KEY]["t1"]
    table = merged.get("_prepared_fpvs_table")
    if table is None or table.dtype != t1.dtype or table.device != t1.device:
        merged["_prepared_fpvs_table"] = fpvs_table_like(t1)
    return merged


def prepare_noahmp_driver_plan(case: Mapping[str, Any], *, device: str | torch.device,
                               table_variant: str = PACKAGE_TABLE_VARIANT, live_activity: bool = True,
                               dtype: torch.dtype | None = None,
                               group_sizes: tuple[int, int] | None = None) -> dict[str, Any]:
    """Everything ``run_noahmp_land_surface_driver`` derives from the host column lists, once per grid.

    The grid controls as device tensors, the land and glacier partitions and their static subset
    templates. Put it in the case under ``NOAHMP_DRIVER_PLAN_KEY``: the driver then runs no
    per-column host work and builds no host tensors, and a compiled call traces none of it. The
    result equals the driver without the plan.

    ``group_sizes`` (land, glacier columns: a layout's largest, ``ufs_mpas_ccpp.land``) pads each nonempty group
    to that size with repeats of its own columns, so every rank of a layout traces the same group shapes. A repeat
    computes its column's bits again and spreads the same bits back.
    """
    case_data = load_case(case)
    dev = torch.device(device)
    real = _case_real(case_data, dev) if dtype is None else dtype
    if real not in (torch.float32, torch.float64):
        raise ValueError("Noah-MP plan requires float32 or float64")
    tables = noahmp_table_bundle(device=dev, table_variant=table_variant, dtype=real)
    land, ice = _host_partitions(case_data, tables, live_activity=live_activity)
    if group_sizes is not None:
        land, ice = (indices + [indices[i % len(indices)] for i in range(size - len(indices))] if indices else indices
                     for indices, size in zip((land, ice), group_sizes, strict=True))
    groups = tuple((glacier, *_partition_template(case_data, indices, device=dev, table_variant=table_variant,
                                                  live_activity=live_activity, dtype=real))
                   for indices, glacier in ((land, False), (ice, True)) if indices)
    return {"ncol": len(case_data["columns"]), "live_activity": live_activity, "device": dev,
            "table_variant": table_variant, "controls": _grid_controls(case_data, live_activity=live_activity,
                device=dev, dtype=real),
            "groups": groups}


def _partition_case(case_data: Mapping[str, Any], indices: list[int], *, device: torch.device, table_variant: str, live_activity: bool = False) -> tuple[dict[str, Any], torch.Tensor]:
    selector = static_tensor(indices, device=device, dtype=torch.int64)
    ncol = len(case_data["columns"])
    subset = {
        **case_data,
        "columns": [dict(case_data["columns"][index]) for index in indices],
        "dimensions": {**case_data["dimensions"], "im": len(indices)},
    }
    subset.pop(PREPARED_TENSOR_COLUMNS_KEY, None)
    subset.pop(PREPARED_METADATA_KEY, None)
    if live_activity:
        for column in subset["columns"]:
            column["flag_iter"] = True
    sliced = {}
    for key in (PREPARED_TENSOR_COLUMNS_KEY, SMOOTH_TENSOR_OVERRIDE_KEY):
        if key in case_data:
            sliced[key] = {
                name: value.index_select(0, selector.to(value.device))
                if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == ncol
                else value
                for name, value in case_data[key].items()
            }
            if live_activity and key == PREPARED_TENSOR_COLUMNS_KEY:
                sliced[key]["flag_iter"] = torch.ones_like(sliced[key]["flag_iter"])
    # The sliced live columns replace the prepared ones below, so they also stand in during preparation.
    subset = prepare_noahmp_land_surface_case(subset, device=device, table_variant=table_variant,
                                              bound=sliced.get(PREPARED_TENSOR_COLUMNS_KEY))
    return {**subset, **sliced}, selector


def _glacier_tail(f_fields: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "vegetation_fraction": f_fields["surface_temperature"] * 0.0,
        "temperature_radiative": f_fields["trad"],
        "net_longwave": f_fields["fira"],
        "surface_temperature": f_fields["surface_temperature"],
        "sensible_heat_total": f_fields["fsh"],
        "latent_heat_total": f_fields["fgev"],
        # The glacier's moisture export is its water flux edir, not its latent heat over con_hvap (a deliberate
        # change from GFS v17; see _final_o_from_penman_flat_impl).
        "evaporation_total": f_fields["edir"],
        "ground_heat_total": f_fields["ssoil"],
        "snow_cover_fraction": torch.ones_like(f_fields["trad"]),
        "z0_total": f_fields["trad"] * 0.0 + 0.002,
        "z0h_total": f_fields["z0h_total"],
        "exchange_heat_total": f_fields["_exchange_heat_total"],
        "soil_moisture_vol": f_fields["smc"],
        "soil_liquid_vol": f_fields["sh2o"],
        "temperature_snow_soil": f_fields["stc"],
        "spec_humidity_surface": f_fields["qsfc"],
        "sw_absorbed_total": f_fields["fsa"],
        "emissivity_total": f_fields["emissi"],
        "runoff_surface": f_fields["runsrf"],
        "evaporation_soil": f_fields["edir"],
        "snow_levels": f_fields["isnow"],
    }


NOAHMP_DRIVER_OUTPUT_FIELDS = tuple("cm ch sfalb weasd snwdph tskin tprcp srflag smc stc slc canopy trans tsurf zorl rb1 fm1 fh1 ustar1 stress1 fm101 fh21 rmol1 flhc1 flqc1 snowxy tvxy tgxy canicexy canliqxy eahxy tahxy cmxy chxy fwetxy sneqvoxy alboldxy qsnowxy wslakexy zwtxy waxy wtxy tsnoxy zsnsoxy snicexy snliqxy lfmassxy rtmassxy stmassxy woodxy stblcpxy fastcpxy xlaixy xsaixy taussxy smoiseq smcwtdxy deeprechxy rechxy albdvis albdnir albivis albinir emiss sncovr1 qsurf gflux drain evap hflx ep runoff cmm chh evbs evcw sbsno pah ecan etran edir snowc stm snohf smcwlt2 smcref2 wet1 t2mmp q2mp zvfun ztmax rca".split())
NOAHMP_VAPOR_EXCHANGE_FIELDS = ("land_vapor_heat_flux", "land_vapor_flux")
NOAHMP_DRIVER_OUTPUT_FIELDS += NOAHMP_VAPOR_EXCHANGE_FIELDS
NOAHMP_LW_EXCHANGE_FIELDS = ("land_net_lw", "land_lw_down")
NOAHMP_EXCHANGE_FIELDS = NOAHMP_VAPOR_EXCHANGE_FIELDS + NOAHMP_LW_EXCHANGE_FIELDS
NOAHMP_DRIVER_OUTPUT_FIELDS += NOAHMP_LW_EXCHANGE_FIELDS
NOAHMP_DRIVER_OUTPUT_FIELDS += ("taqxy", "slc_roundoffxy", "canopy_heat_capacityxy", "tburxy")
# Per-column water-budget terms of one land call (mm/step); "active" and "glacier" masks accompany them.
NOAHMP_WATER_BUDGET_TERMS = (
    "begin_soil_mm", "end_soil_mm", "begin_snow_mm", "end_snow_mm",
    "begin_canopy_mm", "end_canopy_mm", "begin_aquifer_mm", "end_aquifer_mm",
    "precipitation_mm", "driver_precipitation_mm", "runoff_mm", "evaporation_mm",
    "raw_residual_mm", "snow_cleanup_sink_mm", "glacier_reset_source_mm",
    "numerical_outflow_mm", "unexplained_mm")


def _glacier_driver_copyback(case_data: Mapping[str, Any], f: Mapping[str, torch.Tensor], *, device: torch.device) -> dict[str, torch.Tensor]:
    zero = f["trad"] * 0.0
    reset = "canopy canliqxy canicexy fwetxy wslakexy zwtxy waxy wtxy lfmassxy rtmassxy stmassxy woodxy stblcpxy fastcpxy xlaixy xsaixy ecan etran trans evcw pah smcwtdxy deeprechxy rechxy".split()
    result = {name: zero for name in reset}
    snow_initial = _col_tensor(case_data, "weasd", device=device)
    age = _selected_glacier_snow_age(
        dt=float(case_data["driver_options"]["delt"]),
        tg=_col_tensor(case_data, "tgxy", device=device),
        sneqvo=_col_tensor(case_data, "sneqvoxy", device=device),
        sneqv=snow_initial, tauss=_col_tensor(case_data, "taussxy", device=device), return_age=True)
    result.update(snowxy=f["isnow"].to(zero.dtype), weasd=f["_sneqv"], snwdph=f["_snowh"] * 1000.0,
                  tsnoxy=f["stc"][:, :3], snicexy=f["snice"], snliqxy=f["snliq"], zsnsoxy=f["zsnso"],
                  slc=f["sh2o"], slc_roundoffxy=torch.zeros_like(f["sh2o"]),
                  smoiseq=f["smc"], tvxy=f["trad"], tgxy=f["surface_temperature"],
                  tahxy=f["trad"], eahxy=zero + 2000.0, sneqvoxy=snow_initial, taussxy=age,
                  qsnowxy=f["_qsnow"], edir=f["edir"], drain=f["runsub"], evbs=f["fgev"],
                  gflux=-f["ssoil"], sbsno=f["esnow"], snohf=f["qsnbot"] * CON_HFUS,
                  snowc=zero + 1.0, sncovr1=zero + 1.0, emiss=f["emissi"], sfalb=f["albedo"],
                  albdvis=f["_albd"][:, 0], albdnir=f["_albd"][:, 1],
                  albivis=f["_albi"][:, 0], albinir=f["_albi"][:, 1],
                  t2mmp=f["t2m"], q2mp=f["q2e"])
    from .land_energy import load_land_energy_tables
    tables = load_land_energy_tables(device=device, dtype=_case_real(case_data, device))
    result["rca"] = tables.rsmax[_col_int(case_data, "vegtype", device=device) - 1]
    return result


def _driver_water_budget(case, copyback, tail, *, glacier, glacier_fields, device):
    """Each column's water budget of one land call in mm per step: the stored water (soil, snow, canopy,
    aquifer) at the start and end, the fluxes in and out (precipitation, runoff, evaporation) and the named
    internal terms (snow cleanup, glacier reset, numerical loss); ``unexplained_mm`` is what these do not close."""
    dt = float(case["driver_options"]["delt"])
    soil = _mat_tensor(case, "smc", device=device)
    z = _mat_tensor(case, "zsnsoxy", device=device)
    begin_soil = end_soil = torch.zeros_like(soil[:, 0])
    for layer in range(4):
        depth = z[:, layer + 2] - z[:, layer + 3]
        begin_soil = begin_soil + soil[:, layer] * depth * 1000.
        end_soil = end_soil + copyback["smc"][:, layer] * depth * 1000.
    begin_snow = _col_tensor(case, "weasd", device=device)
    end_snow = copyback["weasd"]
    begin_canopy = _col_tensor(case, "canliqxy", device=device) + _col_tensor(case, "canicexy", device=device)
    end_canopy = copyback["canliqxy"] + copyback["canicexy"]
    begin_aquifer = _col_tensor(case, "waxy", device=device)
    end_aquifer = copyback["waxy"]
    driver_precipitation = 1000. * _col_tensor(case, "tprcp", device=device) / dt * dt
    paired_precipitation = (_col_tensor(case, "rainc_mp", device=device)
        + _col_tensor(case, "rainn_mp", device=device))
    precipitation_rate = (1000.*_col_tensor(case, "tprcp", device=device)/dt
        if glacier and not _has_column(case, "precipitation_heat_flux") else paired_precipitation)
    precipitation = precipitation_rate * dt
    runoff = (tail["runoff_surface"] + copyback["drain"]) * dt
    evaporation = (copyback["ecan"] + copyback["etran"] + copyback["edir"]) * dt
    zero = torch.zeros_like(begin_snow)
    if glacier:
        reset = glacier_fields["_glacier_reset_water_source"]
        raw = end_snow - begin_snow - (
            precipitation_rate
            - copyback["edir"] - tail["runoff_surface"] - copyback["drain"]) * dt
        cleanup = outflow = zero
        unexplained = raw - reset
    else:
        raw = tail["budget__raw_residual_mm"]
        cleanup = tail["budget__snow_cleanup_sink_mm"]
        reset = zero
        outflow = tail["budget__numerical_loss_mm"]
        unexplained = raw + outflow
    return dict(begin_soil_mm=begin_soil, end_soil_mm=end_soil,
        begin_snow_mm=begin_snow, end_snow_mm=end_snow,
        begin_canopy_mm=begin_canopy, end_canopy_mm=end_canopy,
        begin_aquifer_mm=begin_aquifer, end_aquifer_mm=end_aquifer,
        precipitation_mm=precipitation, driver_precipitation_mm=driver_precipitation,
        runoff_mm=runoff, evaporation_mm=evaporation, raw_residual_mm=raw,
        snow_cleanup_sink_mm=cleanup, glacier_reset_source_mm=reset,
        numerical_outflow_mm=outflow, unexplained_mm=unexplained)


def noahmp_driver_begin(
    case: Mapping[str, Any], *, device: str | torch.device | None = None,
    table_variant: str = PACKAGE_TABLE_VARIANT,
    activity: torch.Tensor | None = None,
    water_budget: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """``run_noahmp_land_surface_driver`` up to the canopy iteration loop of its land partition.

    ``ctx["canopy"]`` holds the loop state (``vege_flux_opt_sfc3_iterations`` runs the loop), None
    without a land canopy call; ``noahmp_driver_finish`` completes the call.
    """
    case_data = load_case(case)
    dev = torch.device("cpu") if device is None else torch.device(device)
    tables = noahmp_table_bundle(device=dev, table_variant=table_variant, dtype=_case_real(case_data, dev))
    # A loop, not a comprehension: Dynamo (torch 2.15) checks an inlined comprehension's closure by converting it to
    # Python constants, which guards each per-column host record of case_data before the first tensor stops it, so
    # a compiled region held every column's initial value as a constant (one variant per initial condition).
    output = {}
    for name in NOAHMP_DRIVER_OUTPUT_FIELDS:
        if name not in (*NOAHMP_EXCHANGE_FIELDS, "taqxy", "slc_roundoffxy", "canopy_heat_capacityxy", "tburxy"):
            output[name] = _col_tensor(case_data, name, device=dev)
    output["taqxy"] = _optional_column(case_data, "taqxy", _col_tensor(case_data, "tg3", device=dev) - 273.16, device=dev)
    output["slc_roundoffxy"] = _optional_column(case_data, "slc_roundoffxy", torch.zeros_like(output["slc"]), device=dev)
    output["canopy_heat_capacityxy"] = _optional_column(case_data, "canopy_heat_capacityxy",
        torch.full_like(output["slc"][:, :2], -1.), device=dev)
    output["tburxy"] = _optional_column(case_data, "tburxy", output["tgxy"], device=dev)
    for name in NOAHMP_EXCHANGE_FIELDS:  # a loop: see the output loop above
        output[name] = _optional_column(case_data, name, torch.zeros_like(output["tskin"]), device=dev)
    if water_budget is not None:
        if water_budget:
            raise ValueError("Noah-MP water_budget must be an empty output mapping")
        water_budget.update({name: torch.zeros_like(output["tskin"]) for name in NOAHMP_WATER_BUDGET_TERMS})
        water_budget.update(active=torch.zeros_like(output["tskin"], dtype=torch.bool),
            glacier=torch.zeros_like(output["tskin"], dtype=torch.bool))
    if activity is not None:
        if activity.shape != (len(case_data["columns"]),) or activity.dtype != torch.bool or not _device_matches(activity.device, dev):
            raise ValueError("Noah-MP activity must be a column bool tensor on the numerical device")
    live_activity = activity is not None
    plan = case_data.get(NOAHMP_DRIVER_PLAN_KEY)
    if plan is None:
        land, ice = _physical_partitions(case_data, tables, live_activity=live_activity)
        groups = [(glacier, *_partition_case(case_data, indices, device=dev, table_variant=table_variant,
                                              live_activity=live_activity))
                  for indices, glacier in ((land, False), (ice, True)) if indices]
    else:
        if (plan["live_activity"] != live_activity or plan["ncol"] != len(case_data["columns"])
                or not _device_matches(plan["device"], dev) or plan["table_variant"] != table_variant):
            raise ValueError("Noah-MP driver plan was prepared for another call")
        _check_grid_controls(case_data, plan["controls"], live_activity=live_activity)
        # Only the land partition is needed before the canopy loop; noahmp_driver_finish takes the
        # glacier partition's live columns (a compiled begin part would otherwise return them all).
        groups = []  # a loop: see the output loop above
        for glacier, template, selector in plan["groups"]:
            groups.append((glacier, None if glacier else _with_live_columns(template, case_data, selector,
                                                                            live_activity=live_activity), selector))
    g = state = hij = canopy = None
    for group_index, (glacier, subset, selector) in enumerate(groups):
        if not glacier:  # the land partition (at most one), up to its canopy iteration loop
            subset = _canopy_heat_geometry(subset, tables, device=dev)
            g = _compute_g_fields(subset, tables, device=dev)
            state = state_from_case_after_g(subset, g, tables, device=dev)
            hij = land_body_hij_before_canopy(state, tables, subset["driver_options"])
            if hij["has_canopy"]:
                canopy = vege_flux_opt_sfc3_begin(
                    hij["state"], hij["energy_tables"], hij["geometry"], hij["thermo"], hij["_radiation"],
                    dt=hij["dt"], canliq=hij["canliq"], canice=hij["canice"], fwet=hij["fwet"],
                    btran=hij["btran"].btran,
                    surface_exchange_option=int(subset["driver_options"].get("iopt_sfc", 3)),
                )
            groups[group_index] = (glacier, subset, selector)
    return {"output": output, "groups": groups, "device": dev, "tables": tables, "table_variant": table_variant,
            "activity": activity, "water_budget": water_budget, "g": g, "state": state, "hij": hij, "canopy": canopy,
            "case": case_data}


def _group_spread_index(selector: torch.Tensor, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Membership of each column in ``selector`` and its position there (0 outside)."""
    ncol = like.shape[0]
    member = torch.zeros(ncol, dtype=torch.bool, device=like.device).index_fill(0, selector, True)
    position = torch.zeros(ncol, dtype=torch.int64, device=like.device).index_copy(
        0, selector, torch.arange(selector.numel(), dtype=torch.int64, device=like.device))
    return member, position


def _spread_into(base: torch.Tensor, value: torch.Tensor, member: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """``base.index_copy(0, selector, value)`` as a selection: one pointwise pass over the grid per field.

    Separate scatters (two per field and group) were most of the compiled copyback's kernels; these
    passes share their index reads and fuse. The values are the same bits.
    """
    keep = member.reshape((member.numel(),) + (1,) * (base.ndim - 1))
    return torch.where(keep, value.index_select(0, position), base)


def noahmp_driver_finish(ctx: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """``run_noahmp_land_surface_driver`` after the canopy iteration loop (see ``noahmp_driver_begin``)."""
    output, groups, dev, tables, table_variant, activity, water_budget, g, state, hij, canopy, case = (ctx[name] for name in (
        "output groups device tables table_variant activity water_budget g state hij canopy case").split())
    for index, (glacier, subset, selector) in enumerate(groups):
        if subset is None:  # deferred by noahmp_driver_begin
            subset = _with_live_columns(case[NOAHMP_DRIVER_PLAN_KEY]["groups"][index][1], case, selector,
                                        live_activity=activity is not None)
        member, position = _group_spread_index(selector, output["tskin"])
        if glacier:
            f = _glacier_flux(subset, device=dev, table_variant=table_variant)
            tail = _glacier_tail(f)
            copyback = _glacier_driver_copyback(subset, f, device=dev)
            copyback["taqxy"] = _optional_column(subset, "taqxy", _col_tensor(subset, "tg3", device=dev) - 273.16, device=dev)
            copyback["canopy_heat_capacityxy"] = torch.zeros_like(output["canopy_heat_capacityxy"].index_select(0, selector))
            copyback["tburxy"] = tail["surface_temperature"]
            copyback.update({name: f[name] for name in NOAHMP_VAPOR_EXCHANGE_FIELDS})
        else:
            veg_flux = None if canopy is None else vege_flux_opt_sfc3_finish(canopy)
            result = land_body_hij_after_canopy(hij, veg_flux, include_checkpoint_diagnostics=False)
            tail = result.tail
            copyback = {key.removeprefix("driver__"): value for key, value in tail.items() if key.startswith("driver__")}
            copyback["canopy_heat_capacityxy"] = _col_tensor(subset, "canopy_heat_capacityxy", device=dev)
            copyback["tburxy"] = tail["buried_canopy_temperature"]
            lai, sai = _phenology(subset, tables, state.snow_depth, device=dev, effective=False)
            copyback.update(xlaixy=lai, xsaixy=sai, qsnowxy=g["_qsnow_ground"])
        l = _compute_l(subset, tail, device=dev, table_variant=table_variant)
        m = _penman(subset, tail, l, device=dev)
        final = _final_o_fields_from_penman(subset, tail, m, device=dev, table_variant=table_variant)
        copyback.update(land_net_lw=tail["net_longwave"],
                        land_lw_down=_col_tensor(subset, "dlwflx", device=dev))
        copyback.update({key.removeprefix("O__"): value for key, value in final.items() if key != "O__errflg"})
        if water_budget is not None:
            terms = _driver_water_budget(subset, copyback, tail, glacier=glacier,
                glacier_fields=f if glacier else None, device=dev)
            mask = torch.ones_like(terms["raw_residual_mm"], dtype=torch.bool)
            if activity is not None:
                mask = activity.index_select(0, selector)
            terms.update(active=mask, glacier=mask & glacier)
            for name, value in terms.items():
                value = torch.where(mask, value, torch.zeros_like(value))
                water_budget[name] = _spread_into(water_budget[name], value, member, position)
        t1 = _col_tensor(subset, "t1", device=dev)
        q1 = _col_tensor(subset, "q1", device=dev)
        ps = _col_tensor(subset, "ps", device=dev)
        prsl1 = _optional_column(subset, "prsl1", ps * 0.995, device=dev)
        virtual_temperature = t1 * (1.0 + CON_FVIRT * torch.maximum(q1, q1 * 0.0 + 1.0e-8))
        density = prsl1 / (CON_RD * virtual_temperature)
        soiltype = _col_int(subset, "soiltyp", device=dev)[:, 0] - 1
        copyback.update({name: l[name] for name in ("cm", "ch", "rb1", "fm1", "fh1", "ustar1", "stress1", "fm101", "fh21")})
        # noahmpdrv's sentinel for undefined outputs.
        undefined = 9.99e20
        # Keep the exact clipped-zero output without differentiating sqrt(0).
        zvfun_squared = torch.clamp((tail["z0_total"] - 0.1) / 0.9, min=0.0, max=1.0) * torch.clamp(tail["vegetation_fraction"], min=0.1)
        positive_zvfun = zvfun_squared > 0.0
        zvfun = torch.where(positive_zvfun, torch.sqrt(torch.where(positive_zvfun, zvfun_squared, 1.0)), 0.0)
        copyback.update(cmxy=l["cm"], chxy=l["ch"], rmol1=t1 * 0.0 + undefined,
                        flhc1=t1 * 0.0 + undefined, flqc1=t1 * 0.0 + undefined,
                        cmm=l["cm"] * _col_tensor(subset, "wind", device=dev),
                        chh=l["ch"] * _col_tensor(subset, "wind", device=dev) * density,
                        tsurf=final["O__tskin"], zorl=tail["z0_total"] * 100.0,
                        ztmax=tail["z0h_total"],
                        zvfun=zvfun,
                        stm=(0.1 * final["O__smc"][:, 0] + 0.3 * final["O__smc"][:, 1]
                             + 0.6 * final["O__smc"][:, 2] + 1.0 * final["O__smc"][:, 3]) * 1000.0,
                        wet1=final["O__smc"][:, 0] / tables.smcmax[soiltype],
                        smcwlt2=tables.smcdry[soiltype], smcref2=tables.smcref[soiltype])
        for name, value in copyback.items():
            if name in output:
                if name in {"sfalb", "albdvis", "albdnir", "albivis", "albinir"}:
                    condition = copyback["sfalb"] > 0.0
                    value = torch.where(condition, value, output[name][selector])
                if activity is not None:
                    mask = activity.index_select(0, selector).reshape((selector.numel(),) + (1,) * (value.ndim - 1))
                    value = torch.where(mask, value, output[name].index_select(0, selector))
                output[name] = _spread_into(output[name], value, member, position)
    return output


