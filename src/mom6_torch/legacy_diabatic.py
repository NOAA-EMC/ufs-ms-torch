"""Selected legacy ALE preparation, before calculate_kappa_shear.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
MOM_geothermal.F90:geothermal_in_place, MOM_diabatic_aux.F90:find_uv_at_h.
See SOURCE_NOTICE.md. Only the selected Boussinesq, identity-EOS-unit path.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .eos_partials import wright_full_density_partials
from .file_optics import file_manizza_optics
from .opacity import uniform_optics
from .regions import primal_region


GEOTHERMAL_CONTROLS = ("C_p", "H_to_RZ", "Angstrom_H", "H_subroundoff",
                      "geothermal_thick", "g_Earth", "g_Earth_Z_T2", "Rho0", "dt")
VELOCITY_GRID = ("areaCu", "areaCv", "IareaT")


def _replace_physical(original, value, halo):
    ny, nx = original.shape[-2:]
    middle = torch.cat((original[..., halo:ny-halo, :halo], value,
                        original[..., halo:ny-halo, nx-halo:]), -1)
    return torch.cat((original[..., :halo, :], middle, original[..., ny-halo:, :]), -2)


def geothermal_in_place(h, temperature, salinity, geo_heat, mask, internal_heat, controls, *, halo=4):
    """Heat bottom layers and return their buoyancy flux and heat history.

    Supply constructor-scaled geo_heat, exchanged allocations and scalar FP64
    controls. Geothermal thickness and heat capacity must be positive, h and
    mask nonnegative. Negative heat gives a buoyancy flux but no cooling.
    Preserve full temperature/history halos; BFlx has zero halos in the source.
    This selected call has no extra halo. The source computes buoyancy before
    warming, with bottom-interface pressure and bottommost-layer temperature.
    """
    if halo != 4 or h.ndim < 3 or h.shape[-3] < 1 or min(h.shape[-2:]) <= 2*halo:
        raise ValueError("Selected geothermal allocation requires layers and halo=4")
    plane = h.shape[:-3]+h.shape[-2:]
    if temperature.shape != h.shape or salinity.shape != h.shape or \
            any(x.shape != plane for x in (geo_heat, mask, internal_heat)):
        raise ValueError("Geothermal state allocations differ")
    if set(controls) != set(GEOTHERMAL_CONTROLS) or any(x.ndim != 0 for x in controls.values()):
        raise ValueError("Incomplete geothermal scalar controls")
    if any(x.dtype != MODEL_DTYPE or x.device != h.device for x in
           (h, temperature, salinity, geo_heat, mask, internal_heat, *controls.values())):
        raise ValueError("Geothermal inputs require matching FP64 devices")
    return _geothermal(h, temperature, salinity, geo_heat, mask, internal_heat, controls, halo)


@primal_region
def _geothermal(h, temperature, salinity, geo_heat, mask, internal_heat, controls, halo):
    """The geothermal_in_place numerics as one primal-only region."""
    def region(x):
        return x[..., halo:-halo, halo:-halo]
    layers, temp, salt = region(h), region(temperature), region(salinity)
    wet, heat = region(mask), region(geo_heat)
    pressure = torch.zeros_like(heat)
    conversion = controls["H_to_RZ"]*controls["g_Earth"]
    for k in range(h.shape[-3]):
        pressure = pressure+conversion*layers[..., k, :, :]
    drho_dt, _ = wright_full_density_partials(temp[..., -1, :, :], salt[..., -1, :, :], pressure)
    inverse_cp = 1./controls["C_p"]
    inverse_rho2 = 1./controls["Rho0"].square()
    buoyancy = -((controls["g_Earth_Z_T2"]*inverse_rho2)*((inverse_cp*drho_dt)*heat))*wet
    inverse_capacity = 1./(controls["H_to_RZ"]*controls["C_p"])
    initial = wet*(heat*(controls["dt"]*inverse_capacity))
    remaining = initial
    thickness_left = torch.ones_like(heat)*controls["geothermal_thick"]
    warmed = []
    angstrom, neglect = controls["Angstrom_H"], controls["H_subroundoff"]
    for k in range(h.shape[-3]-1, -1, -1):
        layer = layers[..., k, :, :]
        active = (remaining > 0.) & (layer > angstrom)
        complete = (layer-angstrom) >= thickness_left
        denominator = torch.where(active, thickness_left+neglect, torch.ones_like(layer))
        applied = torch.where(complete, remaining, remaining*((layer-angstrom)/denominator))
        applied = torch.where(active, applied, torch.zeros_like(applied))
        thickness_left = torch.where(active, torch.where(complete, torch.zeros_like(layer),
            thickness_left-(layer-angstrom)), thickness_left)
        remaining = torch.where(active, torch.where(complete, torch.zeros_like(layer), remaining-applied), remaining)
        delta = applied/torch.where(active, layer+neglect, torch.ones_like(layer))
        warmed.append(torch.where(active, temp[..., k, :, :]+delta, temp[..., k, :, :]))
    # The source skips the history addition when a complete row has no heat.
    row_active = (initial > 0.).any(dim=-1, keepdim=True)
    accumulated = region(internal_heat)+controls["H_to_RZ"]*(initial-remaining)
    accumulated = torch.where(row_active, accumulated, region(internal_heat))
    return {"Temp": _replace_physical(temperature, torch.stack(warmed[::-1], -3), halo),
            "internal_heat": _replace_physical(internal_heat, accumulated, halo),
            "BBL_BuoyFlux": _replace_physical(torch.zeros_like(mask), buoyancy, halo)}


def find_uv_at_h(u, v, h, grid, h_subroundoff, *, zero_mix=False, halo=4):
    """Original area interpolation, including the geothermal zero-mix branch.

    Return only the physical domain; original work halos are unassigned.
    No entrainment arguments occur at either selected legacy call. Retain the
    different top-layer and lower-layer multiplication order in zero_mix.
    Closed faces require nonnegative areas and zero tracer inverse area.
    """
    if type(zero_mix) is not bool or halo != 4:
        raise ValueError("Selected velocity interpolation requires a static flag and halo=4")
    if h.ndim < 3 or u.shape != h.shape or v.shape != h.shape or min(h.shape[-2:]) <= 2*halo:
        raise ValueError("Velocity interpolation allocations differ")
    plane = h.shape[:-3]+h.shape[-2:]
    if any(grid[n].shape != plane for n in VELOCITY_GRID) or h_subroundoff.ndim != 0:
        raise ValueError("Velocity interpolation metric/control allocations differ")
    if any(x.dtype != MODEL_DTYPE or x.device != h.device for x in
           (h, u, v, h_subroundoff, *(grid[n] for n in VELOCITY_GRID))):
        raise ValueError("Velocity interpolation requires matching FP64 devices")
    ny, nx = h.shape[-2:]
    def region(x, dy=0, dx=0):
        return x[..., halo+dy:ny-halo+dy, halo+dx:nx-halo+dx]
    inverse_area = region(grid["IareaT"])
    weights = []
    for name, dy, dx in (("areaCu", 0, -1), ("areaCv", -1, 0)):
        left, right = region(grid[name], dy, dx), region(grid[name])
        total = left+right
        active = total > 0.
        argument = torch.where(active, 0.5*inverse_area/torch.where(active, total, torch.ones_like(total)),
                               torch.ones_like(total))
        inverse = torch.sqrt(argument)
        weights.append(tuple(torch.where(active, value*inverse, torch.zeros_like(value)) for value in (left, right)))
    (west, east), (south, north) = weights
    zonal = east.unsqueeze(-3)*region(u)+west.unsqueeze(-3)*region(u, dx=-1)
    meridional = north.unsqueeze(-3)*region(v)+south.unsqueeze(-3)*region(v, dy=-1)
    if zero_mix:
        layers = region(h)
        inverse = 1./(layers+h_subroundoff)
        outputs = []
        for value in (zonal, meridional):
            top = (layers[..., :1, :, :]*inverse[..., :1, :, :])*value[..., :1, :, :]
            rest = (layers[..., 1:, :, :]*value[..., 1:, :, :])*inverse[..., 1:, :, :]
            outputs.append(torch.cat((top, rest), -3))
        zonal, meridional = outputs
    return {"u_h": zonal, "v_h": meridional}


def advance_legacy_preparation(previous, grid, controls, geo_heat, internal_heat, optics_inputs):
    """Join geothermal, file optics and shear inputs in actual source order.

    Consume first_frazil, never raw intermediate T/S. Supply the
    interval-entry-reset internal_heat and native constructor-scaled geothermal
    map. optics_inputs supplies records/times/valid/phase/shortwave/controls to
    file_manizza_optics. This ends before set_diffusivity.
    """
    live = previous["first_frazil"]
    if live["SpV_avg"] is not None or live["diabatic_halo"] != 0:
        raise NotImplementedError("Unselected legacy volume or extra-halo path")
    # DO_GEOTHERMAL=False (geo_heat None): no geothermal call, zero BBL buoyancy flux,
    # and find_uv_at_h without zero_mix (MOM_diabatic_driver.F90:694-739).
    if geo_heat is None:
        heated = {"internal_heat": internal_heat, "BBL_BuoyFlux": torch.zeros_like(grid["mask2dT"])}
    else:
        heated = geothermal_in_place(live["h"], live["Temp"], live["Salt"], geo_heat,
                                     grid["mask2dT"], internal_heat, controls)
    # VAR_PEN_SW=False supplies "uniform" opacity controls instead of chlorophyll records.
    optics = uniform_optics(optics_inputs["shortwave"], **optics_inputs["uniform"]) \
        if "uniform" in optics_inputs else file_manizza_optics(**optics_inputs)
    interpolated = find_uv_at_h(live["u"], live["v"], live["h"], grid, controls["H_subroundoff"],
                                zero_mix=geo_heat is not None)
    return {**previous, "legacy_preparation": {**live, **heated, **interpolated, "optics": optics}}
