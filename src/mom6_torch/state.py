"""Selected coordinate setup and registered restart restoration, before RK2 init.

Sources: MOM6 MOM.F90, MOM_restart.F90 (restore_state), MOM_coord_initialization.F90, MOM_state_initialization.F90, MOM_verticalGrid.F90 (setVerticalGridAxes) and the restart registrations of MOM_dynamics_split_RK2.F90, MOM_barotropic.F90, MOM_MEKE.F90, MOM_mixed_layer_restrat.F90, MOM_set_viscosity.F90.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .halo import tripolar_scalar_halos


# Names, vertical extent and conversion follow the selected native registrations.
RESTART_FIELDS = {
    "Temp": ("layer", "identity"), "Salt": ("layer", "identity"),
    "h": ("layer", "thickness"), "u": ("layer", "identity"),
    "v": ("layer", "identity"), "frazil": ("surface", "identity"),
    "ave_ssh": ("surface", "identity"), "First_direction": ("scalar", "identity"),
    "sfc": ("surface", "thickness"), "u2": ("layer", "identity"),
    "v2": ("layer", "identity"), "CAu": ("layer", "identity"),
    "CAv": ("layer", "identity"), "diffu": ("layer", "identity"),
    "diffv": ("layer", "identity"), "ubtav": ("surface", "identity"),
    "vbtav": ("surface", "identity"), "DTBT": ("scalar", "identity"),
    "MEKE": ("surface", "identity"), "MEKE_Kh": ("surface", "identity"),
    "Kd_shear": ("interface", "diffusivity"), "Kv_shear": ("interface", "diffusivity"),
    "MLD": ("surface", "identity"), "h_ML": ("surface", "thickness"),
    "SFC_BFLX": ("surface", "identity"), "MLD_MLE_filtered": ("surface", "thickness"),
}
MANDATORY_FIELDS = ("Temp", "Salt", "h", "u", "v")


def initialize_coordinate(grid, layer_density, surface_gravity=None):
    """COORD_CONFIG=file, Boussinesq and identity density units.

    Validate positive, strictly increasing layer densities outside numerics.
    Surface gravity defaults to the live gravity tensor, not a fixed copy.
    """
    if layer_density.ndim != 1 or layer_density.shape[0] != grid["Rlay"].shape[0]:
        raise ValueError("Coordinate density must match the static layer count")
    gravity = grid["g_Earth"] if surface_gravity is None else surface_gravity
    if gravity.ndim != 0:
        raise ValueError("Surface reduced gravity must be scalar")
    if any(value.dtype != grid["Rlay"].dtype or value.device != grid["Rlay"].device
           for value in (layer_density, gravity)):
        raise ValueError("Coordinate dtype and device must match the initialized grid")
    result = dict(grid)
    result["Rlay"] = layer_density
    result["g_prime"] = torch.cat((gravity.reshape(1),
        (grid["g_Earth"]/grid["Rho0"])*(layer_density[1:]-layer_density[:-1]),
        (10.0*grid["g_Earth"]).reshape(1)))
    result["sLayer"] = layer_density
    if layer_density.shape[0] > 1:
        result["sInterface"] = torch.cat((
            (1.5*layer_density[:1]-0.5*layer_density[1:2]),
            0.5*(layer_density[:-1]+layer_density[1:]),
            (1.5*layer_density[-1:]-0.5*layer_density[-2:-1])))
    else:
        result["sInterface"] = torch.cat((torch.zeros_like(layer_density), 2.0*layer_density))
    result["vertical_max_depth"] = grid["max_depth"]
    return result


def restore_registered_state(raw, grid, halo=4):
    """Restore the selected STORE_CORIOLIS_ACCEL=True registry from raw fields.

    Inputs use (..., layer, y, x), (..., interface, y, x) or (..., y, x).
    Unit scales are identity except for the live Boussinesq thickness conversion.
    File selection, case-insensitive names and first time record are offline I/O.
    This cut exchanges h/Temp/Salt only; velocity/history halos stay allocated.
    Missing optional fields retain source defaults and false initialized flags.
    Missing DTBT has no defined source allocation value and is omitted.
    This is not complete ocean initialization or a continuation-ready snapshot.
    """
    if any(name not in raw for name in MANDATORY_FIELDS):
        raise ValueError("Missing mandatory MOM6 restart field")
    if raw["h"].ndim < 3:
        raise ValueError("Restart thickness must include layer, y and x axes")
    if any(value.dtype != raw["h"].dtype or value.device != raw["h"].device
           for name, value in raw.items() if name in RESTART_FIELDS):
        raise ValueError("Restart field dtype and device differ")
    if grid["H_to_MKS"].dtype != raw["h"].dtype or grid["H_to_MKS"].device != raw["h"].device:
        raise ValueError("Restart dtype and device differ from the initialized grid")
    nk, ny, nx = raw["h"].shape[-3:]
    if nk != grid["Rlay"].shape[0] or (ny+2*halo, nx+2*halo) != grid["bathyT"].shape[-2:]:
        raise ValueError("Restart shape differs from the initialized grid")
    leading = raw["h"].shape[:-3]
    conversions = {"identity": torch.ones_like(grid["H_to_MKS"]),
                   "thickness": 1.0/grid["H_to_MKS"], "diffusivity": 1.0/grid["HZ_T_to_MKS"]}
    values, initialized = {}, {}
    for name, (extent, units) in RESTART_FIELDS.items():
        shape = leading + (() if extent == "scalar" else
                ((nk+(1 if extent == "interface" else 0),) if extent != "surface" else ()) + (ny, nx))
        initialized[name] = name in raw
        if name in raw and raw[name].shape != shape:
            raise ValueError("Restart field shape differs: "+name)
        if name == "DTBT" and name not in raw:
            continue
        if extent == "scalar":
            value = raw[name]*conversions[units] if name in raw else torch.full_like(grid["H_to_MKS"], -1.0).expand(shape)
        else:
            full_shape = shape[:-2]+(ny+2*halo, nx+2*halo)
            value = torch.zeros(full_shape, dtype=raw["h"].dtype, device=raw["h"].device)
            if name in raw:
                value = pad(raw[name]*conversions[units], (halo, halo, halo, halo))
                if name == "h":
                    physical = pad(torch.ones_like(raw[name], dtype=torch.bool), (halo, halo, halo, halo))
                    value = torch.where(physical, value, grid["Angstrom_H"])
        if name in ("h", "Temp", "Salt"):
            value = tripolar_scalar_halos(value, halo=halo)
        values[name] = value
    # These files are consumed by only_read_from_restarts later, not this registry.
    pending = {name: raw[name] for name in ("h2", "uh", "vh") if name in raw}
    return {"values": values, "initialized": initialized, "pending_rk2": pending}
