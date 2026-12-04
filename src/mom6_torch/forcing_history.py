"""Selected MOM_forcing_type accumulation, copy-back and derived fields.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .mechanical_forcing import _root_nonnegative
from .regions import apply
from .thermodynamic_forcing import PLANE_NAMES, SETTINGS, ZERO_CONTROLS


AVERAGED = ("ustar_gustless", "tau_mag_gustless", "evap", "lprec", "fprec", "vprec",
            "lrunoff", "frunoff", "lrunoff_glc", "frunoff_glc", "seaice_melt", "sw",
            "sw_vis_dir", "sw_vis_dif", "sw_nir_dir", "sw_nir_dif", "lw", "latent", "sens", "salt_flux",
            "heat_content_cond", "heat_content_lprec", "heat_content_fprec", "heat_content_vprec",
            "heat_content_lrunoff", "heat_content_frunoff", "heat_content_lrunoff_glc", "heat_content_frunoff_glc")
MECHANICAL = ("ustar", "tau_mag", "omega_w2x", "p_surf", "p_surf_full", "taux", "tauy", "net_mass_src")
MASS_TERMS = ("lprec", "fprec", "vprec", "lrunoff", "frunoff", "lrunoff_glc", "frunoff_glc", "evap", "seaice_melt")


class _ForcingAverage(torch.autograd.Function):
    """Source-ordered forward blend, with its grouped analytic derivative."""

    generate_vmap_rule = True

    @staticmethod
    def forward(first, second, old_weight):
        return old_weight*first+(1.-old_weight)*second

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, gradient):
        first, second, old_weight = ctx.saved_tensors
        return gradient*old_weight, gradient*(1.-old_weight), (gradient*(first-second)).sum_to_size(old_weight.shape)

    @staticmethod
    def jvp(ctx, first_dot, second_dot, weight_dot):
        first, second, old_weight = ctx.saved_tensors
        return old_weight*first_dot+(1.-old_weight)*second_dot+(first-second)*weight_dot


def _validate(fluxes, mechanical, grid, halo):
    mask = grid["mask2dT"]
    if type(halo) is not int or halo < 2 or mask.ndim < 2 or min(mask.shape[-2:]) <= 2*halo:
        raise ValueError("Invalid forcing history grid/halo")
    if set(fluxes["fields"]) != {*PLANE_NAMES, "p_surf_SSH"} or \
            set(fluxes["controls"]) != {*ZERO_CONTROLS, "C_p", "dt_buoy_accum"}:
        raise ValueError("Incomplete selected thermal history")
    if set(fluxes["settings"]) != set(SETTINGS) or any(
            type(fluxes["settings"][name]) is not type(value) or fluxes["settings"][name] != value
            for name, value in SETTINGS.items()):
        raise NotImplementedError("Unselected thermal history settings")
    if not set(MECHANICAL).issubset(mechanical):
        raise ValueError("Missing selected mechanical history fields")
    planes = (*fluxes["fields"].values(), *(mechanical[name] for name in MECHANICAL),
              mask, grid["mask2dCu"], grid["mask2dCv"])
    if any(value.shape != mask.shape for value in planes) or any(value.ndim != 0 for value in fluxes["controls"].values()):
        raise ValueError("Forcing history extents differ from the grid")
    if any(value.dtype != MODEL_DTYPE or value.device != mask.device for value in (*planes, *fluxes["controls"].values())):
        raise TypeError("Forcing history requires matching FP64 tensors")


def _clone(fluxes):
    result = {**fluxes, "fields": {name: fluxes["fields"][name].clone() for name in PLANE_NAMES},
              "controls": {name: value.clone() for name, value in fluxes["controls"].items()},
              "settings": dict(SETTINGS)}
    result["fields"]["p_surf_SSH"] = result["fields"]["p_surf"]
    return result


def accumulate_forcing(current, mechanical, previous, grid, *, halo=4):
    """Average unused fluxes, then copy selected fields back to mechanical forcing.

    Supply selected thermal import results, initialized padded grid masks and
    at least MECHANICAL padded FP64 fields. Durations must be nonnegative with
    positive total duration; validate values outside numerics. This function
    selects the pending-flux branch with fixed, corrected gustless semantics.
    It copies current mechanical pressure, averages ustar/tau_mag and thermal
    AVERAGED fields on physical cells, then copies the old omega_w2x back.
    All other thermal fields, scalars and halos retain previous values.
    Returns (thermal, mechanical_fields, new_weight), without input mutation.
    The caller owns consumed/unused branch selection and parent clock scheduling.
    """
    _validate(previous, mechanical, grid, halo)
    _validate(current, mechanical, grid, halo)
    result = _clone(previous)
    for name in ("forcing_state", "boundary_lrunoff"):
        if name in current:
            result[name] = current[name]
    forces = {name: value.clone() for name, value in mechanical.items() if name != "p_surf_SSH"}
    p = (..., slice(halo, -halo), slice(halo, -halo))
    old_time, new_time = previous["controls"]["dt_buoy_accum"], current["controls"]["dt_buoy_accum"]
    total = old_time+new_time
    old_weight = old_time/total
    new_weight = 1.-old_weight
    result["controls"]["dt_buoy_accum"] = total
    for name in ("p_surf", "p_surf_full"):
        result["fields"][name][p] = mechanical[name][p]
    for name in ("ustar", "tau_mag"):
        result["fields"][name][p] = apply(_ForcingAverage, previous["fields"][name][p], mechanical[name][p], old_weight)
    for name in AVERAGED:
        result["fields"][name][p] = apply(_ForcingAverage, previous["fields"][name][p], current["fields"][name][p], old_weight)
    for name in ("ustar", "omega_w2x", "tau_mag"):
        forces[name][p] = result["fields"][name][p]
    if "p_surf_SSH" in mechanical:
        forces["p_surf_SSH"] = forces["p_surf"]
    return result, forces, new_weight


def derive_forcing(fluxes, mechanical, grid, rho0, *, halo=4):
    """Construct selected gustless stress and mechanical net water mass flux.

    This follows set_derived_forcing_fields, then set_net_mass_forcing with
    identity units and positive scalar Rho0. It uses staggered masked stress
    squares, including west/south halos. Nonpositive masked denominators
    select zero; exact-zero stresses use finite tensor derivatives. No
    classical derivative is claimed at wet-mask or zero-stress transitions.
    Net mass clears the whole allocation, then adds nine physical fluxes in
    source order. It does not change net_mass_src_set or consume the fluxes.
    Returns (thermal, mechanical_fields), without changing input storage.
    """
    _validate(fluxes, mechanical, grid, halo)
    if rho0.ndim != 0 or rho0.dtype != MODEL_DTYPE or rho0.device != grid["mask2dT"].device:
        raise TypeError("Forcing density requires a matching FP64 scalar")
    result = _clone(fluxes)
    forces = {name: value.clone() for name, value in mechanical.items() if name != "p_surf_SSH"}
    p = (..., slice(halo, -halo), slice(halo, -halo))
    west = (..., slice(halo, -halo), slice(halo-1, -halo-1))
    south = (..., slice(halo-1, -halo-1), slice(halo, -halo))
    squares = []
    for name, mask_name, neighbor in (("taux", "mask2dCu", west), ("tauy", "mask2dCv", south)):
        a, b = grid[mask_name][neighbor], grid[mask_name][p]
        denominator = a+b
        square = (a*mechanical[name][neighbor].square()+b*mechanical[name][p].square())/ \
                 torch.where(denominator > 0., denominator, torch.ones_like(denominator))
        squares.append(torch.where(denominator > 0., square, torch.zeros_like(square)))
    magnitude = _root_nonnegative(squares[0]+squares[1])
    result["fields"]["ustar_gustless"][p] = _root_nonnegative(magnitude*(1./rho0))
    result["fields"]["tau_mag_gustless"][p] = magnitude
    net_mass = torch.zeros_like(grid["mask2dT"])
    for name in MASS_TERMS:
        net_mass[p] = net_mass[p]+result["fields"][name][p]
    forces["net_mass_src"] = net_mass
    if "p_surf_SSH" in mechanical:
        forces["p_surf_SSH"] = forces["p_surf"]
    return result, forces
