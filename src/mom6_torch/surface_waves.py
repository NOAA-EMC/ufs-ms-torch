"""Selected coupled surface-band forcing, with native arithmetic and halos.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
MOM_wave_interface, MOM_forcing_type and MOM_interface_heights.
See SOURCE_NOTICE.md. This is not a complete wave constructor or ocean step.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .halo import tripolar_vector_halos


SETTINGS = {"WaveMethod": 1, "DataSource": 2, "NumBands": 3,
            "PartitionMode": 0, "answer_date": 20230101, "Stokes_DDT": False}


def _selected(state):
    if any(type(state["settings"].get(name)) is not type(value) or state["settings"][name] != value
           for name, value in SETTINGS.items()):
        raise NotImplementedError("Unselected surface-wave forcing settings")


def one_minus_exp_x(x):
    """Native piecewise (1-exp(-x))/x, including its thin-layer polynomial."""
    small = x.abs() <= 2.0e-5
    denominator = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1.0-x*(0.5-(1.0/6.0)*x), (1.0-torch.exp(-x))/denominator)


def update_surface_waves(forces, state, *, halo=4):
    """Update three C-grid bands and physical H-grid coupling histories.

    forces contains halo-ready (...,band,y,x) UStkb/VStkb, a matching
    omega_w2x plane and a (3,) stk_wavenumbers tensor. Keep closed-south
    STKx0/STKy0 halos from initialized state; source exchange leaves them alone.
    UStk_Hb/VStk_Hb/Omega_w2x have physical extents without halo padding.
    """
    _selected(state)
    u, v = forces["UStkb"], forces["VStkb"]
    if u.shape != v.shape or u.ndim < 3 or u.shape[-3] != 3 or forces["stk_wavenumbers"].shape != (3,):
        raise ValueError("Coupled Stokes input requires three matching padded bands")
    physical = (..., slice(halo, -halo), slice(halo, -halo))
    east = (..., slice(halo, -halo), slice(halo+1, -halo+1))
    north = (..., slice(halo+1, -halo+1), slice(halo, -halo))
    fields = state["fields"]
    x, y = fields["STKx0"].clone(), fields["STKy0"].clone()
    x[physical] = 0.5*(u[physical]+u[east])
    y[physical] = 0.5*(v[physical]+v[north])
    x, y = tripolar_vector_halos(x, y, halo=halo)
    updated = {**fields, "STKx0": x, "STKy0": y,
               "UStk_Hb": u[physical].clone(), "VStk_Hb": v[physical].clone(),
               "Omega_w2x": forces["omega_w2x"][physical].clone()}
    return {**state, "fields": updated,
            "controls": {**state["controls"], "WaveNum_Cen": forces["stk_wavenumbers"].clone()}}


def update_stokes_drift(dz, ustar, state, z_to_l, *, halo=4):
    """Produce layer/surface C-grid drift and physical turbulent Langmuir number.

    Supply (...,layer,y,x) dz in height units and padded H-grid ustar.
    Controls are model-unit FP64 tensors: WaveNum_Cen, LA_FracHBL,
    LA_HBL_min, La_min, La_Stk_backgnd. No misalignment or tendency is active.
    No classical derivative is claimed at zero Stokes magnitude or limiter ties.
    """
    _selected(state)
    fields, controls = state["fields"], state["controls"]
    x, y = fields["STKx0"], fields["STKy0"]
    if dz.ndim < 3 or dz.shape[:-3] != x.shape[:-3] or dz.shape[-2:] != x.shape[-2:] or \
            ustar.shape != dz.shape[:-3]+dz.shape[-2:]:
        raise ValueError("Wave thickness, bands and friction velocity extents differ")
    physical = (..., slice(halo, -halo), slice(halo, -halo))
    east = (..., slice(halo, -halo), slice(halo+1, -halo+1))
    north = (..., slice(halo+1, -halo+1), slice(halo, -halo))
    west = (..., slice(halo, -halo), slice(halo-1, -halo-1))
    south = (..., slice(halo-1, -halo-1), slice(halo, -halo))
    wn = controls["WaveNum_Cen"]
    zero = torch.zeros_like(ustar[physical])
    surface_x, surface_y = zero, zero
    for b in range(3):
        surface_x = surface_x+x[..., b, :, :][physical]
        surface_y = surface_y+y[..., b, :, :][physical]
    sx, sy = torch.zeros_like(ustar), torch.zeros_like(ustar)
    sx[physical], sy[physical] = surface_x, surface_y
    sx, sy = tripolar_vector_halos(sx, sy, halo=halo)
    dx = 0.5*(dz[physical]+dz[east])
    dy = 0.5*(dz[physical]+dz[north])
    top_x, top_y = zero, zero
    layers_x, layers_y = [], []
    for k in range(dz.shape[-3]):
        thick_x, thick_y = dx[..., k, :, :], dy[..., k, :, :]
        ux, vy = zero, zero
        for b in range(3):
            factor_x = torch.exp(2.0*wn[b]*top_x)*one_minus_exp_x(2.0*wn[b]*thick_x)
            factor_y = torch.exp(2.0*wn[b]*top_y)*one_minus_exp_x(2.0*wn[b]*thick_y)
            ux = ux+x[..., b, :, :][physical]*factor_x
            vy = vy+y[..., b, :, :][physical]*factor_y
        layers_x.append(ux)
        layers_y.append(vy)
        top_x, top_y = top_x-thick_x, top_y-thick_y
    ux, vy = torch.zeros_like(dz), torch.zeros_like(dz)
    ux[physical] = torch.stack(layers_x, dim=-3)
    vy[physical] = torch.stack(layers_y, dim=-3)
    ux, vy = tripolar_vector_halos(ux, vy, halo=halo)

    depth = -torch.maximum(controls["LA_FracHBL"]*dz[..., 0, :, :][physical], controls["LA_HBL_min"])
    avg_x, avg_y = zero, zero
    for b in range(3):
        # Get_SL_Average_Band deliberately retains its older expression.
        argument = (depth*2.0*wn[b]).abs()
        band_x = 0.5*(x[..., b, :, :][physical]+x[..., b, :, :][west])
        band_y = 0.5*(y[..., b, :, :][physical]+y[..., b, :, :][south])
        avg_x = avg_x+band_x*(1.0-torch.exp(-argument))/argument
        avg_y = avg_y+band_y*(1.0-torch.exp(-argument))/argument
    square = avg_x.square()+avg_y.square()
    positive = square > 0.0
    magnitude = torch.where(positive, torch.sqrt(torch.where(positive, square, torch.ones_like(square))), zero)
    ratio = z_to_l*ustar[physical]/(magnitude+controls["La_Stk_backgnd"])
    positive_ratio = ratio > 0.0
    root = torch.where(positive_ratio, torch.sqrt(torch.where(positive_ratio, ratio, torch.ones_like(ratio))), zero)
    langmuir = torch.maximum(controls["La_min"], root)
    return {**state, "fields": {**fields, "Us_x": ux, "Us_y": vy,
                              "Us0_x": sx, "Us0_y": sy, "La_turb": langmuir}}


def prepare_wave_forcing(h, forces, grid, state, dz_work, ustar_work, *, halo=4):
    """Compose selected surface update, Boussinesq dz/ustar and drift update.

    Associated mechanical ustar is required. Write physical cells plus one
    halo for dz/ustar, retaining supplied workspace elsewhere. Host forcing
    preparation, full initialization, clocks and an ocean step are excluded.
    Validate finite nonnegative h/ustar and positive wave controls outside numerics.
    """
    if h.shape != dz_work.shape or forces["ustar"].shape != ustar_work.shape or \
            h.shape[:-3]+h.shape[-2:] != ustar_work.shape:
        raise ValueError("Wave forcing workspace extents differ")
    values = (h, dz_work, ustar_work, *forces.values(), grid["H_to_Z"], grid["Z_to_L"],
              *state["fields"].values(), *state["controls"].values())
    if any(value.dtype != MODEL_DTYPE or value.device != h.device for value in values):
        raise TypeError("Surface-wave forcing requires FP64 tensors on one device")
    expanded = (..., slice(halo-1, -halo+1), slice(halo-1, -halo+1))
    dz, ustar = dz_work.clone(), ustar_work.clone()
    dz[expanded] = grid["H_to_Z"]*h[expanded]
    ustar[expanded] = forces["ustar"][expanded]
    waves = update_surface_waves(forces, state, halo=halo)
    waves = update_stokes_drift(dz, ustar, waves, grid["Z_to_L"], halo=halo)
    return {"state": waves, "dz": dz, "ustar": ustar}
