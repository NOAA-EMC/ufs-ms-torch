"""Selected complete Boussinesq finite-volume pressure force outputs.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_PressureForce_FV.F90:PressureForce_FV_Bouss and
MOM_PressureForce_Montgomery.F90:Set_pbce_Bouss.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .density_integrals import pressure_density_integrals
from .eos import wright_full_density
from .eos_partials import wright_full_density_partials
from .regions import primal_region


def boussinesq_pressure_force(h, temperature, salinity, grid, reference_density, surface_pressure=None, halo=4):
    """Return PFu/PFv, pbce and eta for the selected pressure configuration.

    Arrays use (...,layer,y,x); grid fields use (...,y,x) or scalar tensors.
    h/eta use model H; T/S, surface pressure and metric inverses use physical units.
    Inputs require exchanged nonsymmetric halos and initialized Boussinesq units.
    Selected: PLM, mass bits3, no interface correction/reset, no SAL/tides/Stanley,
    accurate anomalies, GFS/g=1, nk_rho_varies=0, identity length/time/density units.
    Output allocation values outside each source-written rectangle remain zero.
    This kernel does not initialize the pressure control structure or the model.
    """
    fields = pressure_density_integrals(h, temperature, salinity, grid, reference_density, halo=halo)
    return _pressure_force({n: fields[n] for n in ("e", "dpa", "intz_dpa", "intx_dpa", "inty_dpa")},
        h, temperature, salinity, grid, reference_density, surface_pressure, halo=halo)


@primal_region
def _pressure_force(fields, h, temperature, salinity, grid, reference_density, surface_pressure, *, halo):
    """Forces, pbce and eta from the density integrals: one compiled region."""
    ny, nx = h.shape[-2]-2*halo, h.shape[-1]-2*halo
    plane_shape = h.shape[:-3]+h.shape[-2:]
    for value in (grid["IdxCu"], grid["IdyCv"], *(() if surface_pressure is None else (surface_pressure,))):
        if value.dtype != h.dtype or value.device != h.device:
            raise TypeError("Pressure force requires matching FP64 tensors on one device")
        if torch.broadcast_shapes(value.shape, plane_shape) != plane_shape:
            raise ValueError("Pressure plane fields must broadcast over the layer grid")

    def rectangle(value): return value[..., halo:halo+ny+1, halo:halo+nx+1]
    height, widths = rectangle(fields["e"]), rectangle(h)
    dpa, iz = rectangle(fields["dpa"]), rectangle(fields["intz_dpa"])
    t, s = rectangle(temperature), rectangle(salinity)
    gravity, density = grid["g_Earth"], grid["Rho0"]
    surface = (gravity*reference_density)*(height[..., 0, :, :]-grid["Z_ref"])
    if surface_pressure is not None:
        surface = surface+rectangle(surface_pressure.expand(plane_shape))
    pressures = [surface]
    for k in range(h.shape[-3]): pressures.append(pressures[-1]+dpa[..., k, :, :])
    pressure = torch.stack(pressures, -3)

    def force(direction, metric, increments):
        if direction == "x":
            def sides(value): return value[..., :ny, :nx], value[..., :ny, 1:]
        else:
            def sides(value): return value[..., :ny, :nx], value[..., 1:, :nx]
        pl, pr = sides(pressure)
        hl, hr = sides(widths); il, ir = sides(iz)
        zl, zr = sides(height)
        integral = [.5*(pl[..., 0, :, :]+pr[..., 0, :, :])]
        for k in range(h.shape[-3]): integral.append(integral[-1]+increments[..., k, :, :])
        integral = torch.stack(integral[:-1], -3)
        numerator = ((pl[..., :-1, :, :]*hl+il)-(pr[..., :-1, :, :]*hr+ir)) + (
            (hr-hl)*integral-(zr[..., 1:, :, :]-zl[..., 1:, :, :])*increments*grid["Z_to_H"])
        rate = ((2.0*(1.0/density))*metric[..., None, :, :])/((hl+hr)+grid["H_subroundoff"])
        return pad(numerator*rate, (halo, halo, halo, halo))

    ix = fields["intx_dpa"][..., halo:halo+ny, halo:halo+nx]
    iy = fields["inty_dpa"][..., halo:halo+ny, halo:halo+nx]
    metric_u = grid["IdxCu"].expand(plane_shape)[..., halo:halo+ny, halo:halo+nx]
    metric_v = grid["IdyCv"].expand(plane_shape)[..., halo:halo+ny, halo:halo+nx]
    pfu, pfv = force("x", metric_u, ix), force("y", metric_v, iy)

    inverse_total = grid["H_to_Z"]/((height[..., 0, :, :]-height[..., -1, :, :])+grid["dZ_subroundoff"])
    eos_pressure = -(density*gravity)*(height[..., :-1, :, :]-grid["Z_ref"])
    density_surface = wright_full_density(t[..., 0, :, :], s[..., 0, :, :], eos_pressure[..., 0, :, :])
    scale = gravity/density
    pbce = [(scale*(1.0*density_surface))*grid["H_to_Z"]]
    partial_t, partial_s = wright_full_density_partials(.5*(t[..., :-1, :, :]+t[..., 1:, :, :]),
        .5*(s[..., :-1, :, :]+s[..., 1:, :, :]), eos_pressure[..., 1:, :, :])
    changes = ((scale*((height[..., 1:-1, :, :]-height[..., -1:, :, :])*inverse_total[..., None, :, :]))*(
        partial_t*(t[..., 1:, :, :]-t[..., :-1, :, :])+partial_s*(s[..., 1:, :, :]-s[..., :-1, :, :])))
    for k in range(h.shape[-3]-1): pbce.append(pbce[-1]+changes[..., k, :, :])
    return {"PFu": pfu, "PFv": pfv, "pbce": pad(torch.stack(pbce, -3), (halo, halo-1, halo, halo-1)),
        "eta": pad(height[..., 0, :, :]*grid["Z_to_H"], (halo, halo-1, halo, halo-1))}
