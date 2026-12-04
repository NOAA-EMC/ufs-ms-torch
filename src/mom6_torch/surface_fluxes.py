"""Selected Boussinesq extractFluxes1d budget and enthalpy diagnostic writes.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/core/MOM_forcing_type.F90. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .thermodynamic_forcing import PLANE_NAMES, SETTINGS
from .regions import apply


MASS_TERMS = ("lprec", "fprec", "evap", "lrunoff", "lrunoff_glc", "vprec",
              "seaice_melt", "frunoff", "frunoff_glc")


class _MassEnthalpy(torch.autograd.Function):
    """Source-rounded diagnostics with reciprocal units and duration canceled in AD."""

    generate_vmap_rule = True

    @staticmethod
    def forward(mass, outgoing, scale, capacity, sst, h_to_rz, duration):
        net_mass = (1./h_to_rz)*(duration*(scale*mass))
        out_mass = (1./h_to_rz)*(duration*scale*outgoing)
        incoming_heat = torch.where(net_mass > 0., -capacity*out_mass*sst*h_to_rz/duration,
                                   capacity*(net_mass-out_mass)*sst*h_to_rz/duration)
        outgoing_heat = torch.where(net_mass > 0., capacity*out_mass*sst*h_to_rz/duration,
                                   -capacity*(net_mass-out_mass)*sst*h_to_rz/duration)
        return incoming_heat, outgoing_heat

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def coefficients(mass, outgoing, scale, capacity, sst):
        flow = torch.where(mass > 0., -outgoing, mass-outgoing)
        common = capacity*scale*sst
        return (torch.where(mass > 0., torch.zeros_like(common), common), -common,
                capacity*flow*sst, scale*flow*sst, capacity*scale*flow)

    @staticmethod
    def backward(ctx, incoming_gradient, outgoing_gradient):
        mass,outgoing,scale,capacity,sst,h_to_rz,duration = ctx.saved_tensors
        contrast = incoming_gradient-outgoing_gradient
        coefficients = _MassEnthalpy.coefficients(mass,outgoing,scale,capacity,sst)
        values = tuple(contrast*v for v in coefficients)
        return (*values[:3],values[3].sum_to_size(capacity.shape),values[4],
                torch.zeros_like(h_to_rz),torch.zeros_like(duration))

    @staticmethod
    def jvp(ctx, mass_dot, outgoing_dot, scale_dot, capacity_dot, sst_dot, h_to_rz_dot, duration_dot):
        mass,outgoing,scale,capacity,sst,_,_ = ctx.saved_tensors
        coefficients = _MassEnthalpy.coefficients(mass,outgoing,scale,capacity,sst)
        directions = (mass_dot,outgoing_dot,scale_dot,capacity_dot,sst_dot)
        tangent = coefficients[0]*directions[0]
        for coefficient,direction in zip(coefficients[1:],directions[1:]):
            tangent = tangent+coefficient*direction
        return tangent,-tangent


def extract_surface_fluxes(h, temperature, thermal, penetrating_sw, heat_capacity,
                          h_to_rz, rescale_depth, duration, *, halo=4):
    """Extract selected complete physical-plane budgets without consuming fluxes.

    Supply padded (...,layer,y,x) h/temperature, three padded optical bands in
    W m-2, the thermal import state and matching FP64 scalar controls. Thickness
    uses the source model H units. Supply the positive H_to_RZ conversion;
    this identity-unit path derives RZ_to_H as its reciprocal. Physical increments retain source order;
    returned budgets have zero halos. Updated diagnostics preserve their halos.
    Select Boussinesq, AGGREGATE_FW_FORCING=True, identity salinity units,
    USE_RIVER_HEAT_CONTENT=False and USE_CALVING_HEAT_CONTENT=False. No CESM
    heat_content_evap or restoring heat_added allocation applies. Optical-band
    production, layer updates, energetics, messages and consumption stay outside
    this routine. The source computes legacy rate outputs independently of dt;
    dividing integrated outputs by dt does not preserve that contract.
    Mass-enthalpy diagnostics retain source forward rounding, with their analytic
    JVP/VJP grouped after canceling duration and reciprocal units. Validate positive
    duration/capacity/conversion, nonnegative h and finite inputs outside numerics.
    Classical derivatives at zero-depth or sign/limiter transitions are not claimed.
    """
    if type(halo) is not int or halo < 1 or h.ndim < 3 or h.shape != temperature.shape:
        raise ValueError("Invalid surface flux layer extents/halo")
    shape = (*h.shape[:-3], *h.shape[-2:])
    nsw = penetrating_sw.shape[-3] if penetrating_sw.ndim == h.ndim else 0
    if h.shape[-3] < 1 or min(h.shape[-2:]) <= 2*halo or nsw not in (1, 3) or \
            penetrating_sw.shape != (*h.shape[:-3], nsw, *h.shape[-2:]):
        raise ValueError("Selected surface fluxes require one or three padded optical bands")
    if set(thermal["fields"]) != {*PLANE_NAMES, "p_surf_SSH"} or set(thermal["settings"]) != set(SETTINGS):
        raise ValueError("Incomplete selected thermal forcing state")
    if any(type(thermal["settings"][n]) is not type(v) or
           (n != "fluxes_used" and thermal["settings"][n] != v) for n, v in SETTINGS.items()):
        raise NotImplementedError("Unselected thermal forcing settings")
    scalars = (heat_capacity, h_to_rz, rescale_depth, duration)
    if any(v.ndim != 0 for v in scalars) or any(v.shape != shape for v in thermal["fields"].values()):
        raise ValueError("Surface flux controls/state differ from layer extents")
    tensors = (h, temperature, penetrating_sw, *scalars, *thermal["fields"].values())
    if any(v.dtype != MODEL_DTYPE or v.device != h.device for v in tensors):
        raise TypeError("Surface fluxes require matching FP64 tensors")
    p = (..., slice(halo, -halo), slice(halo, -halo))
    f = {n: v[p] for n, v in thermal["fields"].items()}
    depth = h[..., 0, :, :][p]
    for k in range(1, h.shape[-3]):
        depth = depth + h[..., k, :, :][p]
    inverse_limit = torch.where(rescale_depth > 0.,
        1. / torch.where(rescale_depth > 0., rescale_depth, torch.ones_like(rescale_depth)),
        torch.zeros_like(rescale_depth))
    scale = torch.where((inverse_limit > 0.) & (depth*inverse_limit < 1.),
                        depth*inverse_limit, torch.ones_like(depth))
    inverse_heat = 1. / (h_to_rz*heat_capacity)
    rz_to_h = 1. / h_to_rz
    bands = penetrating_sw[p]
    pen = inverse_heat*scale.unsqueeze(-3)*duration*torch.maximum(torch.zeros_like(bands), bands)
    pen_rate = inverse_heat*scale.unsqueeze(-3)*torch.maximum(torch.zeros_like(bands), bands)
    pen_total, pen_total_rate = torch.zeros_like(depth), torch.zeros_like(depth)
    for n in range(nsw):
        pen_total = pen_total + pen[..., n, :, :]
        pen_total_rate = pen_total_rate + pen_rate[..., n, :, :]
    mass = f[MASS_TERMS[0]]
    for n in MASS_TERMS[1:]:
        mass = mass + f[n]
    net_mass = rz_to_h*(duration*(scale*mass))
    net_mass_rate = rz_to_h*(scale*mass)
    outgoing = torch.zeros_like(depth)
    for n in ("evap", "lprec", "seaice_melt", "vprec"):
        outgoing = outgoing + torch.where(f[n] < 0., f[n], torch.zeros_like(f[n]))
    outgoing_mass = rz_to_h*(duration*scale*outgoing)
    heat = f["sw"]+(((f["lw"]+f["latent"])+f["sens"])+f["seaice_melt_heat"])
    net_heat = scale*duration*inverse_heat*heat - pen_total
    net_heat_rate = scale*inverse_heat*heat - pen_total_rate
    salt = 1000.*f["salt_flux"]
    budgets = {"netMassInOut": net_mass, "netMassOut": outgoing_mass,
        "net_heat": net_heat, "net_salt": (scale*duration*salt)*rz_to_h,
        "pen_SW_bnd": pen, "nonpenSW": scale*duration*inverse_heat*f["sw"]-pen_total,
        "netmassInOut_rate": net_mass_rate, "net_heat_rate": net_heat_rate,
        "net_salt_rate": (scale*1.*salt)*rz_to_h, "pen_sw_bnd_rate": pen_rate}
    fields = {n: v.clone() for n, v in thermal["fields"].items() if n != "p_surf_SSH"}
    sst = temperature[..., 0, :, :][p]
    incoming_heat,outgoing_heat = apply(_MassEnthalpy,mass,outgoing,scale,heat_capacity,sst,h_to_rz,duration)
    fields["heat_content_massin"][p] = incoming_heat
    fields["heat_content_massout"][p] = outgoing_heat
    for source, target in (("lprec", "lprec"), ("fprec", "fprec"), ("vprec", "vprec"), ("evap", "cond")):
        fields["heat_content_"+target][p] = torch.where(f[source] > 0.,
            heat_capacity*f[source]*sst, torch.zeros_like(sst))
    for name in ("lrunoff", "lrunoff_glc", "frunoff", "frunoff_glc"):
        fields["heat_content_"+name][p] = heat_capacity*f[name]*sst
    fields["p_surf_SSH"] = fields["p_surf"]
    return {**thermal, "fields": fields}, {n: pad(v, (halo, halo, halo, halo)) for n, v in budgets.items()}
