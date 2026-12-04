"""Selected legacy ALE boundary forcing, energetics and SW absorption.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_diabatic_aux.F90:applyBoundaryFluxesInOut and MOM_opacity.F90:absorbRemainingSW.
See SOURCE_NOTICE.md. Optical properties and pre-forcing state remain inputs.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .regions import apply,region
from .eos_partials import wright_full_density_partials, wright_full_specific_volume_derivatives
from .surface_fluxes import extract_surface_fluxes, MASS_TERMS, _MassEnthalpy


CONTROLS = ("C_p", "Rho0", "gravity", "angstrom", "duration", "minimum_forcing_depth",
            "evap_CFL_limit", "salt_extraction_limit", "PenSW_flux_absorb", "PenSW_absorb_minthick")


class _LayerState(torch.autograd.Function):
    """Source-rounded forcing with its exact per-thickness real map grouped in AD."""

    generate_vmap_rule = True

    @staticmethod
    def forward(h, t, s, mass, heat, salt, minimum, cfl, salt_limit, subroundoff, gravity_conversion, volume_t, volume_s):
        inverse_depth = 1./torch.maximum(subroundoff, minimum-mass)
        fraction = torch.minimum(torch.ones_like(h), h*inverse_depth)
        limited = -fraction*mass > cfl*h
        safe_mass = torch.where(limited, mass, torch.ones_like(mass))
        fraction = torch.where(limited, -cfl*h/safe_mass, fraction)
        dh = torch.maximum(fraction*mass, -h)
        external_heat = fraction*heat
        external_salt = torch.maximum(fraction*salt, -salt_limit*h*s)
        new_h = h+dh
        active = new_h > 0.
        inverse = 1./torch.where(active, new_h, torch.ones_like(new_h))
        dtemp = external_heat+dh*t
        new_t = torch.where(active, (h*t+dtemp)*inverse, t)
        new_s = torch.where(active, ((h*s+external_salt)+0.)*inverse, s)
        energy = torch.where(active, -(0.5*new_h*gravity_conversion)*
            ((dtemp-dh*t)*volume_t+(external_salt-dh*s)*volume_s), torch.zeros_like(h))
        return new_h, new_t, new_s, dh, external_heat, external_salt, energy

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def real_map(h, t, s, mass, heat, salt, minimum, cfl, salt_limit, subroundoff, gravity_conversion, volume_t, volume_s):
        depth = torch.maximum(subroundoff, minimum-mass)
        inverse_depth = 1./depth
        fraction = torch.minimum(torch.ones_like(h), h*inverse_depth)
        limited = -fraction*mass > cfl*h
        safe_h = torch.where(h > 0., h, torch.ones_like(h))
        safe_mass = torch.where(limited, mass, torch.ones_like(mass))
        # In thin and CFL-limited layers, fraction/h is independent of h.
        per_depth = torch.where(h*inverse_depth < 1., inverse_depth, 1./safe_h)
        per_depth = torch.where(limited, -cfl/safe_mass, per_depth)
        mass_density = per_depth*mass
        heat_density = per_depth*heat
        salt_density = torch.maximum(per_depth*salt, -salt_limit*s)
        dh, external_heat, external_salt = h*mass_density, h*heat_density, h*salt_density
        denominator = 1.+mass_density
        active = h > 0.
        inverse = 1./torch.where(active, denominator, torch.ones_like(denominator))
        new_h = h+dh
        new_t = torch.where(active, t+heat_density*inverse, t)
        new_s = torch.where(active, (s+salt_density)*inverse, s)
        energy = torch.where(active, -(0.5*new_h*gravity_conversion)*
            (external_heat*volume_t+h*(salt_density-mass_density*s)*volume_s), torch.zeros_like(h))
        return new_h, new_t, new_s, dh, external_heat, external_salt, energy

    @staticmethod
    def backward(ctx, *gradients):
        _, back = torch.func.vjp(_LayerState.real_map, *ctx.saved_tensors)
        return back(gradients)

    @staticmethod
    def jvp(ctx, *directions):
        return torch.func.jvp(_LayerState.real_map, ctx.saved_tensors, directions)[1]


torch.compiler.allow_in_graph(_LayerState)


class _WaterHistory(torch.autograd.Function):
    """Source-rounded mass diagnostics with their complete real history grouped in AD."""

    generate_vmap_rule = True

    @staticmethod
    def forward(h, temperature, raw_mass, outgoing, scale, wet, capacity, rho, duration,
                minimum, cfl, subroundoff, tempxpme):
        wet = wet > 0.
        mass = (1./rho)*(duration*(scale*raw_mass))
        incoming, leaving = _MassEnthalpy.forward(raw_mass, outgoing, scale, capacity,
                                                temperature[..., 0, :, :], rho, duration)
        moment = tempxpme
        inverse_dt = 1./duration
        for k in range(h.shape[-3]):
            thickness, t = h[..., k, :, :], temperature[..., k, :, :]
            fraction = torch.minimum(torch.ones_like(thickness),
                                     thickness*(1./torch.maximum(subroundoff, minimum-mass)))
            limited = -fraction*mass > cfl*thickness
            fraction = torch.where(limited, -cfl*thickness/torch.where(limited, mass, torch.ones_like(mass)), fraction)
            dh = torch.maximum(fraction*mass, -thickness)
            mass = torch.where(wet, mass-dh, mass)
            incoming = torch.where(wet, incoming+t*torch.maximum(torch.zeros_like(dh), dh)*rho*capacity*inverse_dt, incoming)
            leaving = torch.where(wet, leaving+t*torch.minimum(torch.zeros_like(dh), dh)*rho*capacity*inverse_dt, leaving)
            moment = torch.where(wet, moment+t*dh*rho, moment)
        return incoming, leaving, moment

    @staticmethod
    def real_map(h, temperature, raw_mass, outgoing, scale, wet, capacity, rho, duration,
                 minimum, cfl, subroundoff, tempxpme):
        wet = wet > 0.
        initial_mass = duration*(scale*raw_mass)/rho
        weight = torch.ones_like(raw_mass)
        anomaly = torch.zeros_like(raw_mass)
        sst = temperature[..., 0, :, :]
        for k in range(h.shape[-3]):
            thickness = h[..., k, :, :]
            mass = initial_mass*weight
            fraction = torch.minimum(torch.ones_like(thickness),
                                     thickness/torch.maximum(subroundoff, minimum-mass))
            limited = -fraction*mass > cfl*thickness
            grounded = fraction*mass < -thickness
            safe_mass = torch.where(limited | grounded, mass, torch.ones_like(mass))
            fraction = torch.where(limited, -cfl*thickness/safe_mass, fraction)
            fraction = torch.where(fraction*mass < -thickness, -thickness/safe_mass, fraction)
            applied = torch.where(wet, weight*fraction, torch.zeros_like(weight))
            anomaly = anomaly + (temperature[..., k, :, :]-sst)*applied
            weight = torch.where(wet, weight*(1.-fraction), weight)
        incoming = capacity*scale*(raw_mass-outgoing)*sst
        leaving = capacity*scale*outgoing*sst
        correction = capacity*scale*raw_mass*(anomaly-sst*weight)
        incoming = torch.where(raw_mass > 0., incoming+correction, incoming)
        leaving = torch.where(raw_mass > 0., leaving, leaving+correction)
        original_incoming = capacity*scale*torch.where(raw_mass > 0., -outgoing, raw_mass-outgoing)*sst
        incoming = torch.where(wet, incoming, original_incoming)
        leaving = torch.where(wet, leaving, -original_incoming)
        moment = tempxpme + duration*scale*raw_mass*(sst*(1.-weight)+anomaly)
        return incoming, leaving, moment

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def backward(ctx, *gradients):
        _, back = torch.func.vjp(_WaterHistory.real_map, *ctx.saved_tensors)
        return back(gradients)

    @staticmethod
    def jvp(ctx, *directions):
        return torch.func.jvp(_WaterHistory.real_map, ctx.saved_tensors, directions)[1]


torch.compiler.allow_in_graph(_WaterHistory)


@region
def _shortwave_layer(static, v):
    """One layer k of the penetrating shortwave absorption; static is the band count nsw (3 or 1)."""
    bands = 3 if static is None else static
    c = v["c"]
    minimum, minimum_heat, inverse_length, gravity_conversion = (c[n] for n in
        ("minimum", "minimum_heat", "inverse_length", "gravity_conversion"))
    thickness, current = v["h"], v["t"]
    remaining = [v["r"+str(n)] for n in range(bands)]
    energy = torch.zeros_like(current)
    for n in range(bands):
        active = (thickness > 0.) & (remaining[n] > 0.)
        safe_h = torch.where(active, thickness, torch.ones_like(thickness))
        optical_depth = thickness*v["opacity"+str(n)]
        exponential = torch.exp(-optical_depth)
        transmission = exponential
        reduced = (float(bands)*remaining[n]*transmission < minimum_heat) & (thickness > minimum)
        fully_absorbed = float(bands)*remaining[n] <= minimum_heat*(inverse_length*(thickness-minimum))
        safe_band = torch.where(active, remaining[n], torch.ones_like(remaining[n]))
        reduced_transmission = torch.where(fully_absorbed, torch.zeros_like(transmission),
            torch.minimum(transmission, 1.-(minimum_heat*(inverse_length*(thickness-minimum)))/(float(bands)*safe_band)))
        transmission = torch.where(reduced, reduced_transmission, transmission)
        absorbed = remaining[n]*(1.-transmission)
        current = torch.where(active, current + remaining[n]*(1.-transmission)/safe_h, current)
        large = optical_depth > 1e-2
        safe_depth = torch.where(large, optical_depth, torch.ones_like(optical_depth))
        safe_absorption = torch.where(large, 1.-exponential, torch.ones_like(exponential))
        # MOM_opacity.F90:794-801 multiplies by the numerator, then divides last.
        work = absorbed*v["dsv_dt"]*(0.5*thickness*gravity_conversion)
        tke_change = torch.where(large,
            (work*(optical_depth*(1.+exponential)-2.*(1.-exponential)))/(safe_depth*safe_absorption),
            work*((1./6.)*optical_depth*(1.-(1./60.)*optical_depth**2)))
        energy = torch.where(active, energy - tke_change, energy)
        remaining[n] = torch.where(active, remaining[n]*transmission, remaining[n])
    heated_depth = v["heated_depth"]
    heated_depth = torch.where(thickness >= 2.*minimum, heated_depth+thickness,
        torch.where(thickness > minimum, heated_depth+(2.*thickness-2.*minimum), heated_depth))
    return dict(t=current, energy=energy, heated_depth=heated_depth, **{"r"+str(n): x for n, x in enumerate(remaining)})


@region
def _shortwave_finish(static, v):
    """Spread the unabsorbed shortwave over the heated depth; static is the band count."""
    h, temperatures, heated_depth, limit, minimum = v["h"], v["t"], v["heated_depth"], v["limit"], v["minimum"]
    remaining = [v["r"+str(n)] for n in range(3 if static is None else static)]
    total = remaining[0]
    for band in remaining[1:]: total = total+band
    active = (total > 0.) & (heated_depth > 0.)
    inverse_limit = 1./limit
    sufficient_depth = heated_depth*inverse_limit >= 1.
    safe_depth = torch.where(active, heated_depth, torch.ones_like(heated_depth))
    change = torch.where(active, torch.where(sufficient_depth, total/safe_depth, total*inverse_limit), torch.zeros_like(total))
    unabsorbed = torch.where(sufficient_depth, torch.zeros_like(total), 1.-heated_depth*inverse_limit)
    remaining = [torch.where(active, unabsorbed*x, x) for x in remaining]
    for k in range(h.shape[-3]-1, -1, -1):
        thickness = h[..., k, :, :]
        safe_h = torch.where(thickness > minimum, thickness, torch.ones_like(thickness))
        extra = torch.where(thickness >= 2.*minimum, change,
                           torch.where(thickness > minimum, change*(2.-2.*minimum/safe_h), torch.zeros_like(change)))
        temperatures[k] = torch.where(change > 0., temperatures[k]+extra, temperatures[k])
    return dict(temperature=torch.stack(temperatures, -3), remaining=torch.stack(remaining, -3))


def _absorb_shortwave(h, temperature, bands, opacity, dsv_dt, controls, h_subroundoff, limit):
    rho, gravity, angstrom, dt = (controls[n] for n in ("Rho0", "gravity", "angstrom", "duration"))
    minimum = 2.*angstrom + h_subroundoff
    c = {n: x.reshape(1) for n, x in (("minimum", minimum), ("minimum_heat", controls["PenSW_flux_absorb"]*dt),
        ("inverse_length", 1./(controls["PenSW_absorb_minthick"]+h_subroundoff)), ("gravity_conversion", gravity*rho**2))}
    nsw = bands.shape[-3]
    # The three-band case uses the region key static None; other band counts use nsw.
    static = None if nsw == 3 else nsw
    names = (*("r"+str(n) for n in range(nsw)), "heated_depth")
    layer = dict(heated_depth=torch.zeros_like(h[..., 0, :, :]), **{"r"+str(n): bands[..., n, :, :] for n in range(nsw)})
    temperatures, energies = [], []
    for k in range(h.shape[-3]):
        layer = _shortwave_layer(static, dict(h=h[..., k, :, :], t=temperature[..., k, :, :], dsv_dt=dsv_dt[..., k, :, :],
            **{"opacity"+str(n): opacity[..., n, k, :, :] for n in range(nsw)}, c=c,
            **{n: layer[n] for n in names}))
        temperatures.append(layer["t"]); energies.append(layer["energy"])
    out = _shortwave_finish(static, dict(h=h, t=temperatures, limit=limit.reshape(1), minimum=c["minimum"],
        **{n: layer[n] for n in names}))
    return out["temperature"], torch.stack(energies, -3), out["remaining"]


@region
def _water_history(_, v):
    """Mass-flux heat content and TempxPmE over the column (the source k loop)."""
    return apply(_WaterHistory,*(v[n] for n in ("h", "t", "raw_mass", "outgoing", "scale", "wet", "capacity", "rho",
        "duration", "minimum", "cfl", "subroundoff", "tempxpme")))


@region
def _forced_layer(_, v):
    """Pressure, specific-volume partials and the forced state of layer k."""
    c, wet, old_h, old_t, old_s, mass, heat, salt = (v[n] for n in ("c", "wet", "h", "t", "s", "mass", "heat", "salt"))
    difference = (c["gravity"]*c["Rho0"])*old_h
    center = v["pressure"]+0.5*difference
    td, sd = wright_full_specific_volume_derivatives(old_t, old_s, center)
    layer_h, layer_t, layer_s, dh, dtemp, dsalt, layer_energy = apply(_LayerState,
        old_h, old_t, old_s, mass, heat, salt, c["minimum_forcing_depth"],
        c["evap_CFL_limit"], c["salt_extraction_limit"], c["subroundoff"], c["gravity_conversion"], td, sd)
    return dict(pressure=v["pressure"]+difference, volume_t=td, volume_s=sd,
        mass=torch.where(wet, mass-dh, mass), heat=torch.where(wet, heat-dtemp, heat), salt=torch.where(wet, salt-dsalt, salt),
        h=torch.where(wet, layer_h, old_h), energy=torch.where(wet, layer_energy, torch.zeros_like(old_h)),
        t=torch.where(wet, layer_t, old_t), s=torch.where(wet, layer_s, old_s))


def apply_boundary_fluxes(h, temperature, salinity, thermal, penetrating_sw, opacity,
                         mask, surface_pressure, tempxpme, dsv_dt, dsv_ds, controls, *, halo=4):
    """Apply the selected Boussinesq/aggregated-water boundary call without consuming fluxes.

    Supply padded FP64 layer states, nsw opacity bands (...,nsw,layer,y,x),
    nsw penetrating bands (...,nsw,y,x) (three with Manizza optics, one with
    VAR_PEN_SW=False), and complete prior derivative/diagnostic
    allocations. Controls use identity SI units. WRIGHT_FULL, energetic PBL,
    post-update skin buoyancy, no river mixing/brine plume and optics answer
    date 20250818 apply. Registered diagnostic posting and optics production
    remain outside. Validate physical inputs and wet-mask/land flux admissibility
    outside numerics. Classical derivatives at active-set ties are not claimed.
    Supply surface_pressure=None for the source's unassociated zero-pressure path.
    """
    if set(controls) != set(CONTROLS): raise ValueError("Incomplete selected boundary controls")
    if h.shape != temperature.shape or h.shape != salinity.shape or h.shape != dsv_dt.shape or h.shape != dsv_ds.shape:
        raise ValueError("Boundary layer allocations differ")
    plane_shape = (*h.shape[:-3], *h.shape[-2:])
    planes = (mask, tempxpme) if surface_pressure is None else (mask, surface_pressure, tempxpme)
    nsw = penetrating_sw.shape[-3]
    if opacity.shape != (*h.shape[:-3], nsw, *h.shape[-3:]) or any(v.shape != plane_shape for v in planes):
        raise ValueError("Boundary plane/optical extents differ")
    tensors = (salinity, opacity, *planes, dsv_dt, dsv_ds, *controls.values())
    if any(v.dtype != MODEL_DTYPE or v.device != h.device for v in tensors) or any(v.ndim != 0 for v in controls.values()):
        raise TypeError("Boundary fields/controls require matching FP64 tensors")
    p = (..., slice(halo, -halo), slice(halo, -halo))
    rho, gravity, angstrom, dt, capacity = (controls[n] for n in ("Rho0", "gravity", "angstrom", "duration", "C_p"))
    subroundoff = 1e-20*torch.maximum(angstrom, torch.full_like(angstrom, 1e-17))
    limit = torch.maximum(angstrom, subroundoff)
    updated, budgets = extract_surface_fluxes(h, temperature, thermal, penetrating_sw, capacity, rho, limit, dt, halo=halo)
    fields = updated["fields"]
    local_h, local_t, local_s = h[p], temperature[p], salinity[p]
    pressure_at_surface = torch.zeros_like(mask[p]) if surface_pressure is None else surface_pressure[p]
    pressure = pressure_at_surface
    wet = mask[p] > 0.
    mass = budgets["netMassInOut"][p]
    fields["netMassOut"][p] = torch.where(wet, mass, torch.zeros_like(mass))
    fields["netMassIn"][p] = torch.zeros_like(mass)
    heat, salt = budgets["net_heat"][p], budgets["net_salt"][p]
    raw = {n: thermal["fields"][n][p] for n in MASS_TERMS}
    raw_mass = raw[MASS_TERMS[0]]
    for n in MASS_TERMS[1:]: raw_mass = raw_mass+raw[n]
    outgoing = torch.zeros_like(raw_mass)
    for n in ("evap", "lprec", "seaice_melt", "vprec"):
        outgoing = outgoing+torch.where(raw[n] < 0., raw[n], torch.zeros_like(raw[n]))
    depth = local_h[..., 0, :, :]
    for k in range(1, h.shape[-3]): depth = depth+local_h[..., k, :, :]
    inverse_limit = 1./limit
    scale = torch.where(depth*inverse_limit < 1., depth*inverse_limit, torch.ones_like(depth))
    mass_in, mass_out, temp_mass = _water_history(None, dict(h=local_h, t=local_t, raw_mass=raw_mass, outgoing=outgoing,
        scale=scale, wet=wet.to(h.dtype), capacity=capacity.reshape(1), rho=rho.reshape(1), duration=dt.reshape(1),
        minimum=controls["minimum_forcing_depth"].reshape(1), cfl=controls["evap_CFL_limit"].reshape(1),
        subroundoff=subroundoff.reshape(1), tempxpme=tempxpme[p]))
    gravity_conversion = (gravity*rho)*rho
    c = {n: x.reshape(1) for n, x in (("gravity", gravity), ("Rho0", rho), ("subroundoff", subroundoff),
        ("gravity_conversion", gravity_conversion), *((n, controls[n]) for n in
        ("minimum_forcing_depth", "evap_CFL_limit", "salt_extraction_limit")))}
    layers = {n: [] for n in ("volume_t", "volume_s", "h", "t", "s", "energy")}
    # Aggregated freshwater sets incoming mass to zero; source step A leaves T/S untouched.
    for k in range(h.shape[-3]):
        layer = _forced_layer(None, dict(h=local_h[..., k, :, :], t=local_t[..., k, :, :], s=local_s[..., k, :, :],
            pressure=pressure, mass=mass, heat=heat, salt=salt, wet=wet, c=c))
        pressure, mass, heat, salt = (layer[n] for n in ("pressure", "mass", "heat", "salt"))
        for n, x in layers.items(): x.append(layer[n])
    volume_t, volume_s, local_h, local_t, local_s, energies = (torch.stack(x, -3) for x in layers.values())
    local_t, shortwave_energy, _ = _absorb_shortwave(local_h, local_t, budgets["pen_SW_bnd"][p], opacity[p], volume_t, controls, subroundoff, limit)
    energy = energies+shortwave_energy
    fields["heat_content_massin"][p] = mass_in; fields["heat_content_massout"][p] = mass_out
    net_pen = torch.zeros_like(temp_mass)
    for n in range(nsw): net_pen = net_pen+budgets["pen_sw_bnd_rate"][..., n, :, :][p]
    density_t, density_s = wright_full_density_partials(local_t[..., 0, :, :], local_s[..., 0, :, :], pressure_at_surface)
    buoyancy = -(gravity/rho)*1.*(density_s*(budgets["net_salt_rate"][p]-local_s[..., 0, :, :]*budgets["netmassInOut_rate"][p])+
                                density_t*(budgets["net_heat_rate"][p]+net_pen))
    result = {}
    for name, original, value in (("h", h, local_h), ("temperature", temperature, local_t), ("salinity", salinity, local_s),
        ("dSV_dT", dsv_dt, volume_t), ("dSV_dS", dsv_ds, volume_s), ("TempxPmE", tempxpme, temp_mass)):
        result[name] = original.clone(); result[name][p] = value
    result["cTKE"] = pad(energy, (halo, halo, halo, halo))
    result["SkinBuoyFlux"] = pad(buoyancy, (halo, halo, halo, halo))
    return updated, result
