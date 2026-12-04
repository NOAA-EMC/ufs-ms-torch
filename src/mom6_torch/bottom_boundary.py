"""Selected Boussinesq EOS bottom boundary layer and channel drag.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_set_viscosity.F90:set_viscous_BBL. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import weakref

import torch
from .precision import MODEL_DTYPE

from .eos_partials import wright_full_density_partials
from .regions import apply, one_element, primal_region, region


STATE_FIELDS = ("Kv_bbl_u", "Kv_bbl_v", "bbl_thick_u", "bbl_thick_v", "Ray_u", "Ray_v")
GRID_FIELDS = ("bathyT", "mask2dCu", "mask2dCv", "CoriolisBu", "dy_Cu", "dx_Cv")
CONTROL_FIELDS = ("H_to_Z", "H_to_RZ", "g_Earth", "g_Earth_Z_T2", "m_to_H",
                  "H_subroundoff", "dZ_subroundoff", "Angstrom_H", "Angstrom_Z",
                  "HBBL", "cdrag", "drag_bg_vel", "BBL_thick_min", "Kv_BBL_min",
                  "c_Smag", "Chan_drag_max_vol", "Z_ref")
SETTINGS = {"BOTTOMDRAGLAW": True, "CHANNEL_DRAG": True, "LINEAR_DRAG": False,
            "BBL_USE_EOS": True, "BBL_USE_TIDAL_BG": False, "DRAG_AS_BODY_FORCE": False,
            "CORRECT_BBL_BOUNDS": False, "USE_JACKSON_PARAM": True,
            "VERTEX_SHEAR": False, "TRIG_CHANNEL_DRAG_WIDTHS": True,
            "USE_POROUS_BARRIER": False, "SET_VISC_ANSWER_DATE": 20250818}


class _BottomDragVelocity(torch.autograd.Function):
    """Source-ordered drag mean with grouped analytic weight coefficients."""

    generate_vmap_rule = True

    @staticmethod
    def totals(weights, magnitude):
        total = torch.zeros_like(weights[...,0,:,:])
        numerator = torch.zeros_like(total)
        for k in range(weights.shape[-3]-1,-1,-1):
            total = total+weights[...,k,:,:]
            numerator = numerator+weights[...,k,:,:]*magnitude[...,k,:,:]
        return total,numerator

    @staticmethod
    def forward(weights,magnitude,conversion,background):
        total,numerator = _BottomDragVelocity.totals(weights,magnitude)
        safe = torch.where(total>0.,total,torch.ones_like(total))
        return torch.where(total>0.,conversion*numerator/safe,conversion*background)

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def coefficients(weights,magnitude,conversion,background):
        total,numerator = _BottomDragVelocity.totals(weights,magnitude)
        safe = torch.where(total>0.,total,torch.ones_like(total))
        mean = numerator/safe
        cw = torch.where((total>0.).unsqueeze(-3),conversion*((magnitude-mean.unsqueeze(-3))/safe.unsqueeze(-3)),torch.zeros_like(weights))
        cm = torch.where((total>0.).unsqueeze(-3),conversion*weights/safe.unsqueeze(-3),torch.zeros_like(weights))
        cc = torch.where(total>0.,mean,background)
        cb = torch.where(total>0.,torch.zeros_like(total),torch.zeros_like(total)+conversion)
        return cw,cm,cc,cb

    @staticmethod
    def backward(ctx,gradient):
        weights,magnitude,conversion,background = ctx.saved_tensors
        cw,cm,cc,cb = _BottomDragVelocity.coefficients(weights,magnitude,conversion,background)
        return (gradient.unsqueeze(-3)*cw,gradient.unsqueeze(-3)*cm,
                (gradient*cc).sum_to_size(conversion.shape),(gradient*cb).sum_to_size(background.shape))

    @staticmethod
    def jvp(ctx,weights_dot,magnitude_dot,conversion_dot,background_dot):
        cw,cm,cc,cb = _BottomDragVelocity.coefficients(*ctx.saved_tensors)
        result = torch.zeros_like(cc)
        for k in range(cw.shape[-3]-1,-1,-1):
            result = result+cw[...,k,:,:]*weights_dot[...,k,:,:]+cm[...,k,:,:]*magnitude_dot[...,k,:,:]
        return result+cc*conversion_dot+cb*background_dot


torch.compiler.allow_in_graph(_BottomDragVelocity)


def _sqrt(value):
    # Preserve source zero while avoiding undefined inactive zero-root backwards.
    nonzero = value != 0.
    return torch.where(nonzero, torch.sqrt(torch.where(nonzero, value, torch.ones_like(value))),
                       torch.zeros_like(value))


def _uniform_width(volume, larger, smaller):
    slope = (larger-smaller).abs()
    partial = (slope != 0.).unsqueeze(-3) & (volume < (.5*slope).unsqueeze(-3))
    safe_slope = torch.where(slope != 0., slope, torch.ones_like(slope)).unsqueeze(-3)
    root = _sqrt(torch.where(partial, 2.*volume*(1./safe_slope), torch.ones_like(volume)))
    return torch.where(partial, root, torch.ones_like(volume))


def _concave_width(volume, depth, larger, smaller):
    crv = 3.*(larger+smaller-(2.*depth))
    slope = larger-smaller
    ratio = slope/crv
    open_volume = torch.where(slope >= crv, depth-smaller, .25*slope*ratio+(1./12.)*crv)
    two_volume = torch.where(slope >= crv, open_volume, .5*ratio**2*(crv-(1./3.)*slope))
    inverse = 1./(crv+slope)
    coefficient = (48.*(crv*crv))*(inverse**3)
    def layer(value): return value.unsqueeze(-3)
    partial = volume < layer(open_volume)
    single = partial & (volume < layer(two_volume))
    tiny = single & (layer(coefficient)*volume < 1e-8)
    root = _sqrt(torch.where(tiny, 2.*volume*layer(inverse), torch.ones_like(volume)))
    approximation = root*(1.+layer(2.*(1./3.)*crv*inverse)*root)
    angle_input = torch.where(single & ~tiny, layer(coefficient)*volume-1., torch.zeros_like(volume))
    pi2_3 = 8.*torch.atan(torch.ones_like(depth))/3.
    one = layer((slope+crv)/(4.*crv))*(1.-2.*torch.cos((1./3.)*torch.acos(angle_input)-layer(pi2_3)))
    other_input = torch.where(partial & ~single, 1.-layer(torch.full_like(crv,24.)/crv)*(layer(open_volume)-volume),
                              torch.zeros_like(volume))
    other_input = torch.clamp(other_input, -1., 1.)
    two = .5-torch.cos((1./3.)*torch.acos(other_input)-layer(pi2_3))
    return torch.where(partial, torch.where(single, torch.where(tiny, approximation, one), two),
                       torch.ones_like(volume))


CONVEX_TERMS = ("crv_3", "crv", "slope", "open_volume", "walls", "direct_length", "direct_volume", "c24", "inverse")


def _convex_terms(depth, larger, smaller):
    """Pass-invariant shape terms of the convex channel width."""
    crv_3 = larger+smaller-2.*depth
    crv = 3.*crv_3
    slope = larger-smaller
    open_volume = depth-smaller
    walls = slope < -crv
    direct_length = torch.where(walls, 1.+slope/crv, torch.zeros_like(depth))
    direct_volume = torch.where(walls, -(1./6.)*crv*direct_length**3, torch.zeros_like(depth))
    c24 = torch.where(walls, torch.full_like(crv,24.)/crv, torch.zeros_like(depth))
    inverse = 2./(slope-crv)
    return dict(crv_3=crv_3, crv=crv, slope=slope, open_volume=open_volume, walls=walls,
                direct_length=direct_length, direct_volume=direct_volume, c24=c24, inverse=inverse)


def _convex_layer(v):
    """One bottom-up layer of the convex width: full, direct, one-step or iterated length."""
    vol, below, previous, error, controls = v["vol"], v["below"], v["previous"], v["error"], v["c"]
    crv_3, crv, slope, open_volume, walls, direct_length, direct_volume, c24, inverse = (v[n] for n in CONVEX_TERMS)
    full = vol >= open_volume
    direct = ~full & (vol <= direct_volume)
    iterative = ~full & ~direct
    from_direct = below+error <= direct_volume
    base = torch.where(from_direct, direct_length, previous)
    base_volume = torch.where(from_direct, direct_volume, below+error)
    dv_dl2 = .5*(slope+crv)-crv*base
    delta = vol-base_volume
    tolerance = torch.maximum(.5*controls["Angstrom_Z"]+controls["dZ_subroundoff"], 1e-14*vol)
    quit_at = torch.maximum(.9*controls["Angstrom_Z"]+controls["dZ_subroundoff"], 1e-14*vol)
    curvature_tolerance = tolerance*dv_dl2**2*(dv_dl2*tolerance-2.*crv*base*delta)
    use_base = iterative & (delta <= 0.)
    one = iterative & ~use_base & ((crv*crv*delta**3) < curvature_tolerance)
    search = iterative & ~use_base & ~one
    safe_dv = torch.where(one | search, dv_dl2, torch.ones_like(dv_dl2))
    first_root = _sqrt(torch.where(one | search, base*base+delta/safe_dv, torch.ones_like(vol)))
    upper_choice = dv_dl2*(1.-base*base) < delta+dv_dl2*(open_volume-vol)*inverse
    upper_other = _sqrt(torch.where(search & upper_choice, 1.-(open_volume-vol)*inverse, torch.ones_like(vol)))
    upper = torch.where(upper_choice, upper_other, first_root)
    denominator = torch.where(search, .5*(slope+crv)-crv*upper, torch.ones_like(vol))
    lower = _sqrt(torch.where(search, base*base+delta/denominator, torch.ones_like(vol)))
    def volume_error(length):
        return .5*(length*length)*(slope+crv_3*(3.-4.*length))-vol
    lower_error = .5*(lower**2)*(slope+crv_3*(3.-4.*lower))-vol
    upper_error = .5*(upper**2)*(slope+crv_3*(3.-4.*upper))-vol
    use_lower = search & (lower_error.abs() <= quit_at)
    active = search & ~use_lower
    denominator = torch.where(active, upper_error-lower_error, torch.ones_like(vol))
    length = _sqrt(torch.where(active, (lower**2*upper_error-upper**2*lower_error)/denominator,
                               torch.ones_like(vol)))
    length = torch.where(use_base, base, torch.where(one, first_root, torch.where(use_lower, lower, length)))
    local_error = torch.where(use_lower, lower_error, volume_error(length))
    for unused in range(20):
        measured = volume_error(length)
        local_error = torch.where(active, measured, local_error)
        active = active & (measured.abs() > quit_at)
        denominator = torch.where(active, length*(slope+crv-2.*crv*length), torch.ones_like(vol))
        length = torch.where(active, length-measured/denominator, length)
    direct_argument = torch.where(direct & walls, -.25*c24*vol, torch.ones_like(vol))
    direct_value = torch.where(direct_argument == 0., torch.zeros_like(vol),
                              torch.where(direct_argument == 0., torch.ones_like(vol), direct_argument)**(1./3.))
    previous = torch.where(full, torch.ones_like(vol), torch.where(direct, direct_value, length))
    error = torch.where(iterative, local_error, error)
    return dict(previous=previous, error=error)


@region
def _convex_layers(_, v):
    """Consecutive bottom-up layers of the convex width; v["vol"] lists them from the bottom."""
    state = {n: v[n] for n in ("below", "previous", "error")}
    terms = {n: v[n] for n in CONVEX_TERMS}
    widths = []
    for vol in v["vol"]:
        state = dict(below=vol, **_convex_layer(dict(vol=vol, **state, **terms, c=v["c"])))
        widths.append(state["previous"])
    return dict(widths=widths, **state)


_CONVEX_LAYERS_PER_REGION = 15
_CONVEX_COLUMNS = {}


def _convex_columns(convex, sources):
    """Flat (...,y,x) indices of the convex faces, found once per face geometry.

    sources are the tensors that fix the geometry (bathymetry, face mask, Z_ref, BBL_thick_min).
    The first call reads the index size from the host; later calls reuse the index while each
    source is the same live tensor at the same version, so a step reads no host data."""
    found = _CONVEX_COLUMNS.get(tuple(id(x) for x in sources))
    if found is not None and all(ref() is x and version == x._version for (ref, version), x in zip(found[0], sources)):
        return found[1]
    for key in [key for key, (refs, _) in _CONVEX_COLUMNS.items() if any(ref() is None for ref, _ in refs)]:
        del _CONVEX_COLUMNS[key]
    index = torch.nonzero(convex.reshape(-1)).reshape(-1)
    _CONVEX_COLUMNS[tuple(id(x) for x in sources)] = (tuple((weakref.ref(x), x._version) for x in sources), index)
    return index


@region
def _channel_start(_, v):
    """Channel shape, uniform and concave widths, and the convex terms of all layers."""
    volume, depth, controls = v["volume"], v["depth"], v["c"]
    swap = v["smaller"] > v["larger"]
    larger, smaller = torch.where(swap, v["smaller"], v["larger"]), torch.where(swap, v["larger"], v["smaller"])
    crv = 3.*(larger+smaller-2.*depth)
    slope = larger-smaller
    flat = crv.abs() < 1e-2*(slope+controls["BBL_thick_min"])
    crv = torch.where(flat, torch.zeros_like(crv), crv)
    concave = crv > 0.
    convex = crv < 0.
    uniform = _uniform_width(volume, larger, smaller)
    concave_value = _concave_width(volume, torch.where(concave, depth, torch.full_like(depth,5.)),
        torch.where(concave, larger, torch.full_like(depth,8.)),
        torch.where(concave, smaller, torch.full_like(depth,6.)))
    zero = torch.zeros_like(depth)
    return dict(concave=concave, convex=convex, uniform=uniform, concave_value=concave_value,
                below=zero, previous=zero.clone(), error=zero.clone(),
                **_convex_terms(torch.where(convex, depth, torch.full_like(depth,10.)),
                                torch.where(convex, larger, torch.full_like(depth,8.)),
                                torch.where(convex, smaller, torch.full_like(depth,6.))))


def _channel_width(volume, depth, larger, smaller, controls, sources=None):
    """Channel widths; the convex solve runs on the convex faces only (_convex_columns of sources,
    by default the geometry operands themselves), whose non-convex results the final selection discards."""
    if sources is None: sources = (depth, larger, smaller, controls["BBL_thick_min"])
    c = {n: one_element(controls[n], depth) for n in ("BBL_thick_min", "Angstrom_Z", "dZ_subroundoff")}
    start = _channel_start(None, dict(volume=volume, depth=depth, larger=larger, smaller=smaller, c=c))
    index = _convex_columns(start["convex"], sources)
    terms = {n: start[n] for n in CONVEX_TERMS}
    state = {n: start[n] for n in ("below", "previous", "error")}
    solver_volume=volume
    if volume.dtype==torch.float32:
        # The source's 1e-14 volume tolerance needs a binary64 root solve.
        wide_depth=depth.to(torch.float64)
        high=torch.maximum(larger,smaller).to(torch.float64)
        low=torch.minimum(larger,smaller).to(torch.float64)
        terms=_convex_terms(torch.where(start["convex"],wide_depth,torch.full_like(wide_depth,10.)),
            torch.where(start["convex"],high,torch.full_like(high,8.)),
            torch.where(start["convex"],low,torch.full_like(low,6.)))
        state={n:value.to(torch.float64) for n,value in state.items()}
        c={n:value.to(torch.float64) for n,value in c.items()}
        solver_volume=volume.to(torch.float64)
    nz = volume.shape[-3]
    # Non-convex faces keep zero; the selection below takes their concave or uniform width.
    full = torch.zeros((nz, depth.numel()), dtype=volume.dtype, device=volume.device)
    if index.numel():  # host data of the setup index, not a tensor read
        def faces(x): return x.reshape(-1)[index]
        terms = {n: faces(x) for n, x in terms.items()}
        state = {n: faces(x) for n, x in state.items()}
        layers = [faces(x) for x in solver_volume.unbind(-3)][::-1]
        widths = []
        for k in range(0, nz, _CONVEX_LAYERS_PER_REGION):
            out = _convex_layers(None, dict(vol=layers[k:k+_CONVEX_LAYERS_PER_REGION], **state, **terms, c=c))
            state = {n: out[n] for n in ("below", "previous", "error")}
            widths.extend(out["widths"])
        full = full.index_copy(1, index, torch.stack(widths[::-1]).to(volume.dtype))
    convex_value = full.reshape(nz, *depth.shape).movedim(0, -3)
    return torch.where(start["concave"].unsqueeze(-3), start["concave_value"],
                       torch.where(start["convex"].unsqueeze(-3), convex_value, start["uniform"]))


def _cross_velocity(h, speed, mask, region, dy, dx):
    weights, velocities = {}, {}
    for row, column in ((-dx, -dy), (0, 0), (dy-dx, dx-dy), (dy, dx)):
        face_mask = region(mask, row, column).unsqueeze(-3)
        active = face_mask > 0.
        first = torch.where(active, region(h,row,column), torch.zeros_like(region(h,row,column)))
        second = torch.where(active, region(h,row+dx,column+dy), torch.zeros_like(first))
        weights[row,column] = (first+second)*face_mask
        velocities[row,column] = torch.where(active, region(speed,row,column), torch.zeros_like(first))
    w0, w1 = weights[-dx,-dy], weights[dy,dx]
    w2, w3 = weights[dy-dx,dx-dy], weights[0,0]
    total = (w0+w1)+(w2+w3)
    numerator = ((w3*velocities[0,0])+(w2*velocities[dy-dx,dx-dy]))+((w1*velocities[dy,dx])+(w0*velocities[-dx,-dy]))
    # The v-at-u and u-at-v source expressions group the final pair differently.
    if dy == 1:
        numerator = ((w3*velocities[0,0])+(w2*velocities[dy-dx,dx-dy]))+((w0*velocities[-dx,-dy])+(w1*velocities[dy,dx]))
    return torch.where(total > 0., numerator/torch.where(total > 0.,total,torch.ones_like(total)), torch.zeros_like(total))


def _face_layer(h, temperature, salinity, own_velocity, cross_velocity, wet, pressure, coriolis,
                depth, plus_depth, minus_depth, cell_width, controls, sources):
    c = {n: controls[n].reshape(1) for n in CONTROL_FIELDS}
    head = _face_head(None, dict(h=h, temperature=temperature, salinity=salinity, own_velocity=own_velocity,
        cross_velocity=cross_velocity, wet=wet, pressure=pressure, coriolis=coriolis, depth=depth, c=c))
    widths = _channel_width(head["volumes"], depth, plus_depth, minus_depth, c, sources)
    tail = _face_tail(None, dict(widths=widths, cell_width=cell_width, c=c,
        **{n: head[n] for n in ("volumes", "volume_bbl", "magnitude", "h_mean", "thickness", "ustar")}))
    return tail["viscosity"], head["thickness"], tail["ray"]


@region
def _face_head(_, v):
    """Face state, BBL averages, drag velocity, BBL thickness and cumulative volumes."""
    h, temperature, salinity, wet, depth, controls = (v[n] for n in ("h", "temperature", "salinity", "wet", "depth", "c"))
    own_velocity, cross_velocity, pressure, coriolis = (v[n] for n in ("own_velocity", "cross_velocity", "pressure", "coriolis"))
    nz = h[0].shape[-3]
    layer_wet = wet.unsqueeze(-3)
    h0, h1 = (torch.where(layer_wet, value, torch.ones_like(value)) for value in h)
    z0, z1 = controls["H_to_Z"]*h0, controls["H_to_Z"]*h1
    speed = torch.where(layer_wet, own_velocity, torch.zeros_like(own_velocity))
    other = torch.where(layer_wet, cross_velocity, torch.zeros_like(cross_velocity))
    harmonic = speed*(h1-h0) >= 0.
    h_mean = .5*(h0+h1)
    z_mean = .5*(z0+z1)
    h_face = torch.where(harmonic, 2.*h0*h1/(h0+h1+controls["H_subroundoff"]), h_mean)
    z_face = torch.where(harmonic, 2.*z0*z1/(z0+z1+controls["dZ_subroundoff"]), z_mean)
    t_face = .5*(torch.where(layer_wet,temperature[0],torch.zeros_like(h0))+
                  torch.where(layer_wet,temperature[1],torch.zeros_like(h1)))
    s_face = .5*(torch.where(layer_wet,salinity[0],torch.zeros_like(h0))+
                  torch.where(layer_wet,salinity[1],torch.zeros_like(h1)))
    zero = torch.zeros_like(depth)
    height, weight_total, t_total, s_total = (zero for unused in range(4))
    h_bbl = controls["HBBL"]*controls["m_to_H"]
    background = controls["drag_bg_vel"]*controls["drag_bg_vel"]
    magnitude = _sqrt(speed*speed+other*other+background)
    weights = []
    for k in range(nz-1,-1,-1):
        hk = h_face[...,k,:,:]
        weight = torch.minimum(h_bbl-height, hk)
        active = (height < h_bbl) & (weight >= 1.5*controls["Angstrom_H"]+controls["H_subroundoff"])
        weights.append(torch.where(active,weight,zero))
        height = torch.where(active,height+hk,height)
        weight_total = torch.where(active,weight_total+weight,weight_total)
        t_total = torch.where(active,t_total+weight*t_face[...,k,:,:],t_total)
        s_total = torch.where(active,s_total+weight*s_face[...,k,:,:],s_total)
    positive = weight_total > 0.
    denominator = torch.where(positive,weight_total,torch.ones_like(weight_total))
    c_sqrt = _sqrt(controls["cdrag"])
    conversion = c_sqrt*controls["m_to_H"]
    ustar = apply(_BottomDragVelocity,torch.stack(weights[::-1],dim=-3),magnitude,conversion,controls["drag_bg_vel"])
    t_eos = torch.where(positive & wet,t_total/denominator,zero)
    s_eos = torch.where(positive & wet,s_total/denominator,zero)
    for k in range(nz):
        pressure = pressure+(controls["H_to_RZ"]*controls["g_Earth"])*h_mean[...,k,:,:]
    d_t, d_s = wright_full_density_partials(t_eos,s_eos,pressure)
    threshold = 400.*(controls["H_to_RZ"]/controls["g_Earth_Z_T2"])*ustar**2
    height, z_height, t_total, s_total, old = (zero for unused in range(5))
    running = wet
    for k in range(nz-1,0,-1):
        hk,zk,tk,sk = h_face[...,k,:,:],z_face[...,k,:,:],t_face[...,k,:,:],s_face[...,k,:,:]
        usable = running & (hk > 0.)
        measured = d_t*(t_total-tk*height)+d_s*(s_total-sk*height)
        old = torch.where(usable,measured,old)
        running = running & ~(usable & (old >= threshold))
        usable = usable & running
        delta = (d_t*(tk-t_face[...,k-1,:,:])+d_s*(sk-s_face[...,k-1,:,:]))*(hk+height)
        whole = old+delta <= threshold
        partial = usable & ~whole
        fraction = _sqrt(torch.where(partial,(threshold-old)/torch.where(partial,delta,torch.ones_like(delta)),torch.ones_like(delta)))
        dh = torch.where(whole,hk,hk*fraction)
        dz = torch.where(whole,zk,zk*fraction)
        height = torch.where(usable,height+dh,height)
        z_height = torch.where(usable,z_height+dz,z_height)
        t_total = torch.where(usable,t_total+tk*dh,t_total)
        s_total = torch.where(usable,s_total+sk*dh,s_total)
    top = (old < threshold) & (h_face[...,0,:,:] > 0.) & (
        d_t*(t_total-t_face[...,0,:,:]*height)+d_s*(s_total-s_face[...,0,:,:]*height) < threshold)
    height = torch.where(top,height+h_face[...,0,:,:],height)
    z_height = torch.where(top,z_height+z_face[...,0,:,:],z_height)
    positive_background = controls["cdrag"]*background > 0.
    denominator = torch.where(positive_background,ustar*ustar,torch.ones_like(ustar))
    regular = z_height/(.5+_sqrt(.25+height*height*coriolis*coriolis/denominator))
    regular = torch.where(regular < controls["BBL_thick_min"],controls["BBL_thick_min"],regular)
    root = _sqrt(.25*ustar**2+(height*coriolis)**2)
    floor = z_height*ustar <= (controls["BBL_thick_min"]+controls["dZ_subroundoff"])*(.5*ustar+root)
    safe = torch.where(floor,torch.ones_like(root),.5*ustar+root)
    robust = torch.where(floor,controls["BBL_thick_min"],z_height*ustar/safe)
    thickness = torch.where(positive_background,regular,robust)
    volume_bbl = torch.where(controls["Chan_drag_max_vol"] >= 0.,torch.minimum(thickness,controls["Chan_drag_max_vol"]),thickness)
    thickness = torch.where(thickness > .5*controls["HBBL"],.5*controls["HBBL"],thickness)
    volumes = []
    volume = zero
    for k in range(nz-1,-1,-1):
        volume = volume+z_mean[...,k,:,:]
        volumes.append(volume)
    return dict(volumes=torch.stack(volumes[::-1],dim=-3), volume_bbl=volume_bbl, magnitude=magnitude,
                h_mean=h_mean, thickness=thickness, ustar=ustar)


@region
def _face_tail(_, v):
    """Rayleigh drag of the channel layers and the BBL viscosity."""
    widths, volumes, volume_bbl, magnitude, h_mean, thickness, ustar, cell_width, controls = (v[n] for n in
        ("widths", "volumes", "volume_bbl", "magnitude", "h_mean", "thickness", "ustar", "cell_width", "c"))
    nz = widths.shape[-3]
    zero = torch.zeros_like(thickness)
    c_sqrt = _sqrt(controls["cdrag"])
    next_width, below, viscous_fraction = zero, zero, zero
    ray = []
    for k in range(nz-1,-1,-1):
        width = widths[...,k,:,:]
        drag = width > next_width
        in_bbl = drag & (below < volume_bbl)
        fraction = torch.where(in_bbl,(1.-below/torch.where(in_bbl,volume_bbl,torch.ones_like(volume_bbl)))**2,zero)
        viscous_fraction = torch.where(drag,viscous_fraction+fraction*(width-next_width),viscous_fraction)
        gam = 1.-next_width/torch.where(drag,width,torch.ones_like(width))
        h_positive = h_mean[...,k,:,:]+controls["H_subroundoff"]
        stress = controls["cdrag"]*controls["m_to_H"]
        numerator = stress*(width-next_width)*(1.-fraction)*(12.*controls["c_Smag"]*h_positive)
        denominator = 12.*controls["c_Smag"]*h_positive+stress*gam*(1.-gam)*(1.-1.5*gam)*width**2*cell_width
        rayleigh = torch.where(drag,numerator/torch.where(drag,denominator,torch.ones_like(denominator)),zero)
        ray.append(torch.where(rayleigh > 0.,rayleigh*magnitude[...,k,:,:],zero))
        next_width = width
        below = volumes[...,k,:,:]
    viscosity = (c_sqrt*ustar)*thickness*viscous_fraction
    viscosity = torch.maximum(controls["Kv_BBL_min"],viscosity)
    return dict(viscosity=viscosity, ray=torch.stack(ray[::-1],dim=-3))


def bottom_boundary_layer(h, u, v, temperature, salinity, grid, controls, state, *, surface_pressure=None, halo=4):
    """Update selected bottom viscosity/thickness and reset complete Ray arrays.

    Supply FP64 (...,layer,y,x) h/u/v/T/S, six padded GRID_FIELDS, scalar
    CONTROL_FIELDS, and six persistent STATE_FIELDS on one device. Optional
    surface_pressure has (...,y,x) shape; None selects unassociated zero pressure.
    Units are Boussinesq with identity lateral/time/temperature/salinity scales.
    HBBL is height; its averaging thickness is HBBL*m_to_H. Porous widths are one.
    Require nonnegative h/drag/floors, positive wet bathymetry+Z_ref and cell widths,
    positive HBBL/conversions/gravity/roundoff floors/c_Smag. AD excludes switching
    surfaces, zero-root singularities and changes in stopping iteration count.
    Caller supplies exchanged fields. This routine does not exchange its outputs.
    """
    if h.ndim < 3 or h.shape[-3] < 1 or halo != 4 or min(h.shape[-2:]) <= 2*halo:
        raise ValueError("Selected bottom boundary layer requires layer state and halo=4")
    fields = (u,v,temperature,salinity)
    surface_shape = h.shape[:-3]+h.shape[-2:]
    for value in fields:
        if value.shape != h.shape: raise ValueError("Bottom boundary physical state shapes differ")
    for name in GRID_FIELDS:
        if grid[name].shape != surface_shape: raise ValueError("Bottom boundary grid shape differs: "+name)
    for name in CONTROL_FIELDS:
        if controls[name].ndim != 0: raise ValueError("Bottom boundary controls require scalars")
    for name in STATE_FIELDS:
        if state[name].shape != (h.shape if name.startswith("Ray_") else surface_shape):
            raise ValueError("Bottom boundary allocation shape differs: "+name)
    if surface_pressure is not None and surface_pressure.shape != surface_shape:
        raise ValueError("Bottom boundary surface pressure shape differs")
    for value in (h,*fields,*(grid[n] for n in GRID_FIELDS),*(controls[n] for n in CONTROL_FIELDS),
                  *(state[n] for n in STATE_FIELDS),*((surface_pressure,) if surface_pressure is not None else ())):
        if value.dtype != MODEL_DTYPE or value.device != h.device:
            raise ValueError("Bottom boundary tensors require matching FP64 device")
    result = {}
    ny,nx = h.shape[-2:]
    for suffix,dy,dx,speed,cross,mask,other_mask,metric in (
        ("u",0,1,u,v,"mask2dCu","mask2dCv","dy_Cu"),
        ("v",1,0,v,u,"mask2dCv","mask2dCu","dx_Cv")):
        y0,x0,y1,x1 = halo-dy,halo-dx,ny-halo,nx-halo
        def region(value,row=0,column=0):
            return value[...,y0+row:y1+row,x0+column:x1+column]
        setup = _face_setup(h,cross,grid["bathyT"],grid[mask],grid[other_mask],grid["CoriolisBu"],grid[metric],
                            controls["Z_ref"],surface_pressure,dy=dy,dx=dx,halo=halo)
        wet,depth,pressure,coriolis,width,cross_speed = (setup[n] for n in
            ("wet","depth","pressure","coriolis","width","cross_speed"))
        values = _face_layer((region(h),region(h,dy,dx)),(region(temperature),region(temperature,dy,dx)),
            (region(salinity),region(salinity,dy,dx)),region(speed),cross_speed,wet,pressure,coriolis,
            depth,*setup["edges"],width,controls,(grid["bathyT"],grid[mask],controls["Z_ref"],controls["BBL_thick_min"]))
        written = _face_outputs(tuple(state[prefix+suffix] for prefix in ("Kv_bbl_","bbl_thick_","Ray_")),values,wet,
                                bounds=(y0,y1,x0,x1))
        for prefix,output in zip(("Kv_bbl_","bbl_thick_","Ray_"),written):
            result[prefix+suffix] = output
    return {name:result[name] for name in STATE_FIELDS}


# The face setup and the output writes as compiled passes, in place of separate eager full-field operations per
# direction.
@primal_region
def _face_setup(h, cross, bathymetry, own_mask, cross_mask, coriolis_bu, metric, z_ref, surface_pressure, *, dy, dx, halo):
    """Face wet mask, depth, edge depths, pressure, Coriolis, width and cross velocity of one direction."""
    ny,nx = h.shape[-2:]
    y0,x0,y1,x1 = halo-dy,halo-dx,ny-halo,nx-halo
    def region(value,row=0,column=0):
        return value[...,y0+row:y1+row,x0+column:x1+column]
    wet = region(own_mask) > 0.
    depth = .5*(region(bathymetry)+region(bathymetry,dy,dx))+z_ref
    depth = torch.where(wet,depth,torch.ones_like(depth))
    edges = []
    for direction in (1,-1):
        neighbor = .5*(region(bathymetry,direction*dx,direction*dy)+
                        region(bathymetry,direction*dx+dy,direction*dy+dx))+z_ref
        neighbor = torch.where(wet,neighbor,torch.ones_like(neighbor))
        neighbor_mask = torch.where(wet,region(own_mask,direction*dx,direction*dy),torch.ones_like(neighbor))
        neighbor = neighbor_mask*neighbor
        edges.append(2.*depth*neighbor/(depth+neighbor))
    pressure = torch.zeros_like(depth) if surface_pressure is None else .5*(region(surface_pressure)+region(surface_pressure,dy,dx))
    pressure = torch.where(wet,pressure,torch.zeros_like(pressure))
    coriolis = region(coriolis_bu,-dx,-dy)+region(coriolis_bu)
    coriolis = torch.where(wet,coriolis,torch.zeros_like(coriolis))
    width = torch.where(wet,region(metric),torch.ones_like(depth))
    cross_speed = _cross_velocity(h,cross,cross_mask,region,dy,dx)
    return dict(wet=wet,depth=depth,edges=edges,pressure=pressure,coriolis=coriolis,width=width,cross_speed=cross_speed)


@primal_region
def _face_outputs(previous, values, wet, *, bounds):
    """Kv_bbl, bbl_thick (previous values outside the written rectangle) and Ray (zero outside) of one direction."""
    y0,y1,x0,x1 = bounds
    written = []
    for prefix,before,value in zip(("Kv_bbl_","bbl_thick_","Ray_"),previous,values):
        output = torch.zeros_like(before) if prefix == "Ray_" else before.clone()
        condition = wet.unsqueeze(-3) if prefix == "Ray_" else wet
        output[...,y0:y1,x0:x1] = torch.where(condition,value,output[...,y0:y1,x0:x1])
        written.append(output)
    return tuple(written)
