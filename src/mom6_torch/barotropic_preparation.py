"""Selected btstep preparation through the input to btstep_timeloop.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_barotropic.F90:1198-1892, 2836-2880, 4607-4631, 4741-4764,
4876-5003 and 5107-5134; MOM.F90:746-758. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .barotropic_setup import first_barotropic_setup
from .halo import _exchange, tripolar_scalar_halos, tripolar_vector_halos
from .mechanical_forcing import CONTROL_NAMES, import_mechanical_forcing
from .regions import apply, primal_region
from .remap import _minimum


CONTROL_NAMES_PREPARATION = ("maxCFL", "vel_underflow", "depth_min_dyn", "const_dyn", "ice_length", "dt_bt_filter")


def _symmetric_velocity_halos(u, v, halo):
    """Use the canonical topology on symmetric directional C-grid storage."""
    if u.shape[:-2] != v.shape[:-2] or u.shape[-1] != v.shape[-1]+1 or u.shape[-2]+1 != v.shape[-2]:
        raise ValueError("Symmetric C-grid component extents differ")
    return (_exchange(u, halo, halo, "east", True, True),
            _exchange(v, halo, halo, "north", True, True))


def local_barotropic_continuity(bt, *, halo=4):
    """Reorder original continuity fits and their complete four-wide halos.

    Require nonsymmetric FP64 surface buffers. Select USE_BT_CONT_TYPE=True,
    INTEGRAL_BT_CONTINUITY=False and ADJUST_BT_CONT=False. Return ten fields
    per component on symmetric storage. Folded velocities change polarity;
    positive face areas swap direction after the scalar-pair exchange.
    Zero-endpoint curvature uses the source's inactive branch, with finite AD.
    """
    anchor = bt["uBT_EE"]
    if halo != 4 or anchor.ndim < 2 or anchor.dtype != MODEL_DTYPE:
        raise ValueError("Local barotropic curves require FP64 surfaces and halo=4")
    names = ("uBT_EE", "uBT_WW", "vBT_NN", "vBT_SS", "FA_u_EE", "FA_u_E0", "FA_u_W0", "FA_u_WW",
             "FA_v_NN", "FA_v_N0", "FA_v_S0", "FA_v_SS")
    if any(bt[n].shape != anchor.shape or bt[n].dtype != anchor.dtype or bt[n].device != anchor.device for n in names):
        raise ValueError("Local continuity buffers differ")
    ny, nx = anchor.shape[-2]-2*halo, anchor.shape[-1]-2*halo
    if ny <= halo or nx <= 2*halo or nx % 2:
        raise ValueError("Local continuity requires a valid global tripolar grid")
    result = {"u": {}, "v": {}}
    polarity = _symmetric_velocity_halos(pad(torch.ones_like(anchor), (1, 0, 0, 0)),
        pad(torch.ones_like(anchor), (0, 0, 1, 0)), halo)
    for n, m, velocity in (("uBT_EE", "vBT_NN", True), ("uBT_WW", "vBT_SS", True),
                          ("FA_u_EE", "FA_v_NN", False), ("FA_u_E0", "FA_v_N0", False),
                          ("FA_u_W0", "FA_v_S0", False), ("FA_u_WW", "FA_v_SS", False)):
        u = pad(bt[n][..., halo:halo+ny, halo-1:halo+nx], (halo, halo, halo, halo))
        v = pad(bt[m][..., halo-1:halo+ny, halo:halo+nx], (halo, halo, halo, halo))
        pair = _symmetric_velocity_halos(u, v, halo) if velocity else \
            tripolar_vector_halos(u, v, halo=halo, symmetric=True, scalar_pair=True)
        result["u"][n], result["v"][m] = pair
    for axis, sign, near, far in (("u", polarity[0], "E", "W"), ("v", polarity[1], "N", "S")):
        curves = result[axis]
        for a, b in ((axis+"BT_"+near*2, axis+"BT_"+far*2),
                     ("FA_"+axis+"_"+near*2, "FA_"+axis+"_"+far*2),
                     ("FA_"+axis+"_"+near+"0", "FA_"+axis+"_"+far+"0")):
            x, y = curves[a], curves[b]
            curves[a], curves[b] = torch.where(sign < 0., y, x), torch.where(sign < 0., x, y)
        for direction in (near, far):
            speed = curves[axis+"BT_"+direction*2]
            middle, outer = curves["FA_"+axis+"_"+direction+"0"], curves["FA_"+axis+"_"+direction*2]
            curves[axis+"h_"+direction*2] = speed*((1./3.)*(2.*middle+outer))
            active = speed.abs() > 0.
            denominator = torch.where(active, speed.square(), torch.ones_like(speed))
            curves[axis+"h_crv"+direction] = torch.where(active, ((1./3.)*(outer-middle))/denominator,
                torch.zeros_like(speed))
    return result


class _OuterTransport(torch.autograd.Function):
    """Keep the source flux order and collect the shared endpoint derivative."""

    generate_vmap_rule = True

    @staticmethod
    def forward(velocity, endpoint, middle, outer):
        return (velocity-endpoint)*outer+endpoint*((1./3.)*(2.*middle+outer))

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)

    @staticmethod
    def coefficients(velocity, endpoint, middle, outer):
        return outer, (1./3.)*(2.*middle+outer)-outer, (1./3.)*(2.*endpoint), (velocity-endpoint)+(1./3.)*endpoint

    @staticmethod
    def backward(ctx, gradient):
        inputs = ctx.saved_tensors
        return tuple((gradient*c).sum_to_size(x.shape)
                     for x, c in zip(inputs, _OuterTransport.coefficients(*inputs)))

    @staticmethod
    def jvp(ctx, *tangents):
        coefficients = _OuterTransport.coefficients(*ctx.saved_tensors)
        return sum(c*t for c, t in zip(coefficients, tangents))


def barotropic_transport(velocity, curves, axis):
    """Original transport values, with the source marginal area at zero speed.

    Curves come from local_barotropic_continuity; h/crv fields are derived.
    Equal directional areas have their ordinary nonzero derivative at rest.
    Unequal directional areas use the original marginal helper's midpoint
    convention; no unique classical derivative is claimed at that contact.
    """
    if axis not in ("u", "v"):
        raise ValueError("Unknown transport component")
    near, far = ("E", "W") if axis == "u" else ("N", "S")
    first, last = curves[axis+"BT_"+near*2], curves[axis+"BT_"+far*2]
    zero_flux = velocity*(.5*(curves["FA_"+axis+"_"+near+"0"]+curves["FA_"+axis+"_"+far+"0"]))+torch.zeros_like(velocity)
    return torch.where(velocity == 0., zero_flux,
        torch.where(velocity < first, apply(_OuterTransport, velocity, first,
            curves["FA_"+axis+"_"+near+"0"], curves["FA_"+axis+"_"+near*2]),
        torch.where(velocity < 0., velocity*(curves["FA_"+axis+"_"+near+"0"]+curves[axis+"h_crv"+near]*velocity.square()),
        torch.where(velocity <= last, velocity*(curves["FA_"+axis+"_"+far+"0"]+curves[axis+"h_crv"+far]*velocity.square()),
            apply(_OuterTransport, velocity, last,
                curves["FA_"+axis+"_"+far+"0"], curves["FA_"+axis+"_"+far*2])))))


def barotropic_filter_weights(dt, dtbt, nstep, dt_bt_filter, *, capacity=128):
    """Live source filter schedule in bounded, independently batched storage.

    Select BAROTROPIC_ANSWER_DATE>=20190101. capacity is static metadata,
    not a fixed physical step count. Require schedule_valid at the input
    boundary; invalid/overflow schedules do not give model results.
    Slots after nstep+nfilter are zero padding, not extra source iterations.
    Ordered forward/reverse sums preserve the native normalization order.
    Count transitions and filter/limiter ties lack classical derivatives.
    """
    if type(capacity) is not int or capacity < 1 or nstep.dtype != MODEL_DTYPE or dtbt.shape != nstep.shape:
        raise ValueError("Invalid barotropic filter capacity or timestep metadata")
    if any(x.ndim != 0 or x.dtype != nstep.dtype or x.device != nstep.device for x in (dt, dt_bt_filter)) \
            or dtbt.dtype != nstep.dtype or dtbt.device != nstep.device:
        raise ValueError("Barotropic filter controls differ")
    # Keep Python constants in tensor-valued arithmetic for scalar FP32 duals.
    dt,dtbt,nstep,dt_bt_filter=(x.unsqueeze(-1) for x in (dt,dtbt,nstep,dt_bt_filter))
    zero = torch.zeros_like(dt)
    duration = torch.where(dt_bt_filter >= 0., .5*torch.maximum(zero, torch.minimum(dt_bt_filter, 2.*dt)),
        .5*torch.maximum(zero, dt*torch.minimum(-dt_bt_filter, torch.full_like(dt, 2.))))
    nfilter = torch.ceil(duration/dtbt)
    total = nstep+nfilter
    valid = (nstep >= 1.) & (nfilter >= 0.) & (total <= capacity) & torch.isfinite(total)
    weights = []
    sum_vel = torch.zeros_like(nstep)
    for n in range(1, capacity+1):
        distance = (n-nstep).abs()
        weight = torch.where((n == nstep) | (duration-distance*dtbt >= 0.), torch.ones_like(nstep),
            torch.where(dtbt+duration-distance*dtbt > 0., 1.+duration/dtbt-distance, torch.zeros_like(nstep)))
        weight = torch.where(n <= total, weight, torch.zeros_like(weight))
        weights.append(weight)
        sum_vel = sum_vel+weight
    running = torch.zeros_like(nstep)
    sum_accel = torch.zeros_like(nstep)
    tails = [running]
    for weight in reversed(weights):
        running = running+weight
        tails.append(running)
        sum_accel = sum_accel+running
    inverse_vel = 1./torch.where(sum_vel != 0., sum_vel, torch.ones_like(sum_vel))
    inverse_accel = 1./torch.where(sum_accel != 0., sum_accel, torch.ones_like(sum_accel))
    velocity = torch.stack(weights, -1)*inverse_vel.unsqueeze(-1)
    acceleration = torch.stack(list(reversed(tails)), -1)*inverse_accel.unsqueeze(-1)
    return {"dt_filt": duration.squeeze(-1), "nfilter": nfilter.squeeze(-1), "schedule_valid": valid.squeeze(-1),
        "wt_vel": velocity.squeeze(-2), "wt_eta": velocity.squeeze(-2).clone(), "wt_accel": acceleration.squeeze(-2),
        "wt_trans": acceleration.squeeze(-2).clone(), "wt_accel2": acceleration.squeeze(-2).clone()}


@primal_region
def barotropic_preparation(grid, setup, continuity, physical, fluxes, predictor, friction,
                           mechanical, startup, dt, bebt, controls, *, halo=4, capacity=128,
                           transport_velocity=None):
    """Selected preparation with distinct instantaneous/transport-reference speeds.

    Require source-selected no OBC, no integral/adjusted continuity, no split
    bottom stress, linear surface stress, Sadourny BT Coriolis, weak or strong
    (setup["strong_drag"], static BT_STRONG_DRAG) drag and
    no streaming/linear wave drag. DYNAMIC_SURFACE_PRESSURE and both rigid
    ice pointers are active. startup preserves restored averages and IDat.
    Complete symmetric forcing/remnant fields and source center buffers are returned;
    eta keeps its copied ghosts until the timeloop; eta_PF exchanges here.
    f_4 fields have only their documented source-defined interior strips.
    This prepares, but does not execute, btstep_timeloop or layer acceleration.
    transport_velocity supplies source u_uh0/v_vh0. Its default is physical
    velocity for the first call; the corrector supplies corrected layer means.
    Initial barotropic speed always consumes physical instantaneous velocity.
    """
    h = physical["h"]
    reference = physical if transport_velocity is None else transport_velocity
    ny, nx = h.shape[-2]-2*halo, h.shape[-1]-2*halo
    surface = h.shape[:-3]+h.shape[-2:]
    if halo != 4 or h.ndim < 3 or h.dtype != MODEL_DTYPE or set(controls) != set(CONTROL_NAMES_PREPARATION):
        raise ValueError("Invalid selected barotropic preparation metadata")
    for x in (dt, bebt, *controls.values()):
        if x.ndim != 0 or x.dtype != h.dtype or x.device != h.device:
            raise ValueError("Preparation requires matching scalar controls")
    for x in (continuity["eta_cor"], *[mechanical[n] for n in ("taux", "tauy", "rigidity_ice_u", "rigidity_ice_v")],
              startup["IDatu"], startup["IDatv"]):
        if x.shape != surface or x.dtype != h.dtype or x.device != h.device:
            raise ValueError("Preparation surface input differs")
    for x in (physical["u"], physical["v"], reference["u"], reference["v"],
              fluxes["uh"], fluxes["vh"], predictor["u_bc_accel"], predictor["v_bc_accel"]):
        if x.shape != h.shape or x.dtype != h.dtype or x.device != h.device:
            raise ValueError("Preparation layer input differs")
    curves = local_barotropic_continuity(continuity["BT_cont"], halo=halo)
    result = {"BTCL_u": curves["u"], "BTCL_v": curves["v"]}

    def face(x, zonal, shift=0):
        y, col = (halo, halo-1+shift) if zonal else (halo-1+shift, halo)
        return x[..., y:y+ny+int(not zonal), col:col+nx+int(zonal)]

    def allocated(x, zonal):
        return pad(x, (halo, halo, halo, halo))

    def physical_curve(axis):
        zonal = axis == "u"
        return {n: x[..., halo:halo+ny+int(not zonal), halo:halo+nx+int(zonal)] for n, x in curves[axis].items()}

    for zonal, axis, name in ((True, "u", "frhatu"), (False, "v", "frhatv")):
        weight, viscous = face(setup["wt_"+axis], zonal), face(friction["fields"]["visc_rem_"+axis], zonal)
        initial, flux, accel = face(physical[axis], zonal), face(fluxes["uh" if zonal else "vh"], zonal), face(predictor[axis+"_bc_accel"], zonal)
        transport_speed = face(reference[axis], zonal)
        raw_weight = face(continuity["weights"][name], zonal)
        speed, transport, base, remnant = [torch.zeros_like(initial[..., 0, :, :]) for _ in range(4)]
        for k in range(h.shape[-3]):
            transport = transport+flux[..., k, :, :]
            base = base+raw_weight[..., k, :, :]*transport_speed[..., k, :, :]
            speed = speed+weight[..., k, :, :]*initial[..., k, :, :]
            remnant = remnant+raw_weight[..., k, :, :]*viscous[..., k, :, :]
        result[axis+"hbt0"] = allocated(transport-barotropic_transport(base, physical_curve(axis), axis), zonal)
        speed = torch.where(speed.abs() < controls["vel_underflow"], torch.zeros_like(speed), speed)
        result[axis+"bt"] = allocated(speed, zonal)
        mask = face(grid["mask2dCu" if zonal else "mask2dCv"], zonal)
        if setup.get("strong_drag", False):
            # BT_STRONG_DRAG (MOM_barotropic.F90:1560-1570): nstep*av/(1 + (nstep-1)*av), nstep an integer.
            steps = setup["nstep"][..., None, None]
            result["bt_rem_"+axis] = allocated(mask*((steps*remnant)/(1.0+(steps-1.)*remnant)), zonal)
        else:
            active = mask*remnant > 0.
            safe = torch.where(active, remnant, torch.ones_like(remnant))
            result["bt_rem_"+axis] = allocated(torch.where(active, mask*safe.pow(setup["Instep"][..., None, None]), torch.zeros_like(remnant)), zonal)
        result["av_rem_"+axis] = pad(remnant, (halo-1, halo, halo, halo) if zonal else (halo, halo, halo-1, halo))
        force = torch.where(mask > 0., face(mechanical["taux" if zonal else "tauy"], zonal)*grid["RZ_to_H"]*
            face(startup["IDatu" if zonal else "IDatv"], zonal)*viscous[..., 0, :, :], torch.zeros_like(mask))
        for k in range(h.shape[-3]):
            product = weight[..., k, :, :]*accel[..., k, :, :]
            writable = torch.arange(product.shape[-1 if zonal else -2], device=h.device) > 0
            if not zonal:
                writable = writable[:, None]
            force = force+torch.where(writable, product, torch.zeros_like(product))
        result["BT_force_"+axis] = pad(force, (halo-1, halo, halo, halo) if zonal else (halo, halo, halo-1, halo))
        area_names = ("FA_u_EE", "FA_u_E0", "FA_u_W0", "FA_u_WW") if zonal else ("FA_v_NN", "FA_v_N0", "FA_v_S0", "FA_v_SS")
        areas = [face(continuity["BT_cont"][n], zonal) for n in area_names]
        maximum = areas[0]
        for area in areas[1:]:
            maximum = torch.maximum(maximum, area)
        result["Datu" if zonal else "Datv"] = allocated(maximum, zonal)
    fu, fv = tripolar_vector_halos(result["BT_force_u"], result["BT_force_v"], halo=halo)
    result["BT_force_u"], result["BT_force_v"] = pad(fu, (1, 0, 0, 0)), pad(fv, (0, 0, 1, 0))

    q, du, dv = setup["q"], setup["DCor_u"], setup["DCor_v"]
    # Sadourny f_4 weights: (OBCmask * DCor) * q, the masks 0 at land faces (MOM6 f21e9ea65).
    mu, mv = setup["OBCmask_u"][..., :, 1:-1], setup["OBCmask_v"][..., 1:-1, :]
    qu, qs = q[..., 1:, 1:-1], q[..., :-1, 1:-1]
    f_u = torch.stack((mu*dv[..., :-1, :-1]*qs, mu*dv[..., :-1, 1:]*qs,
                       mu*dv[..., 1:, :-1]*qu, mu*dv[..., 1:, 1:]*qu), -3)
    qw, qe = q[..., 1:-1, :-1], q[..., 1:-1, 1:]
    f_v = torch.stack((mv*du[..., :-1, :-1]*qw, mv*du[..., :-1, 1:]*qe,
                       mv*du[..., 1:, :-1]*qw, mv*du[..., 1:, 1:]*qe), -3)
    result["f_4_u"], result["f_4_v"] = pad(f_u, (1, 1, 0, 0)), pad(f_v, (0, 0, 1, 1))
    uc, vc = tripolar_vector_halos(setup["ubt_Cor"], setup["vbt_Cor"], halo=halo)
    f = result["f_4_u"][..., :, halo:halo+ny, halo:halo+nx+1]
    southwest, southeast = vc[..., halo-1:halo+ny-1, halo-1:halo+nx], vc[..., halo-1:halo+ny-1, halo:halo+nx+1]
    northwest, northeast = vc[..., halo:halo+ny, halo-1:halo+nx], vc[..., halo:halo+ny, halo:halo+nx+1]
    result["Cor_ref_u"] = allocated(((f[..., 3, :, :]*northeast+f[..., 0, :, :]*southwest)+
        (f[..., 2, :, :]*northwest+f[..., 1, :, :]*southeast)), True)
    f = result["f_4_v"][..., :, halo:halo+ny+1, halo:halo+nx]
    southwest, southeast = uc[..., halo-1:halo+ny, halo-1:halo+nx-1], uc[..., halo-1:halo+ny, halo:halo+nx]
    northwest, northeast = uc[..., halo:halo+ny+1, halo-1:halo+nx-1], uc[..., halo:halo+ny+1, halo:halo+nx]
    result["Cor_ref_v"] = allocated(-1.*((f[..., 0, :, :]*southwest+f[..., 3, :, :]*northeast)+
        (f[..., 1, :, :]*southeast+f[..., 2, :, :]*northwest)), False)
    # Equal-width nonsymmetric parent storage skips the separate BT force pass.
    for a, b in (("uhbt0", "vhbt0"), ("Cor_ref_u", "Cor_ref_v")):
        result[a], result[b] = _symmetric_velocity_halos(result[a], result[b], halo)
    ge, gn = tripolar_vector_halos(setup["gtot_E"], setup["gtot_N"], halo=halo, stagger="A", scalar_pair=True)
    gw, gs = tripolar_vector_halos(setup["gtot_W"], setup["gtot_S"], halo=halo, stagger="A", scalar_pair=True)
    pu, pv = tripolar_vector_halos(torch.ones_like(ge), torch.ones_like(gn), halo=halo, stagger="A")
    result.update(gtot_E=torch.where(pu < 0., gw, ge), gtot_W=torch.where(pu < 0., ge, gw),
                  gtot_N=torch.where(pv < 0., gs, gn), gtot_S=torch.where(pv < 0., gn, gs), ubt_Cor=uc, vbt_Cor=vc)

    p = (..., slice(halo, halo+ny), slice(halo, halo+nx))
    def cell_face(x, zonal, shift=0):
        y, col = (halo, halo+1+shift) if zonal else (halo+1+shift, halo)
        return x[..., y:y+ny, col:col+nx]

    def cell_curves(axis, shift=0):
        return {n: cell_face(x, axis == "u", shift) for n, x in curves[axis].items()}

    umax, vmax = grid["dxT"][p]*(controls["maxCFL"]*(1./dt)), grid["dyT"][p]*(controls["maxCFL"]*(1./dt))
    east = barotropic_transport(umax, cell_curves("u"), "u")+cell_face(result["uhbt0"], True)
    west = barotropic_transport(-umax, cell_curves("u", -1), "u")+cell_face(result["uhbt0"], True, -1)
    north = barotropic_transport(vmax, cell_curves("v"), "v")+cell_face(result["vhbt0"], False)
    south = barotropic_transport(-vmax, cell_curves("v", -1), "v")+cell_face(result["vhbt0"], False, -1)
    maximum = dt*(grid["IareaT"][p]*((east-west)+(north-south)))
    old = continuity["eta_cor"][p]
    zero = torch.zeros_like(old)
    depth = grid["bathyT"][p]*grid["Z_to_H"]+setup["eta"][p]
    correction = torch.where(old > 0., _minimum(old, torch.maximum(zero, maximum)),
        torch.maximum(old, -torch.maximum(zero, depth)))
    eta_cor = continuity["eta_cor"].clone()
    eta_cor[p] = torch.where(grid["mask2dT"][p] > 0., correction, old)
    result["eta_cor"] = eta_cor
    result["eta_src"] = pad(grid["mask2dT"][p]*(setup["Instep"][..., None, None]*eta_cor[p]), (halo, halo, halo, halo))
    au, aw = cell_face(result["Datu"], True), cell_face(result["Datu"], True, -1)
    an, ass = cell_face(result["Datv"], False), cell_face(result["Datv"], False, -1)
    iu, iw = grid["IdxCu"][p], grid["IdxCu"][..., halo:halo+ny, halo-1:halo+nx-1]
    inn, iss = grid["IdyCv"][p], grid["IdyCv"][..., halo-1:halo+ny-1, halo:halo+nx]
    cor = grid["Coriolis2Bu"]
    coriolis_sum = (cor[p]+cor[..., halo-1:halo+ny-1, halo-1:halo+nx-1])+\
        (cor[..., halo:halo+ny, halo-1:halo+nx-1]+cor[..., halo-1:halo+ny-1, halo:halo+nx])
    area_sum = ((au*iu)+(aw*iw))+((an*inn)+(ass*iss))
    inv_dt_max2 = .5*(setup["dgeo_de"][..., None, None]*(1.+2.*bebt))*(grid["IareaT"][p]*
        ((result["gtot_E"][p]*(au*iu)+result["gtot_W"][p]*(aw*iw))+
         (result["gtot_N"][p]*(an*inn)+result["gtot_S"][p]*(ass*iss)))+coriolis_sum*setup["coriolis_scale"].square())
    effective = torch.maximum(controls["depth_min_dyn"]*(grid["IdxT"][p].square()+grid["IdyT"][p].square()), grid["IareaT"][p]*area_sum)
    dtbt = setup["dtbt"][..., None, None]
    ceiling = controls["const_dyn"]*torch.maximum(zero, 1.-dtbt.square()*inv_dt_max2)/(dtbt.square()*effective)
    ru, rv = mechanical["rigidity_ice_u"], mechanical["rigidity_ice_v"]
    strength = ((ru[p]+ru[..., halo:halo+ny, halo-1:halo+nx-1])+
        (rv[p]+rv[..., halo-1:halo+ny-1, halo:halo+nx]))/(controls["ice_length"].square()*dtbt)
    result["dyn_coef_eta"] = pad(torch.minimum(ceiling, strength*grid["H_to_Z"]), (halo, halo, halo, halo))
    for name in ("eta_src", "dyn_coef_eta"):
        result[name] = tripolar_scalar_halos(result[name], halo=halo)
    result["eta"] = setup["eta"].clone()
    result["eta_PF"] = tripolar_scalar_halos(setup["eta_PF"], halo=halo)
    result["bt_rem_u"], result["bt_rem_v"] = tripolar_vector_halos(result["bt_rem_u"], result["bt_rem_v"], halo=halo, symmetric=True, scalar_pair=True)
    result["schedule"] = barotropic_filter_weights(dt, setup["dtbt"], setup["nstep"], controls["dt_bt_filter"], capacity=capacity)
    return result


def first_barotropic_preparation(*args, startup, controls, capacity=128, **reset_controls):
    """Compose the raw prefix through the selected first timeloop inputs."""
    prefix = first_barotropic_setup(*args, **reset_controls)
    setup = {**prefix["barotropic_setup"], "coriolis_scale": reset_controls["coriolis_scale"],
             "strong_drag": reset_controls.get("strong_drag", False)}
    mechanical = import_mechanical_forcing(args[5], args[1], {n: args[6]["controls"][n] for n in CONTROL_NAMES},
        rigid_sea_ice=args[6]["settings"]["rigid_sea_ice"])
    # MOM.F90 exchanges the imported stresses before the dynamics call.
    taux, tauy = tripolar_vector_halos(mechanical["fields"]["taux"], mechanical["fields"]["tauy"], halo=4)
    mechanical = {**mechanical, "fields": {**mechanical["fields"], "taux": taux, "tauy": tauy}}
    prepared = barotropic_preparation(args[1], setup, prefix["continuity"], prefix["prefix"]["physical"],
        prefix["fluxes"], prefix["predictor"], prefix["friction"], mechanical["fields"], startup,
        args[9], reset_controls["bebt"], controls, capacity=capacity)
    return {**prefix, "barotropic_preparation": prepared, "barotropic_startup": startup, "mechanical": mechanical}
