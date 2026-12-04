"""Selected positive-definite PPM thickness transport and barotropic reconciliation.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE,policy_device

from .regions import checkpointed, primal_region, region
from .kappa_shear import _bucket, _host_count, _owners, _selection, _write


SETTINGS = {"MONOTONIC_CONTINUITY": False, "SIMPLE_2ND_PPM_CONTINUITY": False,
            "UPWIND_1ST_CONTINUITY": False, "CONT_PPM_AGGRESS_ADJUST": False,
            "CONT_PPM_VOLUME_BASED_CFL": False, "CONT_PPM_BETTER_ITER": True,
            "CONT_PPM_USE_VISC_REM_MAX": True, "CONT_PPM_MARGINAL_FACE_AREAS": True}


def _divide(numerator, denominator, active):
    return numerator / torch.where(active, denominator, torch.ones_like(denominator))


@primal_region
def _sum_layers(value, initial=None):
    total = torch.zeros_like(value[..., 0, :, :]) if initial is None else initial
    for k in range(value.shape[-3]):
        total = total + value[..., k, :, :]
    return total


@primal_region
def _edges(h, mask, floor, bounds):
    y0, y1, x0, x1 = bounds
    def cell(value, shift=0, extra=0):
        return value[..., y0:y1, x0-1+shift-extra:x1+1+shift+extra]
    mid, west, east = (cell(h, shift, 1) for shift in (0, -1, 1))
    slope = .5*(east-west)
    maximum = torch.maximum(torch.maximum(east, west), mid)-mid
    minimum = mid-torch.minimum(torch.minimum(east, west), mid)
    sign = torch.where(slope < 0., -torch.ones_like(slope), torch.ones_like(slope))
    slope = sign*torch.minimum(torch.abs(slope), 2.*torch.minimum(maximum, minimum))
    wet = cell(mask, -1, 1)*cell(mask, 0, 1)*cell(mask, 1, 1)
    slope = torch.where(wet.unsqueeze(-3) == 0., torch.zeros_like(slope), slope)
    mid, west, east = (cell(h, shift) for shift in (0, -1, 1))
    mask_w, mask_e = (cell(mask, shift).unsqueeze(-3) for shift in (-1, 1))
    west = mask_w*west+(1.-mask_w)*mid
    east = mask_e*east+(1.-mask_e)*mid
    left = .5*(west+mid)+(1./6.)*(slope[..., :-2]-slope[..., 1:-1])
    right = .5*(east+mid)+(1./6.)*(slope[..., 1:-1]-slope[..., 2:])
    curvature = 3.*((left+right)-2.*mid)
    delta = right-left
    interior_minimum = (curvature > 0.) & (torch.abs(delta) < curvature)
    constant = interior_minimum & (mid <= 2.*floor)
    numerator = 12.*curvature*(mid-2.*floor)
    denominator = curvature**2+3.*delta**2
    limited = interior_minimum & ~constant & (numerator < denominator)
    scale = _divide(numerator, denominator, limited)
    left = torch.where(constant, mid, torch.where(limited, mid+scale*(left-mid), left))
    right = torch.where(constant, mid, torch.where(limited, mid+scale*(right-mid), right))
    return mid, left, right


@primal_region
def _flux_terms(mid, left, right, reciprocal, face_length, fraction):
    """Velocity-independent PPM face terms, formed once per direction.

    Each term keeps the source association of the face flux expressions.
    """
    left_p, right_p, mid_p = left[..., :-1], right[..., :-1], mid[..., :-1]
    left_n, right_n, mid_n = left[..., 1:], right[..., 1:], mid[..., 1:]
    curv_p, curv_n = (left_p+right_p)-2.*mid_p, (left_n+right_n)-2.*mid_n
    jump_p, jump_n = left_p-right_p, right_n-left_n
    return dict(reciprocal_p=reciprocal[..., :-1].unsqueeze(-3), reciprocal_n=reciprocal[..., 1:].unsqueeze(-3),
        right_p=right_p, left_n=left_n, curv_p=curv_p, curv_n=curv_n,
        jump_p=jump_p, jump_n=jump_n, margin_0=.5*(left_n+right_p),
        length=face_length.unsqueeze(-3)*fraction, fraction=fraction)


@primal_region
def _flux(velocity, terms, viscosity, dt, *, face=True):
    t = terms
    positive, negative = velocity > 0., velocity < 0.
    cfl_p = velocity*dt*t["reciprocal_p"]
    cfl_n = -velocity*dt*t["reciprocal_n"]
    # Half jumps and triple curvatures are formed per call; storing them costs four volumes.
    # Face-sized temporaries are released after their last use to bound peak memory.
    average_p = t["right_p"]+cfl_p*(.5*t["jump_p"]+t["curv_p"]*(cfl_p-1.5))
    average_n = t["left_n"]+cfl_n*(.5*t["jump_n"]+t["curv_n"]*(cfl_n-1.5))
    transport = t["length"]*velocity
    # Retain the native zero flux and its h_marg velocity derivative. A
    # constant-zero branch discards transport sensitivity at rest.
    zero_flux = transport*t["margin_0"]+torch.zeros_like(velocity)
    flux = torch.where(positive, transport*average_p,
                       torch.where(negative, transport*average_n, zero_flux))
    del average_p, average_n, transport
    margin_p = t["right_p"]+cfl_p*(t["jump_p"]+3.*t["curv_p"]*(cfl_p-1.))
    margin_n = t["left_n"]+cfl_n*(t["jump_n"]+3.*t["curv_n"]*(cfl_n-1.))
    del cfl_p, cfl_n
    margin = torch.where(positive, margin_p, torch.where(negative, margin_n, t["margin_0"]))
    del margin_p, margin_n, positive, negative
    return flux, t["length"]*margin*viscosity, margin*t["fraction"]*viscosity if face else None


@primal_region
def _limits(velocity, viscosity, spacing, mask, dt, cfl_limit, has_viscosity):
    maximum_viscosity = torch.amax(viscosity, dim=-3) if has_viscosity else torch.ones_like(spacing[..., :-1])
    inverse = torch.where(maximum_viscosity > 0.,
                          _divide(torch.ones_like(maximum_viscosity), maximum_viscosity, maximum_viscosity > 0.),
                          torch.zeros_like(maximum_viscosity))
    cfl_dt = cfl_limit/dt
    high = 2.*(cfl_dt*spacing[..., :-1])*inverse
    low = -2.*(cfl_dt*spacing[..., 1:])*inverse
    for k in range(velocity.shape[-3]):
        speed, visc = velocity[..., k, :, :], viscosity if viscosity.ndim == 0 else viscosity[..., k, :, :]
        if has_viscosity:
            high_test = high*visc > spacing[..., :-1]*cfl_dt-speed*mask
            low_test = low*visc < -spacing[..., 1:]*cfl_dt-speed*mask
            high = torch.where(high_test, _divide(spacing[..., :-1]*cfl_dt-speed, visc, high_test), high)
            low = torch.where(low_test, _divide(-(spacing[..., 1:]*cfl_dt+speed), visc, low_test), low)
        else:
            high = torch.minimum(high, spacing[..., :-1]*cfl_dt-speed)
            low = torch.maximum(low, -(spacing[..., 1:]*cfl_dt+speed))
    return torch.clamp_min(high, 0.), torch.clamp_max(low, 0.), maximum_viscosity


# Adjust iterations that run on every face before the faces still active are compacted, per device
# type (policy). A device not listed runs all twenty source iterations on every face with no host
# read, as CUDA graph capture of first_two_dynamics requires; inactive faces keep their values.
# Faces stop at different iterations: a later host read leaves fewer active faces in the compacted batch of the
# remaining iterations, at the cost of more full-grid iterations.
# CUDA compacts only grids of COMPACT_FACES or more faces.
COMPACT_AFTER = {"cpu": 3, "cuda": 4}
# Fewest faces per call for which a device compacts. On CUDA a smaller grid keeps the full-grid iterations without
# a host read, so first_two_dynamics stays capturable as a stage graph (mx100); mx025
# exceeds every graph limit and compacts. A static shape decides it, never a tensor value.
COMPACT_FACES = {"cpu": 0, "cuda": 2**20}
_ITERATIONS = 20
# Dynamo specializes a dynamic size of 0 or 1, so a call with one active face would compile one more
# graph. The first inactive faces fill the compacted set up to this count; every update of
# the returned correction and flux is masked by active, so a carried inactive face keeps its values.
_MIN_COMPACT = 2
_FACE_FIXED, _FACE_WORK = ("target", "inverse_area"), ("correction", "active", "error", "total_derivative", "best",
                                                       "high", "low")


def _adjust(velocity, terms, viscosity,
            dt, target, flux, derivative, high, low, inverse_area, eta_tolerance, velocity_tolerance,
            *, retain_flux):
    correction, active, error, total_derivative, best, auxiliary, local_derivative = _adjust_start(
        flux, derivative, target, retain_flux=retain_flux)
    # The source stops each face independently, within a maximum of twenty iterations.
    floats = {n: x for n, x in (("dt", dt), ("eta_tolerance", eta_tolerance), ("velocity_tolerance", velocity_tolerance))
              if not isinstance(x, torch.Tensor)}
    fixed = dict(velocity=velocity, terms=terms, viscosity=viscosity, target=target, inverse_area=inverse_area,
                 **{n: x.reshape(1) if x.ndim == 0 else x for n, x in
                    (("dt", dt), ("eta_tolerance", eta_tolerance), ("velocity_tolerance", velocity_tolerance))
                    if isinstance(x, torch.Tensor)})
    work = dict(correction=correction, active=active, error=error, total_derivative=total_derivative, best=best,
                auxiliary=auxiliary, local_derivative=local_derivative, high=high, low=low)
    floats = tuple(sorted(floats.items()))
    # A trace (torch.compile of a caller) has no host read either.
    key = policy_device(target)
    compact_after = (_ITERATIONS if torch.compiler.is_compiling() or target.numel() < COMPACT_FACES.get(key, 0)
                     else COMPACT_AFTER.get(key, _ITERATIONS))
    for iteration in range(min(compact_after, _ITERATIONS)):
        work = _adjust_step(_adjust_key(iteration, retain_flux, floats), dict(fixed=fixed, work=work))
    if compact_after >= _ITERATIONS:
        return work["correction"], work["auxiliary"]
    # Each face iterates independently and an inactive face never changes its returned correction
    # and flux again. One host read lists the faces still active; the remaining iterations run on
    # those columns only, with the same elementwise arithmetic and layer order, and are copied back.
    # One host read counts them; the batch is the smallest size of kappa's fixed bucket set that holds them, padded with
    # the first inactive faces (every update of a carried inactive face is masked by active), so every compacted call
    # has a static shape.
    active = work["active"].reshape(-1)
    count, _ = _host_count(active)
    if count == 0:
        return work["correction"], work["auxiliary"]
    index = _selection(active, _bucket(max(count, _MIN_COMPACT), active.numel()))
    shape = tuple(target.shape)
    compact, state = _adjust_gathered(shape, dict(index=index, fixed=fixed, work=work))
    # One region call per iteration: each stores its flux and derivative volumes, as the full-grid step does. In one
    # fused call Inductor recomputes the flux inside the layer sums.
    for iteration in range(compact_after, _ITERATIONS):
        state = _adjust_compact_step(_adjust_key(iteration, retain_flux, floats), dict(fixed=compact, work=state))
    out = _adjust_written(shape, dict(index=index, correction=work["correction"], auxiliary=work["auxiliary"],
                                      compact_correction=state["correction"], compact_auxiliary=state["auxiliary"]))
    return out["correction"], out["auxiliary"]


@primal_region
def _adjust_start(flux, derivative, target, *, retain_flux):
    """The initial Newton state of _adjust as one compiled pass (eagerly seven operations, two of them full-volume
    zero fills)."""
    correction = torch.zeros_like(target)
    active = torch.ones_like(target, dtype=torch.bool)
    error = _sum_layers(flux)-target
    total_derivative = _sum_layers(derivative)
    best = torch.abs(error)
    auxiliary = flux if retain_flux else torch.zeros_like(flux)
    local_derivative = torch.zeros_like(derivative)
    return correction, active, error, total_derivative, best, auxiliary, local_derivative


@primal_region
def _adjust_gathered(shape, v):
    """The selected faces of each fixed and work value: (1, faces) and (layers, 1, faces), as one compiled pass."""
    index = v["index"]
    def faces(x):
        return torch.broadcast_to(x, shape).reshape(-1).index_select(0, index).unsqueeze(0)
    def columns(x):
        x = torch.broadcast_to(x, shape[:-2]+x.shape[-3:-2]+shape[-2:])
        return x.movedim(-3, 0).reshape(x.shape[-3], -1).index_select(1, index).unsqueeze(1)
    fixed, work = v["fixed"], v["work"]
    compact = {n: x if x.ndim <= 1 else faces(x) if n in _FACE_FIXED else columns(x)
               for n, x in fixed.items() if n != "terms"}
    compact["terms"] = {n: x if x.ndim == 0 else columns(x) for n, x in fixed["terms"].items()}
    return compact, {n: faces(x) if n in _FACE_WORK else columns(x) for n, x in work.items()}


@primal_region
def _adjust_written(shape, v):
    """The full correction and flux with each selected face read from its compacted slot (kappa _owners/_write; an
    index_copy is a sorted index_put on deterministic CUDA), as one compiled pass."""
    slot, owned = _owners(v["index"], v["correction"].numel())
    correction = _write(v["correction"].reshape(-1), 0, slot, owned, v["compact_correction"].reshape(-1)).reshape(shape)
    auxiliary = v["auxiliary"]
    layers = auxiliary.shape[-3]
    auxiliary = _write(auxiliary.movedim(-3, 0).reshape(layers, -1), 1, slot, owned, v["compact_auxiliary"].squeeze(1))
    return dict(correction=correction, auxiliary=auxiliary.reshape(layers, *shape).movedim(0, -3))


def _adjust_key(iteration, retain_flux, floats):
    tolerance_scale = (1e-6, 1e-4, 1e-2)[iteration] if iteration < 3 else 1.
    return (tolerance_scale, iteration == _ITERATIONS-1, retain_flux, floats)


@region(primal_only=True)
def _adjust_step(static, v):
    """One source Newton/bisection iteration of _adjust. static: (tolerance scale, last, retain_flux, floats)."""
    tolerance_scale, last, retain_flux, floats = static
    fixed = {**v["fixed"], **dict(floats)}
    velocity, terms, viscosity, target, inverse_area = (fixed[n] for n in ("velocity", "terms", "viscosity", "target", "inverse_area"))
    dt, eta_tolerance, velocity_tolerance = (fixed[n] for n in ("dt", "eta_tolerance", "velocity_tolerance"))
    correction, active, error, total_derivative, best, auxiliary, local_derivative, high, low = (v["work"][n] for n in
        ("correction", "active", "error", "total_derivative", "best", "auxiliary", "local_derivative", "high", "low"))
    high = torch.where(error > 0., correction, high)
    low = torch.where(error < 0., correction, low)
    needs_work = ((dt*inverse_area*torch.abs(error) > tolerance_scale*eta_tolerance) |
                  (torch.abs(error) > velocity_tolerance*total_derivative) | (torch.abs(error) > best))
    work = active & (error != 0.) & needs_work
    singular = work & (total_derivative == 0.)
    delta = _divide(-error, total_derivative, work & ~singular)
    previous = correction
    candidate = correction+delta
    # A nonzero residual with zero slope selects source bisection, not Newton.
    tiny = ~singular & (torch.abs(delta) < 1e-15*torch.abs(candidate))
    above = (singular & (error < 0.)) | (~singular & ~tiny & (delta > 0.) & (candidate >= high))
    below = (singular & (error > 0.)) | (~singular & ~tiny & (delta <= 0.) & (candidate <= low))
    candidate = torch.where(above, .5*(previous+high), torch.where(below, .5*(previous+low), candidate))
    exhausted = tiny | (above & (high-previous < 1e-15*torch.abs(candidate))) | \
                (below & (previous-low < 1e-15*torch.abs(candidate)))
    correction = torch.where(work, candidate, correction)
    active = work & ~exhausted
    if not last or retain_flux:
        new_flux, new_derivative, _ = _flux(velocity+correction.unsqueeze(-3)*viscosity,
            terms, viscosity, dt, face=False)
        auxiliary = torch.where(active.unsqueeze(-3), new_flux, auxiliary)
        local_derivative = torch.where(active.unsqueeze(-3), new_derivative, local_derivative)
    if not last:
        error = _sum_layers(auxiliary, -target)
        total_derivative = _sum_layers(local_derivative)
        best = torch.minimum(best, torch.abs(error))
    return dict(correction=correction, active=active, error=error, total_derivative=total_derivative, best=best,
                auxiliary=auxiliary, local_derivative=local_derivative, high=high, low=low)


# The compacted face count is a bucket size: static shapes, one variant per bucket and key (dynamic-shape kernels
# are slower per face).
@region(primal_only=True)
def _adjust_compact_step(static, v):
    """_adjust_step on compacted face columns: (1, faces) and (layers, 1, faces)."""
    return _adjust_step.__wrapped__(static, v)


@primal_region
def _face_limits(velocity, viscosity, max_viscosity, cfl_increment, east, west):
    for k in range(velocity.shape[-3]):
        speed, visc = velocity[..., k, :, :], viscosity if viscosity.ndim == 0 else viscosity[..., k, :, :]
        limit = torch.maximum(visc, .1*max_viscosity)
        test_e = (limit > 0.) & (speed+east*limit > -cfl_increment*visc)
        test_w = (limit > 0.) & (speed+west*limit < cfl_increment*visc)
        east = torch.where(test_e, _divide(-(speed+cfl_increment*visc), limit, test_e), east)
        west = torch.where(test_w, _divide(-(speed-cfl_increment*visc), limit, test_w), west)
    return east, west


def _barotropic_faces(velocity, terms, face_spacing,
                       viscosity, max_viscosity, dt, flux, derivative, high, low,
                       inverse_area, eta_tolerance, velocity_tolerance):
    zero = torch.zeros_like(high)
    correction, _ = _adjust(velocity, terms,
        viscosity, dt, zero, flux, derivative, high, low, inverse_area, eta_tolerance,
        velocity_tolerance, retain_flux=False)
    return _barotropic_coefficients(velocity, terms, face_spacing, viscosity, max_viscosity, dt, correction)


# The face tests, three flux evaluations and the coefficient formulas after the adjustment as one compiled pass:
# eagerly their velocity updates are full-volume operations between the flux regions.
@primal_region
def _barotropic_coefficients(velocity, terms, face_spacing, viscosity, max_viscosity, dt, correction):
    cfl_increment = (1e-6*(1./dt))*face_spacing
    west = torch.clamp_min(correction+cfl_increment, 0.)
    east = torch.clamp_max(correction-cfl_increment, 0.)
    east, west = _face_limits(velocity, viscosity, max_viscosity, cfl_increment, east, west)
    zero_flux, zero_derivative, _ = _flux(velocity+correction.unsqueeze(-3)*viscosity,
        terms, viscosity, dt, face=False)
    west_flux, west_derivative, _ = _flux(velocity+west.unsqueeze(-3)*viscosity,
        terms, viscosity, dt, face=False)
    east_flux, east_derivative, _ = _flux(velocity+east.unsqueeze(-3)*viscosity,
        terms, viscosity, dt, face=False)
    face_zero = _sum_layers(zero_derivative)
    def coefficients(test_flux, test_derivative, test_correction):
        face_end = _sum_layers(test_derivative)
        distance = test_correction-correction
        average = torch.where(distance != 0., _divide(_sum_layers(test_flux), distance, distance != 0.), face_zero)
        maximum = torch.maximum(face_zero, face_end)
        minimum = torch.minimum(face_zero, face_end)
        too_high, too_low = average > maximum, average < minimum
        base = torch.where(~too_high & too_low, average, face_zero)
        average = torch.where(too_high, maximum, average)
        equal = torch.abs(base-face_end) <= 1e-12*base
        transition = torch.where(equal, torch.zeros_like(distance),
            (1.5*distance)*_divide(face_end-average, face_end-base, ~equal))
        return base, face_end, transition
    return (*coefficients(west_flux, west_derivative, west), *coefficients(east_flux, east_derivative, east))


@checkpointed
def _direction(h, velocity, grid, dt, controls, bounds, target, viscosity, build_bt, fraction):
    y0, y1, x0, x1 = bounds
    faces = (..., slice(y0, y1), slice(x0-1, x1))
    cells = (..., slice(y0, y1), slice(x0-1, x1+1))
    mid, left, right = _edges(h, grid["mask"], grid["floor"], bounds)
    speed = velocity[faces]
    has_viscosity = viscosity is not None
    # A unit viscosity or face fraction is a 0-d one: the flux terms and every Newton iteration then read a plane or a
    # scalar, not a full volume of ones (values unchanged: x*1 is exact).
    visc = speed.new_ones(()) if viscosity is None else viscosity[faces]
    fraction = speed.new_ones(()) if fraction is None else fraction[faces]
    spacing, reciprocal = grid["spacing"][cells], grid["reciprocal"][cells]
    length = grid["length"][faces]
    terms = _flux_terms(mid, left, right, reciprocal, length, fraction)
    del mid, left, right
    flux, derivative, _ = _flux(speed, terms, visc, dt, face=False)
    original_flux, original_derivative = flux, derivative
    bt = {}
    corrected = speed
    correction = torch.zeros_like(length)
    if target is not None or build_bt:
        high, low, maximum_viscosity = _limits(speed, visc, spacing, grid["face_mask"][faces],
                                              dt, controls["CFL_limit_adjust"], has_viscosity)
        area = grid["IareaT"][cells]
        inverse_area = torch.minimum(area[..., :-1], area[..., 1:])
        if target is not None:
            correction, flux = _adjust(speed, terms, visc, dt,
                target[faces], flux, derivative, high, low, inverse_area, controls["tol_eta"],
                controls["tol_vel"], retain_flux=True)
            corrected = speed+correction.unsqueeze(-3)*visc
        if build_bt:
            # The unadjusted speed flux equals the initial flux; reuse it, not a second evaluation.
            coefficients = _barotropic_faces(speed, terms,
                grid["face_spacing"][faces], visc, maximum_viscosity, dt, original_flux,
                original_derivative, high, low, inverse_area, controls["tol_eta"], controls["tol_vel"])
            bt.update(zip(("FA_L0", "FA_LL", "BT_LL", "FA_R0", "FA_RR", "BT_RR"), coefficients))
            bt["h_face"] = _flux(corrected, terms, visc, dt)[2]
    candidate = _candidate(h, flux, grid["IareaT"], dt, bounds)
    return candidate, flux, corrected, correction, bt


@primal_region
def _candidate(h, flux, inverse_area, dt, bounds):
    y0, y1, x0, x1 = bounds
    center = (..., slice(y0, y1), slice(x0, x1))
    divergence = flux[..., 1:]-flux[..., :-1]
    return h[center]-(dt*inverse_area[center]).unsqueeze(-3)*divergence


@primal_region
def _replace_rectangle(previous, value, bounds):
    y0, y1, x0, x1 = bounds
    middle = torch.cat((previous[..., y0:y1, :x0], value, previous[..., y0:y1, x1:]), dim=-1)
    return torch.cat((previous[..., :y0, :], middle, previous[..., y1:, :]), dim=-2)


@primal_region
def _zero_rectangle(value, shape, bounds):
    """_replace_rectangle on a zero allocation of shape, with the zeros made inside the compiled pass."""
    return _replace_rectangle.__wrapped__(value.new_zeros(shape), value, bounds)


@primal_region
def _floored_rectangle(previous, candidate, floor, bounds):
    """_replace_rectangle of max(candidate, floor) as one compiled pass."""
    return _replace_rectangle.__wrapped__(previous, torch.maximum(candidate, floor), bounds)


def continuity_ppm(h, u, v, grid, dt, controls, *, first_direction=0, uhbt=None, vhbt=None,
                   visc_rem_u=None, visc_rem_v=None, bt_state=None, halo=4):
    """Selected source continuity_PPM, including optional barotropic constraints.

    Supply halo-filled FP64 (...,layer,y,x) state in model units and the selected
    fixed-grid metrics. Floating controls are scalar tensors with keys tol_eta,
    tol_vel and CFL_limit_adjust. Direction and pointer availability are static.
    No OBC or porous barrier is selected. Preserve supplied BT allocation halos.
    The caller owns global halo exchanges and the split-RK2 scheduler.
    Classical AD excludes limiter, sign, stopping and minimum-thickness switches.
    """
    if h.ndim < 3 or h.dtype != MODEL_DTYPE or halo != 4 or first_direction not in (0, 1):
        raise ValueError("Selected continuity requires FP64 state, halo=4 and direction 0/1")
    if any(value.shape != h.shape or value.dtype != h.dtype or value.device != h.device for value in (u, v)):
        raise ValueError("Continuity velocities differ from thickness")
    if (uhbt is None) != (vhbt is None) or (visc_rem_u is None) != (visc_rem_v is None):
        raise ValueError("Continuity optional transports/viscosity require complete pairs")
    for value in (visc_rem_u, visc_rem_v):
        if value is not None and (value.shape != h.shape or value.dtype != h.dtype or value.device != h.device):
            raise ValueError("Continuity viscosity differs from thickness")
    for name in ("tol_eta", "tol_vel", "CFL_limit_adjust"):
        value = controls[name]
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Continuity controls require matching scalar tensors")
    for name, value in (("dt", dt), ("Angstrom_H", grid["Angstrom_H"])):
        if value.ndim != 0 or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Continuity requires matching scalar tensors: "+name)
    ny, nx = h.shape[-2]-2*halo, h.shape[-1]-2*halo
    if ny < 1 or nx < 1:
        raise ValueError("Continuity requires a nonempty physical rectangle")
    for value in (uhbt, vhbt):
        if value is not None and (value.shape != h.shape[:-3]+h.shape[-2:] or value.dtype != h.dtype or value.device != h.device):
            raise ValueError("Continuity barotropic transports differ from thickness")
    for name in ("mask2dT", "IareaT", "dxT", "dyT", "IdxT", "IdyT", "dy_Cu", "dx_Cv",
                 "dxCu", "dyCv", "mask2dCu", "mask2dCv"):
        value = grid[name]
        if value.shape[-2:] != h.shape[-2:] or value.dtype != h.dtype or value.device != h.device:
            raise ValueError("Continuity metric differs from thickness: "+name)
    # Outputs are new tensors (no input is written), so h and the BT allocations need no copies, and each flux
    # output is written once onto zeros made inside its compiled pass.
    zeros = {"uh": h.shape, "vh": h.shape, "u_cor": u.shape, "v_cor": v.shape,
             "du_cor": h[..., 0, :, :].shape, "dv_cor": h[..., 0, :, :].shape}
    result = {"h": h, **{name: None for name in zeros}}
    bt_output = None if bt_state is None else dict(bt_state)
    for stage, axis in enumerate((0, 1) if first_direction == 0 else (1, 0)):
        transpose = axis == 1
        def orient(value):
            return value.transpose(-1, -2) if transpose and value is not None else value
        oriented_h = orient(result["h"])
        nrow, ncol = (nx, ny) if transpose else (ny, nx)
        bounds = (halo-3 if stage == 0 else halo, halo+nrow+3 if stage == 0 else halo+nrow, halo, halo+ncol)
        dg = {"mask": orient(grid["mask2dT"]), "IareaT": orient(grid["IareaT"]),
              "spacing": orient(grid["dyT" if transpose else "dxT"]),
              "reciprocal": orient(grid["IdyT" if transpose else "IdxT"]),
              "length": orient(grid["dx_Cv" if transpose else "dy_Cu"]),
              "face_spacing": orient(grid["dyCv" if transpose else "dxCu"]),
              "face_mask": orient(grid["mask2dCv" if transpose else "mask2dCu"]), "floor": grid["Angstrom_H"]}
        candidate, flux, corrected, correction, bt = _direction(oriented_h, orient(v if transpose else u),
            dg, dt, controls, bounds, orient(vhbt if transpose else uhbt),
            orient(visc_rem_v if transpose else visc_rem_u), bt_state is not None, None)
        y0, y1, x0, x1 = bounds
        oriented_h = _floored_rectangle(oriented_h, candidate,
            grid["Angstrom_H"] if stage else torch.zeros_like(grid["Angstrom_H"]), bounds)
        result["h"] = orient(oriented_h)
        for name, value in (("vh" if transpose else "uh", flux),
                            ("v_cor" if transpose else "u_cor", corrected),
                            ("dv_cor" if transpose else "du_cor", correction)):
            # Slice writes into fresh constant buffers lose compiled JVPs.
            shape = zeros[name][:-2]+zeros[name][-2:][::-1] if transpose else zeros[name]
            allocation = _zero_rectangle(value, shape, (y0, y1, x0-1, x1))
            result[name] = orient(allocation)
        if bt_output is not None:
            names = ("FA_v_S0", "FA_v_SS", "vBT_SS", "FA_v_N0", "FA_v_NN", "vBT_NN", "h_v") if transpose else \
                    ("FA_u_W0", "FA_u_WW", "uBT_WW", "FA_u_E0", "FA_u_EE", "uBT_EE", "h_u")
            for name, value in zip(names, bt.values()):
                allocation = _replace_rectangle(orient(bt_output[name]), value, (y0, y1, x0-1, x1))
                bt_output[name] = orient(allocation)
    if bt_output is not None:
        result.update(bt_output)
    if uhbt is None:
        del result["u_cor"], result["v_cor"]
    return result
