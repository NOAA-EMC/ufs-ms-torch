"""Selected continuous neutral diffusion of tracers.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_neutral_diffusion.F90: neutral_diffusion_calc_coeffs, interface_scalar,
ppm_edge, PLM_diff, fv_diff, find_neutral_surface_positions_continuous,
interpolate_for_nondim_position, absolute_position, neutral_surface_flux,
ppm_left_right_edge_values, ppm_ave and neutral_diffusion, as called from
MOM_tracer_hor_diff.F90:tracer_hordiff. See SOURCE_NOTICE.md.

Selected: NDIFF_CONTINUOUS=True, local reference pressure (NDIFF_REF_PRES<0),
NDIFF_INTERIOR_ONLY=False (the source still applies its interior limit with
k_bot=1, zeta_bot=0), masked transports, NDIFF_ANSWER_DATE>20240330 (the
rotationally symmetric accumulation), RECALC_NEUTRAL_SURF=False, no vertical
diffusivity structure and no tapering. WRIGHT_FULL density derivatives.
The data-dependent column search is a fixed sequence of 2*nk+2 masked steps.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .eos_partials import wright_full_density_partials
from .halo import tripolar_scalar_halos
from .precision import signed_magnitude
from .constrained_continuity import _replace
from .regions import primal_region


# MOM6 source defaults (neutral_diffusion_init, tracer_hor_diff_init).
DEFAULTS = {"NDIFF_CONTINUOUS": True, "NDIFF_REF_PRES": -1., "NDIFF_INTERIOR_ONLY": False,
            "NDIFF_USE_UNMASKED_TRANSPORT_BUG": False, "RECALC_NEUTRAL_SURF": False}
SELECTED = {"NDIFF_CONTINUOUS": True, "NDIFF_INTERIOR_ONLY": False,
            "NDIFF_USE_UNMASKED_TRANSPORT_BUG": False, "RECALC_NEUTRAL_SURF": False}


def validate_settings(settings):
    """Reject neutral diffusion options outside the selected continuous path."""
    if set(settings) != {*DEFAULTS, "NDIFF_ANSWER_DATE"}:
        raise ValueError("Neutral diffusion settings need exactly the selected names")
    for name, value in SELECTED.items():
        if settings[name] is not value:
            raise NotImplementedError("Unselected neutral diffusion option: "+name)
    if not settings["NDIFF_REF_PRES"] < 0.:
        raise NotImplementedError("Unselected neutral diffusion option: NDIFF_REF_PRES")
    if type(settings["NDIFF_ANSWER_DATE"]) is not int or settings["NDIFF_ANSWER_DATE"] <= 20240330:
        raise NotImplementedError("Unselected neutral diffusion option: NDIFF_ANSWER_DATE")


def _safe(denominator, valid):
    return torch.where(valid, denominator, torch.ones_like(denominator))


def _plm_diff(h, s):
    """PLM_diff(c_method=2, b_method=1): limited fv_diff cell differences."""
    hkm1, hk, hkp1 = h[..., :-2, :, :], h[..., 1:-1, :, :], h[..., 2:, :, :]
    skm1, sk, skp1 = s[..., :-2, :, :], s[..., 1:-1, :, :], s[..., 2:, :, :]
    def inverse(total):
        nonzero = total != 0.
        return torch.where(nonzero, 1./_safe(total, nonzero), total)
    h_sum, hm, hp = inverse((hkm1+hkp1)+hk), inverse(hkm1+hk), inverse(hkp1+hk)
    diff_c = (hk*h_sum)*(((2.*hkm1+hk)*hp)*(skp1-sk)+((2.*hkp1+hk)*hm)*(sk-skm1))
    diff_l, diff_r = 2.*(sk-skm1), 2.*(skp1-sk)
    limited = signed_magnitude(torch.minimum(torch.minimum(diff_l.abs(), diff_c.abs()), diff_r.abs()), diff_c)
    active = ((hkp1+hk)*(hkm1+hk) > 0.) & (torch.sign(diff_l)*torch.sign(diff_r) > 0.)
    inner = torch.where(active, limited, torch.zeros_like(limited))
    zero = torch.zeros_like(s[..., :1, :, :])
    return torch.cat((zero, inner, zero), dim=-3)


def _ppm_edge(hkm1, hk, hkp1, hkp2, ak, akp1, pk, pkp1, h_neglect):
    total = hk+hkp1
    degenerate = total <= 0.
    r = 1./_safe(total, ~degenerate)
    edge = torch.where(hk < hkp1, ak+(hk*r)*(akp1-ak), akp1+(hkp1*r)*(ak-akp1))
    r2 = 1./(((2.*hk+hkp1))+h_neglect)
    r3 = 1./((hk+2.*hkp1)+h_neglect)
    f1 = 1./_safe((hk+hkp1)+(hkm1+hkp2), ~degenerate)
    f2 = ((2.*(hkp1*hk))*r)*((hkm1+hk)*r2-(hkp2+hkp1)*r3)
    f3 = (hk*(hkm1+hk))*r2
    f4 = (hkp1*(hkp1+hkp2))*r3
    edge = edge+f1*(f2*(akp1-ak)-(f3*pkp1-f4*pk))
    return torch.where(degenerate, 0.5*(ak+akp1), edge)


def interface_scalar(h, s, h_neglect):
    """interface_scalar(i_method=2): continuous PPM interface values, layer axis -3."""
    nk = h.shape[-3]
    if nk < 3:
        raise ValueError("Neutral diffusion needs at least three layers")
    diff = _plm_diff(h, s)
    # Layers max(0, k-2) and min(nk-1, k+1) of interfaces k = 1..nk-1, as slices (no host index list).
    hkm1 = torch.cat((h[..., :1, :, :], h[..., :nk-2, :, :]), dim=-3)
    hkp2 = torch.cat((h[..., 2:, :, :], h[..., -1:, :, :]), dim=-3)
    inner = _ppm_edge(hkm1, h[..., :-1, :, :], h[..., 1:, :, :], hkp2, s[..., :-1, :, :], s[..., 1:, :, :],
                      diff[..., :-1, :, :], diff[..., 1:, :, :], h_neglect)
    top = s[..., :1, :, :]-0.5*diff[..., :1, :, :]
    bottom = s[..., -1:, :, :]+0.5*diff[..., -1:, :, :]
    return torch.cat((top, inner, bottom), dim=-3)


def ppm_left_right_edge_values(t, ti):
    """Bounded PPM edge values of each layer from continuous interface values."""
    a_l, a_r = ti[..., :-1, :, :], ti[..., 1:, :, :]
    flat = torch.sign(a_r-t)*torch.sign(t-a_l) <= 0.
    curvature = torch.copysign(torch.full_like(t, 3.), a_r-a_l)*((t-a_l)+(t-a_r))
    span = (a_r-a_l).abs()
    over, under = curvature > span, curvature < -span
    left = torch.where(flat, t, torch.where(over, t+2.*(t-a_r), a_l))
    right = torch.where(flat, t, torch.where(over, a_r, torch.where(under, t+2.*(t-a_l), a_r)))
    return left, right


def _gather(x, index):
    """x(..., n, Fy, Fx) at 1-based index(..., Fy, Fx) or index(..., m, Fy, Fx)."""
    if index.ndim == x.ndim-1:
        return x.gather(-3, (index-1).unsqueeze(-3)).squeeze(-3)
    return x.gather(-3, index-1)


def _interpolate(drho_neg, p_neg, drho_pos, p_pos):
    """interpolate_for_nondim_position where drho_pos-drho_neg > 0 by construction."""
    difference = drho_pos-drho_neg
    positive = difference > 0.
    ratio = torch.clamp(-drho_neg/_safe(difference, positive), 0., 1.)
    zero = torch.where(drho_neg > 0., torch.zeros_like(ratio),
                       torch.where(drho_neg < 0., torch.ones_like(ratio), torch.full_like(ratio, 0.5)))
    inside = torch.where(positive, ratio, torch.where(difference == 0., zero, torch.full_like(ratio, 0.5)))
    # Ppos < Pneg is a FATAL error in the source; it returns NaN here.
    return torch.where(p_pos > p_neg, inside, torch.where(p_pos == p_neg, torch.full_like(ratio, 0.5),
                                                          torch.full_like(ratio, float("nan"))))


def _density(ta, sa, dta, dsa, ia, tb, sb, dtb, dsb, ib):
    return 0.5*((_gather(dta, ia)+_gather(dtb, ib))*(_gather(ta, ia)-_gather(tb, ib))+
                (_gather(dsa, ia)+_gather(dsb, ib))*(_gather(sa, ia)-_gather(sb, ib)))


def _position(p, k, po):
    return _gather(p, k)+po*(_gather(p, k+1)-_gather(p, k))


def _search_step(left, right, state, first):
    """One surface of the source search: the new state, (PoL, PoR, KoL, KoR) and, after the first, hEff."""
    pl, tl, sl, dtl, dsl = left
    pr, tr, sr, dtr, dsr = right
    nk = pl.shape[-3]-1
    kl, kr, last_kl, last_pl, last_kr, last_pr, reached, searching_left = state
    klm1, krm1 = torch.clamp_min(kl-1, 1), torch.clamp_min(kr-1, 1)
    drho = _density(tr, sr, dtr, dsr, kr, tl, sl, dtl, dsl, kl)
    surface = kl+kr == 2
    chosen = torch.where(drho < 0., True, torch.where(drho > 0., False,
                                                      torch.where(surface, True, ~searching_left)))
    searching_left = torch.where(reached, searching_left, chosen)
    # Search in the left column, layer klm1.
    top = _density(tl, sl, dtl, dsl, klm1, tr, sr, dtr, dsr, kr)
    bottom = _density(tl, sl, dtl, dsl, klm1+1, tr, sr, dtr, dsr, kr)
    p_left = torch.where((top > 0.) | surface, torch.zeros_like(top), torch.where(
        top >= bottom, torch.ones_like(top), _interpolate(top, _gather(pl, klm1), bottom, _gather(pl, klm1+1))))
    step = (p_left >= 1.) & (klm1 < nk)
    k_left = torch.where(step, klm1+1, klm1)
    p_left = torch.where(step, p_left-1., p_left)
    back = (k_left-last_kl).to(pl.dtype)+(p_left-last_pl) < 0.
    p_left = torch.where(back, last_pl, p_left)
    k_left = torch.where(back, last_kl, k_left)
    open_r = kr <= nk
    # Search in the right column, layer krm1.
    top = _density(tr, sr, dtr, dsr, krm1, tl, sl, dtl, dsl, kl)
    bottom = _density(tr, sr, dtr, dsr, krm1+1, tl, sl, dtl, dsl, kl)
    p_right = torch.where((top >= 0.) | surface, torch.zeros_like(top), torch.where(
        top >= bottom, torch.ones_like(top), _interpolate(top, _gather(pr, krm1), bottom, _gather(pr, krm1+1))))
    step = (p_right >= 1.) & (krm1 < nk)
    k_right = torch.where(step, krm1+1, krm1)
    p_right = torch.where(step, p_right-1., p_right)
    back = (k_right-last_kr).to(pl.dtype)+(p_right-last_pr) < 0.
    p_right = torch.where(back, last_pr, p_right)
    k_right = torch.where(back, last_kr, k_right)
    open_l = kl <= nk
    zero, unit = torch.zeros_like(p_left), torch.ones_like(p_left)
    nks = torch.full_like(kl, nk)
    out_pl = torch.where(searching_left, p_left, torch.where(open_l, zero, unit))
    out_kl = torch.where(searching_left, k_left, torch.where(open_l, kl, nks))
    out_pr = torch.where(searching_left, torch.where(open_r, zero, unit), p_right)
    out_kr = torch.where(searching_left, torch.where(open_r, kr, nks), k_right)
    kr_next = torch.where(searching_left & open_r, kr+1, kr)
    kl_next = torch.where(~searching_left & open_l, kl+1, kl)
    reached = reached | (searching_left & ~open_r) | (~searching_left & ~open_l)
    searching_left = torch.where(searching_left, open_r, ~open_l)
    # The source always passes k_bot=1 and zeta_bot=0, so its interior limit stays active.
    out_pl = torch.where((out_kl <= 1) & (out_pl < 0.), zero, out_pl)
    out_pr = torch.where((out_kr <= 1) & (out_pr < 0.), zero, out_pr)
    out_kl, out_kr = torch.clamp_min(out_kl, 1), torch.clamp_min(out_kr, 1)
    h_eff = None
    if not first:
        h_l = _position(pl, out_kl, out_pl)-_position(pl, last_kl, last_pl)
        h_r = _position(pr, out_kr, out_pr)-_position(pr, last_kr, last_pr)
        total = h_l+h_r
        thick = total > 0.
        h_eff = torch.where(thick, 2.*h_l*h_r/_safe(total, thick), torch.zeros_like(total))
    state = (kl_next, kr_next, out_kl, out_pl, out_kr, out_pr, reached, searching_left)
    return state, (out_pl, out_pr, out_kl, out_kr), h_eff


# Surfaces per search region call: two compiled variants (with and without the first surface) cover
# the 2*nk+2 surfaces of the 75-layer grid; the steps are the source's, in order.
_SEARCH_BLOCK = 8


@primal_region
def _search_block(left, right, state, first, count):
    """count consecutive surfaces of the search; outputs stacked on axis -3 as the per-surface values."""
    outputs, h_eff = [], []
    for step in range(count):
        state, out, h = _search_step(left, right, state, first and step == 0)
        outputs.append(out)
        if h is not None:
            h_eff.append(h)
    stacked = tuple(torch.stack(values, dim=-3) for values in zip(*outputs))
    return state, stacked, torch.stack(h_eff, dim=-3) if h_eff else None


def find_neutral_surface_positions_continuous(left, right):
    """Positions of the 2*nk+2 neutral surfaces between paired columns.

    left/right are (P, T, S, dRdT, dRdS) interface tensors (..., nk+1, Fy, Fx).
    Returns PoL, PoR (..., ns, Fy, Fx), 1-based KoL, KoR and hEff (..., ns-1, Fy, Fx)
    in pressure units. Each step reproduces the source's sequential branches.
    """
    left, right = tuple(left), tuple(right)
    pl = left[0]
    nk = pl.shape[-3]-1
    shape = pl.shape[:-3]+pl.shape[-2:]
    one = torch.ones(shape, dtype=torch.int64, device=pl.device)
    zero = torch.zeros(shape, dtype=pl.dtype, device=pl.device)
    state = (one, one, one, zero, one, zero, torch.zeros(shape, dtype=torch.bool, device=pl.device),
             torch.ones(shape, dtype=torch.bool, device=pl.device))
    outputs, h_eff = [], []
    for start in range(0, 2*nk+2, _SEARCH_BLOCK):
        state, out, h = _search_block(left, right, state, start == 0, min(_SEARCH_BLOCK, 2*nk+2-start))
        outputs.append(out)
        if h is not None:
            h_eff.append(h)
    return (*(torch.cat(values, dim=-3) for values in zip(*outputs)), torch.cat(h_eff, dim=-3))


def _faces(x, halo, direction):
    ny, nx = x.shape[-2:]
    y0, y1, x0, x1 = halo, ny-halo, halo, nx-halo
    if direction == "u":
        return x[..., y0:y1, x0-1:x1], x[..., y0:y1, x0:x1+1]
    return x[..., y0-1:y1, x0:x1], x[..., y0:y1+1, x0:x1]


@primal_region
def _face_columns(h, temperature, salinity, p_surf, pressure_step, h_neglect, halo):
    """Interface P, T, S and density partials of the left and right columns of every u face, then every
    v face, as (..., nk+1, 1, faces) columns. The search combines layers of one column pair only."""
    top = torch.zeros_like(h[..., 0, :, :]) if p_surf is None else p_surf
    pressures = [top]
    for k in range(h.shape[-3]):
        pressures.append(pressures[-1]+h[..., k, :, :]*pressure_step)
    pint = torch.stack(pressures, dim=-3)
    tint = interface_scalar(h, temperature, h_neglect)
    sint = interface_scalar(h, salinity, h_neglect)
    drdt, drds = wright_full_density_partials(tint, sint, pint)
    sides = ([], [])
    for x in (pint, tint, sint, drdt, drds):
        u, v = _faces(x, halo, "u"), _faces(x, halo, "v")
        for side in (0, 1):
            sides[side].append(torch.cat((u[side].flatten(-2), v[side].flatten(-2)), dim=-1).unsqueeze(-2))
    return tuple(sides[0]), tuple(sides[1])


@primal_region
def _face_positions(positions, mask_u, mask_v, h_to_rz, g_earth, halo):
    """Split the searched columns into the u and v faces and apply the face masks."""
    pa_to_h = 1./(h_to_rz*g_earth)
    result, offset = {}, 0
    for direction, mask in (("u", mask_u), ("v", mask_v)):
        ny, nx = mask.shape[-2:]
        open_face = (mask[..., halo:ny-halo, halo-1:nx-halo] if direction == "u" else
                     mask[..., halo-1:ny-halo, halo:nx-halo]).unsqueeze(-3) > 0.
        count = open_face.shape[-2]*open_face.shape[-1]
        po_l, po_r, ko_l, ko_r, h_eff = (x[..., 0, offset:offset+count].unflatten(-1, open_face.shape[-2:])
                                         for x in positions)
        offset += count
        zero = torch.zeros_like(po_l)
        result[direction] = dict(PoL=torch.where(open_face, po_l, zero), PoR=torch.where(open_face, po_r, zero),
            KoL=torch.where(open_face, ko_l, torch.ones_like(ko_l)), KoR=torch.where(open_face, ko_r, torch.ones_like(ko_r)),
            hEff=torch.where(open_face, h_eff*pa_to_h, torch.zeros_like(h_eff)))
    return result


def neutral_diffusion_calc_coeffs(h, temperature, salinity, grid, *, p_surf=None, halo=4):
    """Neutral surface positions and effective thicknesses at u and v faces.

    Supply FP64 (...,layer,y,x) thickness and exchanged T/S with valid one-cell
    halos. p_surf=None is the unassociated tv%p_surf (zero surface pressure);
    otherwise a (...,y,x) surface pressure in Pa. Masked faces keep the source's
    zero positions, index 1 and zero effective thickness. The u and v faces are
    searched together as one row of independent column pairs.
    """
    left, right = _face_columns(h, temperature, salinity, p_surf, grid["g_Earth"]*grid["H_to_RZ"],
                                grid["H_subroundoff"], halo)
    positions = find_neutral_surface_positions_continuous(left, right)
    return _face_positions(positions, grid["mask2dCu"], grid["mask2dCv"], grid["H_to_RZ"], grid["g_Earth"], halo)


def _ppm_ave(x_l, x_r, a_l, a_r, mean):
    dx = x_r-x_l
    x_ave = 0.5*(x_r+x_l)
    a6o3 = 2.*mean-(a_l+a_r)
    a6 = 3.*a6o3
    same = a_l+(a_r-a_l)*x_r+a6*x_r*(1.-x_r)
    span = (a_l+x_ave*((a_r-a_l)+a6))-a6o3*((x_r*x_r+x_r*x_l)+x_l*x_l)
    return torch.where(dx == 0., same, span)


def _column_values(t, ti, a_l, a_r, positions, index):
    """Top, bottom and layer-mean tracer of each neutral-surface segment of one face side."""
    p_top, p_bottom = positions[..., :-1, :, :], positions[..., 1:, :, :]
    k_top, k_bottom = index[..., :-1, :, :], index[..., 1:, :, :]
    bottom = (1.-p_bottom)*_gather(ti, k_bottom)+p_bottom*_gather(ti, k_bottom+1)
    top = (1.-p_top)*_gather(ti, k_top)+p_top*_gather(ti, k_top+1)
    layer = _ppm_ave(p_top, p_bottom+(k_bottom-k_top).to(t.dtype), _gather(a_l, k_top),
                     _gather(a_r, k_top), _gather(t, k_top))
    return top, bottom, layer


def _reconstruction(h, t, h_neglect):
    """Interface values and bounded PPM edges of every column (they combine layers of one column only)."""
    ti = interface_scalar(h, t, h_neglect)
    return (t, ti)+ppm_left_right_edge_values(t, ti)


def neutral_surface_flux(h_l, h_r, t_l, t_r, faces, h_neglect):
    """Continuous-reconstruction tracer fluxes between neutral surface pairs (..., ns-1, Fy, Fx)."""
    return _surface_flux(_reconstruction(h_l, t_l, h_neglect), _reconstruction(h_r, t_r, h_neglect), faces)


def _surface_flux(left_columns, right_columns, faces):
    """neutral_surface_flux from the reconstructions of the left and right face columns."""
    left = _column_values(*left_columns, faces["PoL"], faces["KoL"])
    right = _column_values(*right_columns, faces["PoR"], faces["KoR"])
    dt_top, dt_bottom = right[0]-left[0], right[1]-left[1]
    dt_ave = 0.5*(dt_top+dt_bottom)
    dt_layer = right[2]-left[2]
    blocked = (torch.sign(dt_top)*torch.sign(dt_bottom) <= 0.) | (torch.sign(dt_ave)*torch.sign(dt_layer) <= 0.)
    dt_ave = torch.where(blocked, torch.zeros_like(dt_layer), dt_layer)
    h_eff = faces["hEff"]
    return torch.where(h_eff == 0., torch.zeros_like(h_eff), dt_ave*h_eff*1.0)


def _face_fluxes(h, tracer, faces, h_neglect, halo):
    """Fluxes on the u and v faces. Each column's reconstruction is computed once and sliced for the
    faces; it combines layers of one column only, so the slices equal the per-face computation bit for bit."""
    columns = _reconstruction(h, tracer, h_neglect)
    out = []
    for direction in ("u", "v"):
        sides = [_faces(x, halo, direction) for x in columns]
        out.append(_surface_flux(tuple(s[0] for s in sides), tuple(s[1] for s in sides), faces[direction]))
    return tuple(out)


@primal_region
def _segment_terms(h, tracers, faces, coef_x, coef_y, h_neglect, halo):
    """Layer targets (side, 1, ..., y, x, segment) and signed terms (side, tracer, ..., segment, y, x) of the
    east, west, north and south accumulations of every physical cell. Each term is the source's
    coef*flux, negated on the west and south sides (a - b == a + (-b) exactly). Layer indices outside
    1..nk target the extra layer nk, which is dropped (the source updates nothing)."""
    nk = h.shape[-3]
    fluxes = [_face_fluxes(h, tracer, faces, h_neglect, halo) for tracer in tracers]
    u, v = faces["u"], faces["v"]
    segments = fluxes[0][0].shape[-3]
    sides = ((u["KoL"][..., :segments, :, 1:], lambda f: f[0][..., 1:], coef_x[..., 1:], False),
             (u["KoR"][..., :segments, :, :-1], lambda f: f[0][..., :-1], coef_x[..., :-1], True),
             (v["KoL"][..., :segments, 1:, :], lambda f: f[1][..., 1:, :], coef_y[..., 1:, :], False),
             (v["KoR"][..., :segments, :-1, :], lambda f: f[1][..., :-1, :], coef_y[..., :-1, :], True))
    targets, terms = [], []
    for index, select, coef, negative in sides:
        k = index.to(torch.int64)
        targets.append(torch.where((k >= 1) & (k <= nk), k-1, torch.full_like(k, nk)))
        products = [coef.unsqueeze(-3)*select(f) for f in fluxes]
        terms.append(torch.stack([-term if negative else term for term in products]))
    # Targets with the segment axis last (contiguous), as sorting and searching use them.
    return torch.stack(targets).unsqueeze(1).movedim(-3, -1).contiguous(), torch.stack(terms)


@primal_region
def _apply_accumulations(h, tracers, accumulators, area_inverse, mask, h_neglect, underflows, halo):
    """Updated physical cells of each tracer from its east, west, north and south accumulations."""
    ny, nx = h.shape[-2:]
    y0, y1, x0, x1 = halo, ny-halo, halo, nx-halo
    nk = h.shape[-3]
    out = []
    for i, (tracer, underflow) in enumerate(zip(tracers, underflows)):
        center = tracer[..., y0:y1, x0:x1]
        east, west, north, south = (accumulators[side, i][..., :nk, :, :] for side in range(4))
        delta = (north+south)+(east+west)
        value = center+delta*(area_inverse[..., y0:y1, x0:x1].unsqueeze(-3)/(h[..., y0:y1, x0:x1]+h_neglect))
        if underflow is not None:
            value = torch.where(value.abs() < underflow, torch.zeros_like(value), value)
        ocean = mask[..., y0:y1, x0:x1].unsqueeze(-3) > 0.
        value = torch.where(ocean, value, center)
        if underflow is not None:
            # The source repeats the underflow over every physical cell when it is positive.
            value = torch.where((underflow > 0.) & (value.abs() < underflow), torch.zeros_like(value), value)
        out.append(_replace(tracer, value, (y0, y1, x0, x1)))
    return tuple(out)


@primal_region
def _layer_sums(order, permutation, count, terms):
    """Per column and side, the sum of the terms of each target layer, added in segment order starting
    from +0 (the source's sequential acc + term), and +0 for a layer without segments.

    order/permutation are the targets stably sorted along their last (segment) axis and count the
    number of targets at or below each layer: each layer's terms form one group in segment order, a
    sequential scan adds each group, and each layer reads the end of its group."""
    sorted_targets = order.movedim(-1, -3)
    values = terms.gather(-3, permutation.movedim(-1, -3).expand(terms.shape))
    zero = torch.zeros_like(values[..., 0, :, :])
    sums = [zero+values[..., 0, :, :]]
    for j in range(1, values.shape[-3]):
        same = sorted_targets[..., j, :, :] == sorted_targets[..., j-1, :, :]
        sums.append(torch.where(same, sums[-1], zero)+values[..., j, :, :])
    sums = torch.stack(sums, dim=-3)
    end = torch.clamp_min(count-1, 0)
    layer = torch.arange(count.shape[-1], device=count.device)
    present = (order.gather(-1, end) == layer).movedim(-1, -3)
    end = end.movedim(-1, -3)
    return torch.where(present, sums.gather(-3, end.expand(sums.shape[:-3]+end.shape[-3:])), zero[..., None, :, :])


def ordered_layer_sums(targets, terms, layers):
    """Sums (..., layers, y, x) of terms (..., segment, y, x) into their 0-based target layers
    (..., y, x, segment; broadcast over the terms' leading axes), each in segment order from +0.

    Deterministic by construction: a stable sort, searchsorted and gathers, with no scatter or
    accumulating index_put, whose deterministic CUDA paths sort on every call."""
    order, permutation = torch.sort(targets, dim=-1, stable=True)
    count = torch.searchsorted(order, torch.arange(layers, device=order.device).expand(
        order.shape[:-1]+(layers,)).contiguous(), right=True)
    return _layer_sums(order, permutation, count, terms)


def neutral_diffusion(h, tracers, faces, coef_x, coef_y, grid, *, underflows=None, halo=4):
    """One neutral_diffusion update of each exchanged tracer in physical cells.

    coef_x/coef_y are I_numitts*khdt at the source u/v face rectangles. underflows holds one scalar
    or None per tracer. Returns the complete allocations with updated physical cells; halos are unchanged.
    Each segment adds to exactly one layer of each column, in segment order as the source
    (_layer_sums); the extra layer nk takes the segments whose layer index is outside 1..nk.
    """
    tracers = tuple(tracers)
    underflows = (None,)*len(tracers) if underflows is None else tuple(underflows)
    targets, terms = _segment_terms(h, tracers, faces, coef_x, coef_y, grid["H_subroundoff"], halo)
    accumulators = ordered_layer_sums(targets, terms, h.shape[-3]+1)
    return _apply_accumulations(h, tracers, accumulators, grid["IareaT"], grid["mask2dT"], grid["H_subroundoff"],
                                underflows, halo)


def neutral_diffuse_tracers(h, temperature, salinity, grid, coefficients, *, capacity=8, halo=4,
                            p_surf=None, temperature_underflow=None, salinity_underflow=None):
    """The tracer_hordiff neutral branch with the original global iteration count.

    Each executed iteration exchanges both tracers; positions come from the
    first exchange (RECALC_NEUTRAL_SURF=False). Thickness remains unchanged.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Positive static diffusion capacity required")
    names, underflows = ("Temp", "Salt"), (temperature_underflow, salinity_underflow)
    values = {"Temp": temperature, "Salt": salinity}
    scale = coefficients["I_numitts"][..., None, None]
    coef_x, coef_y = scale*coefficients["khdt_x"], scale*coefficients["khdt_y"]
    first_exchange = faces = None
    num_itts = coefficients["num_itts"]
    # Empty-set exit (as in ePBL): an iteration in which no member
    # runs returns every value unchanged, so only the iterations in which some member runs execute.
    # One host read per call counts them. num_itts >= 1 (source max(1, ...)), and iteration 0, which
    # also makes first_exchange and the positions, always runs.
    executed = torch.nonzero(torch.arange(capacity, device=num_itts.device) < num_itts.amax()).numel()
    for iteration in range(max(executed, 1)):
        running = (iteration < num_itts)[..., None, None, None]
        passed = {n: torch.where(running, tripolar_scalar_halos(q, halo=halo), q) for n, q in values.items()}
        if iteration == 0:
            first_exchange = passed
            faces = neutral_diffusion_calc_coeffs(h, passed["Temp"], passed["Salt"], grid, p_surf=p_surf, halo=halo)
        updated = neutral_diffusion(h, tuple(passed[n] for n in names), faces, coef_x, coef_y, grid,
                                    underflows=underflows, halo=halo)
        values = {n: torch.where(running, new, passed[n]) for n, new in zip(names, updated)}
    valid = (coefficients["num_itts"] <= capacity) & torch.isfinite(coefficients["max_CFL"])
    return {**values, "first_exchange": first_exchange, "positions": faces, "Coef_x": coef_x, "Coef_y": coef_y,
            "capacity_valid": valid}
