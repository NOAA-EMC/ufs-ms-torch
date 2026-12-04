"""Selected procedural PPM_H4 reconstruction, without boundary extrapolation.

Translated from NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6:
src/ALE/regrid_edge_values.F90 and src/ALE/PPM_functions.F90.
See SOURCE_NOTICE.md.
Answer expressions match REMAPPING_ANSWER_DATE=20250818.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE,signed_magnitude


def _check_inputs(h, q, h_neglect):
    if h.dtype != MODEL_DTYPE or q.dtype != MODEL_DTYPE or h_neglect.dtype != MODEL_DTYPE:
        raise TypeError("The parity path requires float64 tensors")
    if h.shape != q.shape or h.ndim < 1 or h.shape[-1] < 4:
        raise ValueError("H4 requires matching thickness/property arrays with at least four layers")
    if h.device != q.device or h.device != h_neglect.device:
        raise ValueError("Reconstruction inputs must use the same device")
    if torch.broadcast_shapes(h.shape[:-1], h_neglect.shape) != h.shape[:-1]:
        raise ValueError("h_neglect must broadcast over columns, not layers")


def _end_value_h4(dz, q):
    h1, h2, h3, h4 = dz.unbind(-1)
    q1, q2, q3, q4 = q.unbind(-1)
    h3 = torch.where((h2 + h3) < 1.0e-6 * h1, 1.0e-6 * h1 - h2, h3)
    h4 = torch.where((h3 + h4) < 1.0e-6 * h1, 1.0e-6 * h1 - h3, h4)
    h12, h23, h34 = h1 + h2, h2 + h3, h3 + h4
    h123, h234, h1234 = h12 + h3, h2 + h34, h12 + h34
    i_den_b3 = 1.0 / ((h123 * h12) * h23)
    i_h12 = (h123 * h23) * i_den_b3
    i_h23 = (h12 * h123) * i_den_b3
    i_h123 = (h12 * h23) * i_den_b3
    i_denom = 1.0 / (h1234 * (h234 * h34))
    i_h234 = (h1234 * h34) * i_denom
    i_h1234 = (h234 * h34) * i_denom

    w11 = -h1 * ((i_h1234 + i_h123) + i_h12)
    w21 = (h1 * h12) * (i_h234 * i_h1234 + i_h23 * (i_h234 + i_h123))
    w31 = ((-h1 * h12) * h123) * i_denom
    w12 = 2.0 * (i_h12 * (1.0 + (h1 + h12) * (i_h1234 + i_h123))
                 + (h1 * i_h1234) * i_h123)
    w22 = -2.0 * (((h1 * h12) * i_h1234) * (i_h23 * (i_h234 + i_h123))
                  + (h1 + h12) * (i_h1234 * i_h234 + i_h23 * (i_h234 + i_h123)))
    w32 = (2.0 * ((h1 + h12) * h123 + h1 * h12)) * i_denom
    w13 = ((-3.0 * i_h12) * i_h123) * (1.0 + i_h1234 * ((h1 + h12) + h123))
    w23 = (3.0 * i_h23) * (i_h123 + ((i_h1234 * ((h1 + h12) + h123)) * (i_h123 + i_h234)))
    w33 = (-3.0 * ((h1 + h12) + h123)) * i_denom
    w14 = ((4.0 * i_h1234) * i_h123) * i_h12
    w24 = (-4.0 * i_h1234) * (i_h23 * (i_h123 + i_h234))
    w34 = 4.0 * i_denom
    d12, d23, d34 = q2 - q1, q3 - q2, q4 - q3
    # Keep the source's difference-based expressions and ordered additions.
    c1 = ((q1 + w11 * d12) + w21 * d23) + w31 * d34
    c2 = (w12 * d12 + w22 * d23) + w32 * d34
    c3 = (w13 * d12 + w23 * d23) + w33 * d34
    c4 = (w14 * d12 + w24 * d23) + w34 * d34
    return c1, c2, c3, c4


def _boundary_edges(h, q, h_neglect):
    dtype = h.dtype
    if dtype == torch.float32:
        # Three 1e-30 widths need O(1e90) reciprocal products before cancellation.
        h, q, h_neglect = h.double(), q.double(), h_neglect.double()
    dz = torch.maximum(h, h_neglect[..., None])
    c1, c2, c3, c4 = _end_value_h4(dz, q)
    dx = dz[..., 0]
    return (c1[..., None].to(dtype),
            (c1 + dx * (c2 + dx * (c3 + dx * c4)))[..., None].to(dtype))


def edge_values_explicit_h4(h, q, h_neglect):
    """Return raw edges (..., layer, 2) for nonnegative h and positive h_neglect.

    h and q have shape (..., layer). h_neglect broadcasts over the column axes.
    Value-domain validation belongs at input preparation, outside live numerics.
    """
    _check_inputs(h, q, h_neglect)
    h0, h1, h2, h3 = h[..., :-3], h[..., 1:-2], h[..., 2:-1], h[..., 3:]
    singular = ((h0 + h1) == 0.0) | ((h1 + h2) == 0.0) | ((h2 + h3) == 0.0)
    h_min = 1.0e-5 * torch.maximum(h_neglect[..., None], (h0 + h1) + (h2 + h3))
    h0 = torch.where(singular, torch.maximum(h_min, h0), h0)
    h1 = torch.where(singular, torch.maximum(h_min, h1), h1)
    h2 = torch.where(singular, torch.maximum(h_min, h2), h2)
    h3 = torch.where(singular, torch.maximum(h_min, h3), h3)
    i_h12 = 1.0 / (h1 + h2)
    i_den_et2 = 1.0 / (((h0 + h1) + h2) * (h0 + h1))
    i_h012 = (h0 + h1) * i_den_et2
    i_den_et3 = 1.0 / ((h1 + (h2 + h3)) * (h2 + h3))
    i_h123 = (h2 + h3) * i_den_et3
    et1 = (((1.0 + (h1 * i_h012 + (h0 + h1) * i_h123)) * i_h12) * (h2 * (h2 + h3))) * q[..., 1:-2]
    et1 = et1 + (((1.0 + (h2 * i_h123 + (h2 + h3) * i_h012)) * i_h12) * (h1 * (h0 + h1))) * q[..., 2:-1]
    et2 = ((h1 * (h2 * (h2 + h3))) * i_den_et2) * (q[..., 1:-2] - q[..., :-3])
    et3 = ((h2 * (h1 * (h0 + h1))) * i_den_et3) * (q[..., 2:-1] - q[..., 3:])
    interior = (et1 + (et2 + et3)) / ((h0 + h1) + (h2 + h3))
    lower, lower_inner = _boundary_edges(h[..., :4], q[..., :4], h_neglect)
    upper, upper_inner = _boundary_edges(h[..., -4:].flip(-1), q[..., -4:].flip(-1), h_neglect)
    left = torch.cat((lower, lower_inner, interior, upper_inner), dim=-1)
    right = torch.cat((lower_inner, interior, upper_inner, upper), dim=-1)
    return torch.stack((left, right), dim=-1)


def bound_edge_values(h, q, edges):
    """Selected 2019-and-later bounds, preserving Fortran SIGN at zero."""
    ql = torch.cat((q[..., :1], q[..., :-1]), dim=-1)
    qr = torch.cat((q[..., 1:], q[..., -1:]), dim=-1)
    hl = torch.cat((h[..., :1], h[..., :-1]), dim=-1)
    hr = torch.cat((h[..., 1:], h[..., -1:]), dim=-1)
    sigma_l, sigma_r = q - ql, qr - q
    denominator = (hl + hr) + 2.0 * h
    active = denominator > 0.0
    safe_denominator = torch.where(active, denominator, torch.ones_like(denominator))
    sigma_c = torch.where(active, (qr - ql) * (h / safe_denominator), torch.zeros_like(q))
    magnitude = torch.minimum(torch.minimum(sigma_l.abs(), sigma_c.abs()), sigma_r.abs())
    slope = torch.where(sigma_l * sigma_r > 0.0, signed_magnitude(magnitude, sigma_c), torch.zeros_like(q))
    left, right = edges.unbind(-1)
    limited_l = q - signed_magnitude(torch.minimum(slope.abs(), (left - q).abs()), slope)
    limited_r = q + signed_magnitude(torch.minimum(slope.abs(), (right - q).abs()), slope)
    left = torch.where((ql - left) * (left - q) < 0.0, limited_l, left)
    right = torch.where((qr - right) * (right - q) < 0.0, limited_r, right)
    left = torch.maximum(torch.minimum(left, torch.maximum(ql, q)), torch.minimum(ql, q))
    right = torch.maximum(torch.minimum(right, torch.maximum(qr, q)), torch.minimum(qr, q))
    return torch.stack((left, right), dim=-1)


def check_discontinuous_edge_values(q, edges):
    """Make each collocated interface monotonic without modifying neighboring interfaces."""
    left, right = edges.unbind(-1)
    mask = (left[..., 1:] - right[..., :-1]) * (q[..., 1:] - q[..., :-1]) < 0.0
    average = 0.5 * (right[..., :-1] + left[..., 1:])
    average = torch.maximum(torch.minimum(average, torch.maximum(q[..., :-1], q[..., 1:])),
                            torch.minimum(q[..., :-1], q[..., 1:]))
    left = torch.cat((left[..., :1], torch.where(mask, average, left[..., 1:])), dim=-1)
    right = torch.cat((torch.where(mask, average, right[..., :-1]), right[..., -1:]), dim=-1)
    return torch.stack((left, right), dim=-1)


def ppm_reconstruction(h, q, raw_edges):
    """Apply the native limiter and return edges and normalized quadratic coefficients."""
    edges = check_discontinuous_edge_values(q, bound_edge_values(h, q, raw_edges))
    left, right = edges[..., 1:-1, 0], edges[..., 1:-1, 1]
    ql, qc, qr = q[..., :-2], q[..., 1:-1], q[..., 2:]
    flatten = (qr - qc) * (qc - ql) <= 0.0
    expr1 = (3.0 * (right - left)) * ((qc - left) + (qc - right))
    expr2 = (right - left) * (right - left)
    change_l = ~flatten & (expr1 > expr2)
    change_r = ~flatten & ~change_l & (expr1 < -expr2)
    candidate_l = qc + 2.0 * (qc - right)
    candidate_l = torch.maximum(torch.minimum(candidate_l, torch.maximum(ql, qc)), torch.minimum(ql, qc))
    candidate_r = qc + 2.0 * (qc - left)
    candidate_r = torch.maximum(torch.minimum(candidate_r, torch.maximum(qr, qc)), torch.minimum(qr, qc))
    left = torch.where(flatten, qc, torch.where(change_l, candidate_l, left))
    right = torch.where(flatten, qc, torch.where(change_r, candidate_r, right))
    insignificant = (right - left).abs() < torch.clamp_min(torch.finfo(q.dtype).eps * qc.abs(), 1.0e-60)
    left = torch.where(insignificant, qc, left)
    right = torch.where(insignificant, qc, right)
    left = torch.cat((q[..., :1], left, q[..., -1:]), dim=-1)
    right = torch.cat((q[..., :1], right, q[..., -1:]), dim=-1)
    coefficients = torch.stack((left, 4.0 * (q - left) + 2.0 * (q - right),
                                3.0 * ((right - q) + (left - q))), dim=-1)
    return torch.stack((left, right), dim=-1), coefficients


def ppm_h4_reconstruction(h, q, h_neglect):
    """Compose selected native edge estimation and PPM reconstruction from the same inputs."""
    return ppm_reconstruction(h, q, edge_values_explicit_h4(h, q, h_neglect))
