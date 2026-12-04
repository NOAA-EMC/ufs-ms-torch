"""Selected finite-volume pressure PLM prerequisite, not the pressure force.

Source: NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
src/ALE/MOM_ALE.F90:ALE_PLM_edge_values and src/ALE/PLM_functions.F90.
See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE,signed_magnitude
from torch.nn.functional import pad
from .regions import primal_region


def plm_pressure_edges(h, q, h_subroundoff, boundary_extrapolation=True):
    """Return top/bottom values (..., layer, 2), for answer date 20250818.

    h and q share (..., layer) axes. h_subroundoff broadcasts over columns.
    Prepare nonnegative h and positive h_subroundoff outside live numerics.
    The selected pressure scheme uses extrapolation, unlike PPM_H4 remapping.
    """
    if any(a.dtype != MODEL_DTYPE for a in (h, q, h_subroundoff)):
        raise TypeError("The parity path requires float64 tensors")
    if h.shape != q.shape or h.ndim < 1 or h.shape[-1] < 2:
        raise ValueError("Pressure PLM requires matching tensors with at least two layers")
    if h.device != q.device or h.device != h_subroundoff.device:
        raise ValueError("Pressure inputs must use the same device")
    if torch.broadcast_shapes(h.shape[:-1], h_subroundoff.shape) != h.shape[:-1]:
        raise ValueError("h_subroundoff must broadcast over columns, not layers")
    hl, hc, hr = h[..., :-2], h[..., 1:-1], h[..., 2:]
    ql, qc, qr = q[..., :-2], q[..., 1:-1], q[..., 2:]
    tiny = h_subroundoff[..., None]
    central = 2.0*(qr-ql)*(hc/(((hl+2.0*hc)+hr)+tiny))
    low = torch.minimum(torch.minimum(ql, qc), qr)
    high = torch.maximum(torch.maximum(ql, qc), qr)
    magnitude = torch.minimum(central.abs(), 2.0*torch.minimum(qc-low, high-qc))
    slope = torch.where((qc-ql)*(qr-qc)>0.0, signed_magnitude(magnitude, central), torch.zeros_like(qc))
    epsilon = torch.finfo(h.dtype).eps
    rounded = (qc-.5*slope.abs()<low) | (qc+.5*slope.abs()>high)
    slope = torch.where(rounded, slope*(1.0-epsilon), slope)
    slope = torch.where(slope.abs()<1.0e-140, torch.zeros_like(slope), slope)
    slopes = torch.cat((torch.zeros_like(q[..., :1]), slope, torch.zeros_like(q[..., :1])), -1)
    left_neighbor = ql+.5*slopes[..., :-2]
    right_neighbor = qr-.5*slopes[..., 2:]
    magnitude = slope.abs()
    edge = qc-.5*slope
    magnitude = torch.where((edge-left_neighbor)*(qc-edge)<0.0,
        torch.minimum(magnitude, ((.5*(edge+left_neighbor))-qc).abs()*(2.0*(1.0-epsilon))), magnitude)
    edge = qc+.5*slope
    magnitude = torch.where((edge-qc)*(right_neighbor-edge)<0.0,
        torch.minimum(magnitude, ((.5*(edge+right_neighbor))-qc).abs()*(2.0*(1.0-epsilon))), magnitude)
    interior = signed_magnitude(magnitude, slope)

    def extrapolate(h_neighbor, h_boundary, q_neighbor, q_boundary):
        hn, hb = h_neighbor+tiny, h_boundary+tiny
        left_edge = (q_neighbor*hb+q_boundary*hn)/(hn+hb)
        return 2.0*(q_boundary-left_edge)

    if boundary_extrapolation:
        top = -extrapolate(h[..., 1:2], h[..., :1], q[..., 1:2], q[..., :1])
        bottom = extrapolate(h[..., -2:-1], h[..., -1:], q[..., -2:-1], q[..., -1:])
    else:
        top, bottom = torch.zeros_like(q[..., :1]), torch.zeros_like(q[..., -1:])
    limited = torch.cat((top, interior, bottom), -1)
    return torch.stack((q-.5*limited, q+.5*limited), -1)


# One compiled pass, in place of separate eager full-field operations for the two PLM edge computations, the stack
# and the pads.
@primal_region
def reconstruct_pressure_tracers(h, temperature, salinity, h_subroundoff, halo=4):
    """Selected TS_PLM_edge_values over the source's one-cell stencil.

    Inputs have (..., layer, y, x) axes with exchanged nonsymmetric halos.
    Output allocations are zero outside the source-written rectangle.
    h_subroundoff uses the same model-H units as h; it is a scalar tensor.
    """
    if h.ndim < 3 or halo < 1 or min(h.shape[-2:]) <= 2*halo:
        raise ValueError("Pressure reconstruction requires a nonempty haloed grid")
    if temperature.shape != h.shape or salinity.shape != h.shape or h_subroundoff.ndim != 0:
        raise ValueError("Pressure tracers must match h with a scalar thickness regularizer")
    start = halo-1
    stop_y, stop_x = h.shape[-2]-halo+1, h.shape[-1]-halo+1
    widths = h[..., start:stop_y, start:stop_x].movedim(-3, -1)
    result = {}
    for name, tracer in (("T", temperature), ("S", salinity)):
        values = tracer[..., start:stop_y, start:stop_x].movedim(-3, -1)
        edges = plm_pressure_edges(widths, values, h_subroundoff)
        for label, field in zip(("t", "b"), edges.unbind(-1)):
            result[name+"_"+label] = pad(field.movedim(-1, -3), (start, start, start, start))
    return result
