"""Selected btstep postloop pressure projection in pure PyTorch.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_barotropic.F90:1885-2003, 2165-2175 and btstep_layer_accel.
See SOURCE_NOTICE.md. Undefined native exteriors are tensor padding.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE
from torch.nn.functional import pad

from .barotropic import initialize_barotropic_static
from .barotropic_loop import first_barotropic_timeloop
from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .qualify import qualify
from .regions import primal_region


# One compiled pass, in place of separate eager full-volume operations and pads per call.
@primal_region
def barotropic_layer_accel(pbce, gravity, e_anom, u_accel_bt, v_accel_bt,
                          static, dt, vel_underflow):
    """Project supplied mean pressure/acceleration onto physical C-grid faces.

    pbce has FP64 (..., layer, y, x) nonsymmetric storage with four halos.
    e_anom/gravity have the matching surface layout. Acceleration and metric
    buffers have the symmetric wide-halo layout used by btstep_timeloop.
    Outputs use nonsymmetric parent storage; only physical symmetric faces
    are source-defined. Require finite positive scalar dt at the boundary.
    The strict underflow comparison follows the original source; its switch
    is not a claimed classical derivative.
    """
    if pbce.ndim < 3 or pbce.shape[-3] < 1 or pbce.dtype != MODEL_DTYPE:
        raise ValueError("Layer projection requires FP64 layer storage")
    ny, nx = pbce.shape[-2]-8, pbce.shape[-1]-8
    if ny <= 4 or nx <= 8 or nx % 2:
        raise ValueError("Layer projection requires a four-halo global grid")
    surface = (*pbce.shape[:-3], *pbce.shape[-2:])
    for x in (e_anom, *(gravity[n] for n in ("gtot_E", "gtot_W", "gtot_N", "gtot_S"))):
        if x.shape != surface or x.dtype != pbce.dtype or x.device != pbce.device:
            raise ValueError("Layer projection surface buffers differ")
    for x, shape in ((u_accel_bt, (*surface[:-1], surface[-1]+1)),
                     (v_accel_bt, (*surface[:-2], surface[-2]+1, surface[-1]))):
        if x.shape != shape or x.dtype != pbce.dtype or x.device != pbce.device:
            raise ValueError("Layer projection requires symmetric accelerations")
    for name, shape in (("IdxCu", (*surface[:-1], surface[-1]+1)),
                        ("IdyCv", (*surface[:-2], surface[-2]+1, surface[-1]))):
        x = static[name]
        if x.shape[-2:] != shape[-2:] or x.dtype != pbce.dtype or x.device != pbce.device or \
                torch.broadcast_shapes(surface[:-2], x.shape[:-2]) != surface[:-2]:
            raise ValueError("Layer projection metric buffers differ")
    for x in (dt, vel_underflow):
        if x.ndim != 0 or x.dtype != pbce.dtype or x.device != pbce.device:
            raise ValueError("Layer projection controls require matching scalars")
    threshold = vel_underflow*(1./dt)
    result = {}
    for axis, near, far, p0, p1, face, padding in (
        ("u", "gtot_E", "gtot_W", (...,slice(4,4+ny),slice(3,4+nx)),
         (...,slice(4,4+ny),slice(4,5+nx)), (...,slice(4,4+ny),slice(4,5+nx)), (3,4,4,4)),
        ("v", "gtot_N", "gtot_S", (...,slice(3,4+ny),slice(4,4+nx)),
         (...,slice(4,5+ny),slice(4,4+nx)), (...,slice(4,5+ny),slice(4,4+nx)), (4,4,3,4))):
        pressure = ((pbce[p1]-gravity[far][p1].unsqueeze(-3))*e_anom[p1].unsqueeze(-3))-\
            ((pbce[p0]-gravity[near][p0].unsqueeze(-3))*e_anom[p0].unsqueeze(-3))
        wide = u_accel_bt if axis == "u" else v_accel_bt
        metric = static["IdxCu" if axis == "u" else "IdyCv"][face]
        acceleration = wide[face].unsqueeze(-3)-pressure*metric.unsqueeze(-3)
        acceleration = torch.where(acceleration.abs() < threshold, torch.zeros_like(acceleration), acceleration)
        result["accel_layer_"+axis] = pad(acceleration, padding)
    return result


def barotropic_projection(loop, prepared, pbce, static, eta_in, dgeo_de, dt, vel_underflow, *, find_etaav=False):
    """Finish selected btstep outputs after the live-count loop.

    Select answer_date >= 20190101, no OBC/SAL/pressure interpolation,
    no frequency-dependent drag or acceleration diagnostics. find_etaav selects
    the optional source weighted surface mean and its completed scalar exchange.
    e_anom is defined on the one-cell extended rectangle and exchanged north/x
    ghosts. Closed south rows beyond that rectangle remain padding.
    eta_out and layer acceleration exteriors are padding. Mean transport ghosts
    written by the parent directional exchange are defined; untouched automatic
    transport exteriors are not history. CS averages retain restored south ghosts.
    Invalid loop schedules propagate NaN to every numerical output.
    """
    if type(find_etaav) is not bool:
        raise TypeError("find_etaav must be static boolean metadata")
    surface = (*pbce.shape[:-3], *pbce.shape[-2:])
    for x in (eta_in, prepared["eta_PF"], loop["eta"], loop["eta_wtd"],
              *(loop[n] for n in ("ubtav", "vbtav", "uhbtav", "vhbtav"))):
        if x.shape != surface or x.dtype != pbce.dtype or x.device != pbce.device:
            raise ValueError("Postloop surface buffers differ")
    if find_etaav:
        x = loop["eta_sum"]
        if x.shape != surface or x.dtype != pbce.dtype or x.device != pbce.device:
            raise ValueError("Postloop eta_sum buffer differs")
    valid = loop["schedule_valid"]
    if dgeo_de.shape != pbce.shape[:-3] or dgeo_de.dtype != pbce.dtype or dgeo_de.device != pbce.device or \
            valid.shape != dgeo_de.shape or valid.dtype != torch.bool or valid.device != pbce.device:
        raise ValueError("Postloop batch controls differ")
    physical = (..., slice(4,-4), slice(4,-4))
    anomaly = dgeo_de[...,None,None]*(.5*(loop["eta"][physical]+eta_in[physical])-prepared["eta_PF"][physical])
    anomaly = tripolar_scalar_halos(pad(anomaly, (4,4,4,4)), halo=4)
    result = {"e_anom": anomaly, "eta_out": pad(loop["eta_wtd"][physical]*1., (4,4,4,4))}
    if find_etaav:
        result["etaav"] = tripolar_scalar_halos(pad(loop["eta_sum"][physical]*1., (4,4,4,4)), halo=4)
    for u, v in (("ubtav", "vbtav"), ("uhbtav", "vhbtav")):
        result[u], result[v] = tripolar_vector_halos(loop[u], loop[v], halo=4)
    result.update(barotropic_layer_accel(pbce, prepared, anomaly, loop["u_accel_bt"], loop["v_accel_bt"],
        static, dt, vel_underflow))
    return {**qualify(valid, result), "schedule_valid": valid}


def first_barotropic_projection(*args, startup, controls, capacity=128, **reset_controls):
    """Compose the raw first predictor through all selected btstep outputs."""
    prefix = first_barotropic_timeloop(*args, startup=startup, controls=controls, capacity=capacity, **reset_controls)
    static = initialize_barotropic_static(args[1], reset_controls["coriolis_scale"])
    result = barotropic_projection(prefix["barotropic_loop"], prefix["barotropic_preparation"],
        prefix["predictor"]["pbce"], static, prefix["barotropic_setup"]["eta"],
        prefix["barotropic_setup"]["dgeo_de"], args[9], controls["vel_underflow"])
    return {**prefix, "barotropic_projection": result}
