"""Selected MOM6 Coriolis/advection and historical split-RK2 restart branch.

Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .halo import tripolar_scalar_halos, tripolar_vector_halos
from .regions import primal_region


@primal_region
def coriolis_advection(u, v, h, uh, vh, grid, halo=4):
    """SADOURNY75_ENSTRO, KE_ARAKAWA, free slip, BOUND_CORIOLIS=True.

    Inputs have (..., layer, y, x) axes including nonsymmetric global halos.
    Exchange input halos before this call. No OBC or Stokes vortex force applies.
    Thickness and transports use physical MKS units, not scaled model H units.
    Return physical accelerations with zero allocation values outside that region.
    """
    if h.ndim < 3 or any(a.shape != h.shape or a.dtype != h.dtype or a.device != h.device
                         for a in (u, v, uh, vh)):
        raise ValueError("Coriolis inputs must have matching layer/y/x tensors")
    if h.shape[-2:] != grid["areaT"].shape[-2:] or h.shape[-3] != grid["Rlay"].shape[0] or halo < 2:
        raise ValueError("Coriolis inputs differ from the selected grid")
    metric_names = ("areaT", "mask2dT", "dyCv", "dxCu", "mask2dBu", "IareaBu", "CoriolisBu",
                    "IdxCu", "IdyCv", "areaCu", "areaCv", "IareaT", "OBCmaskCu", "OBCmaskCv")
    if any(grid[name].dtype != h.dtype or grid[name].device != h.device or grid[name].shape[-2:] != h.shape[-2:]
           for name in metric_names):
        raise ValueError("Coriolis metrics differ from the state")
    # Insert the independent layer axis after any leading grid batch axes.
    grid = {**grid, **{name: grid[name].unsqueeze(-3) for name in metric_names}}
    ny, nx = h.shape[-2]-2*halo, h.shape[-1]-2*halo

    def qpoint(a, dy=0, dx=0):
        return a[..., halo-1+dy:halo+ny+1+dy, halo-1+dx:halo+nx+1+dx]

    area_h = grid["mask2dT"]*grid["areaT"]
    area_q = (qpoint(area_h)+qpoint(area_h, 1, 1)) + (qpoint(area_h, 0, 1)+qpoint(area_h, 1, 0))
    volume = area_h*h
    harea_u = .5*(qpoint(volume)+qpoint(volume, 0, 1))
    harea_un = .5*(qpoint(volume, 1, 0)+qpoint(volume, 1, 1))
    harea_v = .5*(qpoint(volume)+qpoint(volume, 1, 0))
    harea_ve = .5*(qpoint(volume, 0, 1)+qpoint(volume, 1, 1))
    volume_q = (harea_u+harea_un)+(harea_v+harea_ve)
    # Volume-sized temporaries are released after their last use to bound peak memory.
    del volume, harea_u, harea_un, harea_v, harea_ve
    dvdx = qpoint(v, 0, 1)*qpoint(grid["dyCv"], 0, 1)-qpoint(v)*qpoint(grid["dyCv"])
    dudy = qpoint(u, 1, 0)*qpoint(grid["dxCu"], 1, 0)-qpoint(u)*qpoint(grid["dxCu"])
    relative_vorticity = qpoint(grid["mask2dBu"])*(dvdx-dudy)*qpoint(grid["IareaBu"])
    del dvdx, dudy
    absolute_vorticity = qpoint(grid["CoriolisBu"])+relative_vorticity
    del relative_vorticity
    # Cancel the common model-H unit scale before differentiation.
    subroundoff_m = 1e-20*torch.maximum(grid["Angstrom_m"], torch.full_like(grid["Angstrom_m"], 1e-17))
    inverse_h = area_q/(volume_q+subroundoff_m*(1e-4)**2)
    del volume_q
    q = absolute_vorticity*inverse_h
    del inverse_h

    def physical(a, dy=0, dx=0):
        return a[..., halo+dy:halo+ny+dy, halo+dx:halo+nx+dx]

    def corner(a, dy=0, dx=0):
        return a[..., 1+dy:ny+1+dy, 1+dx:nx+1+dx]

    idx, idy = physical(grid["IdxCu"]), physical(grid["IdyCv"])

    # The native build compiles real MIN/MAX to fminnm/fmaxnm (arm64 gfortran), which order -0 below +0:
    # at equal values MIN returns the operand with the sign bit and MAX the one without. Dry faces expose
    # it once gradKE no longer subtracts a nonzero KEx there (NOAA-EMC/MOM6 a5da88f87).
    def lower(a, b):
        return torch.where((a < b) | ((a == b) & torch.signbit(a)), a, b)

    def upper(a, b):
        return torch.where((a > b) | ((a == b) & ~torch.signbit(a)), a, b)

    def bound(value, neighbors):
        low, high = neighbors[0], neighbors[0]
        for neighbor in neighbors[1:]:
            low = lower(low, neighbor)
            high = upper(high, neighbor)
        return upper(lower(value, high), low)

    # Bound each component before forming the other's neighbor products.
    ca_u = .125*(idx*(corner(q)+corner(q, -1, 0)))*(
        (physical(vh, 0, 1)+physical(vh))+(physical(vh, -1, 0)+physical(vh, -1, 1)))
    fv = (corner(absolute_vorticity)*physical(v, 0, 1), corner(absolute_vorticity)*physical(v),
          corner(absolute_vorticity, -1, 0)*physical(v, -1, 1),
          corner(absolute_vorticity, -1, 0)*physical(v, -1, 0))
    ca_u = bound(ca_u, fv)
    del fv
    ca_v = -.125*(idy*(corner(q, 0, -1)+corner(q)))*(
        (physical(uh, 0, -1)+physical(uh, 1, -1))+(physical(uh)+physical(uh, 1, 0)))
    fu = (-corner(absolute_vorticity)*physical(u, 1, 0), -corner(absolute_vorticity)*physical(u),
          -corner(absolute_vorticity, 0, -1)*physical(u, 1, -1),
          -corner(absolute_vorticity, 0, -1)*physical(u, 0, -1))
    ca_v = bound(ca_v, fu)
    del fu, q, absolute_vorticity

    def kepoint(a, dy=0, dx=0):
        return a[..., halo+dy:halo+ny+1+dy, halo+dx:halo+nx+1+dx]

    u0, uw, v0, vs = kepoint(u), kepoint(u, 0, -1), kepoint(v), kepoint(v, -1, 0)
    ke = ((kepoint(grid["areaCu"])*(u0*u0)+kepoint(grid["areaCu"], 0, -1)*(uw*uw))+
          (kepoint(grid["areaCv"])*(v0*v0)+kepoint(grid["areaCv"], -1, 0)*(vs*vs)))*.25*kepoint(grid["IareaT"])
    # gradKE multiplies by IdxCu_OBCmask = OBCmaskCu*IdxCu (MOM_grid.F90:428; NOAA-EMC/MOM6 a5da88f87),
    # zero at masked faces, so CAu/CAv there keep the Coriolis term alone.
    kex = (ke[..., :ny, 1:]-ke[..., :ny, :nx])*(physical(grid["OBCmaskCu"])*idx)
    key = (ke[..., 1:, :nx]-ke[..., :ny, :nx])*(physical(grid["OBCmaskCv"])*idy)
    return {"CAu": pad(ca_u-kex, (halo, halo, halo, halo)),
            "CAv": pad(ca_v-key, (halo, halo, halo, halo))}


def initialize_rk2_history(restored, grid, halo=4):
    """Selected historical restart cut, not full initialize_dyn_split_RK2.

    Require restored u2/v2. Reuse a complete CAu/CAv pair, otherwise read the
    independent historical h2/uh/vh. Missing history needs unported continuity.
    Unit scales are identity apart from the live Boussinesq thickness scale.
    Final predictor and averaged-velocity exchanges have width two.
    """
    flags, values = restored["initialized"], restored["values"]
    if not all(flags[name] for name in ("u2", "v2")):
        raise NotImplementedError("Missing averaged velocities require the preceding velocity initialization")
    result = {name: values[name] for name in ("u2", "v2")}
    if all(flags[name] for name in ("CAu", "CAv")):
        result.update({name: values[name] for name in ("CAu", "CAv")})
        # Stored CA skips restoration of h_av; register_restarts_dyn_split_RK2
        # leaves its Angstrom_H allocation until constrained continuity writes it.
        result["h2"] = torch.ones_like(values["h"])*grid["Angstrom_H"]
    else:
        history = restored["pending_rk2"]
        if any(name not in history for name in ("h2", "uh", "vh")):
            raise NotImplementedError("Missing RK2 history requires the native continuity fallback")
        shape = values["h"].shape[:-2]+(values["h"].shape[-2]-2*halo, values["h"].shape[-1]-2*halo)
        if any(a.shape != shape or a.dtype != values["h"].dtype or a.device != values["h"].device
               for a in history.values()):
            raise ValueError("Historical restart tensors differ from restored state")
        h2 = pad(history["h2"], (halo, halo, halo, halo))
        physical = pad(torch.ones_like(history["h2"], dtype=torch.bool), (halo, halo, halo, halo))
        h2 = tripolar_scalar_halos(torch.where(physical, h2, grid["Angstrom_m"]), halo=halo)
        uh, vh = (pad(history[name], (halo, halo, halo, halo)) for name in ("uh", "vh"))
        u2, v2 = tripolar_vector_halos(result["u2"], result["v2"], halo=halo, width=2)
        uh, vh = tripolar_vector_halos(uh, vh, halo=halo, width=2)
        inverse_units = 1.0/grid["H_to_MKS"]
        result.update(u2=u2, v2=v2, h2=h2*inverse_units, uh=uh*inverse_units, vh=vh*inverse_units)
        result.update(coriolis_advection(u2, v2, h2, uh, vh, grid, halo=halo))
    result["u2"], result["v2"] = tripolar_vector_halos(result["u2"], result["v2"], halo=halo, width=2)
    result["CAu"], result["CAv"] = tripolar_vector_halos(result["CAu"], result["CAv"], halo=halo, width=2)
    return result
