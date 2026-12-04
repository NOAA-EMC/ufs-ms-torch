"""Selected SSH closure and NUOPC A-grid ocean surface export.

MOM.F90 and mom_ocean_model_nuopc.F90 at db16644c. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .frazil import freezing_point
from .halo import tripolar_vector_halos
from .ocean_ale import _replace_region
from .regions import apply,primal_region


class _SurfaceMean(torch.autograd.Function):
    """Source-ordered mean with anomaly-weighted thickness derivatives."""

    generate_vmap_rule = True

    @staticmethod
    def weights(h, mixed_depth, minimum):
        depth = torch.zeros_like(h[...,0,:,:]);weights = []
        for k in range(h.shape[-3]):
            layer = h[...,k,:,:]
            dh = torch.where(depth+layer < mixed_depth,layer,
                torch.where(depth < mixed_depth,mixed_depth-depth,torch.zeros_like(depth)))
            weights.append(dh);depth = depth+dh
        thin = depth < minimum
        missing = torch.where(thin,minimum-depth,torch.zeros_like(depth))
        effective = torch.stack([weights[0]+missing,*weights[1:]],-3)
        return effective,1./torch.where(thin,minimum,depth)

    @staticmethod
    def forward(h, q, mixed_depth, minimum):
        depth = torch.zeros_like(h[...,0,:,:]);total = torch.zeros_like(depth)
        for k in range(h.shape[-3]):
            layer = h[...,k,:,:]
            dh = torch.where(depth+layer < mixed_depth,layer,
                torch.where(depth < mixed_depth,mixed_depth-depth,torch.zeros_like(depth)))
            total = total+dh*q[...,k,:,:];depth = depth+dh
        thin = depth < minimum
        inverse = 1./torch.where(thin,minimum,depth)
        missing = torch.where(thin,minimum-depth,torch.zeros_like(depth))
        return (total+missing*q[...,0,:,:])*inverse

    @staticmethod
    def setup_context(ctx,inputs,output):
        ctx.save_for_backward(*inputs);ctx.save_for_forward(*inputs)

    @staticmethod
    def coefficients(h,q,mixed_depth,minimum):
        weights,inverse = _SurfaceMean.weights(h,mixed_depth,minimum)
        anomaly = q-q[...,0:1,:,:]
        total = torch.zeros_like(q[...,0,:,:])
        for k in range(h.shape[-3]):total = total+weights[...,k,:,:]*anomaly[...,k,:,:]
        mean_anomaly = total*inverse
        return weights*inverse.unsqueeze(-3),(anomaly-mean_anomaly.unsqueeze(-3))*inverse.unsqueeze(-3)

    @staticmethod
    def backward(ctx,gradient):
        h,q,mixed_depth,minimum = ctx.saved_tensors
        cq,cw = _SurfaceMean.coefficients(h,q,mixed_depth,minimum)
        depth = torch.zeros_like(h[...,0,:,:]);branches = []
        for k in range(h.shape[-3]):
            layer = h[...,k,:,:]
            full = depth+layer < mixed_depth
            partial = (~full)&(depth < mixed_depth)
            branches.append((full,partial))
            depth = depth+torch.where(full,layer,
                torch.where(partial,mixed_depth-depth,torch.zeros_like(depth)))
        gw = gradient.unsqueeze(-3)*cw
        thin = depth < minimum
        gd = torch.where(thin,-gw[...,0,:,:],torch.zeros_like(depth))
        gn = torch.where(thin,gw[...,0,:,:],torch.zeros_like(depth))
        gm = torch.zeros_like(depth);gh = []
        for k in reversed(range(h.shape[-3])):
            full,partial = branches[k]
            seed = gw[...,k,:,:]+gd
            gh.append(torch.where(full,seed,torch.zeros_like(seed)))
            part = torch.where(partial,seed,torch.zeros_like(seed))
            gm = gm+part;gd = gd-part
        return torch.stack(gh[::-1],-3),gradient.unsqueeze(-3)*cq, \
            gm.sum_to_size(mixed_depth.shape),gn.sum_to_size(minimum.shape)

    @staticmethod
    def jvp(ctx,h_dot,q_dot,mixed_dot,minimum_dot):
        h,q,mixed_depth,minimum = ctx.saved_tensors
        cq,cw = _SurfaceMean.coefficients(h,q,mixed_depth,minimum)
        depth = torch.zeros_like(h[...,0,:,:]);depth_dot = torch.zeros_like(depth)
        weights_dot = []
        for k in range(h.shape[-3]):
            layer = h[...,k,:,:]
            full = depth+layer < mixed_depth
            partial = (~full)&(depth < mixed_depth)
            dh = torch.where(full,layer,
                torch.where(partial,mixed_depth-depth,torch.zeros_like(depth)))
            dh_dot = torch.where(full,h_dot[...,k,:,:],
                torch.where(partial,mixed_dot-depth_dot,torch.zeros_like(depth)))
            weights_dot.append(dh_dot)
            depth = depth+dh;depth_dot = depth_dot+dh_dot
        missing_dot = torch.where(depth < minimum,minimum_dot-depth_dot,torch.zeros_like(depth))
        w_dot = torch.stack([weights_dot[0]+missing_dot,*weights_dot[1:]],-3)
        result = torch.zeros_like(q[...,0,:,:])
        for k in range(h.shape[-3]):
            result = result+cq[...,k,:,:]*q_dot[...,k,:,:]+cw[...,k,:,:]*w_dot[...,k,:,:]
        return result


torch.compiler.allow_in_graph(_SurfaceMean)


def extract_ocean_surface(state, grid, sea_level, controls):
    """Extract the selected potential-T/practical-S, A-grid surface state.

    The selected case uses current answers, positive HMIX_SFC_PROP, zero
    HMIX_UV_SFC_PROP, positive HFREEZE, no ice shelves or passive tracers,
    and identity dimensional scaling. Return physical cells only. BLD is
    the diabatic driver's live MOM Hml owner; it is distinct from visc h_ML.
    """
    return _extract({**{n: state[n] for n in ("h", "Temp", "Salt", "u", "v", "frazil", "BLD")},
                     "viscosity": {"h_ML": state["viscosity"]["h_ML"]}},
                    {n: grid[n] for n in ("mask2dT", "areaT")}, sea_level,
                    {n: controls[n] if n != "TFREEZE_FORM" else controls.get(n, "LINEAR") for n in _SURFACE_CONTROLS})


_SURFACE_CONTROLS = ("Hmix", "H_subroundoff", "Hfreeze", "TFREEZE_S0_P0", "DTFREEZE_DS", "DTFREEZE_DP",
                     "H_to_RZ", "C_p", "TFREEZE_FORM")


@primal_region
def _extract(state, grid, sea_level, controls):
    """The extract_ocean_surface numerics as one primal-only region."""
    physical = lambda x: x[..., 4:-4, 4:-4]
    h, temperature, salinity = (physical(state[n]) for n in ("h", "Temp", "Salt"))
    sst = apply(_SurfaceMean,h,temperature,controls["Hmix"],controls["H_subroundoff"])
    sss = apply(_SurfaceMean,h,salinity,controls["Hmix"],controls["H_subroundoff"])
    depth = torch.zeros_like(h[...,0,:,:])
    difference = torch.zeros_like(depth)
    freeze_depth = torch.minimum(controls["Hfreeze"], physical(state["viscosity"]["h_ML"]))
    mass, heat, salt = (torch.zeros_like(depth) for _ in range(3))
    for k in range(h.shape[-3]):
        thickness = h[..., k, :, :]
        dh = torch.where(depth+thickness < freeze_depth, thickness,
                         torch.where(depth < freeze_depth, freeze_depth-depth, torch.zeros_like(depth)))
        depth = depth+dh
        # MOM.F90:4384 extract_surface_state: calculate_TFreeze at zero pressure.
        freezing = freezing_point(salinity[..., k, :, :], controls, controls["TFREEZE_FORM"])
        difference = difference+dh*(temperature[..., k, :, :]-freezing)
        layer_mass = controls["H_to_RZ"]*thickness
        mass = mass+layer_mass
        heat = heat+layer_mass*temperature[..., k, :, :]
        salt = salt+layer_mass*(1.0e-3*salinity[..., k, :, :])
    mask = physical(grid["mask2dT"])
    melt = torch.where(mask > 0.0, controls["C_p"]*controls["H_to_RZ"]*difference, torch.zeros_like(difference))
    # The selected extraction takes layer-one velocities, including west/south
    # stripes. The subsequent cap exchanges the complete C-grid pair.
    u, v = tripolar_vector_halos(state["u"][..., 0, :, :], state["v"][..., 0, :, :], halo=4)
    return {"t_surf": sst+273.15, "s_surf": sss,
            "u_surf": mask*0.5*(physical(u)+u[..., 4:-4, 3:-5]),
            "v_surf": mask*0.5*(physical(v)+v[..., 3:-5, 4:-4]),
            "sea_lev": physical(sea_level), "frazil": physical(state["frazil"]),
            "melt_potential": melt, "area": physical(grid["areaT"]),
            "OBLD": physical(state["BLD"]), "fco2_ocn": torch.zeros_like(depth),
            "ocean_mass": mass, "ocean_heat": heat, "ocean_salt": salt}


def finish_ocean_interval(state, grid, eta_av_bc, dt, duration, cycle, held_ssh,
                          pressure_ssh, controls, *, synchronized=True):
    """Close the selected second dynamics SSH accumulation and thermo clocks.

    Supply the live first-call SSH integral and second-call barotropic eta.
    The selected surface correction uses reference density, limited pressure
    and no interpolation of surface-pressure history. No extra cap pressure
    correction runs. Diagnostic relative time resets at the synchronized state.
    synchronized=False closes a dynamics-only interval of a spanning thermodynamic cycle: the
    clocks keep running (MOM.F90:1083, 1009 do not run) and no thermodynamic time passed.
    """
    p = (..., slice(4,-4), slice(4,-4))
    ssh = grid["H_to_Z"]*eta_av_bc[p]-grid["Z_ref"]
    time = cycle["time_in_cycle"]+dt
    integral = _replace_region(cycle["ssh_rint"], cycle["ssh_rint"][p]+dt*ssh, 4)
    average = integral[p]*(1.0/time)[(...,)+(None,None)]
    corrected = average+pressure_ssh[p]*(1.0/(controls["Rho0"]*controls["gravity"]))
    sea_level = _replace_region(held_ssh, corrected, 4)
    clocks = {**state["clocks"], "t_dyn_rel_thermo": torch.zeros_like(duration),
              "t_dyn_rel_diag": torch.zeros_like(duration)} if synchronized else state["clocks"]
    return {**state, "clocks": clocks, "time_in_thermo_cycle": duration if synchronized else torch.zeros_like(duration),
            "surface_cycle": {"time_in_cycle": time, "ssh_rint": integral},
            "ave_ssh_ibc": sea_level, "surface": extract_ocean_surface(state,grid,sea_level,controls)}
