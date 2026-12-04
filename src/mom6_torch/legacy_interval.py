"""Selected legacy boundary forcing, ePBL, Eulerian mixing and second frazil.

MOM_diabatic_driver db16644c. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from torch.nn.functional import pad

from .boundary_fluxes import apply_boundary_fluxes
from .energetic_pbl import energetic_pbl
from .frazil import make_frazil
from .halo import tripolar_scalar_halos
from .legacy_diabatic import find_uv_at_h,_replace_physical
from .legacy_mixing import entrainment,augment_epbl,adjust_salt,tridiag_ts_eulerian
from .vertical_initialization import shear_startup_halos


def advance_legacy_interval(previous,grid,thermal,waves,boundary_controls,epbl_controls,
        frazil_controls,held,minimum_salinity,epbl_prandtl,*,column_rows=32,epbl_options=None,surface_pressure=None):
    """Consume the live diffusivity owner through the second make_frazil.

    Supply held TempxPmE, salt_deficit, BLD, MLD, h_ML and sfc_buoy_flx
    from the actual raw constructors/restores. Wave state comes from the
    forcing producer; it is None without Langmuir turbulence (static
    epbl_options, energetic_pbl.OPTIONS). surface_pressure is tv%p_surf with
    USE_PSURF_IN_EOS (MOM_diabatic_aux.F90:902,1296), else None. All controls are tensors. This selected path
    has two active T/S tracers, no passive column functions, no boundary
    tracer ALE mixing, no sponge, no increments and no stochastic tendencies.
    This does not execute the subsequent ALE regrid/remap or surface export.
    """
    if type(column_rows) is not int or column_rows<1:
        raise ValueError("Legacy column_rows must be a positive static integer")
    live=previous["legacy_diffusivity"];h=live["h"];ny=h.shape[-2]-8
    physical=lambda x:x[...,4:-4,4:-4]
    c=epbl_controls;dt=boundary_controls["duration"]
    initial_ent=entrainment(physical(h),physical(live["diffusivity"]["Kd_int"]),
        c["H_to_Z"],c["dZ_subroundoff"],dt)
    state_pieces={};thermal_pieces={};epbl_pieces={}
    for start in range(0,ny,column_rows):
        end=min(start+column_rows,ny)
        tile=lambda x:x[...,start:end+8,:]
        rows=lambda x:x[...,start:end,:]
        fields={n:tile(x) for n,x in thermal["fields"].items()}
        tiled_thermal={**thermal,"fields":fields}
        optical=live["optics"]
        bands=pad(rows(optical["bands"]),(4,4,4,4))
        # Pad the opacity planes, then broadcast them over the layers as a view (no layer copies).
        opacity=pad(rows(optical["opacity"]),(4,4,4,4)).unsqueeze(-3).expand(
            *optical["opacity"].shape[:-2],h.shape[-3],end-start+8,h.shape[-1])
        updated,forced=apply_boundary_fluxes(tile(h),tile(live["Temp"]),tile(live["Salt"]),
            tiled_thermal,bands,opacity,tile(grid["mask2dT"]),None if surface_pressure is None else tile(surface_pressure),
            tile(held["TempxPmE"]),torch.zeros_like(tile(h)),torch.zeros_like(tile(h)),boundary_controls)
        interpolated=find_uv_at_h(tile(live["u"]),tile(live["v"]),forced["h"],
            {n:tile(grid[n]) for n in ("areaCu","areaCv","IareaT")},c["H_subroundoff"])
        epbl=energetic_pbl(forced["h"],forced["temperature"],forced["salinity"],
            interpolated["u_h"],interpolated["v_h"],physical(forced["dSV_dT"]),physical(forced["dSV_dS"]),
            forced["cTKE"],forced["SkinBuoyFlux"],tile(grid["mask2dT"]),tile(grid["CoriolisBu"]),updated,
            None if waves is None else
            {**waves,"fields":{**waves["fields"],**{n:tile(waves["fields"][n]) for n in ("STKx0","STKy0")}}},c,dt,
            options=epbl_options)
        aug=augment_epbl(physical(forced["h"]),rows(initial_ent),rows(physical(live["diffusivity"]["Kd_int"])),
            rows(physical(live["viscosity"]["Kd_shear"])),rows(physical(live["viscosity"]["Kv_shear"])),
            epbl["Kd_ePBL"],c["H_to_Z"],c["dZ_subroundoff"],dt,epbl_prandtl)
        salt,deficit=adjust_salt(physical(forced["h"]),physical(forced["salinity"]),physical(tile(grid["mask2dT"])),
            rows(physical(held["salt_deficit"])),minimum_salinity,c["H_to_RZ"],grid["Angstrom_H"])
        t,s=tridiag_ts_eulerian(physical(forced["h"]),aug["ent"],physical(forced["temperature"]),salt,c["H_subroundoff"])
        state=dict(h=physical(forced["h"]),Temp=t,Salt=s,salt_deficit=deficit,TempxPmE=physical(forced["TempxPmE"]),
            MLD=epbl["MLD"],h_ML=c["Z_to_H"]*epbl["MLD"],sfc_buoy_flx=physical(forced["SkinBuoyFlux"]),
            **aug)
        for n,x in state.items():state_pieces.setdefault(n,[]).append(x)
        for n,x in updated["fields"].items():thermal_pieces.setdefault(n,[]).append(physical(x))
        for n,x in epbl.items():epbl_pieces.setdefault(n,[]).append(x)
    state={n:torch.cat(x,-2) for n,x in state_pieces.items()}
    thermal={**thermal,"fields":{n:_replace_physical(thermal["fields"][n],torch.cat(x,-2),4) for n,x in thermal_pieces.items()}}
    viscosity={**live["viscosity"],"Kv_shear":shear_startup_halos(
        _replace_physical(live["viscosity"]["Kv_shear"],state["Kv_shear"],4))}
    bld=_replace_physical(held["BLD"],state["MLD"],4)
    for n in ("MLD","h_ML","sfc_buoy_flx"):
        owner=bld if n=="MLD" else torch.zeros_like(held[n]) if n=="sfc_buoy_flx" else held[n]
        value=_replace_physical(owner,state[n],4)
        viscosity[n]=tripolar_scalar_halos(value,halo=4,width=1)
    # The public MLD getter writes physical cells only before these exchanges.
    output={**live,**{n:_replace_physical(live[n],state[n],4) for n in ("h","Temp","Salt")},
        **{n:_replace_physical(held[n],state[n],4) for n in ("salt_deficit","TempxPmE")},
        "BLD":bld,"viscosity":viscosity,"thermal":thermal,"epbl":{n:torch.cat(x,-2) for n,x in epbl_pieces.items()},
        "ent":state["ent"],"diffusivity":{**live["diffusivity"],
            "Kd_int":_replace_physical(live["diffusivity"]["Kd_int"],state["Kd_int"],4)}}
    frozen=make_frazil(output["h"],output["Temp"],output["Salt"],live["frazil"],grid["mask2dT"],frazil_controls)
    return {**previous,"legacy_interval":{**output,**frozen}}
