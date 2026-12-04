"""Source-ordered legacy set_diffusivity consumer of live geothermal state.

Sources: MOM6 MOM_set_diffusivity.F90 (set_diffusivity), as called from MOM_diabatic_driver.F90.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .diapycnal import after_shear,check_options,rayleigh_mixing_energy
from .kappa_shear import calculate_kappa_shear,CONTROL_FIELDS
from .legacy_diabatic import _replace_physical


def advance_legacy_diffusivity(previous, grid, controls, pressure, tidal, viscosity, thermal, *, column_rows=32,
                               options=None):
    """Advance the actual legacy owner through complete selected diffusivity.

    options are the static diapycnal BBL selections (diapycnal.OPTIONS).

    Supply constructor/file-produced physical tidal buffers and padded held
    viscosity allocations. No Fortran state enters this runtime. Column tiles
    bound temporary storage; all columns retain their source arithmetic.
    This boundary ends before boundary forcing and energetic_PBL.
    """
    if type(column_rows) is not int or column_rows<1:
        raise ValueError("Diffusivity column_rows must be a positive static integer")
    check_options(options,tidal is not None)
    live=previous["legacy_preparation"]
    if live["SpV_avg"] is not None or live["diabatic_halo"]!=0:
        raise NotImplementedError("Unselected legacy diffusivity volume/halo path")
    def physical(x):return x[...,4:-4,4:-4]
    h=physical(live["h"]);temperature=physical(live["Temp"]);salinity=physical(live["Salt"])
    bottom=live["bottom"]["fields"];energy=rayleigh_mixing_energy(live["u"],live["v"],
        bottom["Ray_u"],bottom["Ray_v"],grid,controls["BBL_EFFIC"])
    ny=h.shape[-2];pieces={}
    for start in range(0,ny,column_rows):
        end=min(start+column_rows,ny)
        def rows(x):return x[...,start:end,:]
        ks=calculate_kappa_shear(rows(h),rows(live["u_h"]),rows(live["v_h"]),rows(temperature),rows(salinity),
            rows(physical(pressure)),rows(physical(grid["mask2dT"])),grid["Coriolis2Bu"][...,start:end+8,:],
            {n:controls[n] for n in CONTROL_FIELDS},site=start)
        bbl={"ustar_BBL":rows(physical(bottom["ustar_bbl"])),
            "BBL_meanKE_loss":rows(physical(bottom["BBL_meanKE_loss"]))}
        bbl.update({n:rows(physical(thermal["fields"][n])) for n in ("ustar_tidal","BBL_tidal_dis")})
        bbl.update(CoriolisBu=grid["CoriolisBu"][...,start:end+8,:],rayleigh_energy=rows(energy))
        out=after_shear(rows(h),rows(temperature),rows(salinity),rows(physical(pressure)),
            rows(physical(grid["mask2dT"])),rows(physical(grid["geoLatT"])),ks,
            None if tidal is None else {n:rows(x) for n,x in tidal.items()},bbl,controls,options)
        for n,value in {**ks,**out}.items():pieces.setdefault(n,[]).append(value)
    physical_out={n:torch.cat(values,-2) for n,values in pieces.items()}
    held={**viscosity,**{n:_replace_physical(viscosity[n],physical_out[n],4)
        for n in ("Kd_shear","TKE_turb","Kv_shear")}}
    shape=held["Kd_shear"]
    if viscosity.get("Kv_slow") is not None:
        held["Kv_slow"]=_replace_physical(torch.zeros_like(shape)+controls["KV"],physical_out["Kv_slow"],4)
    diffusivity={**physical_out,"Kd_int":_replace_physical(torch.zeros_like(shape)+controls["KD"],physical_out["Kd_int"],4)}
    return {**previous,"legacy_diffusivity":{**live,"viscosity":held,"diffusivity":diffusivity}}
