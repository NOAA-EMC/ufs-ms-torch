"""Selected MANIZZA_05 optics from NOAA-EMC/MOM6 db16644c.

MOM_opacity.F90:set_opacity/opacity_from_chl. See SOURCE_NOTICE.md.
Chlorophyll is horizontally varying and vertically uniform in the selected file path.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

CONTROL_NAMES = ('blue_fraction','opacity_land','opacity_base','opacity_chlorophyll','opacity_power')
SHORTWAVE_NAMES = ('sw','sw_vis_dir','sw_vis_dif','sw_nir_dir','sw_nir_dif')


def manizza_optics(chlorophyll, mask, shortwave, controls):
    """Return three physical opacity/flux bands from supplied chlorophyll and SW.

    Use matching FP64 plane tensors and identity SI units. Supply positive wet
    chlorophyll for classical AD. Land chlorophyll may be unused/negative.
    Controls contain scalar blue_fraction/opacity_land, three opacity_base values,
    and two opacity_chlorophyll/opacity_power values. The fixed third band has
    no chlorophyll dependence. Optional SW pointers use None; metadata selects
    the original visible/NIR pair or total-flux fallback. Preserve the distinct
    source mask tests (>0 for fluxes; >0.5 for chlorophyll opacity).
    File/time interpolation, constructor registration and diagnostic posting
    remain outside this operation. Validate physical ranges outside numerics.
    """
    if set(shortwave)!=set(SHORTWAVE_NAMES) or set(controls)!=set(CONTROL_NAMES):
        raise ValueError('Incomplete selected Manizza inputs/controls')
    if chlorophyll.ndim<2 or mask.shape!=chlorophyll.shape:
        raise ValueError('Chlorophyll and mask planes differ')
    if any(v is not None and v.shape!=chlorophyll.shape for v in shortwave.values()):
        raise ValueError('Shortwave planes differ from chlorophyll')
    shapes={'blue_fraction':(), 'opacity_land':(), 'opacity_base':(3,),
            'opacity_chlorophyll':(2,), 'opacity_power':(2,)}
    if any(v.shape!=shapes[n] for n,v in controls.items()):
        raise ValueError('Manizza controls have unselected shapes')
    values=(chlorophyll,mask,*controls.values(),*(v for v in shortwave.values() if v is not None))
    if any(v.dtype!=MODEL_DTYPE or v.device!=chlorophyll.device for v in values):
        raise TypeError('Manizza optics require matching FP64 tensors')
    zero=torch.zeros_like(chlorophyll)
    if shortwave['sw_vis_dir'] is not None and shortwave['sw_vis_dif'] is not None:
        visible=shortwave['sw_vis_dir']+shortwave['sw_vis_dif']
    elif shortwave['sw'] is not None:visible=.42*shortwave['sw']
    else:visible=zero
    visible=torch.where(mask>0.,visible,zero)
    if shortwave['sw_nir_dir'] is not None and shortwave['sw_nir_dif'] is not None:
        infrared=shortwave['sw_nir_dir']+shortwave['sw_nir_dif']
    elif shortwave['sw'] is not None:infrared=shortwave['sw']-visible
    else:infrared=zero
    infrared=torch.where(mask>0.,infrared,zero)
    blue=controls['blue_fraction']
    bands=torch.stack((blue*visible,(1.-blue)*visible,1.*infrared),-3)
    active=mask>.5
    safe_chlorophyll=torch.where(active,chlorophyll,torch.ones_like(chlorophyll))
    opacity=[]
    for n in range(2):
        value=controls['opacity_base'][n]+controls['opacity_chlorophyll'][n]*safe_chlorophyll**controls['opacity_power'][n]
        opacity.append(torch.where(active,value,controls['opacity_land']))
    opacity.append(torch.where(active,controls['opacity_base'][2],controls['opacity_land']))
    return {'opacity':torch.stack(opacity,-3),'bands':bands}


def uniform_optics(shortwave, nbands, pen_sw_scale, pen_sw_frac, angstrom_z, dz_subroundoff):
    """MOM_opacity.F90:154-195, set_opacity without chlorophyll (VAR_PEN_SW=False, SINGLE_EXP).

    Supply the physical SW planes, the static band count and scalar FP64
    PEN_SW_SCALE/PEN_SW_FRAC with the grid Angstrom_Z and dZ_subroundoff.
    Each band has the uniform opacity 1/max(scale, Angstrom_Z/10, dZ_subroundoff);
    a nonpositive scale puts no shortwave in the penetrating bands.
    """
    if type(nbands) is not int or nbands < 1:
        raise ValueError("Uniform optics need a static positive band count")
    total = shortwave["sw"]
    inverse = 1.0/torch.maximum(torch.maximum(pen_sw_scale, 0.1*angstrom_z), dz_subroundoff)
    inverse_bands = 1.0 if nbands <= 1 else 1.0/float(nbands)
    band = torch.where(pen_sw_scale <= 0.0, torch.zeros_like(total), (pen_sw_frac*inverse_bands)*total)
    return {"opacity": (torch.zeros_like(total)+inverse).unsqueeze(-3).expand(*total.shape[:-2], nbands, *total.shape[-2:]),
            "bands": band.unsqueeze(-3).expand(*total.shape[:-2], nbands, *total.shape[-2:])}
