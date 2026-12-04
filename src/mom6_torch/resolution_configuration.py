"""Selected raw-grid resolution allocations from original VarMix_init.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_lateral_mixing_coeffs.F90:1914-2055. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE


METRICS=("dxT","dyT","dxBu","dyBu","dxCu","dyCu","dxCv","dyCv",
         "IdxCv","IdyCu","CoriolisBu","Coriolis2Bu")
FIELDS=tuple(name+"_"+point for point in ("h","q","u","v") for name in ("f2_dx2","beta_dx2"))
ZERO_FIELDS=("cg1","Rd_dx_h","Res_fn_h","Res_fn_q","Res_fn_u","Res_fn_v")


def initialize_resolution_metrics(grid, very_small_frequency, *, halo=4, gill_equatorial_ld=True):
    """Return eight metric planes and six initial zero resolution allocations.

    Supply exchanged FP64 nonsymmetric (...,y,x) grid fields and a positive
    scalar frequency in model inverse-time units. Select resolution scaling
    and Rd/dx allocation. This is not complete VarMix_init or wave-speed work.
    No classical derivative at a zero beta norm or frequency-floor tie is claimed.
    """
    value=grid["dxT"]
    if not isinstance(halo,int) or isinstance(halo,bool) or halo<2 or value.ndim<2:
        raise ValueError("Resolution metrics need plane fields and a static halo of at least two")
    if not isinstance(gill_equatorial_ld,bool): raise TypeError("Gill convention must be a static boolean")
    if min(value.shape[-2:])<=2*halo: raise ValueError("Resolution grid is empty")
    if value.dtype!=MODEL_DTYPE: raise TypeError("Resolution metrics require float64")
    for name in METRICS:
        other=grid[name]
        if other.shape!=value.shape or other.dtype!=value.dtype or other.device!=value.device:
            raise ValueError("Resolution grid allocations differ")
    if very_small_frequency.ndim!=0 or very_small_frequency.dtype!=value.dtype or very_small_frequency.device!=value.device:
        raise ValueError("Resolution frequency requires a matching scalar tensor")
    ny,nx=value.shape[-2:];result={name:torch.zeros_like(value) for name in ZERO_FIELDS}
    for point in ("h","q","u","v"):
        y0=halo-1 if point in ("h","q","v") else halo
        x0=halo-1 if point in ("h","q","u") else halo
        y1=ny-halo+1 if point=="h" else ny-halo
        x1=nx-halo+1 if point=="h" else nx-halo

        def at(name,dy=0,dx=0): return grid[name][...,y0+dy:y1+dy,x0+dx:x1+dx]
        def xgrad(dy=0,dx=0):
            return ((at("CoriolisBu",dy,dx)-at("CoriolisBu",dy,dx-1))*at("IdxCv",dy,dx)).square()
        def ygrad(dy=0,dx=0):
            return ((at("CoriolisBu",dy,dx)-at("CoriolisBu",dy-1,dx))*at("IdyCu",dy,dx)).square()

        if point=="h":
            metric=at("dxT").square()+at("dyT").square()
            f2=.25*((at("Coriolis2Bu")+at("Coriolis2Bu",-1,-1))+
                     (at("Coriolis2Bu",0,-1)+at("Coriolis2Bu",-1,0)))
            norm=.5*((xgrad()+xgrad(-1,0))+(ygrad()+ygrad(0,-1)))
        elif point=="q":
            metric=at("dxBu").square()+at("dyBu").square();f2=at("Coriolis2Bu")
            norm=.5*((xgrad()+xgrad(0,1))+(ygrad()+ygrad(1,0)))
        elif point=="u":
            metric=at("dxCu").square()+at("dyCu").square()
            f2=.5*(at("Coriolis2Bu")+at("Coriolis2Bu",-1,0))
            norm=ygrad()+.25*((xgrad(-1,0)+xgrad(0,1))+(xgrad(-1,1)+xgrad()))
        else:
            metric=at("dxCv").square()+at("dyCv").square()
            f2=.5*(at("Coriolis2Bu")+at("Coriolis2Bu",0,-1))
            norm=xgrad()+.25*((ygrad()+ygrad(1,-1))+(ygrad(1,0)+ygrad(0,-1)))
        active=norm>0.
        root=torch.where(active,torch.sqrt(torch.where(active,norm,torch.ones_like(norm))),torch.zeros_like(norm))
        f2_field=torch.zeros_like(value);beta_field=torch.zeros_like(value)
        f2_field[...,y0:y1,x0:x1]=metric*torch.maximum(f2,very_small_frequency.square())
        beta_field[...,y0:y1,x0:x1]=(2. if gill_equatorial_ld else 1.)*metric*root
        result["f2_dx2_"+point]=f2_field;result["beta_dx2_"+point]=beta_field
    return result
