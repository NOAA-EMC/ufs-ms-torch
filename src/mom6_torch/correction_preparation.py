"""Selected split-RK2 corrector mass source and FROM_BT_CONT refresh.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:823-889 and MOM_barotropic.F90:5432-5485.
See SOURCE_NOTICE.md. Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .barotropic import barotropic_layer_weights
from .constrained_continuity import _replace, first_constrained_continuity
from .first_continuity import barotropic_mass_correction


def advance_correction_preparation(prefix, grid, *, begw=0., halo=4):
    """Increment the live mass correction, then refresh continuity weights.

    Select BEGW=0, FROM_BT_CONT, synchronous updates and no OBC. The first
    btstep can limit eta_cor; consume that live field, not first continuity's
    earlier correction. Use corrected hp and the projected eta_pred. Preserve
    exterior correction/weight history. No mass-source halo exchange occurs.
    The selected branch retains first pressure outputs unchanged. Averaging
    registration has no numerical effect with the selected inactive diagnostics.
    End before horizontal viscosity, Coriolis/advection and second btstep.
    """
    if type(begw) not in (int, float) or begw != 0. or halo != 4:
        raise NotImplementedError("Correction preparation selects static BEGW=0 and halo=4")
    h = prefix["prefix"]["physical"]["h"]
    corrected = prefix["constrained_continuity"]
    old = prefix["barotropic_preparation"]["eta_cor"]
    delta = barotropic_mass_correction(corrected["hp"], prefix["barotropic_projection"]["eta_out"],
        grid, old, halo=halo)
    ny,nx = h.shape[-2:]
    physical = (halo,ny-halo,halo,nx-halo)
    p = (...,slice(halo,-halo),slice(halo,-halo))
    eta_cor = _replace(old,old[p]+delta[p],physical)
    weights = barotropic_layer_weights(h,grid,corrected["BT_cont"]["h_u"],corrected["BT_cont"]["h_v"],halo=halo)
    output = {"eta_cor":eta_cor}
    for name,bounds in (("frhatu",(halo,ny-halo,halo-1,nx-halo)),
                        ("frhatv",(halo-1,ny-halo,halo,nx-halo))):
        previous = prefix["continuity"]["weights"][name]
        if previous.shape != h.shape or previous.dtype != h.dtype or previous.device != h.device:
            raise ValueError("Correction weight history differs from thickness")
        y0,y1,x0,x1 = bounds
        output[name] = _replace(previous,weights[name][...,y0:y1,x0:x1],bounds)
    valid = corrected["schedule_valid"]
    output = {n:torch.where(valid[(...,)+(None,)*(value.ndim-valid.ndim)],value,
        value.new_full((), float("nan"))) for n,value in output.items()}
    return {**prefix,"correction_preparation":{**output,"schedule_valid":valid}}


def first_correction_preparation(*args,startup,controls,be,implicit_controls,ntrunc,
                                capacity=128,begw=0.,release=False,**reset_controls):
    """Compose from raw inputs."""
    prefix = first_constrained_continuity(*args,startup=startup,controls=controls,be=be,
        implicit_controls=implicit_controls,ntrunc=ntrunc,capacity=capacity,release=release,**reset_controls)
    return advance_correction_preparation(prefix,args[1],begw=begw)
