"""Selected parent handoff before diabatic evolution.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM.F90:936-939 and 1548-1570. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch


def store_preadvection_history(clocks):
    """Record the original pre-dynamics storage flag without host reads.

    The diagnostic thickness copy is outside this numerical cut. The flag is
    live parent history, initially false and retained across dynamics calls.
    """
    flag=clocks["preadv_h_stored"];time=clocks["t_dyn_rel_adv"]
    if flag.dtype!=torch.bool or flag.shape!=time.shape or flag.device!=time.device:
        raise ValueError("Pre-advection flag differs from parent clock allocation")
    return {**clocks,"preadv_h_stored":flag | (time==0.)}


def finish_tracer_handoff(previous,*,diabatic_halo=0,spv_avg=None,diabatic_first=False):
    """Complete the selected no-extra-exchange Boussinesq parent handoff.

    Constructor metadata must select absent SpV_avg, diabatic_halo=0 and
    DIABATIC_FIRST=False. Other branches require their original numerical
    operations and are rejected, never treated as this selected no-op.
    Preserve all live allocations and clear only preadv_h_stored. Reject false
    schedule_valid outside numerics before invoking the thermodynamic step.
    """
    if type(diabatic_halo) is not int or diabatic_halo!=0 or spv_avg is not None or \
            type(diabatic_first) is not bool or diabatic_first:
        raise NotImplementedError("Unselected tracer halo or derived thermodynamics branch")
    live=previous["tracer_synchronization"];clocks=live["clocks"]
    flag=clocks["preadv_h_stored"];valid=live["schedule_valid"]
    if flag.dtype!=torch.bool or flag.shape!=valid.shape or flag.device!=valid.device:
        raise ValueError("Tracer handoff flag differs from parent schedule allocation")
    clocks={**clocks,"preadv_h_stored":torch.where(valid,torch.zeros_like(flag),flag)}
    return {**previous,"tracer_handoff":{**live,"clocks":clocks,"SpV_avg":None,"diabatic_halo":0}}
