"""Selected first MEKE update and dynamics-parent clocks.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM.F90:1477-1504 and startup clock initialization. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .meke import step_meke
from .mixed_layer_restratification import first_restratification
from .tracer_handoff import store_preadvection_history


CLOCKS = ("t_dyn_rel_adv", "t_dyn_rel_thermo", "t_dyn_rel_diag")
VISC = {"kv_bbl_u": "Kv_bbl_u", "kv_bbl_v": "Kv_bbl_v",
        "bbl_thick_u": "bbl_thick_u", "bbl_thick_v": "bbl_thick_v"}


def initialize_dynamics_clocks(h, first_dir_restart, *, first_direction):
    """Initialize source clocks; retain independently restored direction history.

    Decode the categorical first_direction outside numerical execution. Supply
    original first_dir_restart, including the source fallback if not restored.
    Initialization does not infer clock continuation from a restart timestamp.
    """
    if type(first_direction) is not int or first_direction not in (0, 1):
        raise ValueError("Dynamics completion requires the selected static direction")
    if h.ndim < 3 or h.dtype != MODEL_DTYPE or first_dir_restart.shape != h.shape[:-3] or \
            first_dir_restart.dtype != h.dtype or first_dir_restart.device != h.device:
        raise ValueError("Dynamics clock history differs from FP64 layer state")
    zero = torch.zeros_like(first_dir_restart)
    return {**{n: zero.clone() for n in CLOCKS}, "first_dir_restart": first_dir_restart,
        "n_dyn_steps_in_adv": torch.zeros_like(first_dir_restart, dtype=torch.int64),
        "preadv_h_stored": torch.zeros_like(first_dir_restart, dtype=torch.bool),
        "first_direction": first_direction}


def advance_dynamics_clocks(clocks, dt, valid):
    """Preserve the selected nonalternating, particle-free parent update.

    The near-zero thermodynamic reset uses the original strict inequality.
    No classical derivative is claimed at its reset boundary. Invalid tensor
    schedules produce NaN elapsed times and do not advance the integer counter.
    """
    history = clocks["first_dir_restart"]
    if type(clocks["first_direction"]) is not int or clocks["first_direction"] not in (0, 1):
        raise ValueError("Dynamics clock direction must remain static zero or one")
    if dt.ndim != 0 or dt.dtype != MODEL_DTYPE or dt.device != history.device or \
            valid.shape != history.shape or valid.dtype != torch.bool or valid.device != history.device:
        raise ValueError("Dynamics clock interval/schedule metadata differs")
    for n in (*CLOCKS, "first_dir_restart", "n_dyn_steps_in_adv"):
        x = clocks[n]
        dtype = torch.int64 if n == "n_dyn_steps_in_adv" else MODEL_DTYPE
        if x.shape != history.shape or x.dtype != dtype or x.device != history.device:
            raise ValueError("Dynamics clock/counter allocations differ")
    times = {n: clocks[n]+dt for n in CLOCKS}
    times["t_dyn_rel_thermo"] = torch.where(times["t_dyn_rel_thermo"].abs() < 1e-6*dt,
        torch.zeros_like(times["t_dyn_rel_thermo"]), times["t_dyn_rel_thermo"])
    times = {n: torch.where(valid, x, x.new_full((), float("nan"))) for n, x in times.items()}
    counter = torch.where(valid, clocks["n_dyn_steps_in_adv"]+1, clocks["n_dyn_steps_in_adv"])
    return {**clocks, **times, "n_dyn_steps_in_adv": counter}


def advance_dynamics_completion(prefix, grid, dt, clocks):
    """Bind MEKE to live post-restratification h and source producer history.

    Select zero MEKE advection, restored energy, MEKE_IN_DYNAMICS=True,
    ALTERNATE_FIRST_DIRECTION=False and no particles. Validate source-selected
    controls outside numerics. Retain GM/Rd history and all unchanged carries.
    Earlier prefix dictionaries are historical checkpoints, not current state.
    """
    live = prefix["restratification"]
    initial = prefix["prefix"]
    mixing = initial["mixing"]
    if not mixing["meke"]["settings"]["meke_in_dynamics"] or \
            prefix["continuity"]["first_direction"] != clocks["first_direction"]:
        raise NotImplementedError("Unselected MEKE placement or inconsistent dynamics direction")
    drag = {n: initial["bottom"]["fields"][source] for n, source in VISC.items()}
    meke = step_meke(live["h"], mixing["varmix"]["fields"]["SN_u"],
        mixing["varmix"]["fields"]["SN_v"], drag, grid, mixing["meke"], dt)
    valid = live["schedule_valid"]
    def qualify(x):
        return torch.where(valid[(...,)+(None,)*(x.ndim-valid.ndim)], x,
            x.new_full((), float("nan")))
    meke = {**meke, "fields": {n: qualify(x) if n in ("MEKE", "Kh") else x
        for n, x in meke["fields"].items()}}
    out = {n: live[n] for n in ("h", "uhtr", "vhtr")}
    out.update({n: prefix["corrector_velocity"][n] for n in ("u", "v")})
    out.update({n: initial["physical"][n] for n in ("Temp", "Salt")})
    out.update(meke=meke, clocks=advance_dynamics_clocks(clocks, dt, valid), schedule_valid=valid)
    return {**prefix, "dynamics_completion": out}


def first_dynamics_completion(*args, clocks, **kwargs):
    """Compose the raw prefix through MEKE and the first parent clock update."""
    clocks = store_preadvection_history(clocks)
    prefix = first_restratification(*args, **kwargs)
    return advance_dynamics_completion(prefix, args[1], args[9], clocks)
