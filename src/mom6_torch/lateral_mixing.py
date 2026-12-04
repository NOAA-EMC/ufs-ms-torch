"""Selected first-cycle lateral mixing from restored state and raw controls.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_thickness_diffuse.F90:thickness_diffuse_init and MOM.F90 first dynamics
prefix. See SOURCE_NOTICE.md.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .diffusion import diffuse_with_stored_slopes
from .halo import tripolar_scalar_halos
from .meke_initialization import initialize_meke
from .varmix import calculate_varmix_resolution
from .varmix_initialization import initialize_varmix


DEFAULTS = {"KHTH": 0., "KHTH_MIN": 0., "KHTH_MAX": 0., "KHTH_MAX_CFL": .8,
            "KHTH_SLOPE_MAX": .01, "KD_SMOOTH": 1e-6}
NAMES = {"KHTH": "Khth", "KHTH_MIN": "Khth_Min", "KHTH_MAX": "Khth_Max",
         "KHTH_MAX_CFL": "max_Khth_CFL", "KHTH_SLOPE_MAX": "slope_max", "KD_SMOOTH": "kappa_smooth"}
SETTINGS = {"initialized": True, "thickness_diffuse": True, "read_khth": False,
            "MEKE_GEOMETRIC": False, "full_depth_khth_min": False,
            "use_GME_thickness_diffuse": False, "detangle_interfaces": False,
            "use_FGNV_streamfn": False, "use_stanley_gm": False, "GM_src_alt": False,
            "use_GM_work_bug": False, "Use_KH_in_MEKE": False}


def initialize_thickness_diffusion(grid, floating_controls=None):
    """Selected numerical constructor from physical-unit scalar parameters.

    The caller selects THICKNESSDIFFUSE=True, USE_MEKE=True, no Visbeck,
    interface-height diffusion, EBT/SQG, file Kh, FGNV, GME or detangling.
    Identity length/time/height units and Boussinesq H match initialization.py.
    Supply matching scalar FP64 overrides; negative CFL clamps to zero as in
    the source. Require positive CFL and slope_max for the active consumer.
    KD_SMOOTH uses the live m2_s_to_HZ_T conversion. Inactive allocation,
    host diagnostics and diagnostic-only work arrays are not constructed.
    """
    floating_controls = {} if floating_controls is None else floating_controls
    if set(floating_controls)-set(DEFAULTS):
        raise NotImplementedError("Unselected thickness diffusion constructor control")
    anchor = grid["m2_s_to_HZ_T"]
    values = {name: floating_controls.get(name, torch.full_like(anchor, value))
              for name, value in DEFAULTS.items()}
    if any(value.ndim != 0 or value.dtype != MODEL_DTYPE or value.device != anchor.device
           for value in (anchor, *values.values())):
        raise ValueError("Thickness diffusion controls require matching scalar FP64 tensors")
    controls = {NAMES[name]: value for name, value in values.items()}
    controls["max_Khth_CFL"] = torch.clamp_min(values["KHTH_MAX_CFL"], 0.)
    controls["kappa_smooth"] = values["KD_SMOOTH"]*anchor
    controls.update({name: torch.zeros_like(anchor) for name in ("Khth_Slope_Cff", "Kh_eta_bg", "Kh_eta_vel")})
    return {"controls": controls, "settings": dict(SETTINGS)}


def initialize_lateral_mixing(grid, restored, varmix_controls, meke_controls, diffusion_controls=None,
                             *, varmix_parameters=None, meke_parameters=None, halo=4, gm_source=True):
    """Construct selected VarMix/MEKE/diffusion state.

    Supply the output of target grid/coordinate and registered restart setup.
    Floating constructor inputs use physical units; static options follow the
    existing constructor APIs. MEKE's pending-equilibrium flag stays intact.
    This cut does not initialize dynamics, forcing, clocks or diagnostics.
    """
    nk = restored["values"]["h"].shape[-3]
    return {"varmix": initialize_varmix(grid, varmix_controls, varmix_parameters, nk=nk, halo=halo),
            "meke": initialize_meke(grid, restored, meke_controls, meke_parameters, halo=halo, gm_source=gm_source),
            "diffusion": initialize_thickness_diffusion(grid, diffusion_controls)}


def first_thickness_diffusion(h, temperature, salinity, grid, state, dynamics_dt, tracer_dt,
                             *, surface_pressure=None, halo=4):
    """First selected cycle: resolution, slopes, GM, transport writes and halo.

    Require the initial t_dyn_rel_adv=0 boundary, DIABATIC_FIRST=False,
    THICKNESSDIFFUSE_FIRST=True and no interface filter/stochastic EOS/SKEB.
    Supply restored FP64 layer/y/x h/T/S and initialized lateral-mixing state.
    The source allocates initial uhtr/vhtr as zero; this first-call API does so
    internally. It does not reset or implement a later tracer cycle scheduler.
    Both dynamics_dt and tracer_dt remain live scalar tensors. Preserve source
    MEKE history and VarMix slope/SN fields, then exchange h with PPM width3.
    Derivatives of every producer are not claimed; this is not a full RK2 step.
    A state that carries "transports" (uhtr, vhtr) is inside a thermodynamic cycle that spans coupling
    intervals (t_dyn_rel_adv > 0): only the resolution function runs (MOM.F90:812-822); slopes, GM and
    the h exchange wait for the next cycle start (MOM.F90:1246-1260), and the transports carry on.
    """
    if halo != 4 or h.ndim < 3:
        raise ValueError("The selected first diffusion call requires layer state and halo=4")
    if state["diffusion"]["settings"] != SETTINGS:
        raise NotImplementedError("Unselected first diffusion constructor settings")
    varmix = calculate_varmix_resolution(h, temperature, salinity, grid, state["varmix"], halo=halo)
    if "transports" in state:
        carried = state["transports"]
        return {"h": h, "uhtr": carried["uhtr"], "vhtr": carried["vhtr"],
                "state": {n: x for n, x in {**state, "varmix": varmix}.items() if n != "transports"},
                "diagnostics": {}}
    vc, vf = varmix["controls"], varmix["fields"]
    mc, mf = state["meke"]["controls"], state["meke"]["fields"]
    dc = state["diffusion"]["controls"]
    result = diffuse_with_stored_slopes(h, temperature, salinity, torch.zeros_like(h), torch.zeros_like(h), grid,
        dynamics_dt, tracer_dt, vc["kappa_smooth"], dc["kappa_smooth"], vc["Visbeck_S_max"], dc["slope_max"],
        mf["Kh"], vf["Res_fn_u"], vf["Res_fn_v"], dc["Khth"], mc["KhTh_fac"], dc["Khth_Min"],
        dc["Khth_Max"], dc["max_Khth_CFL"], mf["GM_src"], surface_pressure=surface_pressure,
        slope_x=vf["slope_x"], slope_y=vf["slope_y"], meke_rd=mf["Rd_dx_h"], varmix_rd=vf["Rd_dx_h"], halo=halo)
    varmix = {**varmix, "fields": {**vf, **{name: result[name] for name in ("slope_x", "slope_y", "SN_u", "SN_v")}}}
    gm = result["MEKE_GM_src"] if state["meke"]["settings"].get("gm_src_allocated", True) else mf["GM_src"]
    meke = {**state["meke"], "fields": {**mf, "GM_src": gm, "Rd_dx_h": result["MEKE_Rd"]}}
    return {"h": tripolar_scalar_halos(result["h"], halo=halo, width=3),
            "uhtr": result["uhtr"], "vhtr": result["vhtr"],
            "state": {**state, "varmix": varmix, "meke": meke},
            "diagnostics": {name: value for name, value in result.items() if name not in ("h", "uhtr", "vhtr")}}
