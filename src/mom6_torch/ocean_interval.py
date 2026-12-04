"""One selected coupling interval (one thermodynamic step), using live tensor owners throughout.

MOM.F90, split RK2 and legacy diabatic/ALE at db16644c. See SOURCE_NOTICE.md.
Raw-file decoding and selected-branch validation belong to the host boundary.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch

from .halo import tripolar_scalar_halos

from .bbl_tke import advance_bbl_tke
from .dynamics_continuation import first_two_dynamics,initialize_dynamics_cycle,continuation_inputs
from .forcing_history import derive_forcing
from .frazil import advance_first_frazil,reset_frazil_history
from .legacy_diabatic import advance_legacy_preparation
from .legacy_diffusivity import advance_legacy_diffusivity
from .legacy_interval import advance_legacy_interval
from .mechanical_forcing import CONTROL_NAMES,import_mechanical_forcing
from .ocean_ale import advance_ocean_ale
from .ocean_stocks import ocean_stocks
from .ocean_surface import finish_ocean_interval
from .surface_waves import update_surface_waves
from .thermodynamic_forcing import forcing_accumulate,import_thermodynamic_forcing
from .tracer_advection import advance_tracer_advection
from .tracer_diffusion import advance_tracer_diffusion,synchronize_tracers
from .tracer_handoff import finish_tracer_handoff


def _restart_carry(previous):
    """Dynamics owners that the final restart registry reads, without their histories."""
    history=previous["final_continuity"];barotropic=previous["corrector_barotropic"]
    meke=previous["dynamics_completion"]["meke"]["fields"]
    return {"mechanical":previous["mechanical"],"restratification_state":previous["restratification"]["state"],
        "etaav":barotropic["etaav"],"sfc":barotropic["eta"],"DTBT":previous["barotropic_reset"]["dtbt"],
        "u2":history["u_av"],"v2":history["v_av"],**{n:history[n] for n in ("CAu","CAv")},
        **{n:previous["corrector_acceleration"][n] for n in ("diffu","diffv")},
        **{n:barotropic[n] for n in ("ubtav","vbtav")},"MEKE":meke["MEKE"],"MEKE_Kh":meke["Kh"],"cycle":previous["cycle"]}


def _later_prefix(prefix):
    """The first-dynamics prefix owners that tracer diffusion and BBL production read."""
    return {"bottom":prefix["bottom"],"mixing":{"varmix":prefix["mixing"]["varmix"]}}


def advance_ocean_thermodynamics(previous,grid,constructor,*,column_rows=32,ale_column_rows=None,observe=None,carry=None,
                                 imported=None):
    """Consume synchronized tracers through legacy diabatic/ALE and surface export.

    Constructor values come from raw files or the existing tensor constructors,
    never native intermediate state. observe(boundary, *live_arguments) runs at
    each checked boundary before its history is released; each later stage
    receives only the top-level owners it reads. The selected schedule resets
    frazil and heat at cycle entry and takes two 900-second dynamics calls
    before this step. ale_column_rows (default column_rows) tiles ALE alone: ALE reads no host data, so a
    smaller tile costs launches only, and its intersection work arrays scale with the tile.
    Tiling does not change the values.
    imported, at the end of a spanning thermodynamic cycle, is the cycle's accumulated import (_cycle_forcing);
    this interval then imports nothing more.
    """
    c=constructor;observe=observe or (lambda *a:None)
    # A one-element holder lets this call release the caller's state.
    previous=previous.pop() if isinstance(previous,list) else previous
    carry=_restart_carry(previous) if carry is None else carry
    handed=finish_tracer_handoff(previous)
    observe("tracer_handoff",previous,handed)
    handed={"tracer_handoff":handed["tracer_handoff"],"prefix":_later_prefix(handed["prefix"])};previous=None
    bottom=advance_bbl_tke(handed,grid,c["bbl_controls"])
    observe("bbl_tke",handed,bottom);handed=None
    bottom={"bbl_tke":bottom["bbl_tke"]}
    plane=torch.zeros_like(bottom["bbl_tke"]["h"][...,0,:,:])
    flag=torch.zeros(plane.shape[:-2],dtype=torch.bool,device=plane.device)
    history=reset_frazil_history(plane,flag,torch.ones_like(flag))
    frozen=advance_first_frazil(bottom,grid,c["frazil_controls"],history)
    # The frazil observer reads the held surface pressure from the mechanical owner.
    observe("first_frazil",{**bottom,"mechanical":carry["mechanical"]},frozen,history);bottom=None
    frozen={"first_frazil":frozen["first_frazil"]}
    mechanical=carry["mechanical"]["fields"]
    thermal=import_thermodynamic_forcing(c["boundary"],
        {n:mechanical[n] for n in ("ustar","tau_mag","omega_w2x")},grid,c["forcing"],c["runoff"],
        c["controls"]["dt"],c["geothermal"]["C_p"]) if imported is None else imported
    # mom_ocean_model_nuopc.F90:633 sets the gustless fields that ePBL reads after the import.
    thermal,_=derive_forcing(thermal,mechanical,grid,grid["Rho0"])
    optics={**c["optics"],"shortwave":{n:thermal["fields"][n][...,4:-4,4:-4] for n in
        ("sw","sw_vis_dir","sw_vis_dif","sw_nir_dir","sw_nir_dif")}}
    prepared=advance_legacy_preparation(frozen,grid,c["geothermal"],c["heat"],plane,optics)
    prepared={"legacy_preparation":prepared["legacy_preparation"]};frozen=None
    diffusivity=advance_legacy_diffusivity(prepared,grid,c["controls"],thermal["fields"]["p_surf"],
        c["tidal"],c["viscosity"],thermal,column_rows=column_rows,options=c.get("diffusivity_options"))
    observe("legacy_diffusivity",diffusivity,thermal);prepared=None
    diffusivity={"legacy_diffusivity":diffusivity["legacy_diffusivity"]}
    # Without waves (USE_WAVES=False) Update_Stokes_Drift does not run and ePBL has no Langmuir term.
    waves=None if c["waves"] is None else update_surface_waves(mechanical,c["waves"])
    held={**c["held"],"h_ML":carry["restratification_state"]["h_ML"]}
    mixed=advance_legacy_interval(diffusivity,grid,thermal,waves,c["boundary_controls"],c["epbl_controls"],
        c["frazil_controls"],held,c["minimum_salinity"],c["epbl_prandtl"],column_rows=column_rows,
        epbl_options=c.get("epbl_options"),
        surface_pressure=carry["mechanical"]["fields"]["p_surf"] if c.get("p_surf_in_EOS",False) else None)
    diffusivity=thermal=None
    a=c["ale"]
    remapped=advance_ocean_ale(mixed["legacy_interval"],grid,a["coordinate_resolution"],a["target_density"],
        a["max_interface_depths"],a["max_layer_thickness"],a["h_neglect"],
        column_rows=column_rows if ale_column_rows is None else ale_column_rows,
        old_velocity_widths=c.get("remap_uv_old_alg",True),
        pressure_controls={n:a[n] for n in ("reference_pressure","compressibility_fraction")}
            if "compressibility_fraction" in a else None)
    mixed=None
    final=finish_ocean_interval(remapped,grid,carry["etaav"],c["dt"],c["controls"]["dt"],
        carry["cycle"],c["held_ssh"],mechanical["p_surf_SSH"],c["surface_controls"])
    # The reference stocks come from Ocean_stock_pe, which sums on_PE_only (mom_ocean_model_nuopc.F90:1142-1155).
    return {"ocean_interval":_restart_owners(final,grid,c,carry)}


def _restart_owners(final,grid,c,carry):
    """Stocks and the restart registry owners of a finished interval."""
    final["stocks"]=ocean_stocks(final,grid,c["geothermal"]["C_p"],on_pe_only=True)
    final["restart"]={**{n:final[n] for n in ("h","Temp","Salt","u","v","frazil")},
        "ave_ssh":final["ave_ssh_ibc"],"First_direction":final["clocks"]["first_dir_restart"],
        **{n:carry[n] for n in ("sfc","DTBT","u2","v2","CAu","CAv","diffu","diffv","ubtav","vbtav","MEKE","MEKE_Kh")},
        **{n:final["viscosity"][n] for n in ("Kd_shear","Kv_shear","MLD","h_ML")},
        "SFC_BFLX":final["viscosity"]["sfc_buoy_flx"]}
    # MOM.F90:4069 registers tv%p_surf, which the dynamics set to forces%p_surf (MOM.F90:764).
    if c.get("p_surf_in_EOS",False):final["restart"]["p_surf_EOS"]=carry["mechanical"]["fields"]["p_surf"]
    # MOM_mixed_layer_restrat.F90:2038 registers the filtered MLD only for active restratification.
    if carry["restratification_state"]["active"]:
        final["restart"]["MLD_MLE_filtered"]=carry["restratification_state"]["MLD_filtered"]
    return final


def _cycle_forcing(initial_args,c,cycle,coupling_dt):
    """update_ocean_model's import inside a thermodynamic cycle that spans coupling intervals.

    mom_ocean_model_nuopc.F90:586-627: the cycle's first interval converts its fluxes directly with
    copy_common_forcing_fields; a later one converts into flux_tmp, then forcing_accumulate and
    copy_back_forcing_fields. Each import's dt_buoy_accum is the coupling interval. Returns the accumulated
    fluxes and the copied-back ustar plane (None in the first interval), which MLE reads.
    set_derived_forcing_fields (N:607) runs on the cycle's last fluxes, in advance_ocean_thermodynamics: each
    earlier call's gustless fields are overwritten there and enter no other accumulated plane.
    """
    grid,forcing=initial_args[1],initial_args[6]
    mechanical=import_mechanical_forcing(initial_args[5],grid,{n:forcing["controls"][n] for n in CONTROL_NAMES},
        rigid_sea_ice=forcing["settings"]["rigid_sea_ice"])
    m=mechanical["fields"];first=cycle["fluxes"] is None
    imported=import_thermodynamic_forcing(c["boundary"],{n:m[n] for n in ("ustar","tau_mag","omega_w2x")},grid,
        c["forcing"],c["runoff"],coupling_dt,c["geothermal"]["C_p"],copy_common=first)
    if first:return imported,None
    fluxes,forces=forcing_accumulate(imported,mechanical,cycle["fluxes"])
    return fluxes,forces["fields"]["ustar"]


def _finish_dynamics_interval(previous,grid,c,carry):
    """Export after a dynamics-only interval of a spanning cycle (MOM.F90:1092-1116, extract_surface_state).

    Layer T/S wait for the cycle's tracer step; frazil was reset at the interval start (MOM.F90:801-810);
    Hml, visc MLD/h_ML/sfc_buoy_flx and the shear coefficients keep their last diabatic values. The clocks run on.
    """
    live=previous["dynamics_completion"];held=c["held"]
    viscosity={**c["viscosity"],**{n:held[n] for n in ("MLD","sfc_buoy_flx")},
        "h_ML":carry["restratification_state"]["h_ML"]}
    state={**{n:live[n] for n in ("h","Temp","Salt","u","v","clocks")},"frazil":torch.zeros_like(live["h"][...,0,:,:]),
        **{n:held[n] for n in ("BLD","TempxPmE","salt_deficit")},"viscosity":viscosity}
    final=finish_ocean_interval(state,grid,carry["etaav"],c["dt"],c["controls"]["dt"],carry["cycle"],c["held_ssh"],
        carry["mechanical"]["fields"]["p_surf_SSH"],c["surface_controls"],synchronized=False)
    return _restart_owners(final,grid,c,carry)


def advance_ocean_interval(*initial_args,dynamics,tracers,thermodynamics,column_rows=32,ale_column_rows=None,
                           observe=None,retain_continuation=False,cycle=None):
    """Run the single selected tensor path from constructed raw initial conditions.

    initial_args are the checked first-dynamics numerical constructor arguments.
    No forcing, physics, solver or remapping library outside PyTorch runs here.
    The caller validates the fixed selected schedule and branch configuration.
    observe(boundary, *live_arguments) receives each checked boundary before
    its history is released; the result keeps only the completed interval.
    cycle selects the separate schedule in which one thermodynamic step spans coupling intervals
    (THERMO_SPANS_COUPLING with DT_THERM = DT_TRACER_ADVECT = intervals x coupling interval):
    {"intervals": k, "position": p in 1..k, "fluxes": the accumulated import of the cycle's earlier intervals}.
    Intervals p < k run the dynamics only (GM and slopes at p = 1 with the cycle's tracer step) and export;
    interval k advects over the whole cycle and runs the thermodynamics once with the averaged forcing.
    cycle=None selects the one-step-per-interval schedule.
    """
    steps=dynamics.get("steps",2);span={};last=True
    if cycle is not None:
        imported,copied=_cycle_forcing(initial_args,thermodynamics,cycle,initial_args[9]*steps)
        span=dict(cycle_steps=(cycle["position"]-1)*steps,**({} if copied is None else {"copied_ustar":copied}))
        last=cycle["position"]==cycle["intervals"]
        retain_continuation=retain_continuation or not last
    previous=first_two_dynamics(*initial_args,cycle=initialize_dynamics_cycle(initial_args[0]["h"]),
        release_history=not retain_continuation,keep_continuation=retain_continuation,cycle_end=last,**dynamics,**span)
    continuation=continuation_inputs(previous) if retain_continuation else None
    if retain_continuation:
        continuation["ntrunc"]=previous["corrector_velocity"]["ntrunc"]
        continuation["dtbt"]=previous["barotropic_reset"]["dtbt"]
    carry=_restart_carry(previous)
    if not last:
        result={"ocean_interval":_finish_dynamics_interval(previous,initial_args[1],thermodynamics,carry),
            "continuation":continuation,"thermodynamic_cycle":{**cycle,"fluxes":imported}}
        prefix=continuation["prefix"]
        prefix["mixing"]={**prefix["mixing"],"transports":{n:prefix[n] for n in ("uhtr","vhtr")}}
        return result
    previous={"dynamics_completion":previous["dynamics_completion"],"prefix":_later_prefix(previous["prefix"])}
    under=tracers["under"]
    advected=advance_tracer_advection(previous,initial_args[1],temperature_underflow=under["Temperature"],
        salinity_underflow=under["Salinity"],steps=steps*(1 if cycle is None else cycle["intervals"]),dt=initial_args[9],
        stencil=tracers.get("stencil",2));previous=None
    diffused=synchronize_tracers(advance_tracer_diffusion(advected,initial_args[1],tracers["controls"],capacity=8,
        temperature_underflow=under["Temperature"],salinity_underflow=under["Salinity"],
        settings=tracers.get("settings"),neutral=tracers.get("neutral"),
        # With USE_PSURF_IN_EOS tv%p_surf is the exchanged forces%p_surf (MOM.F90:764, MOM_tracer_hor_diff.F90:490).
        p_surf=tripolar_scalar_halos(carry["mechanical"]["fields"]["p_surf"])
            if thermodynamics.get("p_surf_in_EOS",False) and tracers.get("neutral") is not None else None));advected=None
    if observe is not None:observe("tracer_diffusion",diffused)
    holder=[{"tracer_synchronization":diffused["tracer_synchronization"],"prefix":diffused["prefix"]}];diffused=None
    result=advance_ocean_thermodynamics(holder,initial_args[1],thermodynamics,column_rows=column_rows,
        ale_column_rows=ale_column_rows,observe=observe,carry=carry,imported=None if cycle is None else imported)
    if retain_continuation:
        final=result["ocean_interval"]
        continuation["prefix"]={**continuation["prefix"],
            "physical":{n:final[n] for n in ("h","Temp","Salt","u","v")},"bottom":final["bottom"]}
        continuation["friction"]={**continuation["friction"],"shear":final["viscosity"]["Kv_shear"]}
        continuation["restratification_history"]={**continuation["restratification_history"],
            "h_ML":final["viscosity"]["h_ML"]}
        continuation["clocks"]=final["clocks"]
        result["continuation"]=continuation
    if cycle is not None:result["thermodynamic_cycle"]={**cycle,"fluxes":None}
    return result


def continue_ocean_interval(previous,*initial_args,dynamics,tracers,thermodynamics,
                            column_rows=32,ale_column_rows=None,observe=None,retain_continuation=False):
    """Advance the next coupling cycle from live owners, without a restart restore.

    The host supplies forcing and its time-dependent constructors for this cycle.
    Stored dynamics, mixing and thermodynamic histories remain live tensors.
    previous may be a one-element holder: the call then releases the earlier interval's result, so only the
    owners this interval reads stay live while it runs.
    After an interval of a spanning thermodynamic cycle, the next interval takes the next cycle position.
    """
    previous=previous.pop() if isinstance(previous,list) else previous
    cycle=previous.get("thermodynamic_cycle")
    # After a cycle end the held DTBT is a set_dtbt value; a restart DTBT is held only inside the first cycle.
    ended=cycle is None or cycle["position"]==cycle["intervals"]
    if cycle is not None:
        cycle={**cycle,"position":1} if cycle["position"]==cycle["intervals"] else {**cycle,"position":cycle["position"]+1}
    seed=previous["continuation"];final=previous["ocean_interval"]
    args=list(initial_args)
    args[0]=seed["prefix"]["physical"]
    args[2]=seed["prefix"]["mixing"];args[3]=seed["prefix"]["bottom"]
    args[4]=seed["state"];args[7]=seed["friction"];args[8]=seed["continuity"]
    dynamics={**dynamics,"startup":seed["barotropic_startup"],"clocks":seed["clocks"],
        "restratification":seed["restratification_history"],"ntrunc":seed["ntrunc"],"held_dtbt":seed["dtbt"],
        **({"held_capacity":None} if ended else {})}
    thermal={**thermodynamics,"viscosity":final["viscosity"],"held_ssh":final["ave_ssh_ibc"],
        "held":{n:final[n] if n in ("TempxPmE","salt_deficit","BLD") else final["viscosity"][n]
            for n in ("TempxPmE","salt_deficit","BLD","MLD","h_ML","sfc_buoy_flx")}}
    previous=seed=final=None
    return advance_ocean_interval(*args,dynamics=dynamics,tracers=tracers,thermodynamics=thermal,
        column_rows=column_rows,ale_column_rows=ale_column_rows,observe=observe,retain_continuation=retain_continuation,
        cycle=cycle)
