"""Selected full-dt split-RK2 momentum correction and implicit exchanges.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_dynamics_split_RK2.F90:964-1046. See SOURCE_NOTICE.md.
Runtime numerics use PyTorch tensors only.
Translated from MOM6 (Apache-2.0) with modifications.
"""


from .constrained_continuity import _replace
from .qualify import qualify
from .corrector_barotropic import first_corrector_barotropic
from .halo import tripolar_vector_halos
from .implicit_velocity import implicit_velocity
from .vertical_friction import vertical_friction


def advance_corrector_velocity(prefix, grid, forcing, dt, controls, *, halo_width=3):
    """Correct original instantaneous momentum, then solve at full dt.

    Select nonsymmetric Boussinesq, synchronous passes, FPMIX=False,
    no OBC/shelves/direct stress/Stokes or acceleration diagnostics.
    Use live corrected accelerations, original h and first implicit history.
    Carry its ntrunc; regenerate coefficients and full-dt remnants.
    Complete three-cell scalar-pair remnant and vector velocity passes.
    Copy original h into the two-cell extended h_av rectangle, retaining
    incoming h_av exteriors. End before final continuity. All prior stage
    dictionaries remain historical. AD excludes coefficient/limiter switches.
    """
    if halo_width != 3:
        raise NotImplementedError("Selected corrector requires continuity stencil 3")
    physical = prefix["prefix"]["physical"]
    first = prefix["implicit_velocity"]
    friction = prefix["friction"]
    barotropic = prefix["corrector_barotropic"]
    acceleration = prefix["corrector_acceleration"]
    h = physical["h"]
    ny, nx = h.shape[-2:]
    bounds = (4, ny-4, 4, nx-4)
    p = (..., slice(4,-4), slice(4,-4))
    previous_h_av = prefix["constrained_continuity"]["h_av"]
    if previous_h_av.shape != h.shape or previous_h_av.dtype != h.dtype or previous_h_av.device != h.device:
        raise ValueError("Corrector mean-thickness history differs from h")
    updated = {axis:_replace(physical[axis], grid["mask2dC"+axis][p].unsqueeze(-3)*
        (physical[axis][p]+dt*(acceleration[axis+"_bc_accel"][p]+
            barotropic["accel_layer_"+axis][p])), bounds) for axis in ("u","v")}
    viscosity = {**prefix["prefix"]["bottom"]["fields"], "Kv_shear":friction["shear"]}
    fields = vertical_friction(h, updated["u"], updated["v"], grid, viscosity,
        friction["controls"], dt, first["coefficients"])
    output = implicit_velocity(updated["u"], updated["v"], h, grid, forcing, fields,
        viscosity, dt, controls, first["ntrunc"], reporting=(True,True))
    fields["visc_rem_u"],fields["visc_rem_v"] = tripolar_vector_halos(
        fields["visc_rem_u"], fields["visc_rem_v"], width=halo_width, scalar_pair=True)
    output["u"],output["v"] = tripolar_vector_halos(output["u"], output["v"], width=halo_width)
    mean_bounds = (2, ny-2, 2, nx-2)
    output["h_av"] = _replace(previous_h_av, h[...,2:-2,2:-2], mean_bounds)
    valid = barotropic["schedule_valid"] & first["schedule_valid"]
    output = qualify(valid, output)
    return {**prefix, "corrector_velocity":{**output,
        "coefficients":qualify(valid, fields), "schedule_valid":valid}}


def first_corrector_velocity(*args, startup, controls, be, implicit_controls, ntrunc,
                            viscosity_controls, capacity=128, begw=0., release=False, **reset_controls):
    """Compose frozen raw inputs through completed full-dt corrector passes."""
    prefix = first_corrector_barotropic(*args, startup=startup, controls=controls, be=be,
        implicit_controls=implicit_controls, ntrunc=ntrunc, viscosity_controls=viscosity_controls,
        capacity=capacity, begw=begw, release=release, **reset_controls)
    if release:
        # The second-call seed still reads correction_preparation and barotropic_startup.
        prefix = {n: x for n, x in prefix.items() if n not in ("barotropic_projection", "predictor",
            "corrector_barotropic_setup", "corrector_barotropic_preparation", "corrector_barotropic_loop")}
    return advance_corrector_velocity(prefix, args[1], prefix["mechanical"]["fields"], args[9], implicit_controls)
