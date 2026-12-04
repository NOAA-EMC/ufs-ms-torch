"""Pressure-independent LINEAR or MILLERO_78 freezing and original frazil heat history.

NOAA-EMC/MOM6 db16644cb43aefef5495f528474437499db06eb6,
MOM_diabatic_aux.F90:make_frazil and MOM.F90:therm_reset.
See SOURCE_NOTICE.md. No classical derivatives are claimed at branch ties.
Translated from MOM6 (Apache-2.0) with modifications.
"""

import torch
from .precision import MODEL_DTYPE

from .regions import region


CONTROL_FIELDS = ("C_p", "H_to_RZ", "Angstrom_H", "H_subroundoff",
                  "TFREEZE_S0_P0", "DTFREEZE_DS", "DTFREEZE_DP")
FREEZING_FORMS = ("LINEAR", "MILLERO_78")


def freezing_point(salinity, controls, form):
    """calculate_TFreeze at zero pressure (MOM_TFreeze.F90) for a static TFREEZE_FORM.

    LINEAR: (TFREEZE_S0_P0 + DTFREEZE_DS*S) + DTFREEZE_DP*p. MILLERO_78 (MOM_TFreeze.F90:116-135):
    S*(cS1 + (cS3_2*sqrt(max(S,0)) + cS2*S)) + dTFr_dp*p with the source constants. The zero pressure
    is kept as a term, as the source adds it. The square root takes 0 where S <= 0 without a
    derivative singularity there (land cells hold S = 0).
    """
    pressure = torch.zeros_like(salinity)
    if form == "LINEAR":
        return (controls["TFREEZE_S0_P0"]+controls["DTFREEZE_DS"]*salinity)+controls["DTFREEZE_DP"]*pressure
    if form == "MILLERO_78":
        positive = salinity > 0.
        root = torch.where(positive, torch.sqrt(torch.where(positive, salinity, torch.ones_like(salinity))),
                           torch.zeros_like(salinity))
        return salinity*(-0.0575+(1.710523e-3*root+-2.154996e-4*salinity))+-7.75e-8*pressure
    raise NotImplementedError("Unselected freezing-point form: "+str(form))


def reset_frazil_history(frazil, was_reset, reset):
    """Apply the parent's interval-entry reset, including allocated halos.

    Supply a device-local boolean reset per batch member. Dynamics carry the
    returned history unchanged until make_frazil; do not reset at that call.
    """
    if frazil.ndim < 2 or frazil.dtype != MODEL_DTYPE or \
            was_reset.shape != frazil.shape[:-2] or reset.shape != was_reset.shape or \
            was_reset.dtype != torch.bool or reset.dtype != torch.bool or \
            was_reset.device != frazil.device or reset.device != frazil.device:
        raise ValueError("Frazil history/reset allocations differ")
    return dict(frazil=torch.where(reset[..., None, None], torch.zeros_like(frazil), frazil),
                frazil_was_reset=was_reset | reset)


def _replace_rectangle(original, value, edge):
    ny, nx = original.shape[-2:]
    rows = torch.cat((original[..., edge:ny-edge, :edge], value,
                      original[..., edge:ny-edge, nx-edge:]), dim=-1)
    return torch.cat((original[..., :edge, :], rows, original[..., ny-edge:, :]), dim=-2)


def make_frazil(h, temperature, salinity, frazil, mask, controls, *, reclaim=True,
                pressure_dependent=False, freezing_form=None, use_conT_absS=False,
                halo=4, extra_halo=0):
    """Return complete Temp/frazil allocations under selected freezing units.

    Require nonnegative thickness, positive heat conversion, identity EOS
    temperature/salinity/pressure units and potential temperature/practical
    salinity. Surface reclamation deliberately has no wet-mask condition.
    Layer pressure is zero on this selected path. Thin warm layers do not cool.
    Structural choices remain Python metadata; live controls remain tensors.
    """
    if any(type(x) is not bool for x in (reclaim, pressure_dependent, use_conT_absS)):
        raise ValueError("Frazil structural switches require booleans")
    # The form is static configuration; the constructor records it as controls["TFREEZE_FORM"].
    if freezing_form is None:
        freezing_form = controls.get("TFREEZE_FORM", "LINEAR")
    if pressure_dependent or freezing_form not in FREEZING_FORMS or use_conT_absS:
        raise NotImplementedError("Unselected frazil freezing/pressure/conservative-temperature path")
    if type(halo) is not int or type(extra_halo) is not int or halo != 4 or \
            not 0 <= extra_halo <= halo or h.ndim < 3 or h.shape[-3] < 1 or \
            min(h.shape[-2:]) <= 2*halo:
        raise ValueError("Frazil requires layers, halo=4 and a valid extra halo")
    plane = h.shape[:-3] + h.shape[-2:]
    if temperature.shape != h.shape or salinity.shape != h.shape or \
            frazil.shape != plane or mask.shape != plane:
        raise ValueError("Frazil allocation extents differ")
    values = (h, temperature, salinity, frazil, mask, *(controls[n] for n in CONTROL_FIELDS))
    if any(x.dtype != MODEL_DTYPE or x.device != h.device for x in values) or \
            any(controls[n].ndim != 0 for n in CONTROL_FIELDS):
        raise ValueError("Frazil requires matching FP64 allocations and scalar controls")
    out = _make_frazil((reclaim, halo-extra_halo, freezing_form), dict(h=h, temperature=temperature, salinity=salinity,
        frazil=frazil, mask=mask, c={n: controls[n].reshape(1) for n in CONTROL_FIELDS}))
    return dict(**out, frazil_was_reset=torch.zeros(h.shape[:-3], dtype=torch.bool, device=h.device))


@region
def _make_frazil(static, v):
    """Surface reclamation and the descending layer loop of make_frazil."""
    reclaim, edge, form = static
    h, temperature, salinity, frazil, mask, controls = (v[n] for n in ("h", "temperature", "salinity", "frazil", "mask", "c"))
    ny, nx = h.shape[-2:]
    def interior(x): return x[..., edge:ny-edge, edge:nx-edge]
    layer_h, temp, salt = interior(h), interior(temperature), interior(salinity)
    heat = interior(frazil)
    capacity = controls["C_p"]*controls["H_to_RZ"]
    threshold = 10.0*(controls["Angstrom_H"]+controls["H_subroundoff"])
    def freeze(s):
        return freezing_point(s, controls, form)
    surface = temp[..., 0, :, :]
    if reclaim:
        freezing = freeze(salt[..., 0, :, :])
        active = (heat > 0.) & (surface > freezing)
        hc = capacity*layer_h[..., 0, :, :]
        remaining = heat-hc*(surface-freezing)
        exhausted = active & (remaining <= 0.)
        cooling = torch.where(exhausted, heat, torch.zeros_like(heat)) / \
            torch.where(exhausted, hc, torch.ones_like(hc))
        surface = torch.where(active, torch.where(exhausted, surface-cooling, freezing), surface)
        heat = torch.where(active, torch.where(exhausted, torch.zeros_like(heat), remaining), heat)
    accumulated = torch.zeros_like(heat)
    wet = interior(mask) > 0.
    layers = []
    # Heat deficit moves upward in the original descending layer order.
    for k in range(h.shape[-3]-1, -1, -1):
        t = surface if k == 0 else temp[..., k, :, :]
        freezing = freeze(salt[..., k, :, :])
        active = wet & ((t < 0.) | (accumulated > 0.))
        hc = capacity*layer_h[..., k, :, :]
        cold = t < freezing
        thin = layer_h[..., k, :, :] <= threshold
        produce = active & (torch.where(thin, cold, (accumulated > 0.) | cold))
        remaining = accumulated+hc*(freezing-t)
        exhausted = produce & ~thin & (remaining < 0.)
        cooling = torch.where(exhausted, accumulated, torch.zeros_like(accumulated)) / \
            torch.where(exhausted, hc, torch.ones_like(hc))
        layers.append(torch.where(produce, torch.where(exhausted, t-cooling, freezing), t))
        accumulated = torch.where(produce, torch.where(exhausted, torch.zeros_like(accumulated), remaining), accumulated)
    return dict(Temp=_replace_rectangle(temperature, torch.stack(layers[::-1], dim=-3), edge),
                frazil=_replace_rectangle(frazil, heat+accumulated, edge))


def advance_first_frazil(previous, grid, controls, history, **options):
    """Consume the live bbl_tke owner and the parent's carried heat history."""
    live = previous["bbl_tke"]
    if live["SpV_avg"] is not None or live["diabatic_halo"] != 0:
        raise NotImplementedError("Unselected first-frazil entry volume/halo path")
    if history["frazil_was_reset"].shape != live["h"].shape[:-3] or \
            history["frazil_was_reset"].dtype != torch.bool or \
            history["frazil_was_reset"].device != live["h"].device:
        raise ValueError("First-frazil reset history differs")
    out = make_frazil(live["h"], live["Temp"], live["Salt"], history["frazil"],
                      grid["mask2dT"], controls, **options)
    return {**previous, "first_frazil":{**live, **out}}
