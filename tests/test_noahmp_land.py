"""Noah-MP land: the limits of the precipitation heat and the gradient of the soil-water limiter."""
import pytest
import torch

from noahmp_land_surface_torch.land_body import _ground_precip_after_interception
from noahmp_land_surface_torch.land_energy import _soilwater_limit_liquid_faces
from noahmp_land_surface_torch.tables import noahmp_table_bundle

CPU = torch.device("cpu")


def precipitation_heat(rain, ground, fveg=0.5):
    """Heat (W/m2) that rain at 300 K brings the canopy, the ground below it and the bare ground at ``ground`` K."""
    column = {"t1": 300.0, "u1": 3.0, "v1": 0.0, "rainc_mp": 0.0, "rainn_mp": rain, "snow_mp": 0.0,
              "graupel_mp": 0.0, "ice_mp": 0.0, "canopy": 0.0, "vegtype": 2, "tskin": ground}
    case = {"driver_options": {"iopt_snf": 4, "delt": 300.0}, "columns": [column]}
    ones = torch.ones(1, dtype=torch.float64)
    out = _ground_precip_after_interception(
        case, noahmp_table_bundle(dtype=torch.float64, device=CPU), indices=torch.arange(1),
        indices_cover_all=True, fveg=fveg * ones, elai=2.0 * ones, esai=0.5 * ones, device=CPU, dtype=torch.float64,
        return_heat=True)
    return torch.cat(out[-3:])


def test_precipitation_heat_stays_within_the_noahmp_limits():
    light, heavy = precipitation_heat(1.0e-5, 290.0), precipitation_heat(2.0e-2, 290.0)
    assert bool((light.abs() < 20.0).all()) and float(light.max()) > 0.0
    assert float(heavy.max()) == 20.0 and bool((heavy.abs() <= 20.0).all())
    assert float(precipitation_heat(2.0e-2, 310.0).min()) == -20.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("flux", [1.0e-3, 1.0e-22, 1.0e-39])
def test_soil_water_limiter_has_finite_gradients_at_tiny_fluxes(dtype, flux):
    liquid = torch.full((1, 4), 0.2, dtype=dtype)
    trial = liquid.clone()
    trial[0, 0] = -1.0e-3  # one negative layer: the limiter acts on this column
    faces = torch.tensor([[flux, 0.0, -flux]], dtype=dtype, requires_grad=True)
    zero = torch.zeros(1, dtype=dtype)
    out = _soilwater_limit_liquid_faces(liquid, trial, torch.full((1, 4), 0.1, dtype=dtype), faces, zero + 1.0,
                                        zero, zero, torch.zeros((1, 4), dtype=dtype))
    gradient, = torch.autograd.grad(sum(o.sum() for o in out if o.requires_grad), faces)
    assert bool(torch.isfinite(gradient).all())
