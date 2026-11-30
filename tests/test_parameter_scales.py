"""Tuning-parameter scales: validation, the continuation digest, an adjoint gradient and the physics registry."""
import pytest
import torch
from torch.autograd import forward_ad

from mpas_pytorch.config_defaults import validate_config
from mpas_pytorch.exceptions import MpasConfigError
from mpas_pytorch.io_schema import continuation_configuration_digest
from ufs_mpas_ccpp import parameters

IDENTITY_RTOL = 1.0e-10
FD_STEPS = (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5)  # central differences: the best of these
FD_REL_TOL = 1.0e-2


def _scale(value=1.0):
    return torch.tensor(value, dtype=torch.float64)


def test_dycore_scales_are_validated():
    with pytest.raises(MpasConfigError, match="unsupported keys"):
        validate_config({"parameter_scales": {"config_visc4": _scale()}})
    with pytest.raises(MpasConfigError, match="0-d floating tensor"):
        validate_config({"parameter_scales": {"config_smdiv": torch.ones(2, dtype=torch.float64)}})
    with pytest.raises(MpasConfigError, match="0-d floating tensor"):
        validate_config({"parameter_scales": {"config_smdiv": 1.0}})
    with pytest.raises(MpasConfigError, match="2d_smagorinsky"):
        validate_config({"config_horiz_mixing": "2d_fixed", "parameter_scales": {"config_visc4_2dsmag": _scale()}})
    validated = validate_config({"parameter_scales": {"config_smdiv": _scale(0.5)}})
    assert float(validated["parameter_scales"]["config_smdiv"]) == 0.5


def test_continuation_digest_reads_scaled_keys_not_values():
    def digest(value):
        return continuation_configuration_digest({"config_dt": 720.0, "parameter_scales": {"config_smdiv": _scale(value)}})

    assert digest(1.0) == digest(2.0)
    assert digest(1.0) != continuation_configuration_digest({"config_dt": 720.0})


def _edge_advection_case():
    """A small ordered edge-advection stencil (both upwind signs, one invalid slot)."""
    generator = torch.Generator().manual_seed(40)

    def rand(shape, offset=0.0, scale=1.0):
        return offset + scale * torch.randn(shape, generator=generator, dtype=torch.float64)

    adv_indices = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
    adv_valid = torch.tensor([[True, True], [True, True], [True, False], [True, True], [True, True]])
    local_indices = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])
    local_valid = torch.ones_like(local_indices, dtype=torch.bool)
    local_sign = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]], dtype=torch.float64)
    adv_coef, adv_coef_3rd = rand((5, 2), 0.4, 0.1), rand((5, 2), 0.1, 0.02)
    # Relation tuples in StaticSlotRelation field order (indices 0, valid 1, sign 2, coefficients 4 and 5,
    # valid_all_by_slot 6).
    relation = (adv_indices, adv_valid, None, None, adv_coef, adv_coef_3rd, (True, False), None, None, None, None)
    local = (local_indices, local_valid, local_sign, None, None, None, (True, True), None, None, None, None)
    ru = rand((5, 4), 2.0, 0.2)
    ru[0, 1] = -ru[0, 1]
    ru[3, 2] = -ru[3, 2]
    return relation, local, rand((4, 4)), ru, rand((4, 4))


def test_coef_3rd_order_scale_gradient_through_edge_advection():
    """The w/theta edge-advection stencil's reverse-mode gradients of the field, ru and the config_coef_3rd_order
    scale satisfy the dot-product identity with its forward mode (IDENTITY_RTOL), and the scale gradient meets
    central finite differences (the stencil is linear in the scale, so the difference is exact up to rounding;
    FD_REL_TOL at the best of FD_STEPS, as above)."""
    from mpas_pytorch.autodiff import differentiable_mode
    from mpas_pytorch.dynamics import dyn_tend

    relation, local, field0, ru0, weights = _edge_advection_case()
    tangents = [torch.randn(value.shape, generator=torch.Generator().manual_seed(41 + i), dtype=torch.float64)
                for i, value in enumerate((field0, ru0))] + [_scale(0.7)]

    def objective(field, ru, scale):
        out = dyn_tend._edge_advective_cell_tendency(
            field=field, field_start=0, field_stop=4, ru_edge=ru, edge_adv_cell_relation=relation,
            local_edge_relation=local, sign_ru=dyn_tend.fct_sign_pm(ru), coef_3rd_scale=scale,
        )
        return (weights * out).sum()

    leaves = [field0.clone().requires_grad_(True), ru0.clone().requires_grad_(True),
              _scale(1.3).requires_grad_(True)]
    with differentiable_mode():
        vjp = torch.autograd.grad(objective(*leaves), leaves)
    assert vjp[2] != 0.0, "the stencil does not depend on the scale"
    with differentiable_mode(), forward_ad.dual_level():
        out = objective(*(forward_ad.make_dual(value.detach(), tangent)
                          for value, tangent in zip(leaves, tangents)))
        jvp = forward_ad.unpack_dual(out).tangent
    adjoint = sum((g * t).sum() for g, t in zip(vjp, tangents))
    torch.testing.assert_close(adjoint, jvp, rtol=IDENTITY_RTOL, atol=0.0)
    errors = []
    for h in FD_STEPS:
        fd = (objective(field0, ru0, _scale(1.3 + h)) - objective(field0, ru0, _scale(1.3 - h))) / (2 * h)
        errors.append(float((fd - vjp[2]).abs() / vjp[2].abs()))
    assert min(errors) <= FD_REL_TOL, errors


def test_physics_scales_are_selected_by_registry_key():
    scales = {"pbl.rlmx": _scale(1.2), "samf.evef": _scale(0.9)}
    names = {"samf.evef": "evef", "pbl.elmx": "elmx", "pbl.rlmx": "rlmx"}
    picked = parameters.select(scales, names)
    assert list(picked) == ["evef", "rlmx"] and picked["rlmx"] is scales["pbl.rlmx"]
    assert parameters.select(None, names) == {}
    like = torch.zeros(3, dtype=torch.float32)
    views = parameters.select(scales, names, like=like)
    assert all(v.shape == (1,) and v.dtype == torch.float32 for v in views.values())
    with pytest.raises(KeyError, match="unregistered"):
        parameters.scale(scales, "pbl.not_a_parameter")
