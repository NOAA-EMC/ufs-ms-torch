"""Energy and tracer repairs on small synthetic columns: PBL friction heat, the float32 tracer floor, the ozone floor."""
import pytest
import torch

from sa_tke_edmf_torch.constants import CP, GRAV
from sa_tke_edmf_torch.segments import segment_r
from sa_tke_edmf_torch.segments.segment_r import _MOMENTUM_INPUTS
from sa_tke_edmf_torch.state import SaTkeEdmfState
from ufs_mpas_ccpp.precision import roundoff_floor


def pbl_column(ncol=3, km=6, dt=600.0):
    """A PBL state after its momentum solve: the solved winds are the entry winds slowed by drag."""
    g = torch.Generator().manual_seed(1)
    rand = lambda *shape: torch.rand(*shape, generator=g, dtype=torch.float64)  # noqa: E731
    zeros, col = torch.zeros(ncol, km, dtype=torch.float64), torch.zeros(ncol, dtype=torch.float64)
    u1, v1 = 20.0 * rand(ncol, km) - 10.0, 20.0 * rand(ncol, km) - 10.0
    zi = torch.cumsum(torch.cat((torch.zeros(ncol, 1, dtype=torch.float64), 200.0 + 300.0 * rand(ncol, km)), 1), 1)
    fields = {
        "q1": 1.0e-3 * rand(ncol, km, 10), "t1": 250.0 + 40.0 * rand(ncol, km), "u1": u1, "v1": v1,
        "del": 2000.0 + 3000.0 * rand(ncol, km), "prsl": torch.linspace(95000.0, 50000.0, km,
                                                                       dtype=torch.float64).expand(ncol, km).clone(),
        "zi": zi, "rdzt": 1.0 / (zi[:, 2:] - zi[:, 1:-1]), "dku": zeros, "xmf": zeros, "xmfd": zeros,
        "ucko": zeros, "vcko": zeros, "ucdo": zeros, "vcdo": zeros, "stress": col + 0.05, "spd1": col + 5.0,
        "usfco": col, "vsfco": col, "hpbl": col + 1000.0, "kpbl": torch.ones(ncol, dtype=torch.int64),
        "dku_h": zeros, "dkq_h": zeros, "ten_t": 1.0e-4 * rand(ncol, km), "ten_u": zeros, "ten_v": zeros,
        "dtend": torch.zeros(ncol, km, 13, dtype=torch.float64), "delt": torch.full((ncol,), dt, dtype=torch.float64),
        "momentum_u_solution": 0.9 * u1 + 0.1 * u1.mean(1, keepdim=True),
        "momentum_v_solution": 0.9 * v1 + 0.1 * v1.mean(1, keepdim=True),
    }
    fields.update({"_momentum_entry_" + name: fields.get(name) for name in _MOMENTUM_INPUTS})
    return SaTkeEdmfState(fields)


def kinetic_and_heat(before, after):
    """Column kinetic energy change and the heat the PBL added in one step (J/m2)."""
    mass, dt = before.require("del") / GRAV, before.require("delt")[0]
    u0, v0 = before.require("u1"), before.require("v1")
    u, v = before.require("momentum_u_solution"), before.require("momentum_v_solution")
    kinetic = (0.5 * mass * ((u * u - u0 * u0) + (v * v - v0 * v0))).sum(1)
    heat = (mass * CP * (after.require("ten_t") - before.require("ten_t")) * dt).sum(1)
    return kinetic, heat


def test_pbl_friction_heat_returns_the_kinetic_energy_the_momentum_solve_removes():
    before = pbl_column()
    after = segment_r.run(before)
    kinetic, heat = kinetic_and_heat(before, after)
    assert bool((kinetic < 0.0).all())
    torch.testing.assert_close(kinetic + heat, torch.zeros_like(kinetic), rtol=0.0,
                               atol=1.0e-12 * float(kinetic.abs().max()))
    # Local: each level heats by its own kinetic-energy loss.
    u0, v0 = before.require("u1"), before.require("v1")
    u, v = before.require("momentum_u_solution"), before.require("momentum_v_solution")
    loss = 0.5 * ((u0 * u0 - u * u) + (v0 * v0 - v * v))
    level_heat = CP * (after.require("ten_t") - before.require("ten_t")) * before.require("delt")[0]
    torch.testing.assert_close(level_heat, loss, rtol=1.0e-12, atol=1.0e-12 * float(loss.abs().max()))


def test_column_energy_check_detects_missing_or_reversed_friction_heat():
    before = pbl_column()
    after = segment_r.run(before)
    kinetic, _ = kinetic_and_heat(before, after)
    added = after.require("ten_t") - before.require("ten_t")
    for wrong in (before.require("ten_t"), before.require("ten_t") - added):
        _, heat = kinetic_and_heat(before, after.with_updates({"ten_t": wrong}))
        assert bool(((kinetic + heat).abs() > 0.5 * kinetic.abs()).all())


def test_float32_tracer_floor_admits_a_tendency_cancelling_its_source():
    """A host that applies ``(new - old) / dtp`` as ``old + tendency * dtp`` leaves +-1 ulp of ``old`` where ``new`` is
    0. Float32 admits every such residual and refuses a point 65 ulp of its source below zero, or below the absolute
    floor where the source is 0; float64 keeps the absolute floor."""
    old = torch.rand(1 << 16, generator=torch.Generator().manual_seed(3), dtype=torch.float32) * 1.0e4 + 1.0e-6
    for dtp in (90.0, 360.0, 1200.0):
        dt = torch.tensor(dtp, dtype=torch.float32)
        residual = old + ((torch.zeros_like(old) - old) / dt) * dt
        assert bool((residual < 0.0).any())
        assert bool((residual >= roundoff_floor(-1.0e-8, residual, source=old)).all())
        assert not bool((residual >= roundoff_floor(-1.0e-8, residual)).all())  # the field maximum alone misses it
    eps = torch.finfo(torch.float32).eps
    value = torch.tensor([-3.0214e-8, -65.0 * eps * 0.3903, -1.1e-8, -0.9e-8], dtype=torch.float32)
    source = torch.tensor([0.3903, 0.3903, 0.0, 0.0], dtype=torch.float32)
    assert (value >= roundoff_floor(-1.0e-8, value, source=source)).tolist() == [True, False, False, True]
    assert roundoff_floor(-1.0e-8, value.double(), source=source.double()) == -1.0e-8


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_float32_tracer_floor_scales_with_the_field(dtype):
    value = torch.tensor([3.0, -1.0e-9, 5.0e3], dtype=dtype)
    floor = roundoff_floor(-1.0e-10, value)
    if dtype == torch.float64:
        assert floor == -1.0e-10
    else:
        assert float(floor) == pytest.approx(-64.0 * torch.finfo(dtype).eps * 5.0e3)
