"""MOM6 explicit fourth-order edge estimates and PPM reconstruction (mom6_torch.ppm), data free."""
import torch

from mom6_torch import edge_values_explicit_h4, ppm_h4_reconstruction


def _column(seed):
    generator = torch.Generator().manual_seed(seed)
    h = torch.rand(4, 16, generator=generator, dtype=torch.float64) * 3 + 0.5
    return generator, h, torch.full((4,), 1e-30, dtype=torch.float64)


def _edge_error(power):
    _, h, h_neglect = _column(3)
    top = torch.cumsum(h, -1)
    bottom = top - h
    means = (top ** (power + 1) - bottom ** (power + 1)) / ((power + 1) * h)
    edges = edge_values_explicit_h4(h, means, h_neglect)
    return ((edges[..., 2:-2, 0] - bottom[..., 2:-2] ** power).abs().max() / (bottom ** power).abs().max()).item()


def test_explicit_h4_edges_reproduce_a_cubic_on_a_nonuniform_grid():
    assert _edge_error(3) < 1e-13
    assert _edge_error(4) > 1e-7  # fourth order: a quartic is not reproduced


def test_ppm_reconstruction_reverse_mode_is_the_adjoint_of_forward_mode():
    generator, h, h_neglect = _column(5)
    q = torch.randn(4, 16, generator=generator, dtype=torch.float64)

    def reconstruct(h, q):
        return ppm_h4_reconstruction(h, q, h_neglect)

    direction = (torch.rand(4, 16, generator=generator, dtype=torch.float64),
                 torch.randn(4, 16, generator=generator, dtype=torch.float64))
    outputs, tangents = torch.func.jvp(reconstruct, (h, q), direction)
    weights = tuple(torch.randn(o.shape, generator=generator, dtype=torch.float64) for o in outputs)
    _, pullback = torch.func.vjp(reconstruct, h, q)
    cotangents = pullback(weights)
    forward = sum((t * w).sum() for t, w in zip(tangents, weights))
    reverse = sum((c * d).sum() for c, d in zip(cotangents, direction))
    assert abs(forward - reverse) <= 1e-12 * abs(forward)
