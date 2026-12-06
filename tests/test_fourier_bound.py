"""Fourier dual support-function bounds must stay sound even before ADMM converges."""
import itertools

import numpy as np
import pytest

from pyoptrot1d._certification.fourier import coefficients, dual_upper_bound, fourier_bound


def test_fourier_bound_against_full_enumeration():
    n, k = 4, 8
    rng = np.random.RandomState(4)
    edges = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 0), (1, 0)]
    rel = rng.uniform(0, 2 * np.pi, len(edges))
    c = coefficients(n, k, edges, rel, sigma_deg=30)
    labels = np.array([(0, *x) for x in itertools.product(range(k), repeat=n - 1)])
    energies = []
    for lab in labels:
        p = np.eye(k)[(lab[None, :] - lab[:, None]) % k]
        energies.append((c * p).sum())
    optimum = max(energies)
    # Arbitrary, non-PSD duals also need the eigenvalue correction.
    for scale in [0, .01, .1, 1]:
        dual = scale * rng.randn(n, n, k)
        assert dual_upper_bound(c, dual) >= optimum - 1e-9
    for iterations in [0, 1, 10, 100]:
        result = fourier_bound(c, labels[np.argmax(energies)], budget_s=5,
                               max_iterations=iterations)
        assert result.upper_bound >= optimum - 1e-9
        assert abs(result.primal - optimum) < 1e-9
        assert abs(dual_upper_bound(c, result.dual) - result.upper_bound) < 1e-10


def test_parallel_fourier_bound_matches_serial():
    rng = np.random.RandomState(19)
    n, k = 6, 8
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    c = coefficients(n, k, edges, rng.uniform(0, 2 * np.pi, len(edges)), sigma_deg=30)
    labels = rng.randint(k, size=n)
    serial = fourier_bound(c, labels, max_iterations=20, budget_s=5)
    parallel = fourier_bound(c, labels, max_iterations=20, budget_s=5, workers=2)
    np.testing.assert_allclose(parallel.dual, serial.dual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(parallel.probabilities, serial.probabilities, atol=1e-12, rtol=0)
    assert abs(parallel.upper_bound - serial.upper_bound) < 1e-10


def test_symmetric_projection_preserves_both_spectral_parts():
    torch = pytest.importorskip("torch")
    from pyoptrot1d._certification.fourier_gpu import _symmetric_spectral_part

    rng = np.random.default_rng(823)
    basis, _ = np.linalg.qr(rng.normal(size=(13, 13)))
    values = np.array([-3., -2., -1., -.5, -.25, 0., 0., 0., .125, .25, 1., 2., 3.])
    original = (basis * values) @ basis.T
    batch = torch.tensor(np.stack([original, np.zeros_like(original)]), dtype=torch.float64)
    for positive in (False, True):
        expected = (basis * (np.maximum(values, 0.) if positive else np.minimum(values, 0.))) @ basis.T
        result = _symmetric_spectral_part(batch, 32, torch, positive=positive).numpy()
        np.testing.assert_allclose(result[0], expected, atol=1e-12)
        np.testing.assert_array_equal(result[1], 0.)


@pytest.mark.parametrize("bins,steps", [(5, 1), (8, 24), (64, 24)])
def test_tensor_dual_bound_against_exhaustive_optimum(bins, steps):
    torch = pytest.importorskip("torch")
    from pyoptrot1d._certification.fourier_gpu import fourier_bound_gpu

    rng = np.random.RandomState(13)
    n = 3 if bins == 64 else 4
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)] + [(1, 0)]
    c = coefficients(n, bins, edges, rng.uniform(0, 2 * np.pi, len(edges)), sigma_deg=20)
    assignments = np.array([(0, *x) for x in itertools.product(range(bins), repeat=n - 1)])
    scores = np.zeros(len(assignments))
    for i in range(n):
        for j in range(n):
            scores += c[i, j, (assignments[:, j] - assignments[:, i]) % bins]
    optimum = scores.max()
    old_threads = torch.get_num_threads()
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_num_threads(1)
        result = fourier_bound_gpu(c, assignments[scores.argmax()], device="cpu",
                                   precision="float64", polynomial_steps=steps,
                                   max_iterations=25, check_every=5, workers=1,
                                   budget_s=10)
        assert result.iterations == 25 or result.upper_bound - optimum <= 1e-6
        assert result.upper_bound >= optimum - 1e-9
        assert abs(result.primal - optimum) < 1e-10
        assert abs(dual_upper_bound(c, result.dual) - result.upper_bound) < 1e-10
        assert torch.get_float32_matmul_precision() == old_precision
    finally:
        torch.set_num_threads(old_threads)
        torch.set_float32_matmul_precision(old_precision)


def test_relative_stop_uses_a_checked_full_domain_bound():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.fourier_gpu import fourier_bound_gpu

    c = np.zeros((3, 3, 4))
    c[0, 1, 0] = c[1, 2, 0] = 50.
    c[0, 2, 1] = .5
    witness = np.zeros(3, dtype=int)
    result = fourier_bound_gpu(c, witness, device="cpu", relative_gap_tolerance=.01)
    exact = max(sum(c[i, j, (x[j] - x[i]) % 4] for i in range(3) for j in range(3))
                for x in [(0,) + tail for tail in itertools.product(range(4), repeat=2)])
    assert result.iterations == 0
    assert result.upper_bound >= exact
    assert result.primal >= .99 * result.upper_bound
    assert result.upper_bound - result.primal > 1e-6
    assert dual_upper_bound(c, result.dual) == result.upper_bound


def test_reweighted_warm_start_is_checked_against_new_costs():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.fourier_gpu import fourier_bound_gpu

    rng = np.random.default_rng(833)
    n, k = 4, 5
    c = rng.normal(size=(n, n, k))
    x = np.zeros(n, dtype=int)
    old = fourier_bound_gpu(c, x, device="cpu", max_iterations=20, workers=1)
    shifted = c + rng.normal(0, .05, size=c.shape)
    root = fourier_bound_gpu(shifted, x, device="cpu", max_iterations=0, workers=1,
                             initial_dual=old.dual, initial_probabilities=old.probabilities)
    assert root.upper_bound == pytest.approx(dual_upper_bound(shifted, root.dual), abs=1e-10)
    zero = dual_upper_bound(shifted, np.zeros_like(c))
    assert root.upper_bound == pytest.approx(min(zero, dual_upper_bound(shifted, old.dual)), abs=1e-10)
    warm = fourier_bound_gpu(shifted, x, device="cpu", max_iterations=15, workers=1,
                             initial_dual=old.dual, initial_probabilities=old.probabilities,
                             upper_target=root.upper_bound - 1.)
    nodes = np.arange(n)
    for tail in itertools.product(range(k), repeat=n - 1):
        y = np.array((0, *tail))
        score = shifted[nodes[:, None], nodes[None], (y[None] - y[:, None]) % k].sum()
        assert score <= warm.upper_bound
