"""Check certificates against the complete label space, not the solver's domains."""
import itertools

import numpy as np
import pytest

import pyoptrot1d
from pyoptrot1d.synthetic import generate_problem


def scores(labels, edges, rel, bins, sigma):
    labels = np.atleast_2d(labels)
    i, j = np.asarray(edges).T
    residual = np.abs((2 * np.pi / bins * (labels[:, j] - labels[:, i])
                       - rel + np.pi) % (2 * np.pi) - np.pi)
    sigma = np.deg2rad(sigma)
    radius = max(2 * np.pi / bins, 3 * sigma)
    return np.where(residual < radius, np.exp(-0.5 * (residual / sigma)**2), 0).sum(axis=1)


@pytest.mark.parametrize("seed,bins,n,sigma", [
    (0, 8, 5, 35), (1, 8, 6, 35), (2, 8, 6, 15),
    (3, 16, 4, 10), (4, 64, 3, 5), (5, 8, 5, 35),
])
def test_cycle_full_domain_certificate_against_enumeration(seed, bins, n, sigma):
    rng = np.random.RandomState(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.rand() < 0.8]
    # Reversed and repeated measurements must be aggregated with their signs.
    if seed % 2 == 0:
        edges += [(1, 0), (1, 0)]
    rel = rng.uniform(0, 2 * np.pi, len(edges))
    labels = np.column_stack([
        np.zeros(bins**(n - 1), dtype=int),
        np.array(list(itertools.product(range(bins), repeat=n - 1))),
    ])
    optimum = scores(labels, edges, rel, bins, sigma).max()
    for budget, limit, skip in [(0, 0, False), (0.001, 1, False), (3, 10000, False), (0, 0, True)]:
        result = pyoptrot1d.solve(
            n, edges, rel, num_bins=bins, inlier_threshold_deg=sigma,
            num_levels=bins.bit_length() - 1, use_irls=False,
            num_threads=1, bnb_time_budget_s=budget, bnb_max_nodes=limit,
            skip_bnb=skip, relative_gap_tolerance=0,
            certification_backend="cycle",
        )
        witness = scores(result.coarse_labels, edges, rel, bins, sigma)[0]
        assert witness == pytest.approx(result.energy, abs=1e-9)
        assert result.energy <= optimum + 1e-9
        assert result.upper_bound >= optimum - 1e-9
        assert result.absolute_gap == pytest.approx(result.upper_bound - result.energy)
        if result.certified_optimal:
            assert optimum - result.energy <= 1.01e-6
            assert result.termination == "optimal"
        if budget == 3:
            assert result.certified_optimal


@pytest.mark.parametrize("seed,bins,n,sigma", [
    (0, 8, 5, 35), (2, 8, 5, 15), (3, 16, 4, 10),
])
def test_progressive_full_domain_certificate_against_enumeration(seed, bins, n, sigma):
    pytest.importorskip("torch")
    pytest.importorskip("threadpoolctl")
    rng = np.random.RandomState(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.rand() < 0.8]
    if seed % 2 == 0:
        edges += [(1, 0), (1, 0)]
    rel = rng.uniform(0, 2 * np.pi, len(edges))
    labels = np.column_stack([
        np.zeros(bins**(n - 1), dtype=int),
        np.array(list(itertools.product(range(bins), repeat=n - 1))),
    ])
    optimum = scores(labels, edges, rel, bins, sigma).max()
    for budget in (0.0, 5.0):
        result = pyoptrot1d.solve(
            n, edges, rel, num_bins=bins, inlier_threshold_deg=sigma,
            num_levels=bins.bit_length() - 1, use_irls=False,
            num_threads=1, bnb_time_budget_s=budget,
            relative_gap_tolerance=0.01, certification_backend="progressive",
            certification_device="cpu",
        )
        witness = scores(result.coarse_labels, edges, rel, bins, sigma)[0]
        assert witness == pytest.approx(result.energy, abs=1e-9)
        assert result.energy <= optimum + 1e-9
        assert result.upper_bound >= optimum - 1e-9
        if result.certified_within_tolerance:
            assert result.energy >= 0.99 * optimum - 1e-8


@pytest.mark.parametrize("backend,tolerance", [("cycle", 0.0), ("progressive", 0.01)])
def test_disconnected_graph_and_isolated_gauge(backend, tolerance):
    if backend == "progressive":
        pytest.importorskip("torch")
        pytest.importorskip("threadpoolctl")
    edges = [(1, 2), (2, 3), (3, 1), (4, 5)]
    rel = np.deg2rad([10, 25, -30, 80])
    result = pyoptrot1d.solve(
        6, edges, rel, num_threads=2, relative_gap_tolerance=tolerance,
        certification_backend=backend, certification_device="cpu",
    )
    assert result.certified_within_tolerance
    if tolerance == 0.0:
        assert result.certified_optimal
    assert len(result.coarse_labels) == 6
    assert result.upper_bound >= result.energy
    assert scores(result.coarse_labels, edges, rel, 64, 5)[0] == pytest.approx(result.energy)


@pytest.mark.parametrize("use_full_upper", [False, True])
def test_progressive_result_refines_its_own_witness(monkeypatch, use_full_upper):
    pytest.importorskip("torch")
    pytest.importorskip("threadpoolctl")
    # Two conflicting measurements give two distinct coarse optima, with opposite masks.
    edges, rel, bins = [(0, 1), (0, 1)], np.array([0., np.pi]), 16
    options = dict(num_bins=bins, inlier_threshold_deg=15., num_levels=4,
                   use_irls=False, bridge_components=False, num_threads=1)
    native = pyoptrot1d.solve(2, edges, rel, skip_bnb=True, **options)
    witness = (native.coarse_labels + [0, bins // 2]) % bins
    score = scores(witness, edges, rel, bins, 15.)[0]
    assert score == pytest.approx(1.)

    def certify(n, pairs, angles, **kwargs):
        proof = dict(initial=dict(certified=True, score=score, upper=score),
                     best_feasible_labels=witness, best_feasible_score=score, wall_s=.125)
        if use_full_upper:
            proof["full_upper"] = 2.
        else:
            proof["rounds"] = [dict(upper=2.)]
        return proof

    monkeypatch.setattr(pyoptrot1d, "certify_progressive", certify)
    result = pyoptrot1d.solve(2, edges, rel, certification_backend="progressive",
                              certification_device="cpu", **options)
    np.testing.assert_array_equal(result.coarse_labels, witness)
    np.testing.assert_allclose(result.angles, (witness + .5) * 2*np.pi/bins)
    np.testing.assert_array_equal(result.inlier_mask, ~native.inlier_mask)
    assert result.energy == pytest.approx(score)
    assert result.upper_bound == 2.
    assert result.relative_gap == pytest.approx(.5)
    assert result.progressive_report["initial"]["certified"]
    assert not result.certified_within_tolerance
    assert not result.certified_optimal


@pytest.mark.parametrize("backend", ["cycle", "progressive"])
def test_budget_exhaustion_does_not_claim_a_certificate(backend):
    if backend == "progressive":
        pytest.importorskip("torch")
        pytest.importorskip("threadpoolctl")
    p = generate_problem(100, "sequential", 2, 0.85, seed=1000)
    result = pyoptrot1d.solve(
        100, p.edges, p.rel_angles, bnb_time_budget_s=0,
        num_threads=1, certification_backend=backend, certification_device="cpu",
    )
    assert not result.certified_optimal
    assert not result.certified_within_tolerance
    assert result.termination == "time_limit"
    assert result.absolute_gap > 1e-6
    assert result.timing["bnb_nodes"] == 0
    assert scores(result.coarse_labels, p.edges, p.rel_angles, 64, 5)[0] == pytest.approx(result.energy)


@pytest.mark.parametrize("tolerance", [.01, .1])
def test_relative_certificates_cover_the_full_label_space(tolerance):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        n, bins, sigma = 5, 8, 35
        edges = list(itertools.combinations(range(n), 2))
        rel = rng.uniform(0, 2 * np.pi, len(edges))
        labels = np.array([(0,) + tail for tail in itertools.product(range(bins), repeat=n - 1)])
        exact = scores(labels, edges, rel, bins, sigma).max()
        result = pyoptrot1d.solve(
            n, edges, rel, num_bins=bins, inlier_threshold_deg=sigma,
            num_levels=3, use_irls=False, num_threads=1,
            bnb_time_budget_s=3, relative_gap_tolerance=tolerance,
            certification_backend="cycle",
        )
        assert result.upper_bound >= exact - 1e-9
        assert result.certified_within_tolerance
        assert result.energy >= (1 - tolerance) * exact - 1e-9
        assert result.relative_gap == pytest.approx((result.upper_bound - result.energy) / result.upper_bound)
        assert result.certified_optimal == (result.absolute_gap <= 1e-6)
        assert result.termination == ("optimal" if result.certified_optimal else "gap_tolerance")


@pytest.mark.parametrize("tolerance", [-.01, 1., float("nan"), float("inf")])
def test_invalid_relative_tolerances(tolerance):
    with pytest.raises(ValueError, match="relative_gap_tolerance"):
        pyoptrot1d.solve(2, [(0, 1)], [0.], relative_gap_tolerance=tolerance)
