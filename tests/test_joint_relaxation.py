"""Full-domain and conditional proofs must survive inaccurate SDP proposals."""
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pyoptrot1d._certification.joint import dense_coefficients, factor_certificate, joint_bound


def enumerated(c):
    n, _, k = c.shape
    labels = np.array([(0, *tail) for tail in itertools.product(range(k), repeat=n-1)])
    energy = np.array([c[np.arange(n)[:, None], np.arange(n)[None],
                         (x[None]-x[:, None]) % k].sum() for x in labels])
    return labels, energy


def test_arbitrary_factor_and_every_conditioned_label_bound():
    rng = np.random.default_rng(73)
    n, k = 4, 4
    c = rng.normal(size=(n, n, k))
    labels, energy = enumerated(c)
    dense = dense_coefficients(torch.tensor(c))
    s, m = n-1, 1+(n-1)*k
    for _ in range(20):
        z = torch.tensor(rng.normal(size=(s, m)))
        b = torch.tensor(rng.normal(size=(m, 5)))
        upper, conditional = factor_certificate(dense, z, b, s, k)
        assert upper >= energy.max()-1e-10
        for i in range(s):
            for a in range(k):
                assert conditional[i, a] >= energy[labels[:, i+1] == a].max()-1e-10


def test_fixed_label_combines_incident_pair_with_neighbor_unary():
    # Node 2 earns 10 at label 0, or 10 from disagreement with node 1.
    # With node 1 fixed at 0, it cannot earn both rewards. Summing the
    # separate maxima gives 20 and misses the safe exclusion of that label.
    c = np.zeros((3, 3, 2))
    c[0, 2, 0] = 10.
    c[1, 2, 1] = 10.
    labels, scores = enumerated(c)
    upper, conditional = factor_certificate(dense_coefficients(torch.tensor(c)),
                                            torch.zeros((2, 5)), torch.zeros((5, 1)), 2, 2)
    assert upper >= scores.max()
    assert upper - scores.max() < 1e-8
    fixed_optimum = scores[labels[:, 1] == 0].max()
    assert fixed_optimum == 10.
    assert fixed_optimum <= conditional[0, 0] < fixed_optimum + 1e-8
    assert conditional[0, 0] < scores.max()


def test_full_bound_accounts_for_conflicting_row_maxima_at_multiple_nodes():
    # Two disjoint stars each have two pair tables favoring opposite
    # labels of the center. Every assignment scores exactly 20.
    s, k = 6, 2
    m = 1+s*k
    dense = torch.zeros((m, m), dtype=torch.float64)
    for center in (0, 3):
        for label in (0, 1):
            row = 1+center*k+label
            start = 1+(center+1+label)*k
            dense[row, start:start+k] = dense[start:start+k, row] = 5.
    upper, conditional = factor_certificate(dense, torch.zeros((s, m)), torch.zeros((m, 1)), s, k)
    assert 20 <= upper < 20+1e-8
    assert np.all((conditional >= 20) & (conditional < 20+1e-8))


@pytest.mark.parametrize("steps,scaling,method", [(1, "norm", "polynomial"), (24, "norm", "polynomial"),
                                                 (1, "power", "polynomial"), (20, "power", "polynomial"),
                                                 (20, "power", "rational")])
def test_approximate_projection_preserves_bound_and_anchored_witness(steps, scaling, method):
    rng = np.random.default_rng(31)
    c = rng.uniform(0, 1, size=(4, 4, 4))
    labels, scores = enumerated(c)
    witness = labels[scores.argmax()]
    old_threads = torch.get_num_threads()
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_num_threads(1)
        result = joint_bound(c, witness, device="cpu", anchor=2, max_iterations=25,
                             polynomial_steps=steps, check_every=5, budget_s=10,
                             workers=1, relative_gap_tolerance=0., projection_scaling=scaling,
                             projection_method=method)
        assert result.upper_bound >= scores.max()-1e-9
        assert abs(result.primal-scores.max()) < 1e-10
        assert np.array_equal(result.labels, (witness[result.node_order]-witness[2]) % 4)
        assert result.iterations == 25 or result.certified
        anchored = (labels[:, result.node_order]-labels[:, 2, None]) % 4
        for i in range(3):
            for a in range(4):
                assert result.conditional_bounds[i, a] >= scores[anchored[:, i+1] == a].max()-1e-9
        if result.negative_factor is not None:
            ordered_c = c[result.node_order][:, result.node_order]
            checked, conditional = factor_certificate(dense_coefficients(torch.tensor(ordered_c)),
                                                      torch.tensor(result.normal_multipliers),
                                                      torch.tensor(result.negative_factor), 3, 4)
            assert abs(checked-result.upper_bound) < 1e-10
            assert np.allclose(conditional, result.conditional_bounds, atol=1e-10, rtol=0)
        assert torch.get_float32_matmul_precision() == old_precision
    finally:
        torch.set_num_threads(old_threads)


def test_zero_budget_retains_a_full_domain_bound():
    rng = np.random.default_rng(110)
    c = rng.uniform(size=(3, 3, 4))
    labels, scores = enumerated(c)
    result = joint_bound(c, labels[0], device="cpu", budget_s=0, workers=1)
    assert result.iterations == 0
    assert result.upper_bound >= scores.max()
    assert result.negative_factor is None


def test_relative_certificate_can_stop_before_tensor_iterations():
    c = np.zeros((3, 3, 4))
    c[0, 1, 0] = c[1, 2, 0] = 50.
    c[0, 2, 1] = .5
    result = joint_bound(c, np.zeros(3, dtype=int), device="cpu", relative_gap_tolerance=.01)
    _, scores = enumerated(c)
    assert result.certified and result.iterations == 0
    assert result.upper_bound >= scores.max()
    assert result.primal >= .99*result.upper_bound
    assert result.upper_bound-result.primal > 1e-6


def test_external_upper_target_stops_without_claiming_subproblem_optimality():
    c = np.zeros((3, 3, 4))
    c[0, 1, 0] = c[1, 2, 0] = c[0, 2, 1] = 1.
    result = joint_bound(c, np.zeros(3, dtype=int), device="cpu", upper_target=3.1)
    assert result.iterations == 0 and not result.certified
    assert result.upper_bound >= 3. and result.primal == 2.


@pytest.mark.parametrize("settings", [dict(rho=0), dict(budget_s=-1), dict(relative_gap_tolerance=1),
                                      dict(relative_gap_tolerance=float("nan")), dict(anchor=3),
                                      dict(polynomial_steps=0), dict(projection_method="unknown")])
def test_invalid_bound_settings(settings):
    with pytest.raises(ValueError):
        joint_bound(np.zeros((3, 3, 4)), np.zeros(3, dtype=int), device="cpu", **settings)
