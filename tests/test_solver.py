import numpy as np
import pytest

import pyoptrot1d
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg


def test_noise_free_triangle():
    edges = [(0, 1), (1, 2), (0, 2)]
    rel = np.deg2rad([10.0, 20.0, 30.0])
    res = pyoptrot1d.solve(3, edges, rel)
    est = np.rad2deg((res.angles - res.angles[0]) % (2 * np.pi))
    assert np.allclose(est, [0.0, 10.0, 30.0], atol=0.1)
    assert res.inlier_mask.all()


@pytest.mark.parametrize("graph", ["full", "sparse", "sequential"])
def test_clean_graphs(graph):
    p = generate_problem(30, graph, noise_deg=1.0, outlier_ratio=0.0, seed=1)
    res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles)
    assert res.angles.shape == (30,)
    assert res.inlier_mask.shape == (len(p.edges),)
    assert np.median(rotation_errors_deg(res.angles, p.gt_angles)) < 1.0


def test_high_outlier_rate():
    p = generate_problem(30, "full", noise_deg=1.0, outlier_ratio=0.6, seed=2)
    res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles)
    assert np.median(rotation_errors_deg(res.angles, p.gt_angles)) < 1.0
    recall = np.mean(res.inlier_mask[p.inlier_mask])
    assert recall > 0.9


def test_irls_only_clean():
    p = generate_problem(20, "full", noise_deg=0.5, outlier_ratio=0.0, seed=3)
    angles = pyoptrot1d.solve_irls_only(p.num_nodes, p.edges, p.rel_angles)
    assert np.median(rotation_errors_deg(angles, p.gt_angles)) < 0.5


def test_generator_is_deterministic():
    a = generate_problem(40, "sparse", 2.0, 0.5, 2.0, seed=1000)
    b = generate_problem(40, "sparse", 2.0, 0.5, 2.0, seed=1000)
    assert a.edges == b.edges
    assert np.array_equal(a.rel_angles, b.rel_angles)


def test_input_validation():
    with pytest.raises(ValueError):
        pyoptrot1d.solve(3, [(0, 3)], [0.1])
    with pytest.raises(ValueError):
        pyoptrot1d.solve(3, [(0, 1), (1, 2)], [0.1])
    with pytest.raises(ValueError):
        pyoptrot1d.solve(3, [(1, 1)], [0.1])
