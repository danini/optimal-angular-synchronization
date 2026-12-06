import sys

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
    assert res.certified


@pytest.mark.parametrize("graph", ["full", "sparse", "sequential"])
def test_clean_graphs(graph):
    p = generate_problem(30, graph, noise_deg=1.0, outlier_ratio=0.0, seed=1)
    res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles)
    assert res.angles.shape == (30,)
    assert res.inlier_mask.shape == (len(p.edges),)
    assert np.median(rotation_errors_deg(res.angles, p.gt_angles)) < 1.0
    assert res.certified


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
    with pytest.raises(ValueError):
        pyoptrot1d.solve(3, [(0, 1)], [0.1], certification_backend="unknown")
    with pytest.raises(ValueError):
        pyoptrot1d.solve(3, [(0, 1)], [0.1], certification_device="tpu")
    with pytest.raises(ValueError):
        pyoptrot1d.solve(3, [(0, 1)], [0.1], certification_backend="cycle", strict_pruning=True)


def test_grid_size_is_independent_of_threshold():
    p = generate_problem(20, "full", noise_deg=1.0, outlier_ratio=0.3, seed=4)
    for num_bins in (64, 128):
        res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles, num_bins=num_bins)
        assert np.median(rotation_errors_deg(res.angles, p.gt_angles)) < 1.0
    with pytest.raises(ValueError):
        pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles, num_bins=48)
    with pytest.warns(UserWarning):   # alpha = 11.25 deg > 2 tau = 10 deg
        pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles, num_bins=32)
    with pytest.warns(UserWarning):   # alpha = 5.6 deg > 2 tau = 4 deg
        pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles, inlier_threshold_deg=2.0)


def test_thread_count_does_not_change_cycle_result():
    # Native cycle BnB searches on this instance (tens of thousands of nodes).
    p = generate_problem(20, "sparse", noise_deg=2.0, outlier_ratio=0.6, seed=0)
    one = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles,
                           certification_backend="cycle", num_threads=1)
    many = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles,
                            certification_backend="cycle", num_threads=8)
    assert one.timing["bnb_nodes"] > 0
    assert abs(one.energy - many.energy) < 1e-9
    for res in (one, many):
        assert np.median(rotation_errors_deg(res.angles, p.gt_angles)) < 1.0


def test_default_progressive_falls_back_to_cycle_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    p = generate_problem(15, "sparse", noise_deg=2.0, outlier_ratio=0.4, seed=7)
    with pytest.warns(RuntimeWarning, match="falling back to native C\\+\\+ 'cycle'"):
        res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles, num_threads=2)
    assert "progressive_ms" not in res.timing
    assert res.certified
    assert np.median(rotation_errors_deg(res.angles, p.gt_angles)) < 2.0


def test_default_progressive_certifies_when_torch_is_available():
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("threadpoolctl")
    p = generate_problem(20, "sparse", noise_deg=2.0, outlier_ratio=0.6, seed=0)
    pruned = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles,
                              certification_device="cpu", num_threads=2,
                              bnb_time_budget_s=15.0, retained_only=True)
    assert "progressive_ms" in pruned.timing
    assert pruned.certified
    assert np.median(rotation_errors_deg(pruned.angles, p.gt_angles)) < 2.0

    full = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles,
                            certification_device="cpu", num_threads=2, bnb_time_budget_s=15.0)
    assert "progressive_ms" in full.timing
    assert full.certified
    assert np.median(rotation_errors_deg(full.angles, p.gt_angles)) < 2.0


def test_progressive_large_graph_memory_guard(monkeypatch):
    monkeypatch.setattr(pyoptrot1d, "_PROGRESSIVE_MAX_TABLE_BYTES", 1)
    p = generate_problem(15, "sparse", noise_deg=2.0, outlier_ratio=0.4, seed=7)
    for retained_only in (False, True):
        with pytest.warns(RuntimeWarning, match="falling back to sparse native C\\+\\+ 'cycle'"):
            res = pyoptrot1d.solve(
                p.num_nodes, p.edges, p.rel_angles, num_threads=2, retained_only=retained_only
            )
        assert "progressive_ms" not in res.timing
        assert res.certified
    with pytest.raises(MemoryError, match="dense"):
        pyoptrot1d.certify_progressive(p.num_nodes, p.edges, p.rel_angles)
