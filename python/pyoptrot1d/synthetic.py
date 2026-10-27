"""Synthetic angular-synchronization problems (the generator used in the paper).

Three graph topologies on N nodes:

* ``full``       -- all N(N-1)/2 pairs.
* ``sparse``     -- every node samples ``window`` (default 20) of its incident
                    edges uniformly at random; the graph is the union of the
                    samples (about 32 edges per node at N=50).
* ``sequential`` -- angles drift by 2.5-7.5 deg per step and node i is
                    connected to the next ``window`` (default 10) nodes, a
                    streaming / SLAM-like graph.

Inlier measurements get Gaussian noise; a fraction of the edges is replaced by
uniform outliers on [0, 2*pi) while keeping at least two inlier edges per node.
Optional gravity noise adds a per-node yaw bias eps_i ~ N(0, sigma_grav^2) to
every measurement involving node i (an imperfect IMU gravity direction).

The random-number calls follow the scripts used for the paper exactly, so
``generate_problem(..., seed=1000 + s)`` reproduces the paper instances.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

__all__ = ["SyntheticProblem", "generate_problem", "rotation_errors_deg",
           "DEFAULT_WINDOW"]

TWO_PI = 2.0 * np.pi
DEFAULT_WINDOW = {"sparse": 20, "sequential": 10}


@dataclass
class SyntheticProblem:
    num_nodes: int
    edges: List[Tuple[int, int]]
    rel_angles: np.ndarray      # (E,) measured relative angles in [0, 2*pi)
    gt_angles: np.ndarray       # (N,) ground-truth angles, gt_angles[0] = 0
    inlier_mask: np.ndarray     # (E,) True for inlier edges


def _make_graph(rng, n, graph, window):
    if graph == "full":
        gt = [rng.uniform(0, TWO_PI) for _ in range(n)]
        gt[0] = 0.0
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    elif graph == "sparse":
        gt = [rng.uniform(0, TWO_PI) for _ in range(n)]
        gt[0] = 0.0
        all_edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        incident = {i: [] for i in range(n)}
        for idx, (i, j) in enumerate(all_edges):
            incident[i].append(idx)
            incident[j].append(idx)
        kept = set()
        for node in range(n):
            k = min(window, len(incident[node]))
            kept.update(rng.choice(incident[node], k, replace=False).tolist())
        edges = [all_edges[idx] for idx in sorted(kept)]
    elif graph == "sequential":
        gt = [0.0]
        angle = 0.0
        for _ in range(1, n):
            angle = (angle + np.deg2rad(2.5 + 5.0 * rng.rand())) % TWO_PI
            gt.append(angle)
        edges = [(i, j) for i in range(n) for j in range(i + 1, min(i + window + 1, n))]
    else:
        raise ValueError(f"unknown graph type {graph!r} (use full, sparse or sequential)")
    return np.array(gt), edges


def generate_problem(num_nodes: int = 50, graph: str = "full",
                     noise_deg: float = 2.0, outlier_ratio: float = 0.5,
                     gravity_noise_deg: float = 0.0, seed: int = 0,
                     window: int = None) -> SyntheticProblem:
    """Generate one synthetic instance.

    Parameters
    ----------
    num_nodes : number of nodes N.
    graph : ``"full"``, ``"sparse"`` or ``"sequential"``.
    noise_deg : std of the Gaussian noise on inlier measurements (degrees).
    outlier_ratio : fraction of edges replaced by uniform outliers.
    gravity_noise_deg : std of the per-node yaw bias (degrees), 0 to disable.
    seed : random seed; the paper uses ``1000 + s`` for s = 0..49.
    window : sparse: edges sampled per node; sequential: window size.
    """
    rng = np.random.RandomState(seed)
    n = int(num_nodes)
    if window is None:
        window = DEFAULT_WINDOW.get(graph, n)
    gt, edges = _make_graph(rng, n, graph, window)

    if gravity_noise_deg > 0:
        bias = np.array([rng.randn() * np.deg2rad(gravity_noise_deg) for _ in range(n)])
    else:
        bias = np.zeros(n)

    rel = []
    for (i, j) in edges:
        r = (gt[j] - gt[i]) % TWO_PI
        if noise_deg > 0:
            r = (r + rng.randn() * np.deg2rad(noise_deg)) % TWO_PI
        if gravity_noise_deg > 0:
            r = (r + bias[j] - bias[i]) % TWO_PI
        rel.append(r)

    inlier = np.ones(len(edges), dtype=bool)
    n_out = int(round(outlier_ratio * len(edges)))
    if n_out > 0:
        incident = {i: [] for i in range(n)}
        for idx, (i, j) in enumerate(edges):
            incident[i].append(idx)
            incident[j].append(idx)
        inlier_count = {i: len(incident[i]) for i in range(n)}
        order = list(range(len(edges)))
        rng.shuffle(order)
        outliers = []
        for idx in order:
            if len(outliers) >= n_out:
                break
            i, j = edges[idx]
            if inlier_count[i] <= 2 or inlier_count[j] <= 2:
                continue  # keep at least two inlier edges per node
            outliers.append(idx)
            inlier_count[i] -= 1
            inlier_count[j] -= 1
        for idx in outliers:
            rel[idx] = rng.uniform(0, TWO_PI)
            inlier[idx] = False

    return SyntheticProblem(num_nodes=n, edges=edges, rel_angles=np.array(rel),
                            gt_angles=gt, inlier_mask=inlier)


def rotation_errors_deg(estimated, gt_angles) -> np.ndarray:
    """Per-node angular errors (degrees) after removing the global gauge.

    ``estimated`` is an (N,) array or a dict {node: angle}. The gauge offset is
    the median of the per-node angle differences.
    """
    gt = np.asarray(gt_angles, dtype=np.float64)
    if isinstance(estimated, dict):
        est = np.array([estimated.get(i, 0.0) for i in range(len(gt))])
    else:
        est = np.asarray(estimated, dtype=np.float64)
    offsets = ((gt - est) + np.pi) % TWO_PI - np.pi
    aligned = (est + np.median(offsets)) % TWO_PI
    d = np.abs(gt - aligned)
    return np.rad2deg(np.minimum(d, TWO_PI - d))
