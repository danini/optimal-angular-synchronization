"""Certifiably optimal robust angular synchronization (1D rotation averaging).

Given a graph with N nodes and noisy relative angles
``rel_angles[k] ~ theta[j] - theta[i] (mod 2*pi)`` on its edges ``(i, j)``,
:func:`solve` recovers the absolute angles ``theta`` while rejecting
gross outliers. The C++ engine discretises the circle, solves a
max-consensus MRF with branch-and-bound (returning a certificate of
bin-level global optimality when it closes the gap), refines the angles
with binary graph cuts and polishes them with IRLS on the inliers.

Example
-------
>>> import numpy as np, pyoptrot1d
>>> edges = [(0, 1), (1, 2), (0, 2)]
>>> rel = np.deg2rad([10.0, 20.0, 30.0])
>>> res = pyoptrot1d.solve(3, edges, rel)
>>> np.rad2deg(res.angles - res.angles[0]) % 360   # ~ [0, 10, 30]
"""

import warnings
from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np

from ._core import solve_1d_irls_only as _irls_only
from ._core import solve_1d_rotation_averaging as _solve

__version__ = "1.0.0"
__all__ = ["Result", "solve", "solve_irls_only", "__version__"]


@dataclass
class Result:
    """Output of :func:`solve`.

    Attributes
    ----------
    angles : (N,) float array
        Estimated absolute angles in [0, 2*pi), defined up to a common
        rotation (node 0 anchors the gauge and ends up close to 0).
    inlier_mask : (E,) bool array
        Edges classified as inliers (residual < classification threshold).
    edge_residuals : (E,) float array
        Circular residual |rel_angle - (theta_j - theta_i)| of every edge, radians.
    certified : bool
        True if the bin-level MRF labelling was certified optimal: by TRW-S
        tree agreement, by a primal-dual gap below 0.5%, or by
        branch-and-bound. A finished search proves optimality among the
        labellings that keep every node within its ICM-pruned candidate set;
        branch-and-bound also certifies when its root bound is within 0.5% of
        the incumbent (no search) or within 1% after the search.
    gap : float
        Relative gap between the returned energy and the best upper bound
        found: 0 when branch-and-bound finished; if its budget ran out, the
        bound covers the part of the tree not yet searched. A certificate from
        tree agreement or a gap tolerance can come with a positive ``gap``.
    energy : float
        MRF energy of the returned bin labelling.
    timing : dict
        Per-stage wall-clock times in milliseconds and BnB statistics.
    """

    angles: np.ndarray
    inlier_mask: np.ndarray
    edge_residuals: np.ndarray
    certified: bool
    gap: float
    energy: float
    timing: Dict[str, float] = field(default_factory=dict)


def _prepare(num_nodes, edges, rel_angles):
    num_nodes = int(num_nodes)
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least 2")
    edges_arr = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    rel = np.asarray(rel_angles, dtype=np.float64).reshape(-1)
    if len(edges_arr) != len(rel):
        raise ValueError(f"got {len(edges_arr)} edges but {len(rel)} relative angles")
    if len(edges_arr) == 0:
        raise ValueError("the graph has no edges")
    if edges_arr.min() < 0 or edges_arr.max() >= num_nodes:
        raise ValueError("edge indices must lie in [0, num_nodes)")
    if np.any(edges_arr[:, 0] == edges_arr[:, 1]):
        raise ValueError("self-loops (i, i) are not allowed")
    if not np.all(np.isfinite(rel)):
        raise ValueError("relative angles must be finite")
    pairs = [(int(i), int(j)) for i, j in edges_arr]
    return num_nodes, pairs, np.mod(rel, 2 * np.pi).tolist()


def _to_result(num_nodes, out):
    angles_dict, mask, errors, info = out
    angles = np.array([angles_dict.get(i, 0.0) for i in range(num_nodes)])
    return Result(
        angles=np.mod(angles, 2 * np.pi),
        inlier_mask=np.asarray(mask, dtype=bool),
        edge_residuals=np.asarray(errors, dtype=np.float64),
        certified=bool(info.get("certified", False)),
        gap=float(info.get("gap", 0.0)),
        energy=float(info.get("energy", 0.0)),
        timing={k: v for k, v in info.items()
                if k not in ("certified", "gap", "energy")},
    )


def solve(
    num_nodes: int,
    edges: Sequence[Tuple[int, int]],
    rel_angles: Sequence[float],
    inlier_threshold_deg: float = 5.0,
    num_bins: int = 64,
    num_levels: int = 12,
    classification_threshold_deg: float = 20.0,
    sigma_deg: float = -1.0,
    bnb_time_budget_s: float = 10.0,
    bnb_max_nodes: int = 5_000_000,
    num_threads: int = 0,
    skip_bnb: bool = False,
    use_irls: bool = True,
    bridge_components: bool = True,
    verbose: bool = False,
) -> Result:
    """Robust angular synchronization with a certified discrete stage.

    Parameters
    ----------
    num_nodes : int
        Number of nodes N (angles to estimate).
    edges : sequence of (i, j)
        Measurement graph, node indices in [0, N).
    rel_angles : sequence of float
        Measured relative angles theta_j - theta_i in radians (any range).
    inlier_threshold_deg : float
        Inlier threshold tau of the consensus objective. Also sets the
        kernel width sigma = tau unless ``sigma_deg`` is given.
    num_bins : int
        Number of bins K of the discretised circle (a power of two, >= 8),
        independent of the threshold; bin width alpha = 360 / K deg. Every
        continuous inlier keeps a positive weight when tau + alpha <= r =
        max(alpha, 3 sigma) (Proposition 1 of the paper; alpha <= 2 tau for
        sigma = tau); a warning is issued otherwise. Memory and the cost of
        each branch-and-bound node grow as |E| K^2.
    num_levels : int
        Total resolution levels: log2(K) coarse bits plus binary graph-cut
        refinements, so the final resolution is 360 / 2^num_levels deg
        whatever K is (12 gives 0.09 deg; with K=64 that is 6 refinements).
    classification_threshold_deg : float
        Residual cutoff for the returned inlier mask (and the IRLS inlier set).
    sigma_deg : float
        Gaussian kernel width in degrees; negative means sigma = tau.
    bnb_time_budget_s, bnb_max_nodes : float, int
        Budget of the branch-and-bound search. If it runs out, the best
        solution is returned with ``certified=False`` and its ``gap``.
        Throughput grows with ``num_threads``, so with many threads the
        node budget can run out well before the time budget.
    num_threads : int
        Threads for the parallel stages (branch-and-bound and the graph-cut
        potentials). 0 (or negative) uses the OpenMP default:
        ``OMP_NUM_THREADS`` if set, else all cores. Ignored when the package
        was built without OpenMP.
    skip_bnb : bool
        Skip branch-and-bound (faster, no certificate unless the
        ICM/TRW-S gap is already closed).
    use_irls : bool
        Polish the angles with L1-ADMM + Geman-McClure IRLS on the inliers.
    bridge_components : bool
        Reconnect inlier components that the classification split apart.
    verbose : bool
        Print per-stage progress from the C++ engine.
    """
    n, pairs, rel = _prepare(num_nodes, edges, rel_angles)
    num_bins = int(num_bins)
    if num_bins < 8 or num_bins & (num_bins - 1):
        raise ValueError(f"num_bins must be a power of two >= 8, got {num_bins}")
    alpha = 360.0 / num_bins
    sigma = sigma_deg if sigma_deg > 0 else inlier_threshold_deg
    if inlier_threshold_deg + alpha > max(alpha, 3.0 * sigma):
        warnings.warn(
            f"grid too coarse for the threshold: bin width {alpha:.3g} deg with "
            f"tau={inlier_threshold_deg:.3g} deg and sigma={sigma:.3g} deg violates "
            f"tau + alpha <= max(alpha, 3 sigma), so some inlier edges may get zero "
            f"weight; increase num_bins", stacklevel=2)
    out = _solve(n, pairs, rel,
                 inlier_threshold_deg=inlier_threshold_deg,
                 num_levels=num_levels,
                 sigma_deg=sigma_deg,
                 classification_threshold_deg=classification_threshold_deg,
                 bridge_components=bridge_components,
                 use_irls=use_irls,
                 use_l1=True,
                 verbose=verbose,
                 skip_bnb=skip_bnb,
                 initial_bits_override=num_bins.bit_length() - 1,
                 bnb_time_budget_s=bnb_time_budget_s,
                 bnb_max_nodes=bnb_max_nodes,
                 num_threads=num_threads)
    return _to_result(n, out)


def solve_irls_only(
    num_nodes: int,
    edges: Sequence[Tuple[int, int]],
    rel_angles: Sequence[float],
    sigma_deg: float = 5.0,
    verbose: bool = False,
) -> np.ndarray:
    """L1-ADMM + Geman-McClure IRLS on all edges (the l1-IRLS baseline).

    Returns the (N,) array of estimated angles in [0, 2*pi).
    """
    n, pairs, rel = _prepare(num_nodes, edges, rel_angles)
    out = _irls_only(n, pairs, rel, sigma_deg=sigma_deg, use_l1=True,
                     verbose=verbose)
    return _to_result(n, out).angles
