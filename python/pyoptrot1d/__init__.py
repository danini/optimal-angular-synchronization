"""Certifiably optimal robust angular synchronization (1D rotation averaging).

Given a graph with N nodes and noisy relative angles
``rel_angles[k] ~ theta[j] - theta[i] (mod 2*pi)`` on its edges ``(i, j)``,
:func:`solve` recovers the absolute angles ``theta`` while rejecting
gross outliers. The solver discretises the circle into K bins, certifies
the coarse maximum-consensus MRF using progressive moment-based bounds
(falling back to native C++ branch-and-bound when optional Torch
dependencies are unavailable), refines the bins with binary graph cuts,
and polishes the angles with IRLS on the recovered inliers.

Example
-------
>>> import numpy as np, pyoptrot1d
>>> edges = [(0, 1), (1, 2), (0, 2)]
>>> rel = np.deg2rad([10.0, 20.0, 30.0])
>>> res = pyoptrot1d.solve(3, edges, rel)
>>> np.rad2deg(res.angles - res.angles[0]) % 360   # ~ [0, 10, 30]
"""

from dataclasses import dataclass, field
import importlib.util
import sys
import time
from typing import Dict, Sequence, Tuple
import warnings

import numpy as np

from ._core import solve_1d_irls_only as _irls_only
from ._core import solve_1d_rotation_averaging as _solve

__version__ = "1.0.0"
__all__ = ["Result", "solve", "certify_progressive", "solve_irls_only", "__version__"]

# Progressive certification stores an N x N x K float64 coefficient table.
# Above 2 GiB (N > 2048 at K = 64), dense moment matrices become impractical;
# solve() falls back to sparse native C++ 'cycle' BnB (or raises MemoryError
# for retained_only) instead of risking an OS out-of-memory kill.
_PROGRESSIVE_MAX_TABLE_BYTES = 2 * 1024**3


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
    energy : float
        Coarse-grid MRF energy of ``coarse_labels``.
    upper_bound : float
        Verified upper bound on the full coarse-grid optimum.
    certified : bool
        ``True`` if the coarse-grid solution is certified within the
        requested tolerance (1% by default), ``False`` otherwise.
    coarse_labels : (N,) integer array
        Witness for the coarse-grid objective, before continuous refinement.
    timing : dict
        Per-stage wall-clock times in milliseconds and solver statistics.
    """

    angles: np.ndarray
    inlier_mask: np.ndarray
    edge_residuals: np.ndarray
    energy: float
    upper_bound: float = float("inf")
    certified: bool = False
    coarse_labels: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    timing: Dict[str, float] = field(default_factory=dict)


def _progressive_dependencies_available() -> bool:
    for pkg in ("torch", "scipy", "threadpoolctl"):
        if pkg in sys.modules:
            if sys.modules[pkg] is None:
                return False
            continue
        if importlib.util.find_spec(pkg) is None:
            return False
    return True


def _resolve_device(device: str) -> str:
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("certification_device must be 'auto', 'cuda', or 'cpu'")
    if device == "cpu":
        return "cpu"
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    if device == "cuda" and not cuda_ok:
        raise RuntimeError("certification_device='cuda' was requested, but CUDA is not available")
    return "cuda" if cuda_ok else "cpu"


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
    certificate = {key: info.pop(key) for key in ("upper_bound", "certified", "coarse_labels") if key in info}
    if "coarse_labels" in certificate:
        certificate["coarse_labels"] = np.asarray(certificate["coarse_labels"], dtype=np.int64)
    return Result(
        angles=np.mod(angles, 2 * np.pi),
        inlier_mask=np.asarray(mask, dtype=bool),
        edge_residuals=np.asarray(errors, dtype=np.float64),
        energy=float(info.get("energy", 0.0)),
        timing={k: v for k, v in info.items() if k != "energy"},
        **certificate,
    )


def _finish_certificate(result, upper, tolerance):
    if not np.isfinite(upper) or upper < result.energy - 1e-8:
        raise RuntimeError("full-grid upper bound is below the witness or nonfinite")
    result.upper_bound = max(result.energy, float(upper))
    result.certified = bool(
        result.upper_bound - result.energy <= 1e-6
        or result.energy >= (1.0 - tolerance) * result.upper_bound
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
    relative_gap_tolerance: float = 0.01,
    certification_backend: str = "progressive",
    certification_device: str = "auto",
    retained_only: bool = False,
    strict_pruning: bool = False,
) -> Result:
    """Robust angular synchronization (1D rotation averaging).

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
        sigma = tau); a warning is issued otherwise.
    num_levels : int
        Total resolution levels: log2(K) coarse bits plus binary graph-cut
        refinements, so the final resolution is 360 / 2^num_levels deg
        whatever K is (12 gives 0.09 deg; with K=64 that is 6 refinements).
    classification_threshold_deg : float
        Residual cutoff for the returned inlier mask (and the IRLS inlier set).
    sigma_deg : float
        Gaussian kernel width in degrees; negative means sigma = tau.
    bnb_time_budget_s, bnb_max_nodes : float, int
        Budget of the certification search. If it runs out, the best
        labelling found so far is refined with ``certified=False``.
    relative_gap_tolerance : float
        Optimality gap threshold for certification (default 0.01 = 1%).
        The returned ``Result.certified`` is ``True`` iff a full-grid upper
        bound proves ``energy >= (1 - tolerance) * optimum`` (or absolute
        gap <= 1e-6).
    certification_backend : {"progressive", "cycle"}
        ``progressive`` (default) certifies the ICM-retained box with one-hot
        moment bounds and progressively bounds/expands the exterior using
        Fourier, shared-reference, rotated-fusion, and conflict-window bounds
        (requires optional ``torch``, ``scipy``, and ``threadpoolctl``; falls
        back automatically to ``cycle`` if they are not installed).
        ``cycle`` uses the native C++ circular-difference branch-and-bound
        solver with zero dependencies beyond NumPy.
    certification_device : {"auto", "cuda", "cpu"}
        Device for the ``progressive`` backend. ``auto`` (default) uses CUDA
        when available and otherwise runs on CPU.
    retained_only : bool
        With ``progressive``, certify only the ICM-pruned label box without
        running full-grid exterior certification.
    strict_pruning : bool
        With ``progressive``, continue seeking strict label exclusions after
        certification.
    num_threads : int
        Threads for parallel stages; 0 (or negative) uses the OpenMP default
        for ``cycle`` and up to 6 CPU workers for ``progressive``.
    skip_bnb : bool
        Skip certification search (faster) and keep the multi-start ICM /
        TRW-S labelling.
    use_irls : bool
        Polish the angles with L1-ADMM + Geman-McClure IRLS on the inliers.
    bridge_components : bool
        Reconnect inlier components that the classification split apart.
    verbose : bool
        Print per-stage progress from the C++ engine.
    """
    if certification_backend not in ("progressive", "cycle"):
        raise ValueError("certification_backend must be 'progressive' or 'cycle'")
    if (strict_pruning or retained_only) and certification_backend != "progressive":
        raise ValueError("retained_only and strict_pruning require certification_backend='progressive'")
    if retained_only and strict_pruning:
        raise ValueError("retained_only cannot be combined with strict_pruning")
    if certification_device not in ("auto", "cuda", "cpu"):
        raise ValueError("certification_device must be 'auto', 'cuda', or 'cpu'")
    n, pairs, rel = _prepare(num_nodes, edges, rel_angles)
    if not np.isfinite(inlier_threshold_deg) or inlier_threshold_deg <= 0:
        raise ValueError("inlier_threshold_deg must be finite and positive")
    if not np.isfinite(sigma_deg):
        raise ValueError("sigma_deg must be finite")
    if not np.isfinite(bnb_time_budget_s) or bnb_time_budget_s < 0:
        raise ValueError("bnb_time_budget_s must be finite and nonnegative")
    if bnb_max_nodes < 0:
        raise ValueError("bnb_max_nodes must be nonnegative")
    if not np.isfinite(relative_gap_tolerance) or not 0 <= relative_gap_tolerance < 1:
        raise ValueError("relative_gap_tolerance must be in [0, 1)")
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

    backend = certification_backend
    if backend == "progressive" and not skip_bnb and not _progressive_dependencies_available():
        warnings.warn(
            "progressive certification requires optional dependencies "
            "(torch, scipy, threadpoolctl); falling back to native C++ 'cycle' "
            "branch-and-bound. Install with: pip install '.[gpu]'",
            RuntimeWarning,
            stacklevel=2,
        )
        backend = "cycle"

    if backend == "progressive" and not skip_bnb:
        dense_bytes = n * n * num_bins * 8
        if dense_bytes > _PROGRESSIVE_MAX_TABLE_BYTES:
            if retained_only:
                raise MemoryError(
                    f"retained_only progressive certification requires a "
                    f"{dense_bytes / 1e9:.1f} GB dense N x N x K table for "
                    f"N={n}, K={num_bins} (limit: {_PROGRESSIVE_MAX_TABLE_BYTES / 1e9:.1f} GB)"
                )
            warnings.warn(
                f"graph size N={n}, K={num_bins} requires a {dense_bytes / 1e9:.1f} GB "
                f"dense table for progressive certification; falling back to sparse "
                f"native C++ 'cycle' branch-and-bound",
                RuntimeWarning,
                stacklevel=2,
            )
            backend = "cycle"

    if backend == "progressive" and not skip_bnb:
        from ._core import refine_coarse_labels

        resolved_device = _resolve_device(certification_device)
        start = time.perf_counter()
        deadline = start + bnb_time_budget_s
        proof = certify_progressive(
            n,
            pairs,
            rel,
            num_bins=num_bins,
            inlier_threshold_deg=inlier_threshold_deg,
            sigma_deg=sigma,
            budget_s=max(0.0, deadline - time.perf_counter()),
            relative_gap_tolerance=relative_gap_tolerance,
            device=resolved_device,
            num_threads=num_threads if num_threads > 0 else 6,
            strict_pruning=strict_pruning,
            retained_only=retained_only,
        )
        if retained_only:
            witness = proof["initial"]["labels"]
            witness_score = proof["initial"]["score"]
            upper = proof["initial"]["upper"]
        else:
            witness = proof["best_feasible_labels"]
            witness_score = proof["best_feasible_score"]
            upper = proof["full_upper"] if "full_upper" in proof else proof["rounds"][-1]["upper"]
        out = refine_coarse_labels(
            witness,
            num_bins.bit_length() - 1,
            num_levels,
            pairs,
            rel,
            inlier_threshold_deg,
            sigma,
            classification_threshold_deg,
            bridge_components,
            use_irls,
            verbose,
            num_threads,
        )
        result = _to_result(n, out)
        if not np.isclose(result.energy, witness_score, rtol=1e-10, atol=1e-8):
            raise RuntimeError("progressive witness disagrees with its native coarse score")
        _finish_certificate(result, upper, relative_gap_tolerance)
        result.timing["progressive_ms"] = 1000.0 * proof["wall_s"]
        result.timing["total_ms"] = 1000.0 * (time.perf_counter() - start)
        return result

    out = _solve(
        n,
        pairs,
        rel,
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
        num_threads=num_threads,
        relative_gap_tolerance=relative_gap_tolerance,
        polish_coarse=False,
    )
    return _to_result(n, out)


def certify_progressive(
    num_nodes,
    edges,
    rel_angles,
    *,
    num_bins=64,
    inlier_threshold_deg=None,
    sigma_deg=5.0,
    budget_s=300.0,
    relative_gap_tolerance=0.01,
    device="auto",
    num_threads=6,
    batch=None,
    strict_pruning=False,
    retained_only=False,
    save_omitted_proof=None,
):
    """Certify the ICM-retained domains, then price and expand omitted labels.

    ``initial`` in the returned report covers only the ICM-retained box.
    The last entry of ``rounds`` (and ``full_upper`` / ``full_certified``)
    covers the entire coarse grid. Set ``strict_pruning=True`` to continue
    seeking strict exclusions after meeting ``relative_gap_tolerance``, or
    ``retained_only=True`` to run only the retained-box stage.
    """
    from ._certification.fourier import coefficients
    from ._certification.progressive import progressive_bound
    from ._certification.retained import best_body_shift, icm_domains, labeling_score

    start = time.perf_counter()
    if (
        not np.isfinite(budget_s)
        or budget_s < 0
        or device not in ("auto", "cpu", "cuda")
        or not isinstance(num_threads, int)
        or num_threads < 1
        or (batch is not None and (not isinstance(batch, int) or batch < 1))
        or not np.isfinite(sigma_deg)
        or sigma_deg <= 0
        or not np.isfinite(relative_gap_tolerance)
        or not 0 <= relative_gap_tolerance < 1
    ):
        raise ValueError("invalid progressive certification settings")
    num_bins = int(num_bins)
    if num_bins < 8 or num_bins & (num_bins - 1):
        raise ValueError(f"num_bins must be a power of two >= 8, got {num_bins}")
    n, pairs, angles = _prepare(num_nodes, edges, rel_angles)
    dense_bytes = n * n * num_bins * 8
    if dense_bytes > _PROGRESSIVE_MAX_TABLE_BYTES:
        raise MemoryError(
            f"progressive certification requires a {dense_bytes / 1e9:.1f} GB dense "
            f"N x N x K table for N={n}, K={num_bins} "
            f"(limit: {_PROGRESSIVE_MAX_TABLE_BYTES / 1e9:.1f} GB)"
        )
    threshold = float(sigma_deg if inlier_threshold_deg is None else inlier_threshold_deg)
    native = _to_result(
        n,
        _solve(
            n,
            pairs,
            angles,
            inlier_threshold_deg=threshold,
            num_levels=num_bins.bit_length() - 1,
            sigma_deg=sigma_deg,
            classification_threshold_deg=20.0,
            bridge_components=True,
            use_irls=False,
            use_l1=True,
            verbose=False,
            skip_bnb=True,
            initial_bits_override=num_bins.bit_length() - 1,
            bnb_time_budget_s=0.0,
            bnb_max_nodes=0,
            num_threads=num_threads,
            relative_gap_tolerance=relative_gap_tolerance,
            polish_coarse=False,
        ),
    )
    c = coefficients(n, num_bins, pairs, angles, sigma_deg)
    # Repeated measurements are summed outward in the upper coefficient table.
    # Each native edge reward is in [0, 1]. Allow for summation in a bucket
    # of m repeated undirected edges and the final feasible-score rounding.
    pair_counts = np.unique(np.sort(np.asarray(pairs), axis=1), return_counts=True, axis=0)[1]
    allowance = 8 * np.finfo(float).eps * (len(pairs) + float(pair_counts @ (pair_counts - 1)))

    # Fast path when native ICM + TRW-S already certifies the full grid (and hence
    # also the pruned box), or when zero certification budget was requested.
    if (native.certified and not strict_pruning) or budget_s <= 0.0:
        kept = icm_domains(c, native.coarse_labels)
        elapsed = time.perf_counter() - start
        certified = bool(native.certified)
        initial = dict(
            score=float(native.energy),
            upper=float(native.upper_bound),
            certified=certified,
            labels=native.coarse_labels.copy(),
            boxes=0,
            completed_s=elapsed,
        )
        if retained_only:
            return dict(
                initial=initial,
                initial_domains=kept,
                initial_labels=native.coarse_labels,
                wall_s=elapsed,
            )
        unresolved = int((~kept[1:]).sum())
        round_entry = dict(
            round=0,
            score=float(native.energy),
            global_score=float(native.energy),
            inside_upper=float(native.upper_bound),
            outside_upper=float(native.upper_bound),
            upper=float(native.upper_bound),
            retained_certified=certified,
            full_certified=certified,
            strict_pruning_proved=False,
            all_labels_readmitted=unresolved == 0,
            complete_coverage=unresolved == 0,
            unresolved=unresolved,
        )
        return dict(
            initial=initial,
            rounds=[round_entry],
            domains=kept,
            initial_domains=kept,
            initial_labels=native.coarse_labels,
            labels=native.coarse_labels,
            best_feasible_labels=native.coarse_labels,
            best_feasible_score=float(native.energy),
            full_upper=float(native.upper_bound),
            full_certified=certified,
            pending_shell=None,
            wall_s=elapsed,
        )

    resolved_device = _resolve_device(device)

    def propose(witness, seconds):
        from ._core import polish_coarse_witness, polish_retained_witness

        until = time.perf_counter() + seconds
        gibbs_seconds = min(1.25, 0.25 * seconds)
        choices = [best_body_shift(c, witness)]
        starts = (
            [witness]
            if np.array_equal(witness, native.coarse_labels)
            else [witness, native.coarse_labels]
        )
        for center in starts:
            polished = np.asarray(
                polish_coarse_witness(
                    n,
                    num_bins,
                    pairs,
                    angles,
                    center.tolist(),
                    sigma_deg,
                    (seconds - gibbs_seconds) / len(starts),
                )
            )
            choices.append(best_body_shift(c, polished))

        best = max(choices, key=lambda x: labeling_score(c, x))
        remaining = min(gibbs_seconds, until - time.perf_counter())
        if remaining > 0:
            all_labels = [[0]] + [list(range(num_bins)) for _ in range(n - 1)]
            sampled = polish_retained_witness(
                n, num_bins, pairs, angles, all_labels, best.tolist(), sigma_deg, remaining
            )
            best = max((best, best_body_shift(c, np.asarray(sampled))), key=lambda x: labeling_score(c, x))
        return best

    def polish_retained(domain, witness, seconds):
        from ._core import polish_retained_witness

        allowed = [np.flatnonzero(row).tolist() for row in domain]
        return polish_retained_witness(
            n, num_bins, pairs, angles, allowed, witness.tolist(), sigma_deg, seconds
        )

    result = progressive_bound(
        c,
        native.coarse_labels,
        native.upper_bound,
        budget_s=max(0.0, budget_s - (time.perf_counter() - start)),
        device=resolved_device,
        workers=num_threads,
        relative_gap_tolerance=relative_gap_tolerance,
        strict=strict_pruning,
        batch=batch,
        retained_only=retained_only,
        score_allowance=allowance,
        propose=propose,
        polish_retained=polish_retained,
        save_omitted_proof=save_omitted_proof,
    )
    result["initial_labels"] = native.coarse_labels
    result["wall_s"] = time.perf_counter() - start
    return result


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
    out = _irls_only(n, pairs, rel, sigma_deg=sigma_deg, use_l1=True, verbose=verbose)
    return _to_result(n, out).angles
