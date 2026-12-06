"""Quickstart: compare MRF, pruned-label certification, and full progressive certification."""

import argparse
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import sys

import numpy as np

# Prefer a native module built in this checkout when running directly from source.
source = Path(__file__).resolve().parents[1] / "python"
if any((source / "pyoptrot1d" / ("_core" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
    sys.path.insert(0, str(source))

import pyoptrot1d
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg


def _warmup_cuda(device):
    """Initialize CUDA and cuBLAS once so timings do not charge cold startup to the first GPU call."""
    if device == "cpu":
        return
    try:
        import torch

        if torch.cuda.is_available():
            a = torch.eye(4, device="cuda")
            _ = a @ a
            torch.linalg.eigvalsh(a)
            torch.cuda.synchronize()
    except ImportError:
        pass


def summarize(title, problem, result, *, show_certified=False):
    errors = rotation_errors_deg(result.angles, problem.gt_angles)
    precision = float(np.mean(problem.inlier_mask[result.inlier_mask])) if result.inlier_mask.any() else 0.0
    recall = float(np.mean(result.inlier_mask[problem.inlier_mask])) if problem.inlier_mask.any() else 0.0
    print(title)
    print(f"  angular error: median {np.median(errors):.2f} deg, max {np.max(errors):.2f} deg")
    print(f"  inlier precision {precision:.3f}, recall {recall:.3f}")
    if show_certified:
        print(f"  certified: {result.certified}")
    print(f"  runtime: {result.timing['total_ms'] / 1000:.2f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=50)
    parser.add_argument("--graph", choices=("full", "sparse", "sequential"), default="sparse")
    parser.add_argument("--outliers", type=float, default=0.6, help="fraction of outlier measurements")
    parser.add_argument("--noise", type=float, default=2.0, help="inlier measurement noise (deg)")
    parser.add_argument("--bins", type=int, default=64, help="coarse discretization bins K")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pruned-budget", type=float, default=120.0,
                        help="time budget (s) for pruned-label certification (default: 120s / 2 min)")
    parser.add_argument("--full-budget", type=float, default=300.0,
                        help="time budget (s) for full progressive certification (default: 300s / 5 min)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=0, help="CPU worker threads (0 = auto)")
    args = parser.parse_args()

    problem = generate_problem(
        num_nodes=args.nodes,
        graph=args.graph,
        noise_deg=args.noise,
        outlier_ratio=args.outliers,
        seed=args.seed,
    )
    print(
        f"Graph: {args.graph}, N={args.nodes}, edges={len(problem.edges)}, "
        f"outliers={int(np.sum(~problem.inlier_mask))} ({args.outliers:.0%})",
        flush=True,
    )

    _warmup_cuda(args.device)

    # 1. MRF (without BnB)
    mrf = pyoptrot1d.solve(
        problem.num_nodes,
        problem.edges,
        problem.rel_angles,
        num_bins=args.bins,
        num_threads=args.threads,
        skip_bnb=True,
    )
    summarize("\n1. MRF", problem, mrf)

    # 2. Pruned labels (default 2-minute budget)
    pruned = pyoptrot1d.solve(
        problem.num_nodes,
        problem.edges,
        problem.rel_angles,
        num_bins=args.bins,
        bnb_time_budget_s=args.pruned_budget,
        certification_device=args.device,
        num_threads=args.threads,
        retained_only=True,
    )
    summarize("\n2. Pruned-label method", problem, pruned, show_certified=True)

    # 3. Full progressive method on the full grid (default 5-minute budget)
    full = pyoptrot1d.solve(
        problem.num_nodes,
        problem.edges,
        problem.rel_angles,
        num_bins=args.bins,
        bnb_time_budget_s=args.full_budget,
        certification_device=args.device,
        num_threads=args.threads,
    )
    summarize("\n3. Full progressive method", problem, full, show_certified=True)


if __name__ == "__main__":
    main()
