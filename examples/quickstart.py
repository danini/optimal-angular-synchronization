"""Recover rotations on a sparse graph and certify the coarse-grid solution."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--graph", choices=("full", "sparse", "sequential"), default="sparse")
    parser.add_argument("--outliers", type=float, default=0.6, help="fraction of outlier measurements")
    parser.add_argument("--noise", type=float, default=2.0, help="inlier measurement noise (deg)")
    parser.add_argument("--bins", type=int, default=64, help="coarse discretization bins K")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=float, default=10.0, help="certification time budget (s)")
    parser.add_argument("--relative-gap", type=float, default=0.01, help="target relative optimality gap")
    parser.add_argument("--backend", choices=("progressive", "cycle"), default="progressive",
                        help="certification backend (progressive falls back to cycle without Torch)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="device for progressive certification")
    parser.add_argument("--threads", type=int, default=0, help="CPU worker threads (0 = auto)")
    parser.add_argument("--strict-pruning", action="store_true",
                        help="continue seeking strict label exclusions after meeting the relative gap")
    args = parser.parse_args()

    if args.strict_pruning and args.backend != "progressive":
        parser.error("--strict-pruning requires --backend progressive")

    problem = generate_problem(
        num_nodes=args.nodes,
        graph=args.graph,
        noise_deg=args.noise,
        outlier_ratio=args.outliers,
        seed=args.seed,
    )
    print(
        f"Solving {args.graph} graph: N={args.nodes}, K={args.bins}, "
        f"outliers={args.outliers:.0%}, seed={args.seed}, backend={args.backend}",
        flush=True,
    )

    result = pyoptrot1d.solve(
        problem.num_nodes,
        problem.edges,
        problem.rel_angles,
        num_bins=args.bins,
        bnb_time_budget_s=args.budget,
        relative_gap_tolerance=args.relative_gap,
        certification_backend=args.backend,
        certification_device=args.device,
        num_threads=args.threads,
        strict_pruning=args.strict_pruning,
    )

    tol_label = f"{result.relative_gap_tolerance:.0%}" if result.relative_gap_tolerance > 0 else "exact"
    gap = f"{result.relative_gap:.3%}"
    if gap == f"{result.relative_gap_tolerance:.3%}":
        gap = f"{result.relative_gap:.6%}"

    report = result.progressive_report
    if report is not None:
        retained = report["initial"]
        print(
            f"Retained box     score {retained['score']:.5f}  upper {retained['upper']:.5f}  "
            f"certified ({tol_label}) {retained['certified']}"
        )
        if "domains" in report and "initial_domains" in report:
            original = int(report["initial_domains"].sum())
            expanded = int(report["domains"].sum())
            if expanded > original:
                last = report["rounds"][-1]
                print(
                    f"Expanded box     {original} -> {expanded} choices  score {last['score']:.5f}  "
                    f"upper {last['inside_upper']:.5f}  certified ({tol_label}) {last['retained_certified']}"
                )
        if args.strict_pruning and "rounds" in report and report["rounds"]:
            last = report["rounds"][-1]
            if last.get("strict_pruning_proved") or last.get("all_labels_readmitted"):
                print("Strict pruning   all global optima lie in the certified box")
            else:
                print(f"Strict pruning   {last.get('unresolved', 'n/a')} omitted node-label choices unresolved")

    print(
        f"Full grid        score {result.energy:.5f}  upper {result.upper_bound:.5f}  "
        f"gap {gap}  certified ({tol_label}) {result.certified_within_tolerance}  "
        f"[{result.termination}]"
    )

    errors = rotation_errors_deg(result.angles, problem.gt_angles)
    precision = float(np.mean(problem.inlier_mask[result.inlier_mask])) if result.inlier_mask.any() else 0.0
    recall = float(np.mean(result.inlier_mask[problem.inlier_mask])) if problem.inlier_mask.any() else 0.0
    print(f"edges: {len(problem.edges)}  (outliers: {int(np.sum(~problem.inlier_mask))})")
    print(f"angular error: median {np.median(errors):.2f} deg, max {np.max(errors):.2f} deg")
    print(f"inlier precision {precision:.3f}, recall {recall:.3f}")
    print(f"runtime: {result.timing['total_ms'] / 1000:.2f} s")


if __name__ == "__main__":
    main()
