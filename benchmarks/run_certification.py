"""Measure full-grid certification on the synthetic benchmark generator.

Example (N=100, sparse graphs, paper seeds, 0%..70% outliers):
    python benchmarks/run_certification.py --nodes 100 --seeds 50 --levels 0 .1 .2 .3 .4 .5 .6 .7 --require-all

The coarse witness is independently verified against the raw measurements.
Each completed instance is flushed to JSONL immediately so interrupted runs
retain their measurements.
"""

import argparse
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

# Prefer a native module built in this checkout when running directly from source.
_source = Path(__file__).resolve().parents[1] / "python"
if any((_source / "pyoptrot1d" / ("_core" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
    sys.path.insert(0, str(_source))

import pyoptrot1d
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg


def witness_energy(result, problem, bins, sigma_deg, tolerance):
    labels = result.coarse_labels
    if labels.shape != (problem.num_nodes,) or np.any(labels < 0) or np.any(labels >= bins):
        raise RuntimeError("invalid coarse-label witness")
    i, j = np.asarray(problem.edges).T
    sigma = np.deg2rad(sigma_deg)
    radius = max(2 * np.pi / bins, 3 * sigma)
    residual = np.abs(
        (2 * np.pi / bins * (labels[j] - labels[i]) - problem.rel_angles + np.pi) % (2 * np.pi) - np.pi
    )
    score = np.where(residual < radius, np.exp(-0.5 * (residual / sigma) ** 2), 0.0).sum()
    if not np.isclose(score, result.energy, atol=1e-8, rtol=1e-12):
        raise RuntimeError("reported primal does not match the coarse-label witness")
    if result.upper_bound < score - 1e-8:
        raise RuntimeError("upper bound lies below the witness energy")
    if result.certified and not (
        result.upper_bound - score <= 1.01e-6
        or score >= (1.0 - tolerance) * result.upper_bound - 1e-8
    ):
        raise RuntimeError("certificate flag contradicts the reported bound")
    return float(score)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs", nargs="+", choices=["full", "sparse", "sequential"],
                        default=["sparse"])
    parser.add_argument("--nodes", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--levels", nargs="+", type=float,
                        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    parser.add_argument("--noise", type=float, default=2.0)
    parser.add_argument("--bins", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=5.0)
    parser.add_argument("--budget", type=float, default=295.0,
                        help="certification time budget (s), leaving margin for refinement")
    parser.add_argument("--wall-limit", type=float, default=300.0,
                        help="total per-instance wall-clock limit for --require-all")
    parser.add_argument("--max-nodes", type=int, default=5_000_000)
    parser.add_argument("--relative-gap", type=float, default=0.01)
    parser.add_argument("--backend", choices=["progressive", "cycle"], default="progressive")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="device for progressive certification")
    parser.add_argument("--strict-pruning", action="store_true",
                        help="continue seeking strict exclusions with progressive certification")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/certification/latest.jsonl"))
    parser.add_argument("--require-all", action="store_true",
                        help="exit nonzero if any case is uncertified or exceeds --wall-limit")
    args = parser.parse_args()

    if args.seeds < 1 or not args.levels or any(not 0 <= x <= 0.9 for x in args.levels):
        parser.error("use at least one seed and outlier levels in [0, 0.9]")
    if not math.isfinite(args.wall_limit) or args.wall_limit <= 0:
        parser.error("--wall-limit must be positive and finite")
    if not math.isfinite(args.relative_gap) or not 0 <= args.relative_gap < 1:
        parser.error("--relative-gap must be in [0, 1)")
    if args.strict_pruning and args.backend != "progressive":
        parser.error("--strict-pruning requires --backend progressive")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    source_hash = hashlib.sha256()
    sources = list((root / "include" / "optrot1d").glob("*.h"))
    sources += list((root / "src").glob("*.cpp"))
    sources += [root / "python" / "pyoptrot1d" / "__init__.py"]
    if args.backend == "progressive":
        sources += list((root / "python" / "pyoptrot1d" / "_certification").glob("*.py"))
    for path in sorted(sources):
        source_hash.update(path.name.encode())
        source_hash.update(path.read_bytes())

    total = certified = within_target = 0
    with args.out.open("w") as output:
        for graph in args.graphs:
            for ratio in args.levels:
                for seed in range(args.seed_start, args.seed_start + args.seeds):
                    entry = dict(
                        graph=graph,
                        num_nodes=args.nodes,
                        outlier_ratio=ratio,
                        seed=seed,
                        noise_deg=args.noise,
                        num_bins=args.bins,
                        threshold_deg=args.threshold,
                        budget_s=args.budget,
                        wall_limit_s=args.wall_limit,
                        max_nodes=args.max_nodes,
                        num_threads=args.threads,
                        certification_backend=args.backend,
                        device=args.device if args.backend == "progressive" else "cpu",
                        strict_pruning=args.strict_pruning,
                        source_sha256=source_hash.hexdigest(),
                        core_path=pyoptrot1d._core.__file__,
                    )
                    start = time.perf_counter()
                    try:
                        p = generate_problem(args.nodes, graph, args.noise, ratio, seed=seed)
                        result = pyoptrot1d.solve(
                            p.num_nodes,
                            p.edges,
                            p.rel_angles,
                            num_bins=args.bins,
                            inlier_threshold_deg=args.threshold,
                            num_threads=args.threads,
                            bnb_time_budget_s=args.budget,
                            bnb_max_nodes=args.max_nodes,
                            relative_gap_tolerance=args.relative_gap,
                            certification_backend=args.backend,
                            certification_device=args.device,
                            strict_pruning=args.strict_pruning,
                        )
                        score = witness_energy(result, p, args.bins, args.threshold, args.relative_gap)
                        entry.update(
                            num_edges=len(p.edges),
                            actual_outlier_ratio=float(1.0 - p.inlier_mask.mean()),
                            certified=bool(result.certified),
                            energy=score,
                            upper_bound=float(result.upper_bound),
                            median_error_deg=float(np.median(rotation_errors_deg(result.angles, p.gt_angles))),
                            coarse_labels=result.coarse_labels.tolist(),
                            timing=result.timing,
                        )
                    except Exception as exc:
                        entry.update(certified=False, error=str(exc))
                    entry["wall_s"] = time.perf_counter() - start
                    entry["met_target"] = bool(entry["certified"] and entry["wall_s"] <= args.wall_limit)
                    total += 1
                    certified += int(entry["certified"])
                    within_target += int(entry["met_target"])
                    output.write(json.dumps(entry, allow_nan=False) + "\n")
                    output.flush()
                    status = "certified" if entry["certified"] else "uncertified"
                    err = f"{entry['median_error_deg']:.2f}deg" if "median_error_deg" in entry else "error"
                    print(
                        f"{graph:10s} outliers={ratio:.2f} seed={seed}: "
                        f"{status}, median_err={err}, {entry['wall_s']:.3f}s",
                        flush=True,
                    )
    print(f"Certified {certified}/{total}; within {args.wall_limit:g}s: {within_target}/{total}; saved {args.out}")
    return int(args.require_all and within_target != total)


if __name__ == "__main__":
    raise SystemExit(main())
