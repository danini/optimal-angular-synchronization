"""Synthetic evaluation: our certified solver vs. baselines (Fig. 2 of the paper).

Three sweeps on three graph topologies (N = 50 nodes by default):

* outlier : outlier ratio eta in {0, 0.1, ..., 0.9}, noise 2 deg
* noise   : measurement noise in {0.1, ..., 10} deg, eta = 50%
* gravity : per-node gravity (yaw-bias) noise in {0, ..., 10} deg, eta = 50%, noise 2 deg

Every (level, seed) instance is solved by every method; per-instance median,
mean and max angular errors and runtimes are written to
``<out-dir>/<sweep>_sweep_<graph>.json`` in the format read by
``plot_synthetic.py``.

Examples
--------
    python benchmarks/run_synthetic.py --quick                 # a few minutes
    python benchmarks/run_synthetic.py --sweep outlier --graph full --seeds 10
    python benchmarks/run_synthetic.py --paper                 # Fig. 2, many hours
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

import pyoptrot1d
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import circular_regression, cemp, gnc, l1_irls, spectral_sync  # noqa: E402

SWEEPS = {
    # name: (levels, levels used by --quick)
    "outlier": ([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [0.0, 0.4, 0.6, 0.8]),
    "noise": ([0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0], [0.5, 2.0, 5.0]),
    "gravity": ([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0], [0.0, 2.0, 5.0]),
}
GRAPHS = ["full", "sparse", "sequential"]


def run_ours(n, edges, rel):
    return pyoptrot1d.solve(n, edges, rel).angles


METHODS = {
    "Ours": run_ours,
    "L1-IRLS": l1_irls,
    "Spectral": spectral_sync,
    "CEMP": cemp,
    "CircReg": circular_regression,
    "GNC": gnc,
}


def make_problem(sweep, level, graph, n, seed, noise_deg, outlier_ratio):
    if sweep == "outlier":
        return generate_problem(n, graph, noise_deg, level, 0.0, seed)
    if sweep == "noise":
        return generate_problem(n, graph, level, outlier_ratio, 0.0, seed)
    if sweep == "gravity":
        return generate_problem(n, graph, noise_deg, outlier_ratio, level, seed)
    raise ValueError(sweep)


def run_sweep(sweep, graph, levels, seeds, methods, n, noise_deg, outlier_ratio):
    results = defaultdict(lambda: defaultdict(list))
    for level in levels:
        for s in range(seeds):
            p = make_problem(sweep, level, graph, n, 1000 + s, noise_deg, outlier_ratio)
            edges, rel = p.edges, p.rel_angles.tolist()
            for name in methods:
                t0 = time.time()
                try:
                    est = METHODS[name](p.num_nodes, edges, rel)
                except Exception as exc:  # a failing baseline must not stop the sweep
                    print(f"    {name} failed ({sweep}={level}, seed {1000 + s}): {exc}")
                    continue
                elapsed = time.time() - t0
                err = rotation_errors_deg(est, p.gt_angles)
                results[name][str(level)].append({
                    "median_error": float(np.median(err)),
                    "mean_error": float(np.mean(err)),
                    "max_error": float(np.max(err)),
                    "time": elapsed,
                })
        print_level(sweep, level, results, methods)
    return results


def print_level(sweep, level, results, methods):
    cells = []
    for name in methods:
        runs = results[name].get(str(level), [])
        if runs:
            med = np.mean([r["median_error"] for r in runs])
            t = np.mean([r["time"] for r in runs])
            cells.append(f"{name} {med:6.2f}deg {t:6.2f}s")
    print(f"  {sweep}={level:<5}  " + " | ".join(cells), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=list(SWEEPS) + ["all"], default="outlier")
    ap.add_argument("--graph", choices=GRAPHS + ["all"], default="full")
    ap.add_argument("--seeds", type=int, default=10, help="instances per level (paper: 50)")
    ap.add_argument("--nodes", type=int, default=50, help="number of nodes N")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--noise", type=float, default=2.0,
                    help="inlier noise (deg) for the outlier and gravity sweeps")
    ap.add_argument("--outlier-ratio", type=float, default=0.5,
                    help="outlier ratio for the noise and gravity sweeps")
    ap.add_argument("--levels", type=float, nargs="+", default=None,
                    help="override the sweep levels")
    ap.add_argument("--quick", action="store_true",
                    help="all sweeps and graphs, 3 seeds, a few levels each")
    ap.add_argument("--paper", action="store_true",
                    help="all sweeps and graphs, all levels, 50 seeds (Fig. 2)")
    ap.add_argument("--out-dir", default="results/synthetic")
    args = ap.parse_args()

    sweeps = list(SWEEPS) if (args.sweep == "all" or args.quick or args.paper) else [args.sweep]
    graphs = GRAPHS if (args.graph == "all" or args.quick or args.paper) else [args.graph]
    seeds = 3 if args.quick else 50 if args.paper else args.seeds
    os.makedirs(args.out_dir, exist_ok=True)

    for graph in graphs:
        for sweep in sweeps:
            full, quick = SWEEPS[sweep]
            levels = args.levels or (quick if args.quick else full)
            print(f"\n== {sweep} sweep, {graph} graph, N={args.nodes}, {seeds} seeds ==", flush=True)
            res = run_sweep(sweep, graph, levels, seeds, args.methods, args.nodes,
                            args.noise, args.outlier_ratio)
            path = os.path.join(args.out_dir, f"{sweep}_sweep_{graph}.json")
            with open(path, "w") as f:
                json.dump({m: dict(v) for m, v in res.items()}, f, indent=1)
            print(f"  saved {path}")


if __name__ == "__main__":
    main()
