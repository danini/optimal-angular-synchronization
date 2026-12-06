"""2D pose-graph optimization (PGO) rotation synchronization benchmark (Sec. 4.4 / App. E).

Downloads the six standard planar SLAM pose graphs distributed with Carlone & Censi (TRO'14)
(INTEL, CSAIL, FR079, MITb, M3500, City10000), corrupts a fraction f of loop-closure
rotations with Uniform[0, 2*pi) outliers while keeping odometry edges clean, and evaluates
our three solver variants (Ours-MRF, Ours-Pruned, Ours-Full) alongside l1-IRLS, Spectral,
CEMP, CircReg, GNC, and Odometry dead-reckoning.

Examples
--------
    python benchmarks/run_pgo.py --download-only                 # fetch all 6 datasets
    python benchmarks/run_pgo.py --quick --jobs 4                # all 6 datasets, f=0.5
    python benchmarks/run_pgo.py --datasets INTEL CSAIL --jobs 4 # selected datasets
    python benchmarks/run_pgo.py --paper --jobs 8                # full paper sweep
    python benchmarks/run_pgo.py --certification                 # BnB certification sweep
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import urllib.request

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve

# Prefer a native module built in this checkout when running directly from source.
_source = Path(__file__).resolve().parents[1] / "python"
if any((_source / "pyoptrot1d" / ("_core" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
    sys.path.insert(0, str(_source))

import pyoptrot1d
from pyoptrot1d.synthetic import rotation_errors_deg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines  # noqa: E402
from baselines import angle_wrap  # noqa: E402

# Official 2D pose-graph datasets from https://lucacarlone.mit.edu/datasets/
DATASETS = {
    "INTEL": {
        "filename": "input_INTEL_g2o.g2o",
        "url": "https://www.dropbox.com/s/vcz8cag7bo0zlaj/input_INTEL_g2o.g2o?dl=1",
        "sha256": "e648e42b1f24ab01cce76f56c8d8dad0b606f712afe2b92356bf26f195c602be",
        "expected": (1228, 1483),
    },
    "CSAIL": {
        "filename": "CSAIL_P_toro.graph",
        "url": "https://www.dropbox.com/s/39ac3s1pc5u1it2/CSAIL_P_toro.graph?dl=1",
        "sha256": "fcf4de76b262e7f58ea64b8c5db806fec926a519d2f5d85fcc9c553f8f82fa98",
        "expected": (1045, 1172),
    },
    "FR079": {
        "filename": "FR079_P_toro.graph",
        "url": "https://www.dropbox.com/s/1v8m4s3ko1fg06p/FR079_P_toro.graph?dl=1",
        "sha256": "ba53624ae4ed843258359c8e5713e7456943b6daf2e4a17b800a90e170d7e659",
        "expected": (989, 1217),
    },
    "MITb": {
        "filename": "input_MITb_g2o.g2o",
        "url": "https://www.dropbox.com/s/d8fcn1jg1mebx8f/input_MITb_g2o.g2o?dl=1",
        "sha256": "e5922be0d0689c7a5bc04c58adf3a8e697e240bdd7691cc4218470eaf92956eb",
        "expected": (808, 827),
    },
    "M3500": {
        "filename": "input_M3500_g2o.g2o",
        "url": "https://www.dropbox.com/s/gmdzo74b3tzvbrw/input_M3500_g2o.g2o?dl=1",
        "sha256": "1883593980e602b11bd0ba95799c969e59ee8a6892bdb2a3a48f495459efe9d8",
        "expected": (3500, 5453),
    },
    "CITY10000": {
        "filename": "M10000_P_toro.graph",
        "url": "https://www.dropbox.com/s/in3dlnrxfhddfti/M10000_P_toro.graph?dl=1",
        "sha256": "fe3f14de6f510c403163a374ca0894c21941ef00962038265c7571001c1e0c7b",
        "expected": (10000, 64311),
    },
}

DEFAULT_LEVELS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]
CITY10000_DEFAULT_LEVELS = [0.1, 0.25, 0.5]
PAPER_SEEDS = {
    "INTEL": 5,
    "CSAIL": 5,
    "FR079": 5,
    "MITb": 5,
    "M3500": 3,
    "CITY10000": 2,
}
AUC_THRESHOLDS = (3.0, 5.0, 10.0)
CLASSIFY_TAU_DEG = 5.0

OURS_PARAMS = dict(
    inlier_threshold_deg=3.5,
    num_levels=12,
    classification_threshold_deg=20.0,
    bridge_components=True,
)

# CEMP's pure-Python 3-cycle loop is intractable on City10000's 64k edges (App. E).
CITY10000_SKIP_METHODS = ("CEMP",)
# Dense O(N^2 K) moment matrices for retained-only progressive certification exceed
# practical memory above N=2048 (M3500 and CITY10000); Ours-Full falls back to sparse
# native C++ cycle BnB on those graphs.
PRUNED_MAX_NODES = 2048


def _warmup_cuda(backend: str, device: str):
    if backend != "progressive" or device == "cpu":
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


# ---------------------------------------------------------------------------
# Downloading and parsing
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset(name: str, data_dir: Path, *, allow_download: bool = True) -> Path:
    """Return local path for dataset ``name``, downloading and verifying it if missing."""
    spec = DATASETS[name]
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / spec["filename"]
    if path.is_file():
        if _sha256_file(path) == spec["sha256"]:
            return path
        if not allow_download:
            raise RuntimeError(
                f"checksum mismatch for existing {path}; remove it or rerun without --no-download"
            )
        print(f"Checksum mismatch for {path}; re-downloading...", flush=True)
    elif not allow_download:
        raise FileNotFoundError(
            f"{path} not found and --no-download was set "
            f"(source: https://lucacarlone.mit.edu/datasets/)"
        )

    print(f"Downloading {name} ({spec['filename']})...", end=" ", flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(spec["url"], headers={"User-Agent": "pyoptrot1d-pgo-benchmark"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            n_bytes = 0
            for chunk in iter(lambda: resp.read(1 << 16), b""):
                out.write(chunk)
                n_bytes += len(chunk)
        digest = _sha256_file(tmp)
        if digest != spec["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"downloaded {spec['filename']} failed SHA-256 check "
                f"(got {digest[:16]}, expected {spec['sha256'][:16]})"
            )
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"{n_bytes / 1024:.0f} KB OK", flush=True)
    return path


def parse_pose_graph(path: Path):
    """Parse g2o (VERTEX_SE2/EDGE_SE2) or TORO (VERTEX2/EDGE2) planar pose graphs.

    Returns ``(N, pairs, rel_angles, odom_mask)`` with ``rel_angles`` in ``[0, 2*pi)``
    following ``dtheta = theta_j - theta_i`` and ``odom_mask`` marking ``|i - j| == 1``.
    """
    vertex_ids = set()
    pairs, rel_angles = [], []
    with path.open() as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] in ("VERTEX_SE2", "VERTEX2"):
                vertex_ids.add(int(tok[1]))
            elif tok[0] in ("EDGE_SE2", "EDGE2"):
                i, j = int(tok[1]), int(tok[2])
                if i == j:
                    continue
                dtheta = float(tok[5])
                pairs.append((i, j))
                rel_angles.append(dtheta % (2.0 * np.pi))

    ids = sorted(vertex_ids)
    if ids != list(range(len(ids))):
        remap = {v: k for k, v in enumerate(ids)}
        pairs = [(remap[i], remap[j]) for i, j in pairs]
    n_nodes = len(ids)
    odom_mask = np.array([abs(j - i) == 1 for i, j in pairs], dtype=bool)
    return n_nodes, pairs, np.array(rel_angles, dtype=np.float64), odom_mask


def corrupt_loops(rel_angles, odom_mask, frac: float, seed: int):
    """Replace a fraction ``frac`` of loop-closure rotations with Uniform[0, 2*pi).

    Odometry edges remain clean (standard robust-PGO protocol).
    """
    rng = np.random.RandomState(seed)
    rel = rel_angles.copy()
    inlier_mask = np.ones(len(rel), dtype=bool)
    loop_idx = np.where(~odom_mask)[0]
    n_out = int(round(frac * len(loop_idx)))
    if n_out > 0:
        corrupt_idx = rng.choice(loop_idx, n_out, replace=False)
        rel[corrupt_idx] = rng.uniform(0.0, 2.0 * np.pi, n_out)
        inlier_mask[corrupt_idx] = False
    return rel, inlier_mask


# ---------------------------------------------------------------------------
# Scalable baseline shims (algorithms identical to baselines.py; dense -> sparse)
# ---------------------------------------------------------------------------

def spectral_sync_sparse(n_nodes, pairs, rel_angles, **kwargs):
    """Singer's spectral synchronization using a sparse top-eigenvector solve."""
    rows, cols, vals = [], [], []
    for k, (i, j) in enumerate(pairs):
        z = np.exp(-1j * rel_angles[k])
        rows.append(i); cols.append(j); vals.append(z)
        rows.append(j); cols.append(i); vals.append(np.conj(z))
    H = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=complex)
    try:
        _, v = eigsh(H, k=1, which="LA", tol=1e-8, maxiter=5000)
        angles = np.angle(v[:, 0]) % (2.0 * np.pi)
    except Exception:
        angles = np.zeros(n_nodes)
    angles = (angles - angles[0]) % (2.0 * np.pi)
    return {i: float(angles[i]) for i in range(n_nodes)}


def gnc_sparse(n_nodes, pairs, rel_angles, max_outer=20, max_inner=10,
               mu_init=1.0, mu_factor=1.4, **kwargs):
    """GNC-TLS identical to baselines.gnc, replacing dense solves with sparse spsolve."""
    angles_dict = spectral_sync_sparse(n_nodes, pairs, rel_angles)
    angles = np.array([angles_dict[i] for i in range(n_nodes)], dtype=np.float64)
    n_edges = len(pairs)

    ij = np.asarray(pairs, dtype=np.int64)
    src, dst = ij[:, 0], ij[:, 1]
    rel_arr = np.asarray(rel_angles, dtype=np.float64)
    row_idx = np.repeat(np.arange(n_edges), 2)
    col_idx = ij.reshape(-1)
    data = np.tile([-1.0, 1.0], n_edges)
    A = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_edges, n_nodes))
    gauge = sparse.csr_matrix(([1e6], ([0], [0])), shape=(n_nodes, n_nodes))

    mu = mu_init
    c2 = np.deg2rad(5.0) ** 2

    for _ in range(max_outer):
        residuals = angle_wrap(angles[dst] - angles[src] - rel_arr)
        r2 = residuals ** 2
        lo, hi = mu * c2 / (mu + 1.0), c2 * (mu + 1.0) / mu
        weights = np.zeros(n_edges)
        weights[r2 <= lo] = 1.0
        mid = (r2 > lo) & (r2 <= hi)
        weights[mid] = ((np.sqrt(hi) - np.sqrt(r2[mid])) / (np.sqrt(hi) - np.sqrt(lo))) ** 2

        for _ in range(max_inner):
            residuals = angle_wrap(angles[dst] - angles[src] - rel_arr)
            W = sparse.diags(np.maximum(weights, 1e-10))
            AtWA = (A.T @ W @ A + gauge).tocsc()
            rhs = A.T @ (W @ residuals)
            rhs[0] += 1e6 * angle_wrap(angles[0])
            try:
                step = spsolve(AtWA, rhs)
                if np.any(np.isnan(step)):
                    break
            except Exception:
                break
            angles = (angles - step) % (2.0 * np.pi)
            if np.max(np.abs(step)) < 1e-6:
                break

        mu *= mu_factor
        if mu > 1e6:
            break
    return {i: float(angles[i]) for i in range(n_nodes)}


def odometry_deadreckoning(n_nodes, pairs, rel_angles, **kwargs):
    """Integrate the odometry chain (|i - j| == 1) and ignore all loop closures."""
    step = {}
    for k, (i, j) in enumerate(pairs):
        if j == i + 1 and i not in step:
            step[i] = rel_angles[k]
        elif i == j + 1 and j not in step:
            step[j] = (-rel_angles[k]) % (2.0 * np.pi)
    angles = np.zeros(n_nodes)
    for i in range(1, n_nodes):
        angles[i] = (angles[i - 1] + step.get(i - 1, 0.0)) % (2.0 * np.pi)
    return {i: float(angles[i]) for i in range(n_nodes)}


# Make CEMP and CircReg use the sparse spectral solver on large pose graphs.
baselines.spectral_sync = spectral_sync_sparse

OURS_METHODS = ["Ours-MRF", "Ours-Pruned", "Ours-Full"]
BASELINES = {
    "L1-IRLS": baselines.l1_irls,
    "Spectral": spectral_sync_sparse,
    "CEMP": baselines.cemp,
    "CircReg": baselines.circular_regression,
    "GNC": gnc_sparse,
    "Odometry": odometry_deadreckoning,
}
ALL_METHODS = [*OURS_METHODS, *BASELINES]


# ---------------------------------------------------------------------------
# Metrics and reference (pseudo-GT)
# ---------------------------------------------------------------------------

def auc_at(errors_deg, threshold: float) -> float:
    e = np.minimum(np.asarray(errors_deg, dtype=np.float64), threshold)
    return float(np.mean(1.0 - e / threshold))


def classify_posthoc(est_angles, n_nodes, pairs, rel_angles, tau_deg=CLASSIFY_TAU_DEG):
    """Residual-based inlier classification applied identically to every method."""
    if isinstance(est_angles, dict):
        est = np.array([est_angles.get(i, 0.0) for i in range(n_nodes)], dtype=np.float64)
    else:
        est = np.asarray(est_angles, dtype=np.float64)
    ij = np.asarray(pairs, dtype=np.int64)
    r = np.abs(angle_wrap(est[ij[:, 1]] - est[ij[:, 0]] - np.asarray(rel_angles, dtype=np.float64)))
    return r < np.deg2rad(tau_deg)


def instance_metrics(est_angles, gt_angles, n_nodes, pairs, rel_angles, gt_inlier_mask, elapsed_s):
    errors = rotation_errors_deg(est_angles, gt_angles)
    pred = classify_posthoc(est_angles, n_nodes, pairs, rel_angles)
    true = np.asarray(gt_inlier_mask, dtype=bool)
    tp = int(np.sum(pred & true))
    precision = tp / max(int(np.sum(pred)), 1)
    recall = tp / max(int(np.sum(true)), 1)
    return {
        "median_error": float(np.median(errors)),
        "mean_error": float(np.mean(errors)),
        "max_error": float(np.max(errors)),
        **{f"auc{int(t)}": auc_at(errors, t) for t in AUC_THRESHOLDS},
        "precision": float(precision),
        "recall": float(recall),
        "time": float(elapsed_s),
    }


def compute_pseudo_gt(name: str, n_nodes, pairs, rel_angles, cache_dir: Path, num_threads: int):
    """Rotation-only reference: our solver with native cycle BnB on the uncorrupted graph."""
    cache = cache_dir / f"{name}_pseudo_gt.json"
    if cache.is_file():
        with cache.open() as f:
            d = json.load(f)
        angles = np.array([d["angles"][str(i)] for i in range(n_nodes)], dtype=np.float64)
        return angles, d["meta"]

    t0 = time.perf_counter()
    res = pyoptrot1d.solve(
        n_nodes,
        pairs,
        rel_angles,
        skip_bnb=False,
        bnb_time_budget_s=10.0,
        certification_backend="cycle",
        num_threads=num_threads,
        **OURS_PARAMS,
    )
    meta = {
        "certified": bool(res.certified),
        "energy": float(res.energy),
        "upper_bound": float(res.upper_bound),
        "time": float(time.perf_counter() - t0),
        "inliers": int(np.sum(res.inlier_mask)),
        "edges": len(pairs),
    }
    with cache.open("w") as f:
        json.dump(
            {"angles": {str(i): float(res.angles[i]) for i in range(n_nodes)}, "meta": meta},
            f,
        )
    return res.angles, meta


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def _run_baseline(method_name, n_nodes, pairs, rel_list, gt_angles, gt_inlier_mask):
    baselines.spectral_sync = spectral_sync_sparse
    fn = BASELINES[method_name]
    t0 = time.perf_counter()
    try:
        est = fn(n_nodes, pairs, rel_list)
    except Exception as exc:
        return method_name, {"error": repr(exc)}
    elapsed = time.perf_counter() - t0
    return method_name, instance_metrics(
        est, gt_angles, n_nodes, pairs, np.asarray(rel_list), gt_inlier_mask, elapsed
    )


def run_dataset(
    name: str,
    levels,
    seeds: int,
    methods,
    data_dir: Path,
    out_dir: Path,
    *,
    allow_download: bool,
    solve_kwargs: dict,
    pruned_budget: float,
    full_budget: float,
    executor=None,
):
    path = ensure_dataset(name, data_dir, allow_download=allow_download)
    n_nodes, pairs, rel_angles, odom_mask = parse_pose_graph(path)
    n_loops = int(np.sum(~odom_mask))
    print(
        f"\n== {name}: N={n_nodes} E={len(pairs)} odometry={int(np.sum(odom_mask))} loops={n_loops}",
        flush=True,
    )
    expected = DATASETS[name]["expected"]
    if (n_nodes, len(pairs)) != expected:
        print(f"   WARNING: expected N={expected[0]} E={expected[1]}", flush=True)

    gt_angles, gt_meta = compute_pseudo_gt(
        name, n_nodes, pairs, rel_angles, data_dir, solve_kwargs["num_threads"]
    )
    print(
        f"   reference: certified={gt_meta['certified']} "
        f"inliers={gt_meta['inliers']}/{gt_meta['edges']} ({gt_meta['time']:.1f}s)",
        flush=True,
    )

    use_methods = []
    for m in methods:
        if name == "CITY10000" and m in CITY10000_SKIP_METHODS:
            continue
        if m == "Ours-Pruned" and n_nodes > PRUNED_MAX_NODES:
            print(
                f"   skipping Ours-Pruned on {name} (N={n_nodes} > {PRUNED_MAX_NODES} "
                f"dense moment-matrix limit)",
                flush=True,
            )
            continue
        use_methods.append(m)

    results = {m: {} for m in use_methods}
    results["_meta"] = {
        "N": n_nodes,
        "E": len(pairs),
        "loops": n_loops,
        "pseudo_gt": gt_meta,
    }

    for frac in levels:
        inst_seeds = [1000] if frac == 0.0 else [1000 + s for s in range(seeds)]
        per_method = {m: [] for m in use_methods}
        for seed in inst_seeds:
            rel_c, gt_inl = corrupt_loops(rel_angles, odom_mask, frac, seed)
            rel_list = rel_c.tolist()

            futures = []
            for m in use_methods:
                if m in OURS_METHODS:
                    t0 = time.perf_counter()
                    try:
                        if m == "Ours-MRF":
                            res = pyoptrot1d.solve(
                                n_nodes,
                                pairs,
                                rel_c,
                                skip_bnb=True,
                                num_threads=solve_kwargs["num_threads"],
                                **OURS_PARAMS,
                            )
                        elif m == "Ours-Pruned":
                            res = pyoptrot1d.solve(
                                n_nodes,
                                pairs,
                                rel_c,
                                retained_only=True,
                                bnb_time_budget_s=pruned_budget,
                                **solve_kwargs,
                                **OURS_PARAMS,
                            )
                        else:  # Ours-Full
                            res = pyoptrot1d.solve(
                                n_nodes,
                                pairs,
                                rel_c,
                                bnb_time_budget_s=full_budget,
                                **solve_kwargs,
                                **OURS_PARAMS,
                            )
                    except Exception as exc:
                        per_method[m].append({"error": repr(exc)})
                        continue
                    met = instance_metrics(
                        res.angles, gt_angles, n_nodes, pairs, rel_c, gt_inl, time.perf_counter() - t0
                    )
                    if m != "Ours-MRF":
                        met["certified"] = bool(res.certified)
                    met["timing"] = {
                        k: float(res.timing[k])
                        for k in (
                            "icm_ms",
                            "bnb_ms",
                            "progressive_ms",
                            "graphcut_ms",
                            "classify_ms",
                            "irls_ms",
                            "total_ms",
                        )
                        if k in res.timing
                    }
                    per_method[m].append(met)
                elif executor is not None:
                    futures.append(
                        executor.submit(
                            _run_baseline, m, n_nodes, pairs, rel_list, gt_angles, gt_inl
                        )
                    )
                else:
                    mname, met = _run_baseline(m, n_nodes, pairs, rel_list, gt_angles, gt_inl)
                    per_method[mname].append(met)
            for fut in futures:
                mname, met = fut.result()
                per_method[mname].append(met)

        for m in use_methods:
            ok = [r for r in per_method[m] if "error" not in r]
            results[m][str(frac)] = per_method[m]
            if ok:
                med = np.mean([r["median_error"] for r in ok])
                mean = np.mean([r["mean_error"] for r in ok])
                prec = np.mean([r["precision"] for r in ok])
                rec = np.mean([r["recall"] for r in ok])
                t = np.mean([r["time"] for r in ok])
                print(
                    f"   f={frac:<4g} {m:<11} med={med:6.2f}deg  mean={mean:6.2f}deg  "
                    f"P/R={prec:.2f}/{rec:.2f}  t={t:6.2f}s",
                    flush=True,
                )
            else:
                print(
                    f"   f={frac:<4g} {m:<11} FAILED: {per_method[m][0].get('error')}",
                    flush=True,
                )

    out_path = out_dir / f"pgo2d_{name}.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=1)
    print(f"   saved {out_path}", flush=True)
    return results


def run_certification(
    datasets,
    levels,
    budgets,
    data_dir: Path,
    out_dir: Path,
    *,
    allow_download: bool,
    num_threads: int,
):
    """Run native C++ cycle BnB certification across budgets (sparse O(EK) memory)."""
    rows = []
    for name in datasets:
        path = ensure_dataset(name, data_dir, allow_download=allow_download)
        n_nodes, pairs, rel_angles, odom_mask = parse_pose_graph(path)
        for frac in levels:
            rel_c, _ = corrupt_loops(rel_angles, odom_mask, frac, 1000)
            for budget in budgets:
                t0 = time.perf_counter()
                res = pyoptrot1d.solve(
                    n_nodes,
                    pairs,
                    rel_c,
                    skip_bnb=False,
                    bnb_time_budget_s=budget,
                    certification_backend="cycle",
                    num_threads=num_threads,
                    **OURS_PARAMS,
                )
                elapsed = time.perf_counter() - t0
                row = {
                    "dataset": name,
                    "N": n_nodes,
                    "frac": frac,
                    "budget": budget,
                    "certified": bool(res.certified),
                    "energy": float(res.energy),
                    "upper_bound": float(res.upper_bound),
                    "bnb_nodes": int(res.timing.get("bnb_nodes", 0)),
                    "time": float(elapsed),
                }
                rows.append(row)
                print(
                    f"{name:<9} f={frac:<4g} budget={budget:5.0f}s -> "
                    f"certified={row['certified']} nodes={row['bnb_nodes']} t={elapsed:.1f}s",
                    flush=True,
                )
                if row["certified"]:
                    break
    out_path = out_dir / "pgo2d_certification.json"
    with out_path.open("w") as f:
        json.dump(rows, f, indent=1)
    print(f"saved {out_path}", flush=True)


def print_summary_table(all_results, methods, frac=0.5):
    """Print a compact summary table at corruption level ``frac`` (mirrors Table 3)."""
    datasets = [ds for ds, res in all_results.items() if any(str(frac) in res.get(m, {}) for m in methods)]
    if not datasets:
        available = sorted(
            {float(f) for res in all_results.values() for m in methods for f in res.get(m, {})}
        )
        if not available:
            return
        frac = available[-1]
        datasets = [ds for ds, res in all_results.items() if any(str(frac) in res.get(m, {}) for m in methods)]
    print(f"\n=== Summary at f={frac:g}: median heading error (deg) / runtime (s) ===")
    header = f"{'Method':<12}" + "".join(f"{ds:>19}" for ds in datasets)
    print(header)
    print("-" * len(header))
    for m in methods:
        cols = []
        for ds in datasets:
            runs = [r for r in all_results[ds].get(m, {}).get(str(frac), []) if "error" not in r]
            if runs:
                med = np.mean([r["median_error"] for r in runs])
                t = np.mean([r["time"] for r in runs])
                cols.append(f"{med:5.2f}deg ({t:5.1f}s)")
            else:
                cols.append("--")
        print(f"{m:<12}" + "".join(f"{c:>19}" for c in cols))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=None,
        help="datasets to evaluate (default: all 6)",
    )
    ap.add_argument(
        "--levels",
        nargs="+",
        type=float,
        default=None,
        help="loop-closure corruption fractions (default: paper levels, or [0.5] under --quick)",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="random seeds per nonzero corruption level (default: paper counts, or 1 under --quick)",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS,
        default=None,
        help="methods to evaluate",
    )
    ap.add_argument(
        "--backend",
        choices=["progressive", "cycle"],
        default="progressive",
        help="certification backend for Ours-Pruned / Ours-Full (default: progressive)",
    )
    ap.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="device for progressive certification",
    )
    ap.add_argument(
        "--pruned-budget",
        type=float,
        default=None,
        help="time budget (s) for Ours-Pruned (default: 120s, or 5s with --quick)",
    )
    ap.add_argument(
        "--full-budget",
        type=float,
        default=None,
        help="time budget (s) for Ours-Full (default: 300s, or 10s with --quick)",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=OURS_PARAMS["inlier_threshold_deg"],
        help="inlier threshold tau (deg) for Ours variants (default: 3.5)",
    )
    ap.add_argument(
        "--relative-gap",
        type=float,
        default=0.01,
        help="target relative optimality gap for certified variants",
    )
    ap.add_argument("--data-dir", type=Path, default=Path("data/pgo2d"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/pgo2d"))
    ap.add_argument(
        "--download-only",
        action="store_true",
        help="download and verify the requested datasets without running benchmarks",
    )
    ap.add_argument(
        "--no-download",
        action="store_true",
        help="fail instead of downloading missing dataset files",
    )
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for baselines")
    ap.add_argument("--threads", type=int, default=0, help="worker threads for Ours (0 = auto)")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="fast check: all 6 datasets at f=0.5 (1 seed, 5s/10s certification budgets)",
    )
    ap.add_argument(
        "--paper",
        action="store_true",
        help="full paper sweep across all 6 datasets (Tables 3, 8, 9, 10)",
    )
    ap.add_argument(
        "--certification",
        action="store_true",
        help="run the BnB certification sweep across budgets instead of the corruption sweep",
    )
    ap.add_argument(
        "--cert-budgets",
        nargs="+",
        type=float,
        default=[10.0, 60.0, 300.0],
        help="BnB time budgets (s) for --certification",
    )
    args = ap.parse_args()

    OURS_PARAMS["inlier_threshold_deg"] = args.threshold

    if args.methods is None:
        methods = [m for m in ALL_METHODS if not (args.backend == "cycle" and m == "Ours-Pruned")]
    else:
        methods = list(args.methods)
        if args.backend == "cycle" and "Ours-Pruned" in methods:
            ap.error("--methods Ours-Pruned requires --backend progressive")

    pruned_budget = args.pruned_budget if args.pruned_budget is not None else (5.0 if args.quick else 120.0)
    full_budget = args.full_budget if args.full_budget is not None else (10.0 if args.quick else 300.0)

    if args.datasets is not None:
        datasets = args.datasets
    elif args.certification:
        datasets = [d for d in DATASETS if d != "CITY10000"]
    else:
        datasets = list(DATASETS)

    if args.download_only:
        for name in datasets:
            ensure_dataset(name, args.data_dir, allow_download=not args.no_download)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.certification:
        cert_levels = args.levels if args.levels is not None else [0.0, 0.25]
        run_certification(
            datasets,
            cert_levels,
            args.cert_budgets,
            args.data_dir,
            args.out_dir,
            allow_download=not args.no_download,
            num_threads=args.threads,
        )
        return

    _warmup_cuda(args.backend, args.device)
    solve_kwargs = dict(
        certification_backend=args.backend,
        certification_device=args.device,
        relative_gap_tolerance=args.relative_gap,
        num_threads=args.threads,
    )

    all_results = {}
    # Use 'spawn' rather than Linux's default 'fork': the parent initializes CUDA,
    # PyTorch, and OpenMP thread pools before submitting baseline jobs, and forking
    # a multi-threaded CUDA/OpenMP process deadlocks child workers.
    executor = (
        ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn"))
        if args.jobs > 1
        else None
    )
    try:
        for name in datasets:
            if args.levels is not None:
                levels = args.levels
            elif args.quick:
                levels = [0.5]
            elif name == "CITY10000":
                levels = CITY10000_DEFAULT_LEVELS
            else:
                levels = DEFAULT_LEVELS

            if args.seeds is not None:
                seeds = args.seeds
            elif args.quick:
                seeds = 1
            else:
                seeds = PAPER_SEEDS[name]

            all_results[name] = run_dataset(
                name,
                levels,
                seeds,
                methods,
                args.data_dir,
                args.out_dir,
                allow_download=not args.no_download,
                solve_kwargs=solve_kwargs,
                pruned_budget=pruned_budget,
                full_budget=full_budget,
                executor=executor,
            )
    finally:
        if executor is not None:
            executor.shutdown()

    print_summary_table(all_results, methods, frac=0.5)


if __name__ == "__main__":
    main()
