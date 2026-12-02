# Certifiably Optimal Robust Angular Synchronization

Official implementation of the NeurIPS 2026 paper
**"Certifiably Optimal Robust Angular Synchronization"**
by Daniel Barath, Keisuke Tateno, Marc Pollefeys and Federico Tombari.

Angular synchronization (rotation averaging on the circle *S¹*) recovers absolute
angles θ₁, …, θ_N from noisy pairwise differences θ_ij ≈ θ_j − θ_i, a large
fraction of which may be gross outliers. It is the core of gravity-aligned
structure-from-motion, multi-way point-cloud registration, planar pose-graph
SLAM and in-plane alignment in cryo-EM.

The solver discretises the circle, formulates the maximum-consensus problem as a
pairwise MRF and solves it by **branch-and-bound** with ICM-guided label pruning
and a node-constrained upper bound. When the search closes the optimality gap,
the bin-level solution comes with a **certificate of global optimality**. Binary
graph cuts then refine the bins to sub-degree resolution and IRLS polishes the
angles on the recovered inliers.

The repository contains

* **the engine**: a header-only C++17 library (`include/optrot1d/`) with
  Python bindings (`pyoptrot1d`);
* **the synthetic evaluation** of the paper (Fig. 2): our solver against
  ℓ₁-IRLS, Spectral, CEMP, CircReg and GNC on fully connected, sparse and
  sequential graphs under outlier, noise and gravity-noise sweeps.

---

## 1. Installation

### Requirements

| | |
|---|---|
| Python | ≥ 3.9 |
| C++ compiler | C++17 (GCC ≥ 8, Clang ≥ 7) |
| CMake | ≥ 3.18 (installed automatically by `pip` if missing) |
| Eigen 3 | optional — downloaded automatically if not found |
| OpenMP | optional — parallelises branch-and-bound |

### Install with pip

```bash
git clone https://github.com/danini/optimal-angular-synchronization.git
cd optimal-angular-synchronization
python -m pip install .
```

This compiles the C++ engine and installs the `pyoptrot1d` package (its only
runtime dependency is NumPy). To also run the benchmarks and the tests:

```bash
python -m pip install ".[bench,test]"     # adds SciPy, Matplotlib, pytest
```

Check the installation:

```bash
python -m pytest -q                       # 8 tests, a few seconds
python examples/quickstart.py
```

<details>
<summary>Platform notes</summary>

* **Ubuntu / Debian**: `sudo apt install build-essential libeigen3-dev` gives a
  compiler, Eigen and OpenMP (part of GCC).
* **macOS**: install the Xcode command-line tools (`xcode-select --install`).
  Apple Clang ships without OpenMP, so the package builds without it and
  branch-and-bound runs single-threaded; results are identical, only slower.
* **No internet during the build**: install Eigen system-wide (e.g.
  `libeigen3-dev`, `brew install eigen`), otherwise CMake downloads it.
* **Development install**: `python -m pip install -e . --no-build-isolation`
  (requires `scikit-build-core` and `pybind11` in the environment).

</details>

---

## 2. Quick start

```python
import numpy as np
import pyoptrot1d

# Graph with N = 4 nodes; rel_angles[k] ≈ θ_j − θ_i (radians) for edges[k] = (i, j).
edges = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)]
rel_angles = np.deg2rad([30.0, 45.0, 60.0, 75.0, 105.0, 200.0])   # the last one is an outlier

result = pyoptrot1d.solve(num_nodes=4, edges=edges, rel_angles=rel_angles)

print(np.rad2deg(result.angles))   # ≈ [0, 30, 75, 135], up to a global rotation
print(result.inlier_mask)          # [ True  True  True  True  True False]
print(result.certified, result.gap)
```

A larger example with a ground-truth comparison, `examples/quickstart.py`, solves
a fully connected 50-node graph (1225 measurements, 60 % outliers):

```
$ python examples/quickstart.py
edges: 1225  (outliers: 735)
angular error: median 0.30 deg, max 1.00 deg
inlier precision 0.870, recall 1.000
certified: False  (gap 0.1315)
runtime: 11.54 s
```

---

## 3. Usage

### `pyoptrot1d.solve(num_nodes, edges, rel_angles, **options) -> Result`

| argument | default | meaning |
|---|---|---|
| `num_nodes` | — | number of nodes N |
| `edges` | — | sequence of `(i, j)` with 0 ≤ i, j < N |
| `rel_angles` | — | measured θ_j − θ_i in radians (any range; wrapped to [0, 2π)) |
| `inlier_threshold_deg` | `5.0` | inlier threshold τ of the consensus objective; also sets the kernel width σ = τ |
| `num_bins` | `64` | grid size K (power of two ≥ 8), independent of τ; bin width α = 360°/K. Warns if τ + α > max(α, 3σ) (Proposition 1) |
| `num_levels` | `12` | total resolution levels (log₂K coarse + binary refinements); final resolution 360°/2^`num_levels` for any K (12 → 0.09°) |
| `classification_threshold_deg` | `20.0` | residual cutoff for the returned inlier mask and the IRLS inlier set |
| `bnb_time_budget_s` | `10.0` | wall-clock budget of branch-and-bound |
| `bnb_max_nodes` | `5_000_000` | node budget of branch-and-bound |
| `num_threads` | `0` | threads for branch-and-bound and the graph-cut stage; `0` uses the OpenMP default (`OMP_NUM_THREADS`, else all cores) |
| `skip_bnb` | `False` | skip branch-and-bound (faster, no certificate unless the ICM/TRW-S gap is already closed) |
| `use_irls` | `True` | polish the angles with L1-ADMM + Geman–McClure IRLS on the inliers |
| `verbose` | `False` | print per-stage progress |

`Result` fields:

| field | type | meaning |
|---|---|---|
| `angles` | `(N,)` float | estimated angles in [0, 2π), up to a global rotation (node 0 anchors the gauge) |
| `inlier_mask` | `(E,)` bool | edges whose residual is below `classification_threshold_deg` |
| `edge_residuals` | `(E,)` float | circular residual of every edge (radians) |
| `certified` | bool | `True` if the bin-level MRF labelling was certified optimal (see *Certificates* below) |
| `gap` | float | relative gap between the returned energy and the best upper bound found; 0 when branch-and-bound finished |
| `energy` | float | MRF energy of the returned labelling |
| `timing` | dict | per-stage times in ms (`icm_ms`, `bnb_ms`, `graphcut_ms`, `irls_ms`, `total_ms`) and `bnb_nodes` |

**Certificates.** The certificate concerns the discretised (bin-level) consensus
MRF; see the paper for how it relates to the continuous problem. The solver
first runs multi-start ICM (primal) and TRW-S (dual). The labelling is certified
right away if it satisfies TRW-S tree agreement or if the primal–dual gap is
below 0.5 %; otherwise branch-and-bound searches for a proof. A finished search
proves the labelling optimal among all labellings that keep every node within
its ICM-pruned candidate set F_i (Sec. 3.3 of the paper); labels pruned from F_i
are not covered. Branch-and-bound also certifies when its root bound is within
0.5 % of the incumbent (no search), or within 1 % after the search. If its
budget runs out, the best solution found is returned with `certified=False` and
the remaining `gap`, measured against the best bound over the part of the tree
not yet searched; raise `bnb_time_budget_s` / `bnb_max_nodes` to search longer.
A certificate from TRW-S tree agreement or a gap tolerance can come with a
positive `gap`.

**Baseline.** `pyoptrot1d.solve_irls_only(num_nodes, edges, rel_angles, sigma_deg=5.0)`
runs L1-ADMM + Geman–McClure IRLS on all edges (the ℓ₁-IRLS baseline).

### Synthetic problems

```python
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg

p = generate_problem(num_nodes=50, graph="sparse", noise_deg=2.0,
                     outlier_ratio=0.8, gravity_noise_deg=0.0, seed=1000)
res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles)
print(np.median(rotation_errors_deg(res.angles, p.gt_angles)))
```

`graph` is one of

* `"full"`: all N(N−1)/2 pairs;
* `"sparse"`: every node samples 20 of its incident edges (≈ 32 edges per node at N = 50);
* `"sequential"`: slowly drifting angles, each node linked to the next 10 nodes.

Outliers are uniform on [0, 2π), and every node keeps at least two inlier edges.

### C++

The engine is header-only (Eigen required, OpenMP optional):

```cpp
#include "optrot1d/rotation_averaging_1d.h"

std::vector<std::pair<int, int>> edges = {{0, 1}, {1, 2}, {0, 2}};
std::vector<double> rel_angles = {0.1, 0.2, 0.3};        // radians
RotAvg1DResult res = solve_1d_rotation_averaging(3, edges, rel_angles);
// res.angles (map node -> angle), res.inlier_mask, res.certified, res.gap
```

Build the full example with

```bash
cmake -B build -DOPTROT1D_BUILD_PYTHON=OFF -DOPTROT1D_BUILD_EXAMPLES=ON
cmake --build build -j
./build/quickstart
```

In your own CMake project, `add_subdirectory(optimal-angular-synchronization)`
with `OPTROT1D_BUILD_PYTHON=OFF` and link the `optrot1d` target.

---

## 4. Synthetic evaluation (Fig. 2 of the paper)

Requires `pip install ".[bench]"`. Methods: **Ours**, **ℓ₁-IRLS** (Chatterjee &
Govindu 2013), **Spectral** (Singer 2011), **CEMP** (Lerman & Shi 2022),
**CircReg** (Pan et al. 2024) and **GNC** (Yang et al. 2020); the baselines are in
`benchmarks/baselines.py`.

| sweep | varied parameter | fixed |
|---|---|---|
| `outlier` | outlier ratio η ∈ {0, 0.1, …, 0.9} | noise 2° |
| `noise` | noise σ ∈ {0.1, 0.25, 0.5, 1, 2, 3, 5, 7, 10}° | η = 50 % |
| `gravity` | per-node gravity noise σ_grav ∈ {0, 0.5, 1, 2, 3, 5, 7, 10}° | η = 50 %, noise 2° |

Each sweep runs on the three graph types with N = 50 nodes; instance *s* uses
seed 1000 + *s*.

```bash
# fast check: every sweep and graph, 3 seeds, a few levels each
python benchmarks/run_synthetic.py --quick

# one sweep on one graph type
python benchmarks/run_synthetic.py --sweep outlier --graph sparse --seeds 10

# the full evaluation of the paper (50 seeds per level)
python benchmarks/run_synthetic.py --paper

# plot the 3x3 grid (mean over seeds of the per-instance median error)
python benchmarks/plot_synthetic.py --results results/synthetic --out results/synthetic/benchmark_grid.pdf
```

Results are written to `results/synthetic/<sweep>_sweep_<graph>.json`. Every
entry holds the per-instance median, mean and maximum angular error (degrees)
and the runtime (seconds). Useful options are `--methods Ours CircReg`,
`--nodes 100`, `--levels 0.6 0.8`, `--noise`, `--outlier-ratio` and `--out-dir`.

**Runtime.** On fully connected 50-node graphs, our solver takes about 10–13 s
per instance at a 10 s branch-and-bound budget, and the baselines take under 1 s.
On a 10-core Intel i9-10900K, `--quick` (90 instances) takes about 15 minutes.
`--paper` (4,050 instances) takes about 12 hours, so we recommend running it as
parallel jobs, one `--sweep`/`--graph` combination per job.

---

## 5. Repository layout

```
include/optrot1d/        header-only C++ engine
  rotation_averaging_1d.h  full pipeline (entry point solve_1d_rotation_averaging)
  icm_solver_1d.h          multi-start ICM (primal)
  trws_solver_1d.h         TRW-S (dual bound)
  bnb_solver_1d.h          branch-and-bound with ICM-guided pruning + node-constrained bound
  graph_cut_solver.h       max-flow / QPBO for the binary refinement
  irls_solver_1d.h         L1-ADMM + Geman-McClure IRLS
src/bindings.cpp         pybind11 module pyoptrot1d._core
python/pyoptrot1d/       Python API (solve, solve_irls_only) and synthetic generator
benchmarks/              baselines, sweep runner and plotting
examples/                Python and C++ quick-start examples
tests/                   pytest suite
```

---

## Citation

```bibtex
@inproceedings{barath2026certifiably,
  title     = {Certifiably Optimal Robust Angular Synchronization},
  author    = {Barath, Daniel and Tateno, Keisuke and Pollefeys, Marc and Tombari, Federico},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
