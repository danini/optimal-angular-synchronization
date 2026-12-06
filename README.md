# Certifiably Optimal Robust Angular Synchronization

Official implementation of the NeurIPS 2026 paper
**"Certifiably Optimal Robust Angular Synchronization"**
by Daniel Barath, Keisuke Tateno, Marc Pollefeys and Federico Tombari.

Angular synchronization (rotation averaging on the circle *S¹*) recovers absolute
angles θ₁, …, θ_N from noisy pairwise differences θ_ij ≈ θ_j − θ_i, a large
fraction of which may be gross outliers. It is the core of gravity-aligned
structure-from-motion, multi-way point-cloud registration, planar pose-graph
SLAM and in-plane alignment in cryo-EM.

The solver discretises the circle into *K* bins and formulates the
maximum-consensus problem as a pairwise circulant MRF. It certifies the
coarse-grid solution using a **progressive certification** pipeline (one-hot
moment bounds on the ICM-retained box combined with full-grid Fourier,
shared-reference, pair-split, rotated-fusion, and conflict-window exterior
bounds, with a zero-dependency C++ circular-difference branch-and-bound
fallback). Binary graph cuts then refine the bins to sub-degree resolution and
IRLS polishes the angles on the recovered inliers.

The repository contains:

* **the engine**: a header-only C++17 library (`include/optrot1d/`) with
  pybind11 bindings (`pyoptrot1d._core`) and the progressive Python certifier
  (`pyoptrot1d._certification`);
* **synthetic evaluation (Fig. 2)**: our solver against ℓ₁-IRLS, Spectral,
  CEMP, CircReg and GNC on fully connected, sparse and sequential graphs under
  outlier, noise and gravity-noise sweeps;
* **2D pose-graph optimization benchmark (Sec. 4.4 / App. E)**: automatic
  download and evaluation on six standard planar SLAM pose graphs (INTEL,
  CSAIL, FR079, MITb, M3500, City10000);
* **certification benchmark**: end-to-end full-grid certification evaluation
  with independent witness verification.

---

## 1. Installation

### Requirements

| | |
|---|---|
| Python | ≥ 3.9 |
| C++ compiler | C++17 (GCC ≥ 8, Clang ≥ 7) |
| CMake | ≥ 3.18 (installed automatically by `pip` if missing) |
| Eigen 3 | optional — downloaded automatically if not found |
| OpenMP | optional — parallelises C++ branch-and-bound and graph cuts |
| PyTorch (CUDA or CPU) | optional — enables the default `"progressive"` certifier (falls back to C++ `"cycle"` BnB if absent) |

### Install with pip

```bash
git clone https://github.com/danini/optimal-angular-synchronization.git
cd optimal-angular-synchronization

# Core C++ engine (NumPy only; automatically uses C++ cycle BnB)
python -m pip install .

# Recommended: include PyTorch + SciPy for the default progressive certifier (CUDA or CPU)
python -m pip install ".[gpu]"

# Add benchmark plotting and pytest
python -m pip install ".[gpu,bench,test]"
```

Verify the installation:

```bash
python -m pytest -q
python examples/quickstart.py
```

<details>
<summary>Platform notes</summary>

* **Ubuntu / Debian**: `sudo apt install build-essential libeigen3-dev` provides a
  compiler, Eigen and OpenMP.
* **macOS**: install the Xcode command-line tools (`xcode-select --install`).
  Apple Clang ships without OpenMP, so the package builds single-threaded;
  results are identical, only slower.
* **Offline build**: install Eigen system-wide (`libeigen3-dev` / `brew install eigen`),
  otherwise CMake downloads it during the build.
* **Editable install**: `python -m pip install -e . --no-build-isolation`
  (requires `scikit-build-core` and `pybind11` in the environment).

</details>

---

## 2. Quick start

```python
import numpy as np
import pyoptrot1d

# Graph with N = 4 nodes; rel_angles[k] ≈ θ_j − θ_i (radians) for edges[k] = (i, j).
edges = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 3)]
rel_angles = np.deg2rad([30.0, 45.0, 60.0, 75.0, 105.0, 200.0])  # last edge is an outlier

result = pyoptrot1d.solve(num_nodes=4, edges=edges, rel_angles=rel_angles)

print(np.rad2deg(result.angles))      # ≈ [0, 30, 75, 135], up to a global rotation
print(result.inlier_mask)             # [ True  True  True  True  True False]
print(result.certified)               # True
```

`examples/quickstart.py` runs three versions of our method on the same graph:
1. **MRF** (`skip_bnb=True`)
2. **Pruned-label method** (`retained_only=True`, default 2-minute budget)
3. **Full progressive method** on the full grid (default 5-minute budget;
   selects CUDA when available, CPU otherwise, or falls back to native C++
   `"cycle"` BnB if PyTorch is not installed)

```bash
# Default 50-node sparse graph with 60% outliers
python examples/quickstart.py

# 100-node sparse graph with 70% outliers
python examples/quickstart.py --nodes 100 --outliers 0.7 --seed 1000

# Force CPU
python examples/quickstart.py --device cpu
```

---

## 3. Usage

### `pyoptrot1d.solve(num_nodes, edges, rel_angles, **options) -> Result`

| argument | default | meaning |
|---|---|---|
| `num_nodes` | — | number of nodes *N* |
| `edges` | — | sequence of `(i, j)` with 0 ≤ *i*, *j* < *N* |
| `rel_angles` | — | measured θ_j − θ_i in radians (wrapped to [0, 2π)) |
| `inlier_threshold_deg` | `5.0` | inlier threshold τ of the consensus objective; also sets kernel width σ = τ |
| `num_bins` | `64` | coarse grid size *K* (power of two ≥ 8), bin width α = 360°/*K*. Warns if τ + α > max(α, 3σ) (Proposition 1) |
| `num_levels` | `12` | total resolution levels (log₂*K* coarse + binary graph-cut refinements; 12 → 0.09°) |
| `classification_threshold_deg` | `20.0` | residual cutoff for `inlier_mask` and the IRLS inlier set |
| `sigma_deg` | `-1.0` | Gaussian kernel width in degrees (negative uses `inlier_threshold_deg`) |
| `bnb_time_budget_s` | `10.0` | wall-clock budget (seconds) for certification |
| `bnb_max_nodes` | `5_000_000` | tree-node budget for the `"cycle"` backend |
| `relative_gap_tolerance` | `0.01` | stop once a full-grid bound proves `energy >= (1 - tol) * optimum`; `0` requests absolute gap ≤ 10⁻⁶ |
| `certification_backend` | `"progressive"` | `"progressive"` (default; falls back to `"cycle"` if Torch is not installed) or `"cycle"` (native C++ cycle BnB) |
| `certification_device` | `"auto"` | `"auto"` (CUDA if available, else CPU), `"cuda"`, or `"cpu"` for `"progressive"` |
| `retained_only` | `False` | certify only the ICM-pruned label box (supported by both `"progressive"` and `"cycle"`) |
| `strict_pruning` | `False` | with `"progressive"`, keep seeking strict optimum-preserving label exclusions after certification |
| `num_threads` | `0` | parallel worker threads (`0` = OpenMP default for `"cycle"`, up to 6 for `"progressive"`) |
| `skip_bnb` | `False` | skip certification search and keep the multi-start ICM / TRW-S labelling |
| `use_irls` | `True` | polish angles with L1-ADMM + Geman–McClure IRLS on the recovered inliers |
| `bridge_components` | `True` | reconnect inlier components split by classification |
| `verbose` | `False` | print per-stage progress from the C++ engine |

### `Result` fields

| field | type | meaning |
|---|---|---|
| `angles` | `(N,)` float | estimated absolute angles in [0, 2π) (node 0 anchors the gauge) |
| `inlier_mask` | `(E,)` bool | edges with residual below `classification_threshold_deg` |
| `edge_residuals` | `(E,)` float | circular residual of each edge (radians) |
| `energy` | float | coarse-grid MRF objective of `coarse_labels` |
| `upper_bound` | float | verified upper bound on the full coarse-grid optimum |
| `certified` | bool | `True` if the coarse-grid solution is certified (within `relative_gap_tolerance`, default 1%), `False` otherwise |
| `coarse_labels` | `(N,)` int | coarse-grid witness prior to graph-cut and IRLS refinement |
| `timing` | dict | per-stage wall-clock timings in ms (`icm_ms`, `bnb_ms` / `progressive_ms`, `graphcut_ms`, `irls_ms`, `total_ms`) |

**Certificate scope.** Every reported upper bound and `certified` flag applies
to the truncated-Gaussian MRF on the full *K*-bin coarse grid (every bound is
independently checked in float64 with outward roundoff guards). Subsequent
binary graph-cut refinement and IRLS produce continuous angles and do not
inherit the discrete certificate. When the budget expires, the best coarse
witness is still refined, with `certified = False` unless a valid full-grid
bound certifies the solution.

**Additional entry points.**
* `pyoptrot1d.certify_progressive(num_nodes, edges, rel_angles, ...)` runs the
  progressive certifier directly and returns the detailed stage report
  (`retained_only=True` certifies only the ICM-retained box).
* `pyoptrot1d.solve_irls_only(num_nodes, edges, rel_angles, sigma_deg=5.0)`
  runs the ℓ₁-IRLS baseline (L1-ADMM + Geman–McClure IRLS on all edges).

### Synthetic problems

```python
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg

p = generate_problem(num_nodes=50, graph="sparse", noise_deg=2.0,
                     outlier_ratio=0.7, gravity_noise_deg=0.0, seed=1000)
res = pyoptrot1d.solve(p.num_nodes, p.edges, p.rel_angles)
print(np.median(rotation_errors_deg(res.angles, p.gt_angles)))
```

`graph` is one of `"full"` (all *N*(*N*−1)/2 pairs), `"sparse"` (each node
samples 20 incident edges), or `"sequential"` (slowly drifting angles, each
node linked to the next 10). Outliers are uniform on [0, 2π), and every node
keeps at least two inlier edges.

### C++

The C++17 engine in `include/optrot1d/` is header-only (Eigen required, OpenMP
optional):

```cpp
#include "optrot1d/rotation_averaging_1d.h"

std::vector<std::pair<int, int>> edges = {{0, 1}, {1, 2}, {0, 2}};
std::vector<double> rel_angles = {0.1, 0.2, 0.3};  // radians
RotAvg1DResult res = solve_1d_rotation_averaging(3, edges, rel_angles);
// res.angles, res.inlier_mask, res.edge_errors, res.upper_bound, res.certified
```

Build the standalone C++ example:

```bash
cmake -B build -DOPTROT1D_BUILD_PYTHON=OFF -DOPTROT1D_BUILD_EXAMPLES=ON
cmake --build build -j
./build/quickstart
```

In your own CMake project, `add_subdirectory(optimal-angular-synchronization)`
with `OPTROT1D_BUILD_PYTHON=OFF` and link the `optrot1d` target.

---

## 4. Benchmarks

### Synthetic accuracy evaluation (Fig. 2 of the paper)

Requires `pip install ".[bench]"`. Compares our three variants (**Ours-MRF**,
**Ours-Pruned**, and **Ours-Full**) against **ℓ₁-IRLS** (Chatterjee & Govindu
2013), **Spectral** (Singer 2011), **CEMP** (Lerman & Shi 2022), **CircReg**
(Pan et al. 2024) and **GNC** (Yang et al. 2020), all implemented in
`benchmarks/baselines.py`.

| sweep | varied parameter | fixed |
|---|---|---|
| `outlier` | outlier ratio η ∈ {0, 0.1, …, 0.9} | noise 2° |
| `noise` | noise σ ∈ {0.1, 0.25, 0.5, 1, 2, 3, 5, 7, 10}° | η = 50% |
| `gravity` | per-node gravity noise σ_grav ∈ {0, 0.5, 1, 2, 3, 5, 7, 10}° | η = 50%, noise 2° |

```bash
# Fast check across all sweeps and graphs (3 seeds)
python benchmarks/run_synthetic.py --quick

# Single sweep on one graph topology
python benchmarks/run_synthetic.py --sweep outlier --graph sparse --seeds 10

# Full paper evaluation (50 seeds per level, N = 50)
python benchmarks/run_synthetic.py --paper

# Plot the 3x3 Fig. 2 grid
python benchmarks/plot_synthetic.py --results results/synthetic --out results/synthetic/benchmark_grid.pdf
```

[![Median angular error of all methods against outlier ratio, noise and gravity noise on fully connected, sparse and sequential graphs](docs/benchmark_grid.png)](docs/benchmark_grid.pdf)

*Median angular error against outlier ratio (top), measurement noise (middle)
and gravity noise (bottom) on fully connected, sparse and sequential graphs,
produced by `run_synthetic.py --quick` (3 seeds per level) and
`plot_synthetic.py`. Click the figure for the PDF; `--paper` gives the
50-seed version of Fig. 2.*

Pass `--backend cycle` or `--device cpu` to select the solver backend and
device, and `--pruned-budget` / `--full-budget` to override the per-instance
certification budgets (defaults: 120 s / 300 s, or 5 s / 10 s under `--quick`).

### 2D pose-graph optimization benchmark (Sec. 4.4 / App. E)

`benchmarks/run_pgo.py` automatically downloads and SHA-256-verifies the six
planar SLAM pose graphs from [Luca Carlone's MIT datasets page](https://lucacarlone.mit.edu/datasets/)
(`INTEL`, `CSAIL`, `FR079`, `MITb`, `M3500`, `CITY10000`), corrupts a fraction
*f* of loop-closure rotations with uniform outliers while keeping odometry
edges clean, and compares **Ours-MRF**, **Ours-Pruned**, and **Ours-Full**
against **ℓ₁-IRLS**, **Spectral**, **CEMP**, **CircReg**, **GNC**, and
**Odometry**:

```bash
# Download and verify all six pose graphs into data/pgo2d/
python benchmarks/run_pgo.py --download-only

# Fast end-to-end check across all six datasets at f = 0.5
python benchmarks/run_pgo.py --quick --jobs 4

# Full paper sweep across all six datasets (Tables 3, 8, 9, 10)
python benchmarks/run_pgo.py --paper --jobs 8

# Native C++ cycle-BnB certification sweep across budgets
python benchmarks/run_pgo.py --certification
```

On the largest graphs (`M3500` and `CITY10000`, *N* > 2048), dense *O*(*N*²*K*)
moment matrices exceed practical memory, so both `Ours-Pruned` and `Ours-Full`
automatically fall back to sparse native C++ `"cycle"` branch-and-bound. Pass
`--pruned-budget` / `--full-budget` to override the certification budgets
(defaults: 120 s / 300 s, or 5 s / 10 s under `--quick`).

Median heading error and runtime with half of the loop closures corrupted
(*f* = 0.5, one corruption seed per dataset, as run by `--quick`); best error per
dataset in bold:

| method | INTEL | CSAIL | FR079 | MITb | M3500 | CITY10000 |
|---|---|---|---|---|---|---|
| Ours-MRF | **0.76°** (0.9 s) | **0.52°** (0.7 s) | **0.99°** (0.8 s) | **53.75°** (0.5 s) | **3.64°** (4.5 s) | **0.90°** (66.7 s) |
| Ours-Pruned | **0.76°** (5.5 s) | **0.52°** (6.4 s) | **0.99°** (11.0 s) | **53.75°** (8.8 s) | **3.64°** (10.2 s) | 0.94° (79.1 s) |
| Ours-Full | **0.76°** (34.5 s) | **0.52°** (21.1 s) | **0.99°** (17.9 s) | **53.75°** (15.0 s) | 3.78° (14.5 s) | **0.90°** (76.6 s) |
| ℓ₁-IRLS | 37.14° (0.1 s) | 60.62° (0.0 s) | 1.78° (0.0 s) | 72.65° (0.0 s) | 64.16° (0.3 s) | 66.47° (18.3 s) |
| Spectral | 45.97° (5.5 s) | 78.45° (4.1 s) | 86.66° (4.1 s) | 65.08° (5.6 s) | 77.13° (8.3 s) | 104.40° (5.4 s) |
| CEMP | 62.67° (6.3 s) | 78.15° (3.3 s) | 96.89° (4.3 s) | 54.46° (5.5 s) | 73.76° (8.7 s) | — |
| CircReg | 43.26° (6.6 s) | 80.40° (4.1 s) | 70.10° (4.6 s) | 83.54° (5.8 s) | 67.55° (9.9 s) | 78.09° (21.8 s) |
| GNC | 50.74° (6.1 s) | 79.11° (4.1 s) | 66.97° (4.3 s) | 86.79° (5.4 s) | 70.32° (9.0 s) | 106.93° (10.6 s) |
| Odometry | 42.37° (0.0 s) | 1.90° (0.0 s) | 1.90° (0.0 s) | 82.57° (0.0 s) | 20.22° (0.0 s) | 18.81° (0.0 s) |

— : CEMP is skipped on CITY10000 because its pure-Python 3-cycle loop is
intractable on 64k edges.

### Certification benchmark

`benchmarks/run_certification.py` runs `pyoptrot1d.solve` (defaulting to
`--backend progressive`, `--device auto`), independently verifies every coarse
witness from raw measurements, and streams per-instance JSONL results:

```bash
# Certify N=100 sparse graphs across 50 seeds (0%..70% outliers, 1% gap, 300 s limit)
python benchmarks/run_certification.py --nodes 100 --seeds 50 \
    --levels 0 .1 .2 .3 .4 .5 .6 .7 --require-all

# Quick single-seed diagnostic through 80% outliers
python benchmarks/run_certification.py --nodes 100 --seeds 1 --levels 0 .2 .4 .6 .7 .8
```

Summary of progressive certification performance on *N* = 100 sparse graphs
(64 bins, 2° noise, 5° kernel, 50 paper seeds 1000–1049, ≤300 s, 1% relative
gap, RTX 4090):

| Scope | Outlier rate | Certified seeds | Typical runtime |
|---|---:|---:|---:|
| Full 64-bin grid | 0%–60% | **350 / 350** | ≤ 2.2 s / graph |
| Full 64-bin grid | 70% | **50 / 50** | median 15.2 s |
| ICM-retained box | 0%–80% | **450 / 450** | ≤ 10.1 s (0–70% CPU); median 16.2 s (80% GPU) |

At 80% outliers on *N* = 100 sparse graphs, the ICM-retained box certifies on
all 50 seeds and progressive expansion certifies enlarged Cartesian boxes
(2,000+ node-label choices) alongside rotated-fusion and multi-label conflict
exclusions, while full-grid 1% certification remains open (~19%–21% gap at 64
bins within 300 s).

---

## 5. Repository layout

```
include/optrot1d/          header-only C++17 engine
  rotation_averaging_1d.h    full pipeline (entry point solve_1d_rotation_averaging)
  circular_mrf.h             O(EK) circulant potential storage
  icm_solver_1d.h            multi-start ICM (primal)
  trws_solver_1d.h           TRW-S (dual bound)
  bnb_solver_1d.h            full-domain circular-difference cycle BnB
  primal_fusion.h            roof-duality QPBO fusion proposals
  primal_tempering.h         replica exchange and retained Gibbs polishing
  graph_cut_solver.h         max-flow / QPBO binary refinement
  irls_solver_1d.h           L1-ADMM + Geman-McClure IRLS
src/                       pybind11 extension (pyoptrot1d._core)
  bindings.cpp               Python bindings for solver and coarse polishing
  reference_triangles.cpp    OpenMP triangle message balancing
  fusion_escapes.cpp         integer roof-dual bounds for fusion escapes
python/pyoptrot1d/         Python package
  __init__.py                public API (solve, certify_progressive, solve_irls_only, Result)
  synthetic.py               synthetic benchmark generator and error metrics
  _certification/            progressive moment/Fourier/fusion certification modules
benchmarks/                evaluation and plotting scripts
  baselines.py               l1-IRLS, Spectral, CEMP, CircReg, GNC
  run_synthetic.py           Fig. 2 synthetic sweep runner
  plot_synthetic.py          Fig. 2 3x3 grid plotter
  run_pgo.py                 2D pose-graph optimization downloader & benchmark
  run_certification.py       full-grid certification benchmark runner
examples/                  Python and C++ quick-start examples
tests/                     pytest suite (exhaustive certificates and unit checks)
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
