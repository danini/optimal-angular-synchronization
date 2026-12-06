"""Plot the synthetic evaluation as the 3x3 grid of Fig. 2.

Rows: outlier, noise and gravity-noise sweeps; columns: fully connected,
sparse and sequential graphs. Each point is the mean over seeds of the
per-instance median angular error. Missing result files leave a panel empty.

    python benchmarks/plot_synthetic.py --results results/synthetic --out synthetic.pdf
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {
    "Ours-Full": dict(color="#d62728", marker="o", zorder=12, linewidth=2.2),
    "Ours-Pruned": dict(color="#e377c2", marker="h", linestyle="--", zorder=11, linewidth=1.9),
    "Ours-MRF": dict(color="#17becf", marker="x", linestyle=":", zorder=10, linewidth=1.8),
    "Ours": dict(color="#d62728", marker="o", zorder=10, linewidth=2.2),
    "L1-IRLS": dict(color="#1f77b4", marker="s"),
    "Spectral": dict(color="#2ca02c", marker="^"),
    "CEMP": dict(color="#9467bd", marker="D"),
    "CircReg": dict(color="#ff7f0e", marker="v"),
    "GNC": dict(color="#8c564b", marker="P"),
}
LABELS = {
    "Ours-Full": "Ours (full)",
    "Ours-Pruned": "Ours (pruned)",
    "Ours-MRF": "Ours (MRF)",
    "L1-IRLS": r"$\ell_1$-IRLS",
}
GRAPHS = [("full", "Fully connected"), ("sparse", "Sparse"), ("sequential", "Sequential")]
ROWS = [
    ("outlier", "Outlier ratio (%)", True, "Outlier sweep\n" + r"($\sigma_{\mathrm{noise}}=2°$)"),
    ("noise", r"Noise $\sigma_{\mathrm{noise}}$ (deg)", False, "Noise sweep\n" + r"($\eta=50\%$)"),
    ("gravity", r"Gravity noise $\sigma_{\mathrm{grav}}$ (deg)", False,
     "Gravity noise sweep\n" + r"($\eta=50\%$, $\sigma_{\mathrm{noise}}=2°$)"),
]


def plot_panel(ax, results, percent, y_top):
    for method, style in STYLE.items():
        if method not in results:
            continue
        xs = sorted(results[method], key=float)
        ys = [np.mean([r["median_error"] for r in results[method][x]]) for x in xs]
        xs = [float(x) * (100 if percent else 1) for x in xs]
        ax.plot(xs, ys, label=LABELS.get(method, method), markersize=4,
                linewidth=style.get("linewidth", 1.8), linestyle=style.get("linestyle", "-"),
                color=style["color"], marker=style["marker"], zorder=style.get("zorder", 5))
    ax.set_ylim(0, y_top)
    ax.grid(True, alpha=0.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/synthetic")
    ap.add_argument("--out", default="results/synthetic/benchmark_grid.pdf")
    ap.add_argument("--ymax", type=float, default=10.0, help="y-axis limit (deg)")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "legend.fontsize": 7})
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.0))
    for r, (sweep, xlabel, percent, row_label) in enumerate(ROWS):
        for c, (graph, title) in enumerate(GRAPHS):
            ax = axes[r, c]
            path = os.path.join(args.results, f"{sweep}_sweep_{graph}.json")
            # the sequential graphs span a wider error range under noise
            y_top = args.ymax * 1.5 if (graph == "sequential" and sweep != "outlier") else args.ymax
            if os.path.exists(path):
                with open(path) as f:
                    plot_panel(ax, json.load(f), percent, y_top)
            else:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="gray")
            ax.set_xlabel(xlabel)
            if c == 0:
                ax.set_ylabel("Median error (deg)")
            if r == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
        axes[r, 2].annotate(row_label, xy=(1.15, 0.5), xycoords="axes fraction",
                            fontsize=7, ha="left", va="center", rotation=-90)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles, labels, loc="upper left", fontsize=6.5)
    plt.tight_layout(w_pad=0.4, h_pad=0.6)
    plt.subplots_adjust(right=0.92)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight", dpi=200)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
