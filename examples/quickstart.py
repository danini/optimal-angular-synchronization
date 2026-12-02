"""Minimal example: recover 50 angles from measurements with 60% outliers."""

import numpy as np

import pyoptrot1d
from pyoptrot1d.synthetic import generate_problem, rotation_errors_deg

# A fully connected graph on 50 nodes: 1225 relative angles, 2 deg noise,
# 60% of them replaced by uniformly random outliers.
time_budget_s = 120.0
problem = generate_problem(num_nodes=50, graph="sparse", noise_deg=2.0,
                           outlier_ratio=0.5, seed=0)

result = pyoptrot1d.solve(problem.num_nodes, 
                          problem.edges, 
                          problem.rel_angles, 
                          bnb_time_budget_s=time_budget_s, 
                          verbose=True, 
                          bnb_max_nodes=10_000_000)

errors = rotation_errors_deg(result.angles, problem.gt_angles)
precision = np.mean(problem.inlier_mask[result.inlier_mask])
recall = np.mean(result.inlier_mask[problem.inlier_mask])

print(f"edges: {len(problem.edges)}  (outliers: {np.sum(~problem.inlier_mask)})")
print(f"angular error: median {np.median(errors):.2f} deg, max {np.max(errors):.2f} deg")
print(f"inlier precision {precision:.3f}, recall {recall:.3f}")
print(f"certified: {result.certified}  (gap {result.gap:.4f})")
print(f"runtime: {result.timing['total_ms'] / 1000:.2f} s ({time_budget_s:.1f} s BnB budget)")
