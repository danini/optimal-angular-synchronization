"""Baselines for 1D rotation averaging (angular synchronization on S^1).

All functions take (N, edges, rel_angles) with rel_angles[k] ~ theta_j - theta_i
for edges[k] = (i, j), and return a dict {node: angle in [0, 2*pi)}.

1. Spectral synchronization (Singer 2011)
2. l1-IRLS on all edges (Chatterjee & Govindu 2013), via the C++ core
3. CEMP, cycle-edge message passing (Lerman & Shi 2022)
4. CircReg, robust circular regression (Pan et al., ECCV 2024)
5. GNC, graduated non-convexity (Yang et al. 2020)
"""

import numpy as np
from scipy import sparse

import pyoptrot1d


def circ_dist(a, b):
    """Circular distance between two angles."""
    d = np.abs(a - b) % (2 * np.pi)
    return np.minimum(d, 2 * np.pi - d)


def angle_wrap(a):
    """Wrap angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def gauge_align(estimated, gt):
    """Find optimal global offset to align estimated to GT angles."""
    offsets = angle_wrap(np.array([gt[i] - estimated[i] for i in range(len(gt))]))
    return np.median(offsets)


# =========================================================================
# 1. Spectral synchronization (Singer 2011)
# =========================================================================

def spectral_sync(N, pairs, rel_angles, **kwargs):
    """Angular synchronization via top eigenvector of the connection matrix.

    Build Hermitian matrix H where H[i,j] = exp(i * measured_ij).
    Convention: measured_ij = theta_j - theta_i, so H[i,j] = exp(i*(theta_j - theta_i)).
    The top eigenvector v satisfies v[j]/v[i] ~ exp(i*(theta_j - theta_i)).
    So theta_i = angle(v[i]).

    This is Singer's original angular synchronization (2011).
    """
    # Build sparse Hermitian connection matrix
    # H[i,j] = exp(-i * m_ij) where m_ij = theta_j - theta_i
    # Then H*z = d*z for z_k = exp(i*theta_k), since:
    #   H[i,j]*z_j = exp(-i*m_ij)*exp(i*theta_j) = exp(i*(theta_j - m_ij)) = exp(i*theta_i) = z_i
    rows, cols, vals = [], [], []
    for k, (i, j) in enumerate(pairs):
        z = np.exp(-1j * rel_angles[k])  # exp(-i * (theta_j - theta_i))
        rows.append(i); cols.append(j); vals.append(z)
        rows.append(j); cols.append(i); vals.append(np.conj(z))

    H = sparse.csr_matrix((vals, (rows, cols)), shape=(N, N), dtype=complex)

    # Find top eigenvector (largest eigenvalue)
    try:
        H_dense = H.toarray()
        eigenvalues, eigenvectors = np.linalg.eigh(H_dense)
        v = eigenvectors[:, -1]  # largest eigenvalue
        angles = np.angle(v) % (2 * np.pi)
    except Exception:
        angles = np.zeros(N)

    # Gauge: align so node 0 is at 0
    offset = angles[0]
    angles = (angles - offset) % (2 * np.pi)

    return {i: float(angles[i]) for i in range(N)}


# =========================================================================
# 2. L1+IRLS (no outlier filtering) - via C++ binding
# =========================================================================

def l1_irls(N, pairs, rel_angles, sigma_deg=5.0, **kwargs):
    """L1-ADMM + Geman-McClure IRLS on all edges (no outlier filtering)."""
    angles = pyoptrot1d.solve_irls_only(N, pairs, rel_angles, sigma_deg=sigma_deg)
    return {i: float(a) for i, a in enumerate(angles)}


# =========================================================================
# 3. CEMP (Cycle-Edge Message Passing)
# =========================================================================

def cemp(N, pairs, rel_angles, num_iterations=10, beta=1.0, **kwargs):
    """Cycle-Edge Message Passing for 1D rotation averaging.

    Computes cycle-closure errors on 3-cycles, iteratively updates
    edge corruption scores, filters outlier edges, then runs spectral sync.

    Reference: Shi & Lerman, "Message passing least squares framework and
    its application to rotation synchronization" (ICML 2020).
    """
    E = len(pairs)

    # Build adjacency
    adj = {i: {} for i in range(N)}
    for k, (i, j) in enumerate(pairs):
        adj[i][j] = k
        adj[j][i] = k

    # Find 3-cycles: for each edge (i,j), find common neighbors k
    edge_to_cycles = [[] for _ in range(E)]  # edge_idx -> list of cycle closure errors

    for k, (i, j) in enumerate(pairs):
        common = set(adj[i].keys()) & set(adj[j].keys())
        for c in common:
            # Cycle (i, j, c): edges (i,j), (j,c), (c,i)
            k_ij = k
            k_jc = adj[j].get(c, adj[c].get(j, -1))
            k_ci = adj[c].get(i, adj[i].get(c, -1))
            if k_jc < 0 or k_ci < 0:
                continue

            # Cycle closure error: m_ij + m_jc + m_ci should be ~0 (mod 2pi)
            m_ij = rel_angles[k_ij]
            # Need to handle direction: m_jc means theta_c - theta_j
            if pairs[k_jc] == (j, c):
                m_jc = rel_angles[k_jc]
            else:
                m_jc = (-rel_angles[k_jc]) % (2 * np.pi)

            if pairs[k_ci] == (c, i):
                m_ci = rel_angles[k_ci]
            else:
                m_ci = (-rel_angles[k_ci]) % (2 * np.pi)

            closure = abs(angle_wrap(m_ij + m_jc + m_ci))
            edge_to_cycles[k].append(closure)
            edge_to_cycles[k_jc].append(closure)
            edge_to_cycles[k_ci].append(closure)

    # Initialize edge weights (corruption scores)
    scores = np.zeros(E)
    for k in range(E):
        if edge_to_cycles[k]:
            scores[k] = np.mean(edge_to_cycles[k])
        else:
            scores[k] = np.pi  # no cycles -> assume outlier

    # Iterative message passing
    for iteration in range(num_iterations):
        new_scores = np.zeros(E)
        for k, (i, j) in enumerate(pairs):
            common = set(adj[i].keys()) & set(adj[j].keys())
            cycle_errors = []
            for c in common:
                k_jc = adj[j].get(c, adj[c].get(j, -1))
                k_ci = adj[c].get(i, adj[i].get(c, -1))
                if k_jc < 0 or k_ci < 0:
                    continue
                # Weighted closure: weight by exp(-beta * scores of other edges)
                w_jc = np.exp(-beta * scores[k_jc])
                w_ci = np.exp(-beta * scores[k_ci])

                m_ij = rel_angles[k]
                if pairs[k_jc] == (j, c):
                    m_jc = rel_angles[k_jc]
                else:
                    m_jc = (-rel_angles[k_jc]) % (2 * np.pi)
                if pairs[k_ci] == (c, i):
                    m_ci = rel_angles[k_ci]
                else:
                    m_ci = (-rel_angles[k_ci]) % (2 * np.pi)

                closure = abs(angle_wrap(m_ij + m_jc + m_ci))
                cycle_errors.append(closure * (w_jc + w_ci) / 2)

            if cycle_errors:
                new_scores[k] = np.mean(cycle_errors)
            else:
                new_scores[k] = scores[k]

        scores = new_scores

    # Filter: keep edges with low scores
    threshold = np.median(scores) + 1.0 * np.std(scores)
    inlier_mask = scores < threshold

    # Run spectral sync on inliers only
    inlier_pairs = [pairs[k] for k in range(E) if inlier_mask[k]]
    inlier_rel = [rel_angles[k] for k in range(E) if inlier_mask[k]]

    if not inlier_pairs:
        return {i: 0.0 for i in range(N)}

    return spectral_sync(N, inlier_pairs, inlier_rel)


# =========================================================================
# 4. Pan et al. ECCV 2024 (robust circular regression)
# =========================================================================

def circular_regression(N, pairs, rel_angles, max_iterations=50,
                        sigma_init_deg=30.0, sigma_final_deg=2.0, **kwargs):
    """Robust circular regression with iterative reweighting.

    Implements the gravity-aligned rotation averaging approach from
    Pan, Pollefeys, Barath (ECCV 2024).

    Uses iteratively reweighted circular mean:
    1. Initialize via spectral synchronization
    2. Iteratively reweight edges by Geman-McClure kernel
    3. Update angles via weighted circular mean of neighbors
    """
    # Initialize with spectral
    angles_dict = spectral_sync(N, pairs, rel_angles)
    angles = np.array([angles_dict[i] for i in range(N)])

    # Build adjacency
    adj = [[] for _ in range(N)]
    for k, (i, j) in enumerate(pairs):
        adj[i].append((j, k, 1))   # neighbor, edge_idx, direction (+1)
        adj[j].append((i, k, -1))  # neighbor, edge_idx, direction (-1)

    # Graduated sigma schedule
    sigmas = np.geomspace(np.deg2rad(sigma_init_deg),
                          np.deg2rad(sigma_final_deg),
                          max_iterations)

    for iteration in range(max_iterations):
        sigma = sigmas[iteration]
        sigma2 = sigma * sigma

        new_angles = angles.copy()

        for i in range(N):
            if i == 0:  # gauge fixed
                continue

            # Collect weighted votes from neighbors
            sin_sum = 0.0
            cos_sum = 0.0

            for (j, k, direction) in adj[i]:
                # Predicted angle for i based on j and measurement
                if direction == 1:
                    # Edge (i,j): rel = theta_j - theta_i -> theta_i = theta_j - rel
                    vote = (angles[j] - rel_angles[k]) % (2 * np.pi)
                else:
                    # Edge (j,i): rel = theta_i - theta_j -> theta_i = theta_j + rel
                    vote = (angles[j] + rel_angles[k]) % (2 * np.pi)

                # Residual
                r = abs(angle_wrap(vote - angles[i]))

                # Geman-McClure weight
                w = sigma2 / (r * r + sigma2) ** 2

                sin_sum += w * np.sin(vote)
                cos_sum += w * np.cos(vote)

            if abs(sin_sum) + abs(cos_sum) > 1e-10:
                new_angles[i] = np.arctan2(sin_sum, cos_sum) % (2 * np.pi)

        # Check convergence
        diff = np.max(np.abs(angle_wrap(new_angles - angles)))
        angles = new_angles

        if diff < 1e-6:
            break

    return {i: angles[i] for i in range(N)}


# =========================================================================
# 5. GNC (Graduated Non-Convexity)
# =========================================================================

def gnc(N, pairs, rel_angles, max_outer=20, max_inner=10,
        mu_init=1.0, mu_factor=1.4, **kwargs):
    """Graduated Non-Convexity for 1D rotation averaging.

    Starts with convex (L2) loss and gradually increases robustness
    by decreasing the GNC parameter mu toward truncated least squares.
    """
    # Initialize via spectral
    angles_dict = spectral_sync(N, pairs, rel_angles)
    angles = np.array([angles_dict[i] for i in range(N)])

    E = len(pairs)

    # Build incidence matrix
    rows, cols, vals = [], [], []
    for k, (i, j) in enumerate(pairs):
        rows.append(k); cols.append(i); vals.append(-1.0)
        rows.append(k); cols.append(j); vals.append(1.0)
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(E, N))

    # GNC parameter
    mu = mu_init
    c2 = (np.deg2rad(5.0)) ** 2  # TLS threshold squared

    for outer in range(max_outer):
        # Compute residuals
        residuals = np.array([
            angle_wrap(angles[j] - angles[i] - rel_angles[k])
            for k, (i, j) in enumerate(pairs)
        ])

        # GNC-TLS weights
        r2 = residuals ** 2
        weights = np.zeros(E)
        for k in range(E):
            if r2[k] <= mu * c2 / (mu + 1):
                weights[k] = 1.0
            elif r2[k] <= c2 * (mu + 1) / mu:
                weights[k] = (np.sqrt(c2 * (mu + 1) / mu) - np.sqrt(r2[k])) ** 2
                weights[k] /= (np.sqrt(c2 * (mu + 1) / mu) - np.sqrt(mu * c2 / (mu + 1))) ** 2
            else:
                weights[k] = 0.0

        # Solve weighted least squares (inner iterations)
        for inner in range(max_inner):
            residuals = np.array([
                angle_wrap(angles[j] - angles[i] - rel_angles[k])
                for k, (i, j) in enumerate(pairs)
            ])

            W = sparse.diags(np.maximum(weights, 1e-10))
            AtWA = A.T @ W @ A
            # Fix gauge: add large penalty for node 0
            AtWA_dense = AtWA.toarray()
            AtWA_dense[0, 0] += 1e6

            rhs = A.T @ (W @ residuals)
            rhs[0] += 1e6 * angle_wrap(angles[0])

            try:
                step = np.linalg.solve(AtWA_dense, rhs)
                if np.any(np.isnan(step)):
                    break
            except Exception:
                break

            angles = angles - step
            angles = angles % (2 * np.pi)

            if np.max(np.abs(step)) < 1e-6:
                break

        # Update mu (make more robust)
        mu *= mu_factor
        if mu > 1e6:
            break

    return {i: angles[i] for i in range(N)}
