"""Experimental full-label bound with one node's gauge fixed.

The joint moment vector is (1, onehot(x_1), ..., onehot(x_{N-1})). Its
matrix is positive semidefinite and annihilates v_i = e_0 - sum_a e_(i,a).
For any Z and B, Lambda = V Z + Z' V' - B B' has nonpositive support on
that cone. The remaining local probability-simplex support is an upper
bound on the original discrete objective, without a convergence assumption.

Polynomial or rational PSD projections and Anderson acceleration propose duals.
Every reported improvement is rebuilt from the original coefficients in
float64 with a Gram-product roundoff allowance.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import time

import numpy as np
import torch

from .fourier import dual_upper_bound


def dense_coefficients(c):
    n, _, k = c.shape
    s = n - 1
    out = c.new_zeros((1 + s*k, 1 + s*k))
    delta = (torch.arange(k, device=c.device)[None] - torch.arange(k, device=c.device)[:, None]) % k
    out[0, 0] = c[0, 0, 0]
    out[0, 1:] = c[0, 1:].reshape(-1)
    out[1:, 0] = c[1:, 0][:, (-torch.arange(k, device=c.device)) % k].reshape(-1)
    out[1:, 1:] = c[1:, 1:][:, :, delta].permute(0, 2, 1, 3).reshape(s*k, s*k)
    return (out + out.T).mul_(.5)


def _left_null_projection(a, s, k):
    d = a[0][None] - a[1:].reshape(s, k, -1).sum(1)
    v = (d - d.sum(0, keepdim=True)/(k+s)) / k
    out = a.clone()
    out[0] -= v.sum(0)
    out[1:].reshape(s, k, a.shape[1]).add_(v[:, None, :])
    return out


def _null_projection(a, s, k):
    out = _left_null_projection(a, s, k)
    out = _left_null_projection(out.T, s, k).T
    return (out + out.T) * .5


def _normal_multipliers(a, s, k):
    d = a[0][None] - a[1:].reshape(s, k, -1).sum(1)
    v = (d - d.sum(0, keepdim=True)/(k+s)) / k
    cv = v[:, 0, None] - v[:, 1:].reshape(s, s, k).sum(-1)
    w = (cv - cv.sum(1, keepdim=True)/(k+s)) / k
    wv = v.new_empty(v.shape)
    wv[:, 0] = w.sum(1)
    wv[:, 1:] = -w[:, :, None].expand(s, s, k).reshape(s, s*k)
    return v - .5*wv


def _normal_matrix(z, s, k):
    a = z.new_empty((1+s*k, 1+s*k))
    a[0] = z.sum(0)
    a[1:] = -z[:, None].expand(s, k, a.shape[1]).reshape(s*k, -1)
    return a + a.T


def _certificate_residual(c, z, b, s, k):
    """Form C - VZ - (VZ)' + BB' without expanding either dense normal term."""
    residual = b @ b.T
    residual.add_(c)
    normal_row = z.sum(0)
    residual[0].sub_(normal_row)
    residual[:, 0].sub_(normal_row)
    residual[1:].view(s, k, -1).add_(z[:, None, :])
    residual[:, 1:].view(len(residual), s, k).add_(z.T[:, :, None])
    return (residual + residual.T).mul_(.5)


def factor_certificate(c, z, b, s, k):
    """Return a full-domain bound and bounds for each unfixed node/label.

    C must contain the original objective in the anchored dense ordering.
    No spectral or convergence properties of the supplied Z and B are used.
    """
    with torch.no_grad():
        c, z, b = c.double(), z.double(), b.double()
        residual = _certificate_residual(c, z, b, s, k)
        unary = residual.diagonal()[1:].reshape(s, k) + 2*residual[0, 1:].reshape(s, k)
        blocks = residual[1:, 1:].reshape(s, k, s, k).permute(0, 2, 1, 3)
        half_rows = blocks.amax(-1)
        maxima = half_rows.amax(-1)
        value = float(residual[0, 0] + unary.amax(-1).sum() + 2*torch.triu(maxima, diagonal=1).sum())
        norms = torch.linalg.vector_norm(b, dim=1)
        mass = float(norms[0] + norms[1:].reshape(s, k).amax(-1).sum())
        eps = np.finfo(float).eps
        gamma = b.shape[1]*eps / max(1e-16, 1-b.shape[1]*eps)
        maximum_residual = float(residual.abs().max())
        guard = gamma*mass**2 + 256*eps*(s+1)**2*(
            1 + maximum_residual + 2*s*float(z.abs().max()) + float(norms.max())**2)
        conditional = unary - unary.amax(-1, keepdim=True)
        # Fixing node i makes each incident pair a unary term on its
        # neighbor. Maximize that term together with the neighbor's unary;
        # separate maxima may require two different labels of that neighbor.
        row_maxima = (2*blocks + unary[None, :, None, :]).amax(-1)
        reduced = row_maxima - unary.amax(-1)[None, :, None] - 2*maxima[:, :, None]
        own = torch.arange(s, device=c.device)
        reduced[own, own] = 0
        conditional += value + reduced.sum(1)

        # Upper-bound a pair table by its row maxima, then maximize what
        # remains in each column. Averaging this decomposition and the
        # reverse ordering gives a unary share for each endpoint. Here
        # blocks holds half of the symmetric pair reward.
        half_rows[own, own] = 0
        shares = half_rows + (blocks - half_rows.transpose(0, 1)[:, :, None, :]).amax(-1)
        shares[own, own] = 0
        stars = unary + shares.sum(1)
        star_maxima = stars.amax(-1)
        star_value = residual[0, 0] + star_maxima.sum()
        # Once i is fixed, the remaining incident pair rewards are unary
        # functions of their other endpoint and can be included exactly.
        neighbor = stars[None] - shares.transpose(0, 1)
        fixed_neighbor = ((2*blocks + neighbor[:, :, None, :]).amax(-1)
                          - shares - star_maxima[None, :, None])
        fixed_neighbor[own, own] = 0
        star_conditional = star_value + stars - star_maxima[:, None] + fixed_neighbor.sum(1)
        conditional = torch.minimum(conditional, star_conditional)
        # Every possible assignment appears in one label branch of each node.
        upper = min(value, float(star_value), float(conditional.amax(-1).amin()))
        guard += 64*eps*(s+1)**3*(1+maximum_residual)
        return upper + guard, conditional.clamp_max(upper).cpu().numpy() + guard


def _simplex(v):
    threshold = (v.sum(-1, keepdim=True)-1) / v.shape[-1]
    for _ in range(16):
        active = v > threshold
        threshold = (torch.where(active, v, 0).sum(-1, keepdim=True)-1) / active.sum(-1, keepdim=True).clamp_min(1)
    return (v-threshold).clamp_min(0)


def _local_projection(a, s, k):
    blocks = a[1:, 1:].reshape(s, k, s, k).permute(0, 2, 1, 3)
    projected = _simplex(blocks.reshape(s*s, k*k)).reshape(s, s, k, k)
    out = a.new_empty(a.shape)
    out[1:, 1:] = projected.permute(0, 2, 1, 3).reshape(s*k, s*k)
    unary = _simplex((2*a[0, 1:].reshape(s, k) + a.diagonal()[1:].reshape(s, k))/3)
    out[0, 0] = 1
    out[0, 1:] = out[1:, 0] = unary.reshape(-1)
    own = torch.arange(s, device=a.device)
    out[1:, 1:].reshape(s, k, s, k).permute(0, 2, 1, 3)[own, own] = torch.diag_embed(unary)
    return (out + out.T) * .5


def _power_scale(a, basis, iterations, margin):
    if basis is None:
        generator = torch.Generator(device=a.device).manual_seed(73)
        basis = torch.randn((len(a), 4), dtype=a.dtype, device=a.device, generator=generator)
    for _ in range(iterations):
        basis = a @ basis
        basis /= torch.linalg.vector_norm(basis, dim=0).clamp_min(1e-20)
    estimate = torch.linalg.vector_norm(a @ basis, dim=0).max()
    return (margin*estimate).clamp_min(1e-20), basis


def _positive_proposal(a, steps, basis=None, scaling="norm"):
    safe_scale = torch.minimum(torch.linalg.matrix_norm(a), a.abs().sum(-1).max()).clamp_min(1e-20)
    scale = safe_scale
    if scaling == "power":
        # This spectral estimate controls a proposal only. Underestimation
        # cannot produce a certificate: the independent factor check does.
        estimate, basis = _power_scale(a, basis, 8, 1.2)
        scale = torch.minimum(safe_scale, estimate)
    sign = a / scale
    for _ in range(steps):
        sign = 1.5*sign - .5*((sign @ sign) @ sign)
        sign = (sign + sign.T) * .5
    positive = (a + a @ sign) * .5
    if not bool(torch.isfinite(positive).all()) or float(positive.abs().max()) > 1e4*float(safe_scale):
        if scaling == "power":
            return _positive_proposal(a, steps, scaling="norm")
        raise RuntimeError("nonfinite or unstable spectral proposal")
    return (positive + positive.T) * .5, basis


def _rational_positive_proposal(a, basis=None):
    """Apply five rational sign iterations to approximate the positive part.

    The scalar map 2 sqrt(l) x / (x² + l) sends [l, 1] into
    [2 sqrt(l)/(1+l), 1]. Odd symmetry gives the corresponding negative
    interval. The final factor check covers approximate linear solves.
    """
    scale, basis = _power_scale(a, basis, 6, 1.3)
    sign = a / scale
    lower = 3e-4
    for _ in range(5):
        denominator = sign @ sign
        denominator.diagonal().add_(lower)
        factor, info = torch.linalg.cholesky_ex(denominator, check_errors=False)
        if int(info) != 0:
            return _positive_proposal(a, 20, basis, "norm")
        sign = torch.cholesky_solve(sign, factor) * (2*math.sqrt(lower))
        sign = (sign + sign.T) * .5
        lower = 2*math.sqrt(lower)/(1+lower)
    positive = (a + a @ sign) * .5
    if not bool(torch.isfinite(positive).all()):
        return _positive_proposal(a, 20, basis, "norm")
    return (positive + positive.T) * .5, basis


def _factor_proposal(lam, s, k, delta_hint):
    z = _normal_multipliers(lam.double(), s, k)
    a = _null_projection(lam, s, k)
    eye = torch.eye(len(a), dtype=a.dtype, device=a.device)
    delta = max(1e-10, delta_hint)
    for _ in range(14):
        b, info = torch.linalg.cholesky_ex(delta*eye-a, check_errors=False)
        if int(info) == 0 and bool(torch.isfinite(b).all()):
            return z, b, delta
        delta *= 4
    raise RuntimeError("could not construct a finite factor proposal")


class _Anderson:
    def __init__(self, depth):
        self.depth = depth
        self.x, self.r = [], []
        self.backup = None
        self.previous_norm = math.inf
        self.rollbacks = 0

    def update(self, value, updated):
        if not self.depth:
            return updated
        residual = updated-value
        sample = residual.reshape(-1)[::64]
        norm = float(torch.linalg.vector_norm(sample))
        if self.backup is not None and (not math.isfinite(norm) or norm > 2*self.previous_norm):
            restored = self.backup
            self.x, self.r, self.backup = [], [], None
            self.previous_norm = math.inf
            self.rollbacks += 1
            return restored
        self.x.append(value)
        self.r.append(residual)
        if len(self.x) > self.depth+1:
            self.x.pop(0)
            self.r.pop(0)
        self.previous_norm, self.backup = norm, None
        if len(self.x) < 3:
            return updated
        dr = torch.stack([(self.r[i+1]-self.r[i]).reshape(-1)[::64] for i in range(len(self.r)-1)], 1)
        gram, target = (dr.T @ dr).double(), (dr.T @ sample).double()
        gram.diagonal().add_(1e-7*max(1e-30, float(gram.trace())))
        try:
            weights = torch.linalg.solve(gram, target)
        except RuntimeError:
            return updated
        if not bool(torch.isfinite(weights).all()) or float(weights.norm()) > 50:
            return updated
        proposal = updated.clone()
        for i, weight in enumerate(weights):
            proposal -= .8*float(weight)*(self.x[i+1]-self.x[i]+self.r[i+1]-self.r[i])
        self.backup = updated
        return proposal


@dataclass
class JointBound:
    upper_bound: float
    primal: float
    conditional_bounds: np.ndarray
    node_order: np.ndarray
    labels: np.ndarray
    normal_multipliers: object
    negative_factor: object
    iterations: int
    elapsed_s: float
    certified: bool
    rollbacks: int


def joint_bound(c, labels, *, dual=None, probabilities=None, budget_s=300., device="cuda",
                rho=2., polynomial_steps=24, anderson_depth=5, check_every=20,
                relative_gap_tolerance=.01, anchor=None, workers=8, max_iterations=10000,
                verbose=False, projection_scaling="norm", projection_method="polynomial",
                upper_target=None):
    """Full-label anchored bound; one tensor/check may overrun budget_s.

    Returned labels and conditional rows follow node_order, with the anchor
    first. Conditional row i concerns node_order[i+1], in the anchored gauge.
    If the initial Fourier bound is best, the factor fields are None. A caller
    combining several bounds may stop at upper_target. The certified flag
    always refers to this subproblem's own feasible score and gap tolerance.
    """
    start = time.perf_counter()
    c = np.asarray(c, dtype=float)
    if c.ndim != 3 or c.shape[0] != c.shape[1] or c.shape[0] < 2 or c.shape[2] < 2 or not np.isfinite(c).all():
        raise ValueError("coefficients must be finite with shape (N,N,K), N,K >= 2")
    n, _, k = c.shape
    labels = np.asarray(labels)
    if (labels.shape != (n,) or not np.isfinite(labels).all() or np.any(labels != np.floor(labels))
            or np.any(labels < 0) or np.any(labels >= k)):
        raise ValueError("invalid full-grid witness")
    if (not math.isfinite(budget_s) or budget_s < 0 or not math.isfinite(rho) or rho <= 0
            or not math.isfinite(relative_gap_tolerance) or not 0 <= relative_gap_tolerance < 1
            or min(workers, check_every, polynomial_steps) < 1 or min(anderson_depth, max_iterations) < 0):
        raise ValueError("invalid budget or solver settings")
    if projection_scaling not in ("norm", "power"):
        raise ValueError("projection_scaling must be norm or power")
    if projection_method not in ("polynomial", "rational"):
        raise ValueError("projection_method must be polynomial or rational")
    if upper_target is not None and not math.isfinite(upper_target):
        raise ValueError("upper_target must be finite")
    labels = labels.astype(int)
    dual = np.zeros_like(c) if dual is None else np.asarray(dual, dtype=float)
    if dual.shape != c.shape or not np.isfinite(dual).all():
        raise ValueError("invalid initial dual")
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.shape != c.shape or not np.isfinite(probabilities).all():
            raise ValueError("invalid initial probabilities")
    energy = c[np.arange(n)[:, None], np.arange(n)[None], (labels[None]-labels[:, None]) % k]
    if anchor is None:
        anchor = int(energy.sum(1).argmax())
    if not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < n:
        raise ValueError("invalid anchor")
    order = np.r_[anchor, np.arange(n)[np.arange(n) != anchor]]
    c, dual = c[order][:, order], dual[order][:, order]
    labels = (labels[order]-labels[anchor]) % k
    primal = float(energy.sum())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        best = float(dual_upper_bound(c, dual, map_fn=pool.map))
    s = n-1
    best_z = best_b = None
    conditional = np.full((s, k), best)
    sufficient = lambda: best-primal <= 1e-6 or primal >= (1-relative_gap_tolerance)*best
    def finished():
        return sufficient() or (upper_target is not None and best <= upper_target)
    iteration = 0
    accelerator = _Anderson(anderson_depth)
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        if max_iterations and not finished() and time.perf_counter()-start < budget_s:
            dtype = torch.float32 if str(device).startswith("cuda") else torch.float64
            c64 = dense_coefficients(torch.tensor(c, dtype=torch.float64, device=device))
            ct = c64.to(dtype)
            vector = torch.zeros(1+s*k, dtype=dtype, device=device)
            vector[0] = 1
            vector[1+torch.arange(s, device=device)*k+torch.tensor(labels[1:], device=device)] = 1
            q = vector[:, None]*vector[None]
            if probabilities is not None:
                p = torch.tensor(probabilities[order][:, order], dtype=dtype, device=device)
                delta = (torch.arange(k, device=device)[None]-torch.arange(k, device=device)[:, None]) % k
                q[0, 0] = 1
                q[0, 1:] = q[1:, 0] = 1/k
                q[1:, 1:] = p[1:, 1:][:, :, delta].permute(0, 2, 1, 3).reshape(s*k, s*k)/k
            u = dense_coefficients(torch.tensor(dual/rho, dtype=dtype, device=device))
            state = q+u
            del q, u
            delta = 1e-5
            basis = None
            next_print = time.perf_counter()+10
            while iteration < max_iterations and time.perf_counter()-start < budget_s:
                projected = _null_projection(state, s, k)
                if projection_method == "rational":
                    positive, basis = _rational_positive_proposal(projected, basis)
                else:
                    positive, basis = _positive_proposal(projected, polynomial_steps, basis, projection_scaling)
                q = _null_projection(positive, s, k)
                u = state-q
                p = _local_projection(2*q-state+ct/rho, s, k)
                state = accelerator.update(state, state+1.6*(p-q))
                del projected, positive, q, p
                iteration += 1
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                if iteration % check_every == 0 or iteration == max_iterations or time.perf_counter()-start >= budget_s:
                    z, b, delta = _factor_proposal(rho*u, s, k, delta/4)
                    upper, proposed_conditional = factor_certificate(c64, z, b, s, k)
                    if upper < best:
                        best, conditional = float(upper), proposed_conditional
                        best_z, best_b = z.cpu().numpy(), b.cpu().numpy()
                    del z, b
                    if verbose and (time.perf_counter() >= next_print or sufficient()):
                        print(json.dumps(dict(event="bound", iterations=iteration, upper_bound=best,
                                              primal=primal, elapsed_s=time.perf_counter()-start)), flush=True)
                        next_print = time.perf_counter()+10
                    if finished():
                        break
                del u
    finally:
        torch.set_float32_matmul_precision(old_precision)
    return JointBound(best, primal, conditional, order, labels, best_z, best_b,
                      iteration, time.perf_counter()-start, sufficient(), accelerator.rollbacks)
