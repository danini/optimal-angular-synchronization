"""Fit shared three-node moments and bound the original full grid."""
from dataclasses import dataclass
import time
from typing import Optional

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .fourier import dual_upper_bound
from .fourier_gpu import _polynomial_psd_projection, _symmetric_spectral_part, fourier_bound_gpu
from .reference_tables import _structure, reference_majorant
from .split import split_bound


def layout(c, probabilities, features):
    n, _, k = c.shape
    i, j = np.triu_indices(n, 1)
    w = c[i, j] + c[j, i][:, -np.arange(k) % k]
    labels = np.argsort(-(w + 1e-6 * probabilities[i, j]), axis=1, kind='stable')[:, :features]
    labels[~np.any(w != 0, axis=1)] = -1
    edges, active, offsets, degrees, triples, sides = _structure(n, k, labels)
    edge, slot = np.nonzero(labels >= 0)
    vertices = np.concatenate((i[edge], j[edge]))
    neighbors = np.concatenate((j[edge], i[edge]))
    unary_slots = offsets[vertices, neighbors] + np.tile(slot, 2)
    unary_pairs = np.tile(edge*k + labels[edge, slot], 2)
    # Encode a triple configuration by two differences. Its three incident
    # references must read and update the same scalar whenever they cover it.
    codes, pivots, rows, cols = [], [], [], []
    left_slot, right_slot = np.indices((features, features)).reshape(2, -1)
    for pivot, (left, right) in enumerate(((0, 1), (0, 2), (1, 2))):
        t = np.flatnonzero(active[sides[:, left]] & active[sides[:, right]])
        a, b = sides[t, left], sides[t, right]
        first, second = labels[a][:, left_slot], labels[b][:, right_slot]
        if pivot == 0:
            d01, d02 = first, second
        elif pivot == 1:
            d01, d02 = first, (first + second) % k
        else:
            d01, d02 = (first - second) % k, first
        v = triples[t, pivot]
        adjacent = ((1, 2), (0, 2), (0, 1))[pivot]
        codes.append((t[:, None]*k*k + d01*k + d02).ravel())
        pivots.append(np.repeat(v, features**2))
        rows.append((offsets[v, triples[t, adjacent[0]], None] + left_slot).ravel())
        cols.append((offsets[v, triples[t, adjacent[1]], None] + right_slot).ravel())
    config, inverse = np.unique(np.concatenate(codes), return_inverse=True)
    triangle, d01d02 = np.divmod(config, k*k)
    d01, d02 = np.divmod(d01d02, k)
    diffs = np.stack((d01, d02, (d02-d01) % k), axis=1)
    counts = np.bincount(triangle, minlength=len(triples))
    width = int(counts.max(initial=0))
    pad = triangle*width + np.arange(len(triangle)) - np.repeat(counts.cumsum()-counts, counts)
    group, group_index = np.unique(((triangle[:, None]*3 + np.arange(3))*k + diffs).ravel(),
                                   return_inverse=True)
    side, difference = np.divmod(group, k)
    t, side = np.divmod(side, 3)
    cap_pairs = sides[t, side]*k + difference
    hits = (diffs[:, :, None] == labels[sides[triangle]]).any(axis=2)
    t, axis, slot = np.nonzero(labels[sides] >= 0)
    event_pairs = sides[t, axis]*k + labels[sides[t, axis], slot]
    return dict(edges=edges, labels=labels, size=1+features*int(degrees.max()), sides=sides, width=width,
                triangle=triangle, diffs=diffs, hits=hits, groups=group_index.reshape(-1, 3),
                cap_pairs=cap_pairs, event_pairs=event_pairs, event_triangles=t, pad=pad,
                unary=(vertices, unary_slots, unary_pairs),
                cross=(np.concatenate(pivots), np.concatenate(rows), np.concatenate(cols), pad[inverse]))


def _fit_duals(c, root, m, deadline, device, fit_times):
    """Yield dual proposals after each time slice, preserving the optimization iterates."""
    n, _, k = c.shape
    nt, width = len(m['sides']), m['width']
    i, j = m['edges'].T
    raw = np.maximum(0., root.probabilities[i, j])
    raw /= raw.sum(1, keepdims=True)
    p_size, q_size = raw.size, nt*width
    tr, group, pad = m['triangle'], m['groups'], m['pad']
    hits = m['hits']
    multiplicity = hits.sum(1)-1
    # Product initialization only proposes triple masses. Each tracked cell is
    # shared, including triangles seen from all three of their vertices.
    marginal = raw[m['sides'][tr], m['diffs']]
    init = np.zeros(len(tr))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        init += hits[:, a]*hits[:, b]*marginal[:, a]*marginal[:, b]
    init /= np.where(multiplicity == 1, 1, 3)
    capacity = raw.ravel()[m['cap_pairs']]
    load = np.bincount(group.ravel(), weights=np.repeat(init, 3), minlength=len(capacity))
    ratio = np.divide(capacity, load, out=np.ones_like(capacity), where=load > 0)
    init *= np.minimum(1., ratio[group].min(1))
    padded = np.zeros((nt, width))
    padded.ravel()[pad] = init

    real = torch.float32 if str(device).startswith('cuda') else torch.float64
    def tensor(v):
        return torch.as_tensor(v, device=device, dtype=real)
    def index(v):
        return torch.as_tensor(v, device=device, dtype=torch.long)

    p, q = tensor(raw), tensor(padded)
    old_p, old_q = p, q
    y = tensor(root.dual)
    z = p.new_zeros((n, m['size'], m['size']))
    prices, mass = p.new_zeros(len(capacity)), p.new_zeros(nt)
    cap, event, event_t = (index(m[key]) for key in ('cap_pairs', 'event_pairs', 'event_triangles'))
    ua, ui, up = map(index, m['unary'])
    va, vi, vj, vq = map(index, m['cross'])
    itri, groups, active = map(index, (tr, group, pad))
    weight = tensor(multiplicity)
    i, j, rev, diag = map(index, (i, j, -np.arange(k) % k, np.arange(n)))
    pair_cost = tensor(c[m['edges'][:, 0], m['edges'][:, 1]]
                       + c[m['edges'][:, 1], m['edges'][:, 0]][:, -np.arange(k) % k])
    p_degree = 2 + 3*np.bincount(m['unary'][2], minlength=p_size)
    p_degree = p_degree + .2*(np.bincount(m['cap_pairs'], minlength=p_size)
                             + np.bincount(m['event_pairs'], minlength=p_size))
    q_degree = 2*np.bincount(m['cross'][3], minlength=q_size).astype(float)
    q_degree[pad] += .2*(3+multiplicity)
    p_step = tensor(.94/p_degree.reshape(-1, k).max(1))[:, None]
    q_step = tensor(.94/np.maximum(1., q_degree.reshape(nt, width).max(1)))[:, None]
    cap_step = tensor(.188/(1+np.bincount(group.ravel(), minlength=len(capacity))))
    mass_step = tensor(.188/(np.bincount(m['event_triangles'], minlength=nt)
                            + np.bincount(tr, weights=multiplicity, minlength=nt)))
    valid = torch.zeros_like(q, dtype=torch.bool)
    valid.ravel()[active] = True
    bins, positions = tensor(np.arange(1, k+1)), tensor(np.arange(1, width+1))

    def simplex(v, denominator, partial=False):
        order = v.sort(-1, descending=True).values
        level = (order.cumsum(-1)-1)/denominator
        last = (order > level).sum(-1, keepdim=True).clamp_min(1)-1
        threshold = level.gather(-1, last)
        if partial:
            threshold = threshold.clamp_min(0)
        return (v-threshold).clamp_min(0)

    iterations = 0
    for seconds in fit_times:
        stage_end = min(deadline, time.perf_counter() + seconds)
        while time.perf_counter() < stage_end:
            pb, qb = 2*p-old_p, 2*q-old_q
            gram = torch.zeros_like(z)
            gram[:, 0, 0] = 1
            gram[ua, 0, ui] = gram[ua, ui, 0] = gram[ua, ui, ui] = pb.ravel()[up]
            gram[va, vi, vj] = gram[va, vj, vi] = qb.ravel()[vq]
            candidate = z + .94*gram
            z = _symmetric_spectral_part(candidate, 22, torch, positive=False)
            y = y.clone()
            y[i, j] += .94*pb
            y[j, i] += .94*pb[:, rev]
            y[diag, diag, 0] += .94
            freq = torch.fft.rfft(y, dim=-1, norm='ortho').permute(2, 0, 1)
            cone = -_polynomial_psd_projection(-.5*(freq+freq.mH), 24, torch)
            y = torch.fft.irfft(cone.permute(1, 2, 0), n=k, dim=-1, norm='ortho')
            cells = qb.ravel()[active]
            residual = -pb.ravel()[cap]
            for side in range(3):
                residual.index_add_(0, groups[:, side], cells)
            prices = (prices+cap_step*residual).clamp_min(0)
            total = torch.full_like(mass, -1)
            total.index_add_(0, event_t, pb.ravel()[event])
            total.index_add_(0, itri, -cells*weight)
            mass = (mass+mass_step*total).clamp_min(0)
            grad = (pair_cost-y[i, j]-y[j, i][:, rev]).ravel()
            grad.index_add_(0, up, -(2*z[ua, 0, ui]+z[ua, ui, ui]))
            grad.index_add_(0, cap, prices)
            grad.index_add_(0, event, -mass[event_t])
            grad_q = q.new_zeros(q_size)
            grad_q.index_add_(0, vq, -2*z[va, vi, vj])
            grad_q[active] += -prices[groups].sum(1) + mass[itri]*weight
            old_p, p = p, simplex(p+p_step*grad.reshape_as(p), bins)
            trial = (q+q_step*grad_q.reshape_as(q)).masked_fill(~valid, -torch.inf)
            old_q, q = q, simplex(trial, positions, partial=True).masked_fill(~valid, 0)
            iterations += 1
            if str(device).startswith('cuda'):
                torch.cuda.synchronize(device)
        yield tuple(v.cpu().numpy().astype(float) for v in (y, z, prices, mass)), iterations


@dataclass
class ReferenceBound:
    anchors: Optional[tuple]
    upper_bounds: np.ndarray
    root_upper: float
    reference_upper: float
    iterations: int
    proof: Optional[dict]
    features: int = 0
    majorant_at_witness: Optional[float] = None


def reference_bound(c, labels, *, budget_s=300., device='cuda', workers=8, relative_gap_tolerance=.01,
                    features=None, reference_seconds=None, retain_proof=False, _near_bound=None):
    """Return valid bounds on all labels, with early stopping at the requested global gap.

    The selected differences produce features of the moment relaxation. They
    impose no domain restriction. If the global bound is insufficient, split
    on all relative rotations of two nodes using the verified pairwise majorant.
    """
    start = time.perf_counter()
    c = np.asarray(c, dtype=float)
    labels = np.asarray(labels)
    if (c.ndim != 3 or c.shape[0] != c.shape[1] or min(c.shape) < 2 or not np.isfinite(c).all()
            or labels.shape != (len(c),) or labels.dtype.kind not in 'iu'
            or np.any((labels < 0) | (labels >= c.shape[2]))):
        raise ValueError("invalid full-grid coefficients or labels")
    labels = labels.astype(np.intp, copy=False)
    n, _, k = c.shape
    if features is None:
        # At 64 and 128 bins the default features span the same angular width.
        # Eight caps the per-reference Gram size on finer grids.
        features = min(8, max(4, k//16))
    if not isinstance(features, (int, np.integer)) or features < 1:
        raise ValueError("the number of incident features must be a positive integer")
    automatic_fit = reference_seconds is None
    if automatic_fit:
        reference_seconds = min(.25*budget_s, 25. if features <= 4 else 55.)
    if (not np.isfinite([budget_s, reference_seconds, relative_gap_tolerance]).all()
            or min(budget_s, reference_seconds) < 0 or not 0 <= relative_gap_tolerance < 1
            or not isinstance(workers, (int, np.integer)) or workers < 1):
        raise ValueError("invalid reference features, budget, tolerance or worker count")
    features = min(k, features)
    if n <= 3:
        exact = split_bound(c, labels, device=device, workers=workers, budget_s=0.)
        value = float(exact.upper_bounds.max())
        proof = dict(small_graph=True, anchors=exact.anchors) if retain_proof else None
        return ReferenceBound(exact.anchors, exact.upper_bounds, value, value, 0, proof)
    energy = float(c[np.arange(n)[:, None], np.arange(n)[None], (labels[None]-labels[:, None]) % k].sum())
    def sufficient(value):
        return value-energy <= 1e-6 or energy >= (1-relative_gap_tolerance)*value

    deadline = start + budget_s
    target = max(energy+1e-6, energy/(1-relative_gap_tolerance))
    with threadpool_limits(limits=1, user_api='blas'), torch.no_grad():
        root = fourier_bound_gpu(c, labels, budget_s=max(0., min(7., deadline-time.perf_counter())),
                                 workers=workers, device=device, relative_gap_tolerance=relative_gap_tolerance)
        # For a small residual gap, several conditional displacements can be
        # bounded together. For a wide gap, keep the full reference/pair fit.
        if (_near_bound is not None and not sufficient(root.upper_bound)
                and root.upper_bound-target <= .055*max(1., abs(energy))
                and time.perf_counter() < deadline):
            return _near_bound(c, labels, root, start, deadline, target, features, workers, device)
        upper = np.full(k, root.upper_bound)
        f, offset, local = c, 0., root.upper_bound
        majorant_at_witness = energy
        split_dual, reference_remainder = None, None
        proof = dict(root_dual=root.dual) if retain_proof else None
        iterations, anchors = 0, None
        if n >= 3 and reference_seconds > 0 and not sufficient(local) and time.perf_counter() < deadline:
            m = layout(c, root.probabilities, features)
            if m['width'] and time.perf_counter() < deadline:
                # Recheck at the original interval so a certificate reached
                # during the extended fit can stop the solve early.
                fit_times = [reference_seconds]
                if automatic_fit:
                    remaining = .60*budget_s-reference_seconds
                    for _ in range(2):
                        extra = min(reference_seconds, remaining)
                        if extra <= 0:
                            break
                        fit_times.append(extra)
                        remaining -= extra
                fits = _fit_duals(c, root, m, deadline, device, fit_times)
                precision = torch.get_float32_matmul_precision()
                try:
                    torch.set_float32_matmul_precision('high')
                    for stage, ((y, z, prices, mass), iterations) in enumerate(fits):
                        projected = []
                        try:
                            trial, shift = reference_majorant(c, m['labels'], z, prices, mass,
                                                              deadline=deadline-.25, workers=workers,
                                                              save_projection=projected.append)
                        except TimeoutError:
                            break
                        score = float(trial[np.arange(n)[:, None], np.arange(n)[None],
                                            (labels[None]-labels[:, None]) % k].sum() + shift)
                        if score < energy-1e-8:
                            raise RuntimeError("reference majorant is below the original feasible score")
                        value = float(dual_upper_bound(trial, y) + shift)
                        resume = (stage+1 < len(fit_times) and value > target and
                                  value-target <= max(.02*abs(energy), 2*(target-energy)))
                        if resume:
                            probe = fourier_bound_gpu(
                                trial, labels, budget_s=max(0., min(8., deadline-time.perf_counter())),
                                device=device, workers=workers, initial_dual=y,
                                initial_probabilities=root.probabilities, upper_target=target-shift)
                            if probe.upper_bound+shift < value:
                                value, y = probe.upper_bound+shift, probe.dual
                        if split_dual is None or value < local:
                            f, offset, local, split_dual = trial, shift, value, y
                            reference_remainder = (m['labels'], projected[0], None) if projected else None
                            majorant_at_witness = score
                            upper = np.minimum(upper, value)
                            if retain_proof:
                                proof.update(feature_labels=m['labels'], star_dual=z,
                                             cap_dual=prices, mass_dual=mass, dual=y, effective=f,
                                             rank_prob=root.probabilities, r=features, selection='evidence',
                                             passes=2, scale=1., offset=offset)
                        if not resume or sufficient(upper.max()) or time.perf_counter() >= deadline:
                            break
                finally:
                    fits.close()
                    torch.set_float32_matmul_precision(precision)
        if not sufficient(upper.max()) and time.perf_counter() < deadline:
            # The split sees a transformed objective. Stop when adding its
            # offset certifies the original feasible score at the user's gap.
            split = split_bound(f, labels, budget_s=max(0., deadline-time.perf_counter()-.75),
                                device=device, workers=workers, relative_gap_tolerance=relative_gap_tolerance,
                                retain_factors=retain_proof, upper_target=target-offset, initial_dual=split_dual,
                                reference_remainder=reference_remainder,
                                initial_probabilities=root.probabilities if split_dual is not None else None)
            prices = split.upper_bounds
            if split.reference_upper_bounds is not None:
                prices = np.minimum(prices, split.reference_upper_bounds)
            upper = np.minimum(upper, np.nextafter(prices+offset, np.inf))
            anchors = split.anchors
            if retain_proof:
                proof['modified_difference_bounds'] = split.upper_bounds
                proof.update({f'split_{key}':v for key, v in (split.proof or {}).items()})
    return ReferenceBound(anchors, upper, root.upper_bound, local, iterations, proof, features, majorant_at_witness)
