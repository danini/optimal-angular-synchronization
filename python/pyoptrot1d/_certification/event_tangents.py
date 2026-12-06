"""Batch full-domain label prices using the retained and omitted physical bins."""

import time
from itertools import product

import numpy as np
import torch


class EventTangents:
    """Checked Fourier tangents for events x_i=a, with the original gauge fixed."""

    def __init__(self, c, dual, domain):
        self.domain = domain
        self.n, self.k = domain.shape
        n, k = domain.shape
        bins = np.arange(k)
        residual = c - dual
        self.pairs = residual + residual.transpose(1, 0, 2)[:, :, -bins % k]
        maxima = self.pairs.max(2)
        limited = np.flatnonzero(~domain.all(1))
        for idx, i in enumerate(limited):
            for j in limited[idx + 1:]:
                diffs = (np.flatnonzero(domain[j]) - np.flatnonzero(domain[i])[:, None]) % k
                maxima[i, j] = maxima[j, i] = self.pairs[i, j, diffs].max()
        np.fill_diagonal(maxima, 0)
        self.maxima = maxima
        self.incident = maxima[:, 1:].sum(1)
        self.base = np.trace(residual[:, :, 0]) + np.triu(maxima[1:, 1:], 1).sum()
        h = np.fft.rfft(dual, axis=2, norm="ortho").transpose(2, 0, 1)
        h = (h + h.conj().transpose(0, 2, 1)) * .5
        try:
            eigenvalues = np.linalg.eigvalsh(h)
            low, high = eigenvalues[:, 0], eigenvalues[:, -1]
        except np.linalg.LinAlgError:
            high = abs(h).sum(2).max(1)
            low = -high
        eps = np.finfo(float).eps
        tau = high + 256 * eps * n * (1 + np.linalg.norm(h, axis=(1, 2)))
        self.weights = np.full(len(h), 2.0 / np.sqrt(k))
        self.weights[0] *= .5
        if k % 2 == 0:
            self.weights[-1] *= .5
        self.base += n * (self.weights @ tau)
        self.q = -h
        idx = np.arange(n)
        self.q[:, idx, idx] += tau[:, None]
        self.norm = n * (self.weights @ abs(self.q).sum(2).max(1))
        self.step = .5 / max(1e-8, np.sqrt(k) * (tau - low).max())
        self.scale = 1 + abs(c).sum() + abs(dual).sum() + abs(self.base)

    def fields(self, nodes, labels):
        n, k = self.domain.shape
        nodes = np.asarray(nodes).reshape(len(nodes), -1)
        labels = np.asarray(labels).reshape(nodes.shape)
        linear = np.broadcast_to(self.pairs[0], (len(nodes), n, k)).copy()
        base = self.base - self.incident[nodes].sum(1)
        for col, (i, a) in enumerate(zip(nodes.T, labels.T)):
            diff = (np.arange(k)[None, None] - a[:, None, None]) % k
            linear += self.pairs[i[:, None, None], np.arange(n)[None, :, None], diff]
            base += self.pairs[0, i, a]
            # Each pair of fixed body vertices was removed twice from the
            # free maxima. Restore one maximum and add its exact physical reward.
            previous = nodes[:, :col]
            base += (self.maxima[previous, i[:, None]] +
                     self.pairs[previous, i[:, None], (a[:, None] - labels[:, :col]) % k]).sum(1)
        linear[:, 0] = 0
        linear[np.arange(len(nodes))[:, None], nodes] = 0
        return base, linear

    def check(self, nodes, labels, points):
        """Evaluate arbitrary proposed directions using the input double-precision dual."""
        base, linear = self.fields(nodes, labels)
        nodes = np.asarray(nodes).reshape(len(nodes), -1)
        labels = np.asarray(labels).reshape(nodes.shape)
        z = np.fft.rfft(np.asarray(points, dtype=float), axis=-1).conj().transpose(2, 1, 0)
        qz = self.q @ z
        slope = linear - 2 * np.fft.irfft(qz.conj(), n=self.k, axis=0, norm="ortho").transpose(2, 1, 0)
        peaks = np.where(self.domain, slope, -np.inf).max(2)
        rows = np.arange(len(nodes))
        peaks[:, 0] = slope[:, 0, 0]
        peaks[rows[:, None], nodes] = slope[rows[:, None], nodes, labels]
        cost = self.weights @ (z.conj() * qz).real.sum(1)
        guard = 2048 * np.finfo(float).eps * (self.n + self.k + 1) * (
            self.scale + self.norm * (1 + abs(z).max(axis=(0, 1)))**2
        )
        return base + cost + peaks.sum(1) + guard

    def propose(self, nodes, labels, probabilities, target, deadline, device, iterations):
        """Optimize on one device and return the best proposed direction for each event."""
        n, k = self.domain.shape
        base, linear = self.fields(nodes, labels)
        nodes = np.asarray(nodes).reshape(len(nodes), -1)
        labels = np.asarray(labels).reshape(nodes.shape)
        gpu = str(device).startswith("cuda")
        real = torch.float32 if gpu else torch.float64
        complex_type = torch.complex64 if gpu else torch.complex128

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=real)

        q = torch.as_tensor(self.q, device=device, dtype=complex_type)
        weights = tensor(self.weights)
        allowed = torch.as_tensor(self.domain, device=device)
        widths = allowed.sum(1)
        # The first moments of the Fourier proposal provide a physical gauge
        # for the initial tangent. No feasibility of that proposal is needed.
        initial = np.maximum(probabilities[0], 0) * self.domain
        initial /= np.maximum(initial.sum(1, keepdims=True), 1e-30)
        p = tensor(np.broadcast_to(initial, linear.shape).copy())
        z = p.clone()
        best_points = torch.zeros_like(p)
        best_value = tensor(np.full(len(nodes), np.inf))
        live = torch.arange(len(nodes), device=device)
        piv = torch.as_tensor(nodes, device=device)
        angles = torch.as_tensor(labels, device=device)
        base, linear = tensor(base), tensor(linear)

        def fix(v, rows):
            v[:, 0] = 0
            v[:, 0, 0] = 1
            v[rows[:, None], piv] = 0
            v[rows[:, None], piv, angles] = 1
            return v

        rows = torch.arange(len(nodes), device=device)
        p, z = fix(p, rows), fix(z, rows)
        for it in range(iterations + 1):
            if time.perf_counter() >= deadline:
                break
            zh = torch.fft.rfft(z, dim=-1).conj().permute(2, 1, 0).contiguous()
            qz = q @ zh
            slope = linear - 2 * torch.fft.irfft(qz.conj().permute(2, 1, 0), n=k, dim=-1, norm="ortho")
            if it in (0, 5, 12, 24) or it % 12 == 0 or it == iterations:
                peaks = slope.masked_fill(~allowed, -torch.inf).amax(2)
                peaks[:, 0] = slope[:, 0, 0]
                peaks[rows[:, None], piv] = slope[rows[:, None], piv, angles]
                value = base + ((zh.conj() * qz).real.sum(1) * weights[:, None]).sum(0) + peaks.sum(1)
                improve = value < best_value[live]
                best_points[live[improve]] = z[improve]
                best_value[live] = torch.minimum(best_value[live], value)
                pending = best_value[live] > target - 2e-4
                if not pending.any().item():
                    break
                if not pending.all().item():
                    live, piv, angles, base = live[pending], piv[pending], angles[pending], base[pending]
                    linear, slope, p, z = linear[pending], slope[pending], p[pending], z[pending]
                    rows = torch.arange(len(live), device=device)
            trial = z + self.step * slope
            cut = torch.maximum(
                trial.masked_fill(~allowed, -torch.inf).amax(2) - 1,
                (trial.masked_fill(~allowed, 0).sum(2) - 1) / widths,
            )
            for _ in range(5):
                active = allowed & (trial > cut[:, :, None])
                cut = (trial.masked_fill(~active, 0).sum(2) - 1) / active.sum(2).clamp_min(1)
            trial = fix((trial - cut[:, :, None]).clamp_min(0).masked_fill(~allowed, 0), rows)
            z, p = trial + (it / (it + 3)) * (trial - p), trial
        return best_points.cpu().numpy()


def price_events(c, dual, probabilities, domains, candidates, target, deadline, device, *,
                 iterations=144, save=None):
    """Bound each candidate on the supplied Cartesian domain. Untouched events retain infinity."""
    result = np.full(domains.shape, np.inf)
    if not candidates.any() or time.perf_counter() >= deadline:
        return result
    model = EventTangents(c, dual, domains)
    nodes, labels = np.where(candidates & domains)
    if np.any(nodes == 0):
        raise ValueError("the fixed gauge cannot be priced as a candidate")
    # Interleave vertices to make progress across the graph on an early timeout.
    order = np.argsort(np.abs((labels - probabilities[0, nodes].argmax(1) + model.k // 2) % model.k
                              - model.k // 2), kind="stable")[::-1]
    nodes, labels = nodes[order], labels[order]
    batch = 192 if str(device).startswith("cuda") else 48
    for start in range(0, len(nodes), batch):
        if time.perf_counter() >= deadline:
            break
        v, a = nodes[start:start + batch], labels[start:start + batch]
        points = model.propose(v, a, probabilities, target, deadline, device, iterations=iterations)
        # The proposal backend supplies directions only. Recheck every event on CPU.
        for pos in range(0, len(v), 32):
            ids = slice(pos, pos + 32)
            result[v[ids], a[ids]] = model.check(v[ids], a[ids], points[ids])
        if save is not None:
            selected = result[v, a] <= target
            if selected.any():
                save(v[selected], a[selected], points[selected])
    return result


def propagate_difference_cuts(caps, target, pivots):
    """A surviving difference must be a difference of two labels relative to every pivot."""
    n, _, k = caps.shape
    reverse = -np.arange(k) % k
    retired = float(caps[caps <= target].max(initial=-np.inf))
    if retired == -np.inf:
        return
    for pivot in pivots:
        possible = caps[pivot] > target
        widths = possible.sum(1)
        for i in np.flatnonzero((widths > 0) & (widths < k)):
            if i == pivot:
                continue
            # Two cyclic subsets whose sizes sum to more than K intersect
            # at every displacement. Only the other pairs require a test.
            js = np.flatnonzero((np.arange(n) > i) & (np.arange(n) != pivot) & (widths[i]+widths <= k))
            if not len(js):
                continue
            reachable = np.zeros((len(js), k), dtype=bool)
            for a in np.flatnonzero(possible[i]):
                reachable |= np.roll(possible[js], -int(a), axis=1)
            updated = np.minimum(caps[i, js], np.where(reachable, np.inf, retired))
            caps[i, js] = updated
            caps[js, i] = updated[:, reverse]


def price_relative_cuts(c, offset, proposal, x, caps, target, deadline, device, workers, *,
                        retained=None, trace=None, record=None):
    """Propagate checked cuts on relative rotations and return global node-label prices.

    Every assignment violating an existing cut has score at most 'retired'.
    Subtracting a penalty on those differences leaves the objective on all
    survivors unchanged. Re-rooting at a new vertex prices another set of
    differences simultaneously, in the presence of all earlier cuts.
    """
    from .fourier_gpu import fourier_bound_gpu

    n, _, k = c.shape
    vertices, reverse = np.arange(n), -np.arange(k) % k
    pair_caps = np.full(c.shape, np.inf)
    pair_caps[0, 1:] = caps[1:]
    pair_caps[1:, 0] = caps[1:, reverse]
    best = caps.copy()
    root = float(caps.max(1).min())
    dual, probabilities = proposal.dual, proposal.probabilities
    # Test the entire omitted set of each selected vertex before re-rooting.
    # Even one nearly fixed relative rotation can sharpen subsequent pair cuts.
    if retained is not None and deadline - time.perf_counter() > 30:
        from concurrent.futures import ThreadPoolExecutor
        from .displacement import fit_displacement

        with ThreadPoolExecutor(workers) as pool:
            for pivot in range(1, min(7, n)):
                if deadline - time.perf_counter() < 20:
                    break
                order = np.r_[0, pivot, vertices[(vertices != 0) & (vertices != pivot)]]
                domain = pair_caps[0, order] > target
                domain[0] = False
                domain[0, 0] = True
                domain[1] &= ~retained[pivot]
                retired = float(pair_caps[pair_caps <= target].max(initial=-np.inf))
                if not domain[2:].any(1).all():
                    return np.minimum(best, retired)
                if not domain[1].any():
                    continue
                save = (lambda z, mu: record("seed", pivot, domain, z, mu)) if record is not None else None
                checked, _, _ = fit_displacement(
                    c[order][:, order], domain, dual[order][:, order], probabilities[order][:, order],
                    min(deadline-15, time.perf_counter()+5.5), 1.5, target-offset, device,
                    pool.map if workers > 1 else map, save_dual=save,
                )
                prices = pair_caps[0, pivot]
                prices[domain[1]] = np.minimum(prices[domain[1]], np.maximum(retired, checked[1] + offset))
                pair_caps[pivot, 0] = prices[reverse]
                best[pivot] = np.minimum(best[pivot], prices)
    # The caller already orders the non-gauge vertices by incident witness reward.
    for pivot in range(1, n):
        remaining = deadline - time.perf_counter()
        if remaining < 3:
            break
        propagate_difference_cuts(pair_caps, target, range(pivot))
        cut = pair_caps <= target
        retired = float(pair_caps[cut].max(initial=-np.inf))
        if cut.all(2).any():
            return np.minimum(best, retired)
        penalized = c.copy()
        penalized[cut] -= .8
        if cut.any():
            fit = fourier_bound_gpu(
                penalized, x, budget_s=min(14., .65 * (remaining - 1)), workers=workers,
                device=device, upper_target=target-offset, initial_dual=dual,
                initial_probabilities=probabilities,
            )
            dual, probabilities = fit.dual, fit.probabilities
            root = min(root, max(retired, fit.upper_bound + offset))
            best = np.minimum(best, root)
        if trace is not None:
            trace.append(dict(pivot=pivot, excluded_differences=int(cut.sum()//2), upper=root))
        if record is not None:
            record("fit", pivot, cut, dual)
        if root <= target or time.perf_counter() >= deadline-2:
            break
        order = np.r_[pivot, vertices[vertices != pivot]]
        allowed = ~cut[pivot, order]
        allowed[0] = False
        allowed[0, 0] = True
        candidates = allowed.copy()
        candidates[0] = False
        until = min(deadline - 1, time.perf_counter() + 14.)
        prices = price_events(
            penalized[order][:, order], dual[order][:, order], probabilities[order][:, order],
            allowed, candidates, target-offset, until, device, iterations=96,
            save=(lambda i, a, z: record("tangents", pivot, i, a, z)) if record is not None else None,
        )
        lifted = np.maximum(retired, prices[1:] + offset)
        neighbors = order[1:]
        pair_caps[pivot, neighbors] = np.minimum(pair_caps[pivot, neighbors], lifted)
        pair_caps[neighbors, pivot] = pair_caps[pivot, neighbors][:, reverse]
        best[1:] = np.minimum(best[1:], pair_caps[0, 1:])
        if not np.any((lifted <= target) & allowed[1:]) and pivot >= min(3, n-1):
            break
    return np.minimum(best, best.max(1).min())


def price_partition(c, dual, probabilities, domains, target, deadline, device, *, max_branches=256):
    """Bound disjoint joint assignments of vertices with few surviving labels."""
    n, k = domains.shape
    result = np.full((n, k), np.inf)
    counts = domains.sum(1)
    pivots = []
    size = 1
    for i in np.argsort(counts[1:], kind="stable") + 1:
        if not counts[i]:
            return result
        if size * counts[i] > max_branches or len(pivots) >= 8:
            break
        pivots.append(int(i))
        size *= int(counts[i])
    if len(pivots) < 2 or time.perf_counter() >= deadline:
        return result
    labels = np.asarray(list(product(*(np.flatnonzero(domains[i]) for i in pivots))))
    nodes = np.tile(pivots, (size, 1))
    model = EventTangents(c, dual, domains)
    caps = np.full(size, np.inf)
    batch = 96 if str(device).startswith("cuda") else 24
    for begin in range(0, size, batch):
        if time.perf_counter() >= deadline:
            break
        section = slice(begin, min(begin + batch, size))
        points = model.propose(nodes[section], labels[section], probabilities, target, deadline, device, 240)
        for offset in range(begin, section.stop, 16):
            group = slice(offset, min(offset+16, section.stop))
            caps[group] = model.check(nodes[group], labels[group], points[offset-begin:group.stop-begin])
    result[:] = caps.max()
    for j, i in enumerate(pivots):
        for a in np.flatnonzero(domains[i]):
            result[i, a] = caps[labels[:, j] == a].max()
    return result
