"""Grow a jointly excluded product of omitted labels around a contracted moment proof."""

import math
import time

import numpy as np


def edge_conflict_order(c, labels, eligible, tie, deadline):
    """Choose the next fixed label by its upper bound with the other vertices free."""
    n, _, k = c.shape
    bins = np.arange(k)
    w = c + c.transpose(1, 0, 2)[:, :, -bins % k]
    w[np.arange(n), np.arange(n)] = 0.
    best_edge = w.max(2)
    # With i fixed, row j becomes a field in the remaining label of j.
    incident = np.take_along_axis(w, (bins - labels[:, None, None]) % k, axis=2)
    free = np.ones(n, dtype=bool)
    field = np.zeros((n, k))
    chosen = []
    for _ in eligible:
        pending = eligible[free[eligible]]
        if time.perf_counter() >= deadline:
            return np.r_[chosen, pending[np.argsort(-tie[pending], kind="stable")]].astype(np.intp)
        body = np.flatnonzero(free)
        peaks = field.max(1)
        # The change in the edge upper consists of v's own field, removal of
        # its free-free edge maxima, and the newly combined neighbor fields.
        change = field[pending, labels[pending]] - peaks[pending]
        change -= best_edge[np.ix_(pending, body)].sum(1)
        combined = incident[pending[:, None], body] + field[body]
        change += (combined.max(2) - peaks[body]).sum(1)
        v = int(pending[np.lexsort((-tie[pending], np.round(change, 10)))[0]])
        chosen.append(v)
        free[v] = False
        field += incident[v]
    return np.asarray(chosen, dtype=np.intp)


def domain_multiplier(row):
    """Number of anchor tuples at one shift. A singleton anchor distinguishes all shifts."""
    return math.prod(map(len, row.get("anchor_domains", ())))


class OmittedWindows:
    """Maximize each measured edge over the admitted labels of its anchor endpoints."""

    def __init__(self, c, anchors, template):
        n, _, k = c.shape
        anchors = np.asarray(anchors, dtype=np.intp)
        self.k = k
        self.anchors = anchors
        self.free = np.setdiff1d(np.arange(n), anchors)
        bins = np.arange(k)
        rounded = np.ceil(c * (1 << 24))
        if (not np.isfinite(rounded).all()
                or np.abs(rounded).max(2).sum(dtype=np.longdouble) >= 2**46):
            raise ValueError("window costs exceed the exact dyadic summation range")
        raw = rounded / (1 << 24)
        w = raw + raw.transpose(1, 0, 2)[:, :, -bins % k]
        self.body = w[self.free[:, None], self.free] / 2
        self.loops = raw[anchors, anchors, 0].sum()
        self.between = w[anchors[:, None], anchors].copy()
        diagonal = np.arange(len(anchors))
        self.between[diagonal, diagonal] = 0.
        # Bank[i,a,j,b] is the exact score of an anchor-body edge at (a,b).
        incident = w[anchors[:, None], self.free]
        self.bank = incident[:, :, (bins[None] - bins[:, None]) % k].transpose(0, 2, 1, 3).copy()
        self.allowed = np.eye(k, dtype=bool)[template[anchors]]
        self.field = self.bank[diagonal, template[anchors]].copy()
        target = (template[anchors][None, :, None] - bins) % k
        self.partner = np.take_along_axis(self.between, target, axis=2)
        self.internal = self.partner[diagonal, :, template[anchors]].copy()

    def table(self):
        m, k = len(self.free), self.k
        c = np.zeros((1 + m, 1 + m, k))
        c[1:, 1:] = self.body
        c[0, 0, 0] = self.loops + np.triu(self.internal, 1).sum()
        c[0, 1:] = self.field.sum(0) / 2
        c[1:, 0] = c[0, 1:][:, -np.arange(k) % k]
        return c

    def admit(self, i, a):
        self.allowed[i, a] = True
        np.maximum(self.field[i], self.bank[i, a], out=self.field[i])
        best = np.maximum(self.internal[i], self.partner[i, :, a])
        self.internal[i] = self.internal[:, i] = best
        incident = self.between[:, i][:, (a - np.arange(self.k)) % self.k]
        np.maximum(self.partner[:, i, :], incident, out=self.partner[:, i, :])

    def addition_prices(self, constant, stars, eligible):
        """One upper bound for adding each label to the whole current product."""
        caps = np.full(eligible.shape, np.inf)
        current = self.loops + np.triu(self.internal, 1).sum()
        for i in np.flatnonzero(eligible.any(1)):
            labels = np.flatnonzero(eligible[i])
            change = np.maximum(0., self.bank[i, labels] - self.field[i])
            internal = np.maximum(0., self.partner[i][:, labels] - self.internal[i, :, None]).sum(0)
            caps[i, labels] = constant + current + internal + (stars + change).max(2).sum(1)
        return caps

    def release_prices(self, constant, stars):
        """Split one anchor by its exact replacement label and leave every body vertex free."""
        caps = np.empty((len(self.anchors)-1, self.k))
        for i in range(1,len(self.anchors)):
            change = self.partner[i].sum(0)-self.internal[i].sum()
            fields = stars-self.field[i]+self.bank[i]
            caps[i-1] = constant+change+fields.max(2).sum(1)
        return np.nextafter(caps,np.inf)

    def best_release(self, constant, stars, template, lower, cutoff):
        """The pivot whose newly certified labels cover the most strict, then 1%-safe, tuples."""
        if len(self.anchors)<2:
            return None
        caps = self.release_prices(constant,stars)
        best = None
        for i,u in enumerate(caps,1):
            outside = ~self.allowed[i]
            width = int(self.allowed[i].sum())
            strict = np.count_nonzero((u < lower) & outside)
            passed = np.count_nonzero((u <= cutoff) & outside)
            # Every score is multiplied by the same total window volume.
            rank = (strict/width, passed/width, -u.max())
            if passed and (best is None or rank > best[0]):
                best = rank,i
        if best is None:
            return None
        i = best[1]
        indices = np.delete(np.arange(len(self.anchors)),i)
        anchors = self.anchors[indices]
        v = int(self.anchors[i])
        domains = [np.flatnonzero(ds).tolist() for ds in self.allowed[indices]]
        u = caps[i-1]
        strict = int((u < lower).sum())
        return dict(method="released_window",anchors=anchors.tolist(),anchor_labels=template[anchors].tolist(),
                    anchor_domains=domains,vertex=v,fit_label=int(template[v]),upper_bounds=u.tolist(),
                    strict_labels=strict,tolerance_labels=int((u <= cutoff).sum()),
                    unrestricted_vertices=len(self.free)-1,
                    excluded_assignments=strict*math.prod(map(len,domains))*self.k**len(self.free))


class WindowTangents:
    """Retain the negative Gram square when repricing candidate domain enlargements."""

    def __init__(self, factor, m, k, device):
        import torch

        self.matrix = torch.as_tensor(factor, dtype=torch.float64, device=device)
        self.rows = self.matrix[1:].float()
        self.m, self.k = m, k
        norms = torch.linalg.vector_norm(self.matrix, dim=1)
        self.mass = norms[0] + norms[1:].reshape(m, k).amax(1).sum()
        v = torch.ones(len(self.rows), device=device, dtype=self.rows.dtype)
        for _ in range(10):
            v = self.rows @ (self.rows.T @ v)
            v /= v.norm().clamp_min(1e-16)
        self.step = 1. / max(1e-8, 2.1 * float((self.rows.T @ v).square().sum()))

    def terms(self, directions):
        import torch

        b = self.matrix
        t = torch.as_tensor(directions, dtype=torch.float64, device=b.device)
        norm2 = t.square().sum(1)
        guard = 128*np.finfo(float).eps*(b.shape[1]+self.m+1)*(1+norm2+2*norm2.sqrt()*self.mass)
        return norm2 - 2*(t @ b[0]) + guard, (-2*(t @ b[1:].T)).reshape(-1, self.m, self.k)

    def fit(self, constants, fields, target, deadline):
        import torch

        from .joint import _simplex

        data = torch.as_tensor(fields, dtype=torch.float64, device=self.rows.device)
        offsets = torch.as_tensor(constants, dtype=torch.float64, device=self.rows.device)
        best = (offsets + data.amax(2).sum(1)).cpu().numpy()
        directions = np.zeros((len(best), self.matrix.shape[1]), dtype=np.float32)
        p = torch.full_like(data, 1/self.k, dtype=torch.float32)
        y = p
        rewards = data.float()
        for step in range(160):
            if time.perf_counter() >= deadline:
                break
            t = self.matrix[0].float() + y.flatten(1) @ self.rows
            gradient = rewards - 2*(t @ self.rows.T).reshape_as(y)
            trial = _simplex(y + self.step*(gradient - gradient.mean(2, keepdim=True)))
            y, p = trial + (step/(step+3.))*(trial-p), trial
            if step % 16 == 15:
                extra, field = self.terms(t)
                caps = np.nextafter((offsets + extra + (data + field).amax(2).sum(1)).cpu().numpy(), np.inf)
                improved = caps < best
                directions[improved] = t.cpu().numpy()[improved]
                np.minimum(best, caps, out=best)
                if best.min() <= target:
                    break
        return best, directions


def price_window(c, g, h, kept, order, size, lower, cutoff, deadline, device, workers, save_proof,
                 *, initial_additions=0):
    """Fit the free-body moment bound once and certify later additions using that factor."""
    import torch

    from .fourier_gpu import fourier_bound_gpu
    from .joint import joint_bound
    from .split import _pair_shares, _residual

    now = time.perf_counter()
    seconds = deadline - now
    if seconds < 3. or not 1 <= size < len(order):
        return []
    anchors = order[:size]
    box = OmittedWindows(c, anchors, h)
    eligible = ~kept[anchors].copy()
    eligible[0] = False  # This singleton identifies the common rotation uniquely.
    # Fit the next moment proof to simultaneous enlargements. Before the
    # fit, rank them by their effects on the anchor-to-body edge bound.
    candidates = eligible.copy()
    for _ in range(initial_additions):
        available = candidates & ~box.allowed
        if not available.any() or time.perf_counter() >= deadline:
            break
        costs = box.addition_prices(0., box.field.sum(0), available)
        i, a = np.unravel_index(np.argmin(costs), costs.shape)
        box.admit(i, a)
        candidates[i] = False
    sub = box.table()
    initial_fields = box.field.sum(0)
    x = np.r_[0, g[box.free]]
    root = fourier_bound_gpu(sub, x, budget_s=min(1.8, .17 * seconds), workers=workers,
                             device=device, upper_target=lower - 1e-5)
    reserve = min(4.5, .28 * seconds)
    moment = joint_bound(sub, x, anchor=0, dual=root.dual, probabilities=root.probabilities,
                         budget_s=max(0., deadline - time.perf_counter() - reserve), rho=3.,
                         projection_method="rational", workers=workers, device=device, check_every=12,
                         upper_target=lower - .025 * max(1., abs(lower)), relative_gap_tolerance=0.)
    if moment.normal_multipliers is None:
        return []
    z, b = moment.normal_multipliers, moment.negative_factor
    with torch.no_grad():
        base, unary, pair = _residual(torch.as_tensor(sub, device=device),
                                      torch.as_tensor(z, device=device), torch.as_tensor(b, device=device))
        i, j = torch.triu_indices(len(box.free), len(box.free), 1, device=device)
        left, right = _pair_shares(pair)
        stars = unary.index_add(0, i, left).index_add_(0, j, right).cpu().numpy()
        del pair, left, right
    n, _, k = c.shape
    eps = np.finfo(float).eps
    # All differences and maxima of input edge rewards are exact dyadics.
    # Allow for the accumulation of the pair shares and the final row maxima.
    guard = 2048 * eps * (n + k + 1)**3 * (1 + abs(base) + abs(stars).max() + abs(sub).max())
    fixed_constant = base + guard - sub[0, 0, 0]
    remaining = np.isin(box.free, order[size:])
    vpos = np.flatnonzero(remaining)
    rows = []
    previous_domains = None
    proof = dict(normal=z, factor=b) if save_proof is not None else None
    curvature = None
    direction = None
    intercept, linear = 0., 0.

    def prices():
        fields = stars + (box.field.sum(0) - initial_fields) + linear
        upper = fixed_constant + intercept + box.loops + np.triu(box.internal, 1).sum() + fields.max(1).sum()
        return fields, np.nextafter(upper + (fields[vpos] - fields[vpos].max(1)[:, None]), np.inf)

    def record(fields,bounds):
        nonlocal previous_domains
        # Prefer physical vertices with many strict reductions, then many
        # tolerance reductions. The reported row retains all 64 label prices.
        strict = (bounds < lower).sum(1)
        within = (bounds <= cutoff).sum(1)
        which = np.lexsort((bounds.min(1), -within, -strict))[0]
        if not within[which]:
            return
        vertex = int(box.free[vpos[which]])
        domains = [np.flatnonzero(d).tolist() for d in box.allowed]
        count = math.prod(map(len, domains))
        row = dict(method="joint_window", anchors=anchors.tolist(), anchor_labels=h[anchors].tolist(),
                   anchor_domains=domains, vertex=vertex, fit_label=int(h[vertex]),
                   upper_bounds=bounds[which].tolist(), strict_labels=int(strict[which]),
                   tolerance_labels=int(within[which]), unrestricted_vertices=n-size-2,
                   excluded_assignments=int(strict[which])*count*k**(n-size-1), seconds=time.perf_counter()-now)
        if domains != previous_domains:
            previous_domains = domains
            constant = fixed_constant + intercept + box.loops + np.triu(box.internal,1).sum()
            release = box.best_release(constant,fields,h,lower,cutoff)
            additions = [row]
            if release is not None:
                release["seconds"] = time.perf_counter()-now
                additions.append(release)
            rows.extend(additions)
            if save_proof is not None:
                certificate = proof if direction is None else dict(proof, translation=direction)
                for item in additions:
                    save_proof(item,certificate)

    fields, bounds = prices()
    record(fields,bounds)
    for target in (np.nextafter(lower, -np.inf), cutoff):
        while time.perf_counter() < deadline and bounds.max() <= target:
            options = eligible & ~box.allowed
            if not options.any():
                break
            caps = box.addition_prices(fixed_constant + intercept, fields, options)
            fits = np.nextafter(caps, np.inf) <= target
            # Favor growth at vertices with small domains. Recheck each
            # accepted joint product before it can enter the cover.
            gain = np.log1p(1. / box.allowed.sum(1))
            cost = np.maximum(0., caps - bounds.max()) / gain[:, None]
            if fits.any():
                i, a = np.unravel_index(np.argmin(np.where(fits, cost, np.inf)), caps.shape)
            else:
                if deadline - time.perf_counter() < .18:
                    break
                if curvature is None:
                    curvature = WindowTangents(b, len(box.free), k, device)
                best = np.argsort(cost, axis=None)[:min(12, np.count_nonzero(options))]
                ids, labels = np.unravel_index(best, caps.shape)
                changes = np.maximum(0., box.bank[ids, labels] - box.field[ids])
                delta = np.maximum(0., box.partner[ids, :, labels] - box.internal[ids]).sum(1)
                constant = fixed_constant + box.loops + np.triu(box.internal, 1).sum()
                current = stars + (box.field.sum(0) - initial_fields)
                checked, vectors = curvature.fit(constant+delta, current+changes, target, deadline)
                allowed = checked <= target
                if not allowed.any():
                    break
                choice = np.argmin(np.where(allowed, (checked-bounds.max()) / gain[ids], np.inf))
                i, a = ids[choice], labels[choice]
                direction = vectors[choice].copy()
                extra, field = curvature.terms(direction[None])
                intercept, linear = float(extra[0]), field[0].cpu().numpy()
            box.admit(i, a)
            fields, bounds = prices()
        record(fields,bounds)
    return rows
