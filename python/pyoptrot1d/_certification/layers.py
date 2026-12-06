"""Positive-escape one-hot moment bounds for Cartesian shell expansion."""

import time

import numpy as np

from .retained import RetainedBox, incident_label_scores, transfer_dual


class PositiveEscapeBox(RetainedBox):
    """A trial product with a positive count of restored labels in each specified group."""

    def __init__(self, c, trial, old, *, groups=None, minimum=1):
        n, k = trial.shape
        if (old.shape != trial.shape or old.dtype != np.bool_ or trial.dtype != np.bool_
                or np.any(old & ~trial) or not old.any(1).all() or not np.array_equal(old[0], trial[0])):
            raise ValueError("expected nested gauge-fixed boxes")
        self.added = trial & ~old
        changed = np.flatnonzero(self.added.any(1))
        self.groups = (changed,) if groups is None else tuple(np.asarray(g) for g in groups)
        if (not self.groups or any(g.ndim != 1 or g.dtype.kind not in "iu" or not 1 <= len(g) <= k
                                   for g in self.groups)
                or not np.array_equal(np.sort(np.concatenate(self.groups)), changed)):
            raise ValueError("the positive count groups must partition the changed vertices and fit the grid")
        if not isinstance(minimum, (int, np.integer)) or not 1 <= minimum <= min(map(len, self.groups)):
            raise ValueError("the minimum count must be attainable in each group")
        self.minimum = int(minimum)
        count = len(self.groups)
        extended = np.zeros((n+count, n+count, k), dtype=np.float64)
        extended[:n, :n] = c
        domains = np.vstack((trial, *(np.arange(k) < len(g)+1-self.minimum for g in self.groups)))
        super().__init__(extended, domains)
        vertices = self.owner+1
        directions = np.zeros((len(self.cost), count))
        for j, group in enumerate(self.groups):
            physical = np.flatnonzero(np.isin(vertices, group))
            auxiliary = np.flatnonzero(vertices == n+j)
            directions[1+physical, j] = self.added[vertices[physical], self.labels[physical]]
            directions[1+auxiliary, j] = -(self.minimum+self.labels[auxiliary])
        # The unique auxiliary bin is the count minus the required minimum.
        self.normal = np.column_stack((self.normal, directions))
        self.inverse = np.linalg.inv(self.normal.T @ self.normal)

    def lift_labels(self, labels):
        nodes = np.arange(len(self.added))
        labels = np.asarray(labels)
        if (labels.shape != nodes.shape or labels.dtype.kind not in "iu"
                or np.any((labels < 0) | (labels >= self.domain.shape[1])) or not self.domain[nodes, labels].all()):
            raise ValueError("labeling outside the trial")
        active = self.added[nodes, labels]
        counts = np.array([active[g].sum() for g in self.groups])
        if np.any(counts < self.minimum):
            raise ValueError("an exterior witness must meet the minimum restored count in each group")
        return np.r_[labels, counts-self.minimum]


def price_shell_history(c, boxes, pivot, labels, witness, cutoff, deadline, device, *, save=None):
    """Bound a pivot by the last recorded expansion used at any other vertex."""
    labels = np.asarray(labels)
    n, _, k = c.shape
    if (not boxes or not 0 < pivot < n or labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= k)) or np.any(labels[1:] <= labels[:-1])):
        raise ValueError("invalid historical shell labels")
    regions = []
    previous = None
    nodes = np.arange(n)
    for box in boxes:
        if (box.shape != (n, k) or box.dtype != np.bool_ or not box.any(1).all() or box[pivot, labels].any()
                or not box[0, 0] or box[0].sum() != 1 or (previous is not None and (previous & ~box).any())):
            raise ValueError("expected nested gauge-fixed boxes disjoint from the proposed pivot labels")
        domain = box.copy()
        domain[pivot] = False
        domain[pivot, labels] = True
        old = None if previous is None else previous.copy()
        if old is not None:
            old[pivot] = domain[pivot]
        changed = np.empty(0, dtype=int) if old is None else np.flatnonzero((domain & ~old).any(1))
        previous = box
        if old is not None and not len(changed):
            continue
        if len(changed) > k:
            return None
        if len(changed) == 1:
            domain[changed] &= ~old[changed]
        weight = (int(domain.sum())/1000.)**2.5*(1.4 if len(changed) > 1 else 1.)
        regions.append((domain, old, changed, int(box.sum()), weight))
    caps = np.full(len(labels), -np.inf)
    weights = sum(r[-1] for r in regions)
    rows = []
    warm = None
    start = time.perf_counter()
    evidence = incident_label_scores(c, witness)
    for i, (domain, old, changed, size, weight) in enumerate(regions):
        now = time.perf_counter()
        if now >= deadline-.15:
            return None
        until = min(deadline, now+max(3.3 if i == 0 else 1., (deadline-now)*weight/weights))
        weights -= weight
        x = witness.copy()
        missing = ~domain[nodes, x]
        x[missing] = np.where(domain[missing], evidence[missing], -np.inf).argmax(1)
        if len(changed) > 1:
            model = PositiveEscapeBox(c, domain, old)
            if not model.added[nodes, x].any():
                h = incident_label_scores(c, x)
                v, a = np.unravel_index(np.where(model.added, h-h[nodes, x, None], -np.inf).argmax(), domain.shape)
                x[v] = a
            x = model.lift_labels(x)
        else:
            model = RetainedBox(c, domain)
        proposal = None
        if warm is not None:
            source, dual = warm
            if len(source) < len(model.domain):
                source = np.vstack((source, np.zeros((1, k), bool)))
            elif len(source) > len(model.domain):
                source = source[:n]
                dual = dual[:source.sum(), :source.sum()]
            proposal = transfer_dual(source, dual, model.domain)
        fit = model.fit(x, deadline=until, target=np.nextafter(cutoff, -np.inf), warm=proposal,
                        device=device, max_iterations=1300, portable_dual=save is not None)
        warm = model.domain, fit.dual
        upper, conditional = (fit.upper, fit.conditional) if save is None else model.support(fit.dual)
        prices = np.minimum(upper, conditional[pivot, labels])
        caps = np.maximum(caps, prices)
        rows.append(dict(box_choices=size, changed=changed.tolist(), upper=float(upper), prices=prices.tolist()))
        if save is not None:
            save(i, model, fit.dual)
        if np.all(caps > cutoff):
            return None
    return dict(pivot=int(pivot), labels=labels.tolist(), box_choices=[int(box.sum()) for box in boxes],
                regions=rows, prices=caps.tolist(),
                cutoff=float(cutoff), wall_s=time.perf_counter()-start)


def price_restored_interactions(c, shell, released, seed, cutoff, deadline, device, *, save=None):
    """Bound a new pivotal label jointly with earlier expansions in either or both groups."""
    core = shell & released
    forced = np.flatnonzero(~core.any(1))
    if len(forced) != 1:
        return None
    pivot = int(forced[0])
    core[pivot] = shell[pivot]
    restored = np.flatnonzero((shell & ~core).any(1))
    if not 2 <= len(restored) <= 2*shell.shape[1]:
        return None
    groups = np.array_split(restored, 2)
    cases = []
    for active in ((), (0,), (1,), (0, 1)):
        domain = core.copy()
        for i in active:
            domain[groups[i]] = shell[groups[i]]
        # The positive-count cases have extra constraints. Budget the dense
        # solves by their matrix sizes and redistribute unused time at each step.
        weight = (int(domain.sum())/1000.)**3*(1+.3*len(active))
        cases.append((active, domain, weight))
    labels = np.flatnonzero(shell[pivot])
    cap = np.full(len(labels), -np.inf)
    rows = []
    start = time.perf_counter()
    nodes = np.arange(len(c))
    evidence = incident_label_scores(c, seed)
    for i, (active, domain, weight) in enumerate(cases):
        now = time.perf_counter()
        if now >= deadline-.15:
            return None
        until = now+(deadline-now)*weight/sum(item[2] for item in cases[i:])
        x = np.array(seed, copy=True)
        outside = ~domain[nodes, x]
        x[outside] = np.where(domain[outside], evidence[outside], -np.inf).argmax(1)
        required = [groups[j] for j in active]
        if required:
            model = PositiveEscapeBox(c, domain, core, groups=required)
            for group in required:
                if not model.added[group, x[group]].any():
                    unary = incident_label_scores(c, x)[group]
                    gain = unary-unary[np.arange(len(group)), x[group], None]
                    v, a = np.unravel_index(np.where(model.added[group], gain, -np.inf).argmax(), gain.shape)
                    x[group[v]] = a
            x = model.lift_labels(x)
        else:
            model = RetainedBox(c, domain)
        fit = model.fit(x, deadline=until, target=np.nextafter(cutoff, -np.inf), device=device,
                        max_iterations=1500, portable_dual=save is not None)
        upper, conditional = (fit.upper, fit.conditional) if save is None else model.support(fit.dual)
        prices = np.minimum(conditional[pivot, labels], upper)
        cap = np.maximum(cap, prices)
        rows.append(dict(positive_groups=list(active), upper=float(upper), prices=prices.tolist()))
        if save is not None:
            save(active, model, fit.dual)
        if np.all(cap > cutoff):
            return None
    return dict(pivot=pivot, labels=labels.tolist(), groups=[g.tolist() for g in groups], cases=rows,
                prices=cap.tolist(), wall_s=time.perf_counter()-start)


def price_admission_corners(c, previous, current, trial, witness, inside_upper, cutoff, fallback,
                            deadline, device, *, roots=(), save=None):
    """Extend an already certified vertex expansion by proving single and multiple changes from its base."""
    added = trial & ~current
    prior = current & ~previous
    known = np.flatnonzero(prior.any(1))
    vertices = np.flatnonzero(added.any(1))
    if (len(known) != 1 or not len(vertices) or (previous & ~current).any() or (current & ~trial).any()
            or added[known].any() or (trial[0] != previous[0]).any() or not np.isfinite(fallback)):
        raise ValueError("expected one completed pivot and new choices at other vertices")
    start = time.perf_counter()
    if deadline-start < .2:
        return None
    n, k = trial.shape
    nodes = np.arange(n)
    changed = trial & ~previous
    multi = PositiveEscapeBox(c, trial, previous, minimum=2)
    x = witness.copy()
    # Supply a feasible witness even when the stored incumbent is still in the original box.
    for _ in range(2-int(changed[nodes, x].sum())):
        scores = incident_label_scores(c, x)
        gain = scores-scores[nodes, x, None]
        allowed = changed & ~changed[nodes, x, None]
        v, a = np.unravel_index(np.where(allowed, gain, -np.inf).argmax(), changed.shape)
        x[v] = a

    warm_roots = list(roots)
    def fit(model, seed, until, key):
        warm = None
        if warm_roots:
            domain = model.domain[:n]
            old, dual = max(warm_roots, key=lambda r: int((r[0] & domain).sum()))
            if len(model.domain) > n:
                old = np.vstack((old, np.zeros((len(model.domain)-n, k), bool)))
            warm = transfer_dual(old, dual, model.domain)
        result = model.fit(seed, deadline=until, target=np.nextafter(cutoff, -np.inf), warm=warm,
                           device=device, max_iterations=1200, portable_dual=save is not None)
        if len(model.domain) == n:
            warm_roots.append((model.domain, result.dual))
        if save is not None:
            save(key, model, result.dual)
            return model.support(result.dual)
        return result.upper, result.conditional

    until = start+.40*(deadline-start)
    multi_upper, multi_caps = fit(multi, multi.lift_labels(x), until, "multiple")
    multi_caps = np.minimum(multi_upper, multi_caps[:n])
    if np.all(multi_caps[added] > cutoff) and fallback > cutoff:
        return None
    prices = np.full((n, k), float(fallback))
    cases = []
    evidence = incident_label_scores(c, witness)
    for index, v in enumerate(vertices):
        labels = np.flatnonzero(added[v])
        single = np.full(len(labels), float(fallback))
        upper = fallback
        now = time.perf_counter()
        if np.any(multi_caps[v, labels] <= cutoff) and now < deadline-.15:
            domain = previous.copy()
            domain[v] = added[v]
            seed = witness.copy()
            missing = ~domain[nodes, seed]
            seed[missing] = np.where(domain[missing], evidence[missing], -np.inf).argmax(1)
            until = now+(deadline-now)/(len(vertices)-index)
            upper, conditional = fit(RetainedBox(c, domain), seed, until, int(v))
            single = np.minimum(upper, conditional[v, labels])
        # With x[v] newly added, either v alone changed from the previous
        # product, or the positive-count model with minimum two applies.
        prices[v, labels] = np.minimum(fallback, np.maximum(single, multi_caps[v, labels]))
        cases.append(dict(vertex=int(v), labels=labels.tolist(), single_upper=float(upper),
                          single=single.tolist(), multiple=multi_caps[v, labels].tolist(),
                          prices=prices[v, labels].tolist()))
    upper = min(fallback, max(inside_upper, float(prices[added].max())))
    prices[current] = upper
    record = dict(previous_choices=int(previous.sum()), previous_vertex=int(known[0]),
                  previous_added=np.flatnonzero(prior[known[0]]).tolist(), fallback=float(fallback),
                  multiple_upper=float(multi_upper), cases=cases, cutoff=float(cutoff),
                  wall_s=time.perf_counter()-start)
    return dict(labels=witness, upper=upper, conditional_upper_bounds=prices, record=record)
