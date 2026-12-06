"""Conditional prices for omitted labels with all unselected vertices unrestricted."""

import time

import numpy as np

from .fourier import spectral_support
from .retained import incident_label_scores


class ConflictPrices:
    """Contract a common rotation of the anchors and price all labels at a further vertex."""

    def __init__(self, c, vertices, labels, vertex):
        n, _, k = c.shape
        anchors = np.asarray(vertices, dtype=np.intp)
        h = np.asarray(labels, dtype=np.intp)
        if (
            c.shape != (n, n, k)
            or not np.isfinite(c).all()
            or anchors.ndim != 1
            or h.shape != anchors.shape
            or len(anchors) < 1
            or len(set(anchors)) != len(anchors)
            or np.any((h < 0) | (h >= k))
            or np.any((anchors <= 0) | (anchors >= n))
            or not 0 < vertex < n
            or vertex in anchors
        ):
            raise ValueError("invalid omitted-label conflict")
        unit = 1 << 24
        rounded = np.ceil(c * unit)
        if abs(rounded).max(2).sum(dtype=np.longdouble) >= 2**46:
            raise ValueError("conflict rewards exceed the dyadic summation range")
        raw = rounded / unit
        b = np.arange(k)
        w = raw + raw.transpose(1, 0, 2)[:, :, -b % k]
        free = self.free = np.setdiff1d(np.arange(n), np.r_[anchors, vertex])
        i, j = np.triu_indices(len(anchors), 1)
        constant = (
            raw[vertex, vertex, 0]
            + raw[anchors, anchors, 0].sum()
            + w[anchors[i], anchors[j], (h[j] - h[i]) % k].sum()
        )
        self.offset = constant + w[anchors[:, None], vertex, (b - h[:, None]) % k].sum(0)
        fields = w[anchors[:, None, None], free[None, :, None], (b - h[:, None, None]) % k].sum(0)
        self.fields = fields + w[vertex, free[None, :, None], (b[None, None, :] - b[:, None, None]) % k]
        self.body = w[free[:, None], free] / 2
        self.k = k

    def table(self, a):
        m = len(self.free)
        c = np.zeros((m + 1, m + 1, self.k))
        c[1:, 1:] = self.body
        c[0, 0, 0] = self.offset[a]
        c[0, 1:] = self.fields[a] / 2
        c[1:, 0] = c[0, 1:][:, -np.arange(self.k) % self.k]
        return c

    def edge_upper(self):
        i, j = np.triu_indices(len(self.free), 1)
        base = np.trace(self.body[:, :, 0]) + 2 * self.body[i, j].max(1).sum()
        return base + self.offset + self.fields.max(2).sum(1)

    def upper(self, dual):
        """Any multiplier bounds every branch. Only its anchor unaries vary with the label."""
        m, k = len(self.free), self.k
        if dual.shape != (m + 1, m + 1, k) or not np.isfinite(dual).all():
            raise ValueError("invalid conflict Fourier multiplier")
        rev = -np.arange(k) % k
        i, j = np.triu_indices(m, 1)
        residual = 2 * self.body[i, j] - dual[i + 1, j + 1] - dual[j + 1, i + 1][:, rev]
        support, mass = spectral_support(dual, fixed_dc=True)
        common = (
            support + residual.max(1).sum() + np.trace(self.body[:, :, 0] - dual[1:, 1:, 0]) - dual[0, 0, 0]
        )
        unary = self.fields - dual[0, 1:] - dual[1:, 0][:, rev]
        raw = common + self.offset + unary.max(2).sum(1)
        magnitude = (
            1
            + mass
            + abs(dual).sum()
            + abs(self.body).sum()
            + abs(self.offset).max()
            + abs(self.fields).max(2).sum(1).max()
        )
        return np.nextafter(raw + 512 * np.finfo(float).eps * (m + k + 2) * magnitude, np.inf)


def price_omitted_conflicts(
    c, guide, other, kept, lower, cutoff, deadline, device, workers, *, save_proof=None
):
    """Find conditional domain reductions by growing or shrinking a prefix of omitted choices."""
    n, _, k = c.shape
    g, h = np.asarray(guide, dtype=np.intp), np.asarray(other, dtype=np.intp)
    nodes = np.arange(n)
    eligible = nodes[(nodes != 0) & ~kept[nodes, h]]
    if len(eligible) < 2:
        return []
    field = incident_label_scores(c, g)
    loss = field[eligible, g[eligible]] - field[eligible, h[eligible]]
    order = eligible[np.argsort(-loss, kind="stable")]
    if time.perf_counter() >= deadline:
        return []
    from .omitted_windows import edge_conflict_order, price_window

    if n*n*k <= 2_000_000:
        tie = np.zeros(n)
        tie[eligible] = loss
        order = edge_conflict_order(c, h, eligible, tie, deadline)
    if str(device) == "cpu":
        # At the chosen template label this edge bound is monotone along the
        # prefix. Fixing one more rotation can only reduce the maxima on its
        # incident edges. Keep the smallest checked strictly excluded prefix.
        start = time.perf_counter()
        low, high = 1, len(order) + 1
        size = len(order)
        best = None
        while low < size < high and time.perf_counter() < deadline:
            anchors, v = order[: size - 1], int(order[size - 1])
            model = ConflictPrices(c, anchors, h[anchors], v)
            bounds = model.edge_upper()
            if bounds[h[v]] < lower:
                high = size
                strict = int(np.sum(bounds < lower))
                best = dict(
                    anchors=anchors.tolist(),
                    anchor_labels=h[anchors].tolist(),
                    vertex=v,
                    fit_label=int(h[v]),
                    upper_bounds=bounds.tolist(),
                    strict_labels=strict,
                    tolerance_labels=int(np.sum(bounds <= cutoff)),
                    unrestricted_vertices=n - size - 1,
                    excluded_assignments=strict * k ** (n - size),
                    method="edge_max",
                )
            else:
                low = size
            size = (low + high) // 2
        if best is None:
            return []
        best["seconds"] = time.perf_counter() - start
        if save_proof is not None:
            save_proof(best, None)
        return [best]

    from .fourier_gpu import fourier_bound_gpu
    from .sibling_cuts import fourier_sibling_caps

    records = []
    # A contracted one-hot moment factors the entire remaining body once.
    # Reserve a short Fourier pass when a broad window misses the cutoff.
    seconds = deadline - time.perf_counter()
    count = min(len(order)-1, max(2, round(.18*n)))
    if (str(device).startswith("cuda") and seconds >= 8. and count >= 2
            and (n-count)*k <= 6000 and count*(n-count)*k*k <= 24_000_000):
        now = time.perf_counter()
        first_deadline = now + .54*(deadline-now) if seconds >= 17. else deadline
        records = price_window(c, g, h, kept, order, count, lower, cutoff,
                               first_deadline, device, workers, save_proof)
        # A first prefix with no certified label needs a stronger condition
        # before admitting several alternatives at once.
        increase = max(2,n//30) if records else max(3,n//18)
        next_count = min(len(order)-1,count+increase)
        if (time.perf_counter()+5. < deadline and next_count > count and
                next_count*(n-next_count)*k*k <= 24_000_000):
            records += price_window(c, g, h, kept, order, next_count, lower, cutoff, deadline, device,
                                    workers, save_proof, initial_additions=max(2, next_count//4))
        if records:
            return records

    # Larger prefixes give smaller restricted problems. A successful bound on
    # a prefix stays valid even when later tested prefixes remain open.
    low, high = 1, len(order) + 1
    size = min(len(order), max(2, (n + 3) // 4))
    while low < size < high and deadline - time.perf_counter() > 0.4:
        start = time.perf_counter()
        anchors, v = order[: size - 1], int(order[size - 1])
        model = ConflictPrices(c, anchors, h[anchors], v)
        # Free vertices include the original gauge. The common body phase is
        # restored only after lifting the reduced labeling to the full graph.
        seed = np.r_[0, g[model.free]]
        sub = model.table(h[v])
        fit = fourier_bound_gpu(
            sub,
            seed,
            max(0.0, min(2.5, deadline - time.perf_counter())),
            max_iterations=900,
            check_every=30,
            workers=workers,
            device=device,
            upper_target=lower - 0.002,
        )
        bounds = model.upper(fit.dual)
        steps = []
        if bounds.min() <= cutoff and time.perf_counter() < deadline:
            siblings = fourier_sibling_caps(
                sub,
                model.offset - model.offset[h[v]],
                model.fields - model.fields[h[v]],
                fit.dual,
                0.0,
                deadline,
                iterations=80,
                target=lower - 1e-6,
                completed=steps,
            )
            bounds = np.minimum(bounds, siblings)
        strict = bounds < lower
        if strict.any():
            high = size
        else:
            low = size
        row = dict(
            anchors=anchors.tolist(),
            anchor_labels=h[anchors].tolist(),
            vertex=v,
            fit_label=int(h[v]),
            upper_bounds=bounds.tolist(),
            strict_labels=int(strict.sum()),
            tolerance_labels=int((bounds <= cutoff).sum()),
            unrestricted_vertices=n - size - 1,
            excluded_assignments=int(strict.sum()) * k ** (n - size),
            tangent_steps=steps[0] if steps else None,
            seconds=time.perf_counter() - start,
        )
        records.append(row)
        if save_proof is not None:
            save_proof(row, fit.dual)
        if high == len(order) + 1:
            size = min(len(order), size + max(2, n // 16))
        else:
            size = max((low + high) // 2, high - max(2, n // 25))
    return records


def conflict_box_upper(rows, domain):
    """Use a conditional price when each completion of a Cartesian box matches the anchors."""
    k = domain.shape[1]
    upper = np.inf
    for row in rows:
        permitted = row.get("anchor_domains") or [[a] for a in row["anchor_labels"]]
        # The first anchor has one reference label. Its physical domain
        # determines every possible common shift in this Cartesian box.
        shifts = (np.flatnonzero(domain[row["anchors"][0]]) - permitted[0][0]) % k
        if any(not np.isin((np.flatnonzero(domain[i])[:, None] - shifts) % k, ds).all()
               for i, ds in zip(row["anchors"][1:], permitted[1:])):
            continue
        labels = np.flatnonzero(domain[row["vertex"]])
        reduced = (labels[:, None] - shifts) % k
        upper = min(upper, np.asarray(row["upper_bounds"])[reduced].max(initial=-np.inf))
    return float(upper)
