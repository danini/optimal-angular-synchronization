"""Price all exceptional labels at one vertex of two independently rotated patterns."""

import math
import time

import numpy as np

from .._core import _fusion_escape_upper


_UNIT = 1 << 20


class _EdgePrices:
    def __init__(self, c, guide):
        k = c.shape[2]
        self.bins = np.arange(k)
        self.g = guide[1:]
        self.m = len(self.g)
        self.nodes = np.arange(self.m)
        scaled = c * _UNIT
        if np.max(np.abs(scaled), axis=2).sum(dtype=np.longdouble) + c.shape[0] ** 2 >= 2**46:
            raise ValueError("edge scores exceed the dyadic fusion price range")
        up, lo = np.ceil(scaled).astype(np.int64), np.floor(scaled).astype(np.int64)
        self.loops = int(np.trace(up[:, :, 0]))
        rev = -self.bins % k
        w = up + up.transpose(1, 0, 2)[:, :, rev]
        l = lo + lo.transpose(1, 0, 2)[:, :, rev]
        self.edge_upper = (self.loops + np.triu(w.max(2), 1).sum()) / _UNIT
        self.gauge, self.gauge_lo = w[0, 1:], l[0, 1:]
        body_edges = (w[1:, 1:] != 0).any(2) | (l[1:, 1:] != 0).any(2)
        np.fill_diagonal(body_edges, False)
        self.i, self.j = i, j = np.where(body_edges)
        self.e = np.arange(len(i))
        self.w, self.l = w[i + 1, j + 1], l[i + 1, j + 1]
        self.shifted_bins = (self.bins[:, None, None] + self.bins) % k
        self.gauge_forced = self.gauge[self.nodes[None, :, None], self.shifted_bins]
        self.gauge_g = self.gauge[self.nodes, (self.g + self.bins[:, None]) % k]
        self.gauge_g_lo = self.gauge_lo[self.nodes, (self.g + self.bins[:, None]) % k]
        self.to_g = self.w[self.e[:, None], (self.g[j, None] - self.bins) % k]
        self.gg = self.w[self.e, (self.g[j] - self.g[i]) % k]
        self.gg_lo = self.l[self.e, (self.g[j] - self.g[i]) % k]

    def repair(self, h, core):
        """Subtract a convex combination of the two legal repairs, edge by edge."""
        i, j, b, e = self.i, self.j, self.bins, self.e
        k = len(b)
        to_h = self.w[e[:, None], (h[j, None] - b) % k]
        hg = self.l[e, (self.g[j] - h[i]) % k]
        gh = self.l[e, (h[j] - self.g[i]) % k]
        hh = self.l[e, (h[j] - h[i]) % k]
        gauge_h = self.gauge_lo[self.nodes, (h + b[:, None]) % k]
        upper = np.full((k, self.m, k), np.iinfo(np.int64).max, dtype=np.int64)
        for alpha in (0, 2, 4):
            diff = np.maximum(
                4 * self.to_g - (alpha * self.gg_lo + (4 - alpha) * hg)[:, None],
                4 * to_h - (alpha * gh + (4 - alpha) * hh)[:, None],
            )
            aggregate = np.zeros((self.m, k), dtype=np.int64)
            np.add.at(aggregate, i, diff)
            gauge = 4 * self.gauge_forced - (alpha * self.gauge_g_lo + (4 - alpha) * gauge_h)[:, :, None]
            np.minimum(upper, aggregate[None] + gauge, out=upper)
        value = np.nextafter(core[:, None, None] + upper / (4 * _UNIT), np.inf)
        return np.minimum(value, self.edge_upper), to_h

    def binary_tables(self, h, to_h):
        """Write the rounded physical score as a binary quadratic for each fixed exception."""
        i, j, b, e = self.i, self.j, self.bins, self.e
        k, m = len(b), self.m
        gh = self.w[e, (h[j] - self.g[i]) % k]
        hg = self.w[e, (self.g[j] - h[i]) % k]
        hh = self.w[e, (h[j] - h[i]) % k]
        pair = np.zeros((m, m), np.int64)
        pair[i, j] = self.gg - gh - hg + hh
        field = np.zeros(m, np.int64)
        np.add.at(field, i, hg - self.gg)
        fields = field + self.gauge[self.nodes, (h + b[:, None]) % k] - self.gauge_g
        baseline = self.loops + self.gg[i < j].sum() + self.gauge_g.sum(1)
        forced = np.zeros((m, k), np.int64)
        np.add.at(forced, i, self.to_g - self.gg[:, None])
        constants = baseline[:, None, None] + forced[None] + self.gauge_forced - self.gauge_g[:, :, None]
        corrections = np.zeros((m, k, m), np.int64)
        corrections[i, :, j] = to_h - self.to_g - (gh - self.gg)[:, None]
        return pair, fields, constants, corrections


def expansion_volume(guide, other, bins):
    """Return an upper bound and, when distinct rows and columns cannot meet, the exact union size."""
    m = len(guide) - 1
    same = np.bincount(
        (np.asarray(guide, dtype=np.intp)[1:] - np.asarray(other, dtype=np.intp)[1:]) % bins, minlength=bins
    )
    total = 0
    for shared in same.tolist():
        different = m - shared
        total += (1 + shared * (bins - 1)) * (1 << different)
        total += different * (bins - 2) * (1 << max(0, different - 1))
    upper = min(bins**m, bins * total)
    # Two cells with different rows AND columns can jointly match a vertex
    # only at one of two offsets. At most two other vertices may be exceptional.
    if m - sum(sorted(same.tolist())[-2:]) <= 2:
        return upper, None
    # In a shared row, zero or one difference from its pure template belongs
    # to every column. Two differences belong to two columns exactly when
    # their secondary offsets differ. Three or more determine a unique column.
    all_columns = (1 + m * (bins - 1)) * (bins - 1)
    double_columns = math.comb(m, 2) * ((bins - 1) ** 2 - (bins - 2)) - sum(
        math.comb(r, 2) for r in same.tolist()
    )
    exact = bins * total - 2 * bins * (all_columns + double_columns)
    return upper, exact


def certify_one_exception(c, guide, other, core, cutoff, *, deadline=np.inf, workers=1):
    """Bound each phase with one arbitrary body vertex and two choices everywhere else.

    core[s,t] must already bound the binary product in that phase. On timeout,
    unvisited cases retain an unconditional sum of edge maxima.
    """
    c = np.asarray(c, dtype=float)
    n, _, k = c.shape
    g, h = np.asarray(guide), np.asarray(other)
    core = np.asarray(core, dtype=float)
    if (
        n < 2
        or k < 2
        or c.shape != (n, n, k)
        or not np.isfinite(c).all()
        or core.shape != (k, k)
        or not np.isfinite(core).all()
        or not np.isfinite(cutoff)
        or workers < 1
        or any(
            x.shape != (n,) or x.dtype.kind not in "iu" or x[0] != 0 or np.any((x < 0) | (x >= k))
            for x in (g, h)
        )
    ):
        raise ValueError("invalid fusion exception inputs")
    g, h = g.astype(np.intp), h.astype(np.intp)
    start = time.perf_counter()
    data = _EdgePrices(c, g)
    b = data.bins
    total = (n - 1) * (k * k * (k - 2) + k)
    certified = total if data.edge_upper <= cutoff else 0
    phases = np.full((k, k), data.edge_upper)
    repaired = refinements = 0
    integer_cutoff = max(-(1 << 60), min(1 << 60, math.floor(cutoff * _UNIT)))
    for delta in b:
        if time.perf_counter() >= deadline:
            break
        t = (b + delta) % k
        secondary = (h[1:] + delta) % k
        values, to_h = data.repair(secondary, core[b, t])
        omitted = (data.g[:, None] != b) & (secondary[:, None] != b)
        bad = np.argwhere((values > cutoff) & omitted)
        count = int(k * omitted.sum())
        repaired += count - len(bad)
        if len(bad) and time.perf_counter() < deadline:
            tables = data.binary_tables(secondary, to_h)
            try:
                prices = _fusion_escape_upper(
                    *tables,
                    np.ascontiguousarray(bad),
                    integer_cutoff,
                    max(0.0, deadline - time.perf_counter()),
                    workers,
                )
            except OverflowError:
                # The incident-edge repair remains valid on inputs whose
                # lifted flow capacities exceed the exact binary64 range.
                pass
            else:
                s, v, q = bad.T
                values[s, v, q] = np.minimum(values[s, v, q], prices / _UNIT)
                refinements += int(np.sum(values[s, v, q] <= cutoff))
        values[:, ~omitted] = -np.inf
        phases[b, t] = np.maximum(np.minimum(data.edge_upper, core[b, t]), values.max((1, 2)))
        if data.edge_upper > cutoff:
            certified += count - int(np.sum(values > cutoff))
    union_upper, exact = expansion_volume(g, h, k)
    return dict(
        phase_upper=phases.tolist(),
        upper=float(phases.max()),
        total_cases=total,
        certified_cases=certified,
        repair_cases=repaired,
        cut_cases=refinements,
        certified_cells=int(np.sum(phases <= cutoff)),
        total_cells=k * k,
        union_size_upper=union_upper,
        union_size=exact,
        seconds=time.perf_counter() - start,
    )
