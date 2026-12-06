"""Check a full-grid pairwise majorant from shared reference moments.

For every vertex u, v_u contains a constant 1 and selected incident edge
indicators. For each labeling, ||v_u||² <= 1 + degree(u). Subtracting
v_u' Z_u v_u from the objective costs at most (1 + degree(u)) times the
positive part of the largest eigenvalue of Z_u. Products of indicators on
different incident edges depend on just three nodes. On each triangle we
bound the sum of these products by three pair functions and a constant,
checking all K² relative labelings together.

"""
import time

import numpy as np


def _active_rows(labels, k):
    if labels.ndim != 2 or labels.dtype.kind not in 'iu' or not 1 <= labels.shape[1] <= k:
        raise ValueError("invalid incident edge labels")
    active = np.all(labels >= 0, axis=1)
    if (np.any(labels[~active] != -1) or np.any(labels >= k)
            or np.any(np.diff(np.sort(labels[active], axis=1), axis=1) == 0)):
        raise ValueError("incident labels must be distinct valid bins or an inactive row")
    return active


def _structure(n, k, labels):
    edges = np.stack(np.triu_indices(n, 1), axis=1)
    active = _active_rows(labels, k)
    if len(labels) != len(edges):
        raise ValueError("invalid incident edge labels")
    index = np.zeros((n, n), dtype=int)
    i, j = edges.T
    index[i, j] = index[j, i] = np.arange(len(edges))
    offsets = np.zeros((n, n), dtype=int)
    degrees = np.zeros(n, dtype=int)
    codes = []
    for vertex in range(n):
        incident = np.flatnonzero(active & ((i == vertex) | (j == vertex)))
        neighbors = i[incident] + j[incident] - vertex
        offsets[vertex, neighbors] = 1 + labels.shape[1] * np.arange(len(incident))
        degrees[vertex] = len(incident)
        a, b = np.triu_indices(len(neighbors), 1)
        first = np.minimum(vertex, np.minimum(neighbors[a], neighbors[b]))
        last = np.maximum(vertex, np.maximum(neighbors[a], neighbors[b]))
        middle = vertex + neighbors[a] + neighbors[b] - first - last
        codes.append((first*n+middle)*n+last)
    pair, last = np.divmod(np.unique(np.concatenate(codes)), n)
    first, middle = np.divmod(pair, n)
    triples = np.stack((first, middle, last), axis=1)
    sides = index[triples[:, (0, 0, 1)], triples[:, (1, 2, 2)]]
    return edges, active, offsets, degrees, triples, sides


def _triple_tables(triples, sides, labels, active, offsets, z, k):
    count, features = len(sides), labels.shape[1]
    table = np.zeros((count, k, k))
    # Codes record which side marginals have a capacity price, including
    # configurations whose proposed Gram entries happen to be exactly zero.
    used = np.zeros((count, 3, k), dtype=bool)
    slots = np.arange(features)
    for pivot, (left, right) in enumerate(((0, 1), (0, 2), (1, 2))):
        batch = np.flatnonzero(active[sides[:, left]] & active[sides[:, right]])
        if not len(batch):
            continue
        a, b = sides[batch, left], sides[batch, right]
        first, second = labels[a, :, None], labels[b, None, :]
        if pivot == 0:
            d01, d02 = first, second
        elif pivot == 1:
            d01, d02 = first, (first + second) % k
        else:
            d01, d02 = (first - second) % k, first
        vertex = triples[batch, pivot]
        neighbors = ((1, 2), (0, 2), (0, 1))[pivot]
        row = offsets[vertex, triples[batch, neighbors[0]], None, None] + slots[:, None]
        col = offsets[vertex, triples[batch, neighbors[1]], None, None] + slots[None, :]
        block = batch[:, None, None]
        table[block, d01, d02] -= 2 * z[vertex[:, None, None], row, col]
        for side, difference in enumerate((d01, d02, (d02 - d01) % k)):
            used[block, side, difference] = True
    return table, used


def projected_reference_dual(z):
    """Negative semidefinite part used by the majorant and its affine corrections."""
    z = np.asarray(z, dtype=float)
    values, vectors = np.linalg.eigh((z + z.transpose(0, 2, 1)) / 2)
    projected = (vectors * np.minimum(values, 0.)[:, None, :]) @ vectors.transpose(0, 2, 1)
    return (projected + projected.transpose(0, 2, 1)) / 2


class ReferenceCorrection:
    """Recover a checked affine term from the quadratic retained by a reference majorant."""

    def __init__(self, n, k, labels, z, *, project=True):
        edges, _, offsets, self.degrees, _, _ = _structure(n, k, labels)
        row, slot = np.nonzero(labels >= 0)
        self.i, self.j = edges[row].T
        self.a = labels[row, slot]
        self.left = offsets[self.i, self.j] + slot
        self.right = offsets[self.j, self.i] + slot
        self.h = -projected_reference_dual(z) if project else -(z + z.transpose(0, 2, 1)) / 2
        self.negative = np.maximum(0.0, -np.linalg.eigvalsh(self.h)[:, 0])
        self.norm = np.linalg.norm(self.h, axis=(1, 2))

    def moment(self, probabilities):
        u = np.zeros(self.h.shape[:2])
        u[:, 0] = 1.0
        u[self.i, self.left] = u[self.j, self.right] = probabilities[self.i, self.j, self.a]
        return u

    def apply(self, coefficients, offset, u):
        """For any feature directions u, bound -v'Hv by u'Hu-2u'Hv pointwise."""
        if u.shape != self.h.shape[:2] or not np.isfinite(u).all():
            raise ValueError("invalid reference tangent directions")
        hu = (self.h @ u[:, :, None])[:, :, 0]
        n, _, k = coefficients.shape
        price = -(hu[self.i, self.left] + hu[self.j, self.right])
        c = coefficients.copy()
        c[self.i, self.j, self.a] += price
        c[self.j, self.i, -self.a % k] += price
        length = np.linalg.norm(u, axis=1) + np.sqrt(1 + self.degrees)
        guard = (self.negative * length**2).sum()
        eps = np.finfo(float).eps
        guard += 2048 * eps * (n + k + self.h.shape[-1]) * (
            1 + abs(offset) + abs(coefficients).sum() + abs(price).sum()
            + ((1 + self.norm) * (1 + length)**2).sum()
        )
        return c, float(offset + (u * hu).sum() - 2 * hu[:, 0].sum() + guard)


def _balance_groups(triples, sides, labels, active, offsets, z, prices, mass, extra, passes, chunk,
                    deadline, workers):
    """Add the checked pair functions of these triangles to extra."""
    if prices.ndim != 1 or not np.isfinite(prices).all():
        raise ValueError("invalid triangle prices")
    if workers is not None:
        from .._core import _balance_reference_triangles
    k = extra.shape[1]
    bins = np.arange(k)
    diff = (bins[None, :] - bins[:, None]) % k
    shifted = (bins[:, None] + bins[None, :]) % k
    # Bound scratch space as K grows. Each triangle has K² cells and several
    # work tables are needed to check its three sets of line maxima.
    chunk = min(chunk, max(1, 2**20 // (k*k)))
    first = 0
    constant = magnitude = 0.
    for start in range(0, len(sides), chunk):
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("triangle verification reached its deadline")
        group = sides[start:start + chunk]
        table, used = _triple_tables(triples[start:start+chunk], group, labels, active, offsets, z, k)
        phi = np.zeros((len(group), 3, k))
        last = first + int(np.count_nonzero(used))
        if last > len(prices):
            raise ValueError("missing triangle prices")
        phi[used] = prices[first:last]
        first = last
        batch, side, slot = np.nonzero(labels[group] >= 0)
        phi[batch, side, labels[group[batch, side], slot]] -= mass[start + batch]
        magnitude += np.abs(table).sum() + np.abs(phi).sum()
        if workers is None:
            residual = table - phi[:, 0, :, None] - phi[:, 1, None, :] - phi[:, 2, diff]
            residual -= residual.max(axis=(1, 2), keepdims=True)
            for _ in range(passes):
                left = residual.max(axis=2) / 3
                right = residual.max(axis=1) / 3
                closing = residual[:, bins[:, None], shifted].max(axis=1) / 3
                phi[:, 0] += left
                phi[:, 1] += right
                phi[:, 2] += closing
                residual -= left[:, :, None] + right[:, None, :] + closing[:, diff]
            exact = table - phi[:, 0, :, None] - phi[:, 1, None, :] - phi[:, 2, diff]
            upper = exact.max(axis=(1, 2))
        else:
            phi, upper = _balance_reference_triangles(table, phi, passes, workers)
        constant += upper.sum()
        magnitude += np.abs(phi).sum()
        for side in range(3):
            np.add.at(extra, group[:, side], phi[:, side])
    if first != len(prices):
        raise ValueError("unexpected triangle prices")
    return constant, magnitude


class ReferenceTables:
    """Check reference-moment bounds, optionally reusing all triangles disjoint from vertex 0."""

    def __init__(self, n, k, labels, z, mass, *, passes=2, project=True, chunk=48, workers=None):
        self.n, self.k = n, k
        self.labels = np.array(labels, copy=True)
        self.edges, self.active, self.offsets, degrees, self.triples, self.sides = _structure(n, k, self.labels)
        self.dimension = 1 + self.labels.shape[1] * int(degrees.max())
        self.mass = np.array(mass, dtype=float, copy=True)
        z = np.asarray(z, dtype=float)
        if (z.shape != (n, self.dimension, self.dimension) or self.mass.shape != (len(self.sides),)
                or chunk <= 0 or passes < 0 or not np.isfinite(z).all() or not np.isfinite(self.mass).all()):
            raise ValueError("invalid reference moment proof")
        if workers is not None and (not isinstance(workers, (int, np.integer)) or workers < 1):
            raise ValueError("worker count must be a positive integer")
        self.passes, self.chunk, self.workers = passes, chunk, workers
        self.z = projected_reference_dual(z) if project else (z + z.transpose(0, 2, 1)) / 2
        eps = np.finfo(float).eps
        largest = np.linalg.eigvalsh(self.z)[:, -1]
        largest += 256 * eps * self.dimension * (1 + np.linalg.norm(self.z, axis=(1, 2)))
        self.constant = -self.z[:, 0, 0].sum() + np.maximum(0., largest) @ (1 + degrees)
        self.magnitude = 1 + abs(self.constant) + np.abs(self.z).sum()
        self.extra = np.zeros((len(self.edges), k))
        self.edge, self.slot = np.nonzero(self.labels >= 0)
        ends = self.edges[self.edge]
        self.linear = np.zeros(len(ends))
        for vertex, neighbor in (ends.T, ends.T[::-1]):
            row = self.offsets[vertex, neighbor] + self.slot
            self.linear -= 2*self.z[vertex, 0, row] + self.z[vertex, row, row]
        # Triples and edges are in lexicographic order. Rotating one anchor
        # changes feature slots only on (0,j), and hence only this prefix of triples.
        self.reference_count = int(np.searchsorted(self.triples[:, 0], 1))
        self.stop = len(self.triples)

    def _balance(self, section, labels, prices, extra, deadline):
        return _balance_groups(self.triples[section], self.sides[section], labels, self.active, self.offsets,
                               self.z, np.asarray(prices), self.mass[section], extra, self.passes,
                               self.chunk, deadline, self.workers)

    def cache_body(self, body_prices, *, deadline=None):
        """Verify the fixed suffix once. A timeout leaves the checker in its original state."""
        if self.stop != len(self.triples):
            raise ValueError("body triangles already cached")
        extra = self.extra.copy()
        value, magnitude = self._balance(slice(self.reference_count, None), self.labels, body_prices,
                                         extra, deadline)
        self.extra = extra
        self.constant += value
        self.magnitude += magnitude
        self.stop = self.reference_count

    def majorant(self, c, prices, *, reference_labels=None, deadline=None):
        """Return a pointwise majorant. The optional (0,j) labels must retain the same active edges."""
        c = np.asarray(c, dtype=float)
        if c.shape != (self.n, self.n, self.k) or not np.isfinite(c).all():
            raise ValueError("invalid coefficient table")
        labels = self.labels
        if reference_labels is not None:
            rows = np.asarray(reference_labels)
            if (rows.shape != labels[:self.n-1].shape or
                    not np.array_equal(_active_rows(rows, self.k), self.active[:self.n-1])):
                raise ValueError("invalid reference edge labels")
            labels = labels.copy()
            labels[:self.n-1] = rows
        extra = self.extra.copy()
        extra[self.edge, labels[self.edge, self.slot]] += self.linear
        value, magnitude = self._balance(slice(self.stop), labels, prices, extra, deadline)
        constant = self.constant + value
        i, j = self.edges.T
        result = c.copy()
        result[i, j] += extra / 2
        result[j, i] += extra[:, -np.arange(self.k) % self.k] / 2
        guard = 128 * np.finfo(float).eps * (1 + len(self.triples) + self.n + self.k + self.dimension) * (
            self.magnitude + magnitude + np.abs(c).sum() + np.abs(extra).sum() + abs(constant))
        return result, float(constant + guard)


def reference_majorant(c, labels, z, prices, mass, passes=2, project=True, chunk=48, deadline=None,
                       workers=None, save_projection=None):
    """Return F and b such that E_C(x) <= E_F(x) + b on the entire grid.

    Prices and mass can have either sign. They only propose pair functions.
    The final enumeration checks their validity independently of convergence.
    Supplying a worker count runs the triangle enumeration in the C++ core.
    The NumPy implementation also serves as an independent certificate replay.
    """
    c = np.asarray(c, dtype=np.float64)
    if c.ndim != 3 or c.shape[0] != c.shape[1] or min(c.shape) < 2:
        raise ValueError("expected an N by N by K coefficient table")
    proof = ReferenceTables(len(c), c.shape[2], labels, z, mass, passes=passes, project=project,
                            chunk=chunk, workers=workers)
    result = proof.majorant(c, prices, deadline=deadline)
    if save_projection is not None:
        save_projection(proof.z)
    return result
