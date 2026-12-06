"""Transport a retained moment proof to a new label with the other domains fixed."""

import time

import numpy as np
from scipy.linalg import eigh

from .retained import RetainedBox


class ShellTransport:
    """Reuse one quadratic form for many one-vertex changes of the retained box."""

    def __init__(self, c, domain, dual, *, free_domain=None, exact_one_model=None):
        self.c = c
        self.model = model = RetainedBox(c, domain) if exact_one_model is None else exact_one_model
        self.required_omission = None
        if exact_one_model is not None:
            if (model.count != 1 or free_domain is None or not np.array_equal(domain, model.domain)
                    or free_domain[model.owner+1, model.labels][model.outside].any()):
                raise ValueError("an exact-one tangent needs retained free labels and a count-one multiplier")
            self.required_omission = np.zeros_like(domain)
            self.required_omission[model.owner+1, model.labels] = model.outside
        y, h, top = model._spectral_terms(dual)
        constant, self.unary, self.pairs, self.maxima, guard = model._residual_factors(y)
        if free_domain is None:
            free_domain = domain
        if (free_domain.shape != domain.shape or free_domain.dtype != bool
                or not free_domain.any(1).all() or (free_domain & ~domain).any()):
            raise ValueError("free labels must form a nonempty subbox of the multiplier domain")
        self.free = free_domain[model.owner+1, model.labels]
        self.free_offsets = np.r_[0, np.cumsum(free_domain[1:].sum(1))]
        if not self.free.all():
            sub = self.pairs[np.ix_(self.free, self.free)]
            starts = self.free_offsets[:-1]
            self.maxima = np.maximum.reduceat(np.maximum.reduceat(sub, starts, axis=1), starts, axis=0)
        n = len(domain)
        self.base = constant + np.triu(self.maxima, 1).sum() + n * top
        self.q = -0.5 * (h + h.T)
        self.q.flat[::len(h) + 1] += top
        self.norm = float(np.abs(self.q).sum(1).max())
        # This estimate only sets the step length of the proposal iterations.
        try:
            lip = eigh(self.q, subset_by_index=[len(h) - 1] * 2, eigvals_only=True, check_finite=False)[0]
        except np.linalg.LinAlgError:
            lip = self.norm
        self.step = 0.5 / max(1e-8, lip)
        self.guard = guard + 256 * np.finfo(float).eps * n**2 * (1 + np.abs(c).max())

    def _fields(self, queries):
        model, c = self.model, self.c
        if self.required_omission is not None:
            v, a, b = queries.T
            if (a != b).any() or not self.required_omission[v, b].all():
                raise ValueError("the fixed physical choice must be the one omitted coordinate")
        n, k = model.domain.shape
        linear = np.zeros((len(self.q), len(queries)))
        constant = np.empty(len(queries))
        indices = np.empty(len(queries), dtype=int)
        for col, (i, a, b) in enumerate(queries):
            body = i - 1
            start, end = model.offset[body:body + 2]
            v = start + np.searchsorted(model.labels[start:end], b)
            indices[col] = v
            differences = (model.labels - np.array([a, b])[:, None]) % k
            w = c[i, model.owner + 1, differences] + c[model.owner + 1, i, -differences % k]
            # Replacing the physical a by virtual b changes just its incident rewards.
            linear[1:, col] = self.unary + self.pairs[v] + w[0] - w[1]
            linear[1 + start:1 + end, col] = self.unary[start:end]
            anchor = c[0, i, [a, b]] + c[i, 0, -np.array([a, b]) % k]
            constant[col] = (
                self.base - self.maxima[body].sum() + self.maxima[body, body]
                + anchor[0] - anchor[1]
            )
        return linear, constant, indices

    def _project(self, points, vertices, indices):
        model = self.model
        points[0] = 1
        for start, end in zip(1 + model.offset[:-1], 1 + model.offset[1:]):
            block = points[start:end]
            valid = self.free[start-1:end-1]
            chosen = block if valid.all() else block[valid]
            descending = np.sort(chosen, axis=0)[::-1]
            means = (descending.cumsum(0) - 1) / np.arange(1, len(chosen) + 1)[:, None]
            block[:] = np.maximum(block - means.max(0), 0)
            if len(chosen) != len(block):
                block[~valid] = 0
        for col, (i, v) in enumerate(zip(vertices, indices)):
            points[1 + model.offset[i - 1]:1 + model.offset[i], col] = 0
            points[1 + v, col] = 1
        return points

    def _check(self, z, qz, linear, constant, vertices, indices):
        # For every one-hot v, -v'Qv <= z'Qz - 2v'Qz. Maximize the
        # resulting linear terms over each node, fixing the virtual focal bin.
        n = len(self.model.domain)
        slope = linear - 2 * qz
        maxima = np.maximum.reduceat(slope[1:][self.free], self.free_offsets[:-1], axis=0)
        columns = np.arange(z.shape[1])
        maxima[vertices - 1, columns] = slope[1 + indices, columns]
        value = constant + (z * qz).sum(0) + slope[0] + maxima.sum(0)
        # Outward allowance for dense matrix products, sums and the tangent.
        scale = (
            1 + abs(constant) + n * abs(linear).max(0)
            + (abs(z).sum(0) + 2 * n) * self.norm * abs(z).max(0)
        )
        return value + self.guard + 128 * np.finfo(float).eps * (len(z) + n) * scale

    def _inputs(self, queries, center):
        raw = np.asarray(queries)
        if raw.size == 0:
            return np.empty((0, 3), dtype=int), np.asarray(center)
        domain = self.model.domain
        if raw.dtype.kind not in "iu" or raw.ndim != 2 or raw.shape[1] != 3:
            raise ValueError("expected integer vertex, label and replacement triples")
        queries = raw.astype(int)
        i, a, b = queries.T
        n, k = domain.shape
        if (
            np.any((i < 1) | (i >= n)) or np.any((a < 0) | (a >= k) | (b < 0) | (b >= k))
            or not domain[i, b].all()
        ):
            raise ValueError("invalid shell label or retained replacement")
        center = np.asarray(center)
        if (center.shape != (n,) or center.dtype.kind not in "iu" or np.any((center < 0) | (center >= k))
                or not domain[np.arange(n), center].all()):
            raise ValueError("the initial tangent center must belong to the retained box")
        return queries, center

    def bounds(self, queries, center, *, target, deadline, iterations=100):
        """Bound (vertex, physical label, retained replacement) over every other retained label."""
        queries, center = self._inputs(queries, center)
        if not len(queries):
            return np.empty(0)
        i = queries[:, 0]
        linear, constant, indices = self._fields(queries)
        zero = np.zeros_like(linear)
        best = self._check(zero, zero, linear, constant, i, indices)
        initial = np.r_[1.0, self.model.labels == center[self.model.owner + 1]]
        p = self._project(np.repeat(initial[:, None], len(i), axis=1), i, indices)
        z = p.copy()
        active = np.arange(len(i))
        for it in range(iterations + 1):
            if time.perf_counter() >= deadline:
                break
            pending = best[active] > target
            if not pending.any():
                break
            if not pending.all():
                active = active[pending]
                i, indices, constant = i[pending], indices[pending], constant[pending]
                linear, p, z = linear[:, pending], p[:, pending], z[:, pending]
            qz = self.q @ z
            if it in (0, 5, 12, 24) or it % 12 == 0 or it == iterations:
                best[active] = np.minimum(best[active], self._check(z, qz, linear, constant, i, indices))
            if it != iterations:
                trial = self._project(z + self.step * (linear - 2 * qz), i, indices)
                z, p = trial + (it / (it + 3)) * (trial - p), trial
        return best

    def gpu_bounds(self, queries, center, *, target, deadline, device, iterations=96,
                   initial_direction=None, direction_output=None):
        """Propose batched tangents on CUDA and check them against the CPU multiplier."""
        queries, center = self._inputs(queries, center)
        if not len(queries):
            return np.empty(0)
        base = (np.r_[1., self.model.labels == center[self.model.owner+1]]
                if initial_direction is None else initial_direction)

        def prepare(section):
            block = queries[section]
            fields, constant, bins = self._fields(block)
            return fields, constant, block[:, 0][None, :], bins[None, :], np.repeat(base[:, None], len(block), axis=1)

        return self._gpu_tangents(len(queries), prepare, target, deadline, device, iterations, direction_output)

    def _gpu_tangents(self, events, prepare, target, deadline, device, iterations, direction_output=None, *,
                      batch_size=192, include_zero=True):
        import torch

        m = self.model
        sizes = np.diff(self.free_offsets)
        indices = self.free_offsets[:-1, None] + np.arange(sizes.max())
        valid = np.arange(sizes.max()) < sizes[:, None]
        padding = torch.as_tensor(np.flatnonzero(self.free)[np.where(valid, indices, 0)], device=device)
        mask = torch.as_tensor(valid[:, :, None], device=device)
        owner = torch.as_tensor(m.owner, device=device)
        widths = torch.as_tensor(sizes[:, None], device=device)
        excluded = torch.as_tensor(~self.free[:, None], device=device)
        q = torch.as_tensor(self.q, dtype=torch.float32, device=device)
        best = np.full(events, np.inf)
        for begin in range(0, events, batch_size):
            if time.perf_counter() >= deadline:
                break
            section = slice(begin, begin+batch_size)
            fields, constant, vertices, bins, initial = prepare(section)
            count = fields.shape[1]
            columns = torch.arange(count, device=device)
            focal = torch.as_tensor(vertices-1, device=device)
            chosen = torch.as_tensor(bins, device=device)
            is_focal = (owner[None, :, None] == focal[:, None, :]).any(0) | excluded
            linear = torch.as_tensor(fields, dtype=q.dtype, device=device)
            shift = torch.as_tensor(constant, dtype=q.dtype, device=device)

            def project(points):
                body = points[1:]
                tiles = body[padding]
                cut = (tiles.masked_fill(~mask, 0).sum(1) - 1) / widths
                for _ in range(5):
                    use = mask & (tiles > cut[:, None])
                    cut = (tiles.masked_fill(~use, 0).sum(1)-1) / use.sum(1).clamp_min(1)
                body[:] = (body-cut[owner]).clamp_min(0).masked_fill(is_focal, 0)
                body[chosen, columns] = 1
                points[0] = 1
                return points

            p = project(torch.as_tensor(initial, device=device, dtype=q.dtype))
            z = p.clone()
            points = torch.zeros_like(z)
            approximate = torch.full((count,), torch.inf, device=device)
            for it in range(iterations+1):
                if time.perf_counter() >= deadline:
                    break
                qz = q @ z
                slope = linear - 2*qz
                if it in (0, 5, 12, 24) or it % 12 == 0 or it == iterations:
                    maxima = slope[1:][padding].masked_fill(~mask, -torch.inf).amax(1)
                    maxima[focal, columns] = slope[1+chosen, columns]
                    value = shift + (z*qz).sum(0) + slope[0] + maxima.sum(0)
                    better = value < approximate
                    points = torch.where(better, z, points)
                    approximate = torch.minimum(approximate, value)
                    if (approximate <= target - 2e-4).all().item():
                        break
                trial = project(z+self.step*slope)
                z, p = trial + it/(it+3)*(trial-p), trial
            proposal = points.double().cpu().numpy()
            proposal[:, ~np.isfinite(proposal).all(0)] = 0
            if direction_output is not None:
                direction_output[:, section] = proposal
            best[section] = self._check(proposal, self.q @ proposal, fields, constant, vertices, bins)
            if include_zero:
                zero = np.zeros_like(fields)
                best[section] = np.minimum(best[section], self._check(zero, zero, fields, constant, vertices, bins))
        return best
