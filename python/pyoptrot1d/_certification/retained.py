"""Checked one-hot moment bounds for an arbitrary retained Cartesian box."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


def labeling_score(c, labels, allowance=0.0):
    """Evaluate the supplied coarse coefficients with extended-precision summation."""
    nodes = np.arange(len(labels))
    values = c[nodes[:, None], nodes, (labels[None] - labels[:, None]) % c.shape[2]]
    value = float(values.sum(dtype=np.longdouble))
    # A positive allowance is supplied for the nonnegative physical objective
    # when its coefficients have been aggregated and rounded upward.
    return max(0.0, value - allowance) if allowance else value


def best_body_shift(c, labels):
    """Optimize the common shift of all vertices other than the fixed gauge."""
    n, _, k = c.shape
    nodes = np.arange(1, n)[:, None]
    shifts = (labels[1:, None] + np.arange(k)) % k
    # Internal differences are invariant. Only factors incident to zero change.
    rewards = c[0, nodes, shifts] + c[nodes, 0, -shifts % k]
    step = int(rewards.sum(0, dtype=np.longdouble).argmax())
    candidate = labels.copy()
    candidate[1:] = shifts[:, step]
    return candidate


def incident_label_scores(c, center):
    """Score all choices at each vertex with every neighbor at its guide label."""
    n, _, k = c.shape
    center = np.asarray(center, dtype=np.intp)
    bins = np.arange(k)
    weights = c+c.transpose(1, 0, 2)[:, :, -bins % k]
    weights[np.arange(n), np.arange(n)] = 0
    return np.take_along_axis(weights, (center[None, :, None]-bins) % k, axis=2).sum(1)


def icm_domains(c, center):
    """Reproduce compute_feasible_from_icm in the released BnB, with gauge zero."""
    c = np.asarray(c, dtype=np.float64)
    if (
        c.ndim != 3
        or c.shape[0] != c.shape[1]
        or c.shape[0] < 2
        or c.shape[2] < 2
        or not np.isfinite(c).all()
    ):
        raise ValueError("expected finite coefficients on an N-by-N-by-K grid")
    n, _, k = c.shape
    center = np.asarray(center)
    if (
        center.shape != (n,)
        or center.dtype.kind not in "iu"
        or center[0] != 0
        or np.any((center < 0) | (center >= k))
    ):
        raise ValueError("expected a labeling on the requested grid with gauge zero")
    scores = incident_label_scores(c, center)
    allowed = scores >= 0.3 * scores.max(1, keepdims=True)
    allowed[np.arange(n), center] = True
    fallback = np.flatnonzero(allowed.sum(1) < 3)
    allowed[fallback[:, None], (center[fallback, None] + np.arange(-2, 3)) % k] = True
    allowed[0] = False
    allowed[0, 0] = True
    return allowed


@dataclass
class BoxBound:
    upper: float
    conditional: np.ndarray
    dual: np.ndarray | None
    probabilities: np.ndarray
    iterations: int = 0
    split_scores: np.ndarray | None = None
    moment: np.ndarray | None = None


def covered_box_upper(box, conditional, covered):
    """Use earlier Cartesian certificates and bounds conditional on the current box."""
    full = float(np.where(box, conditional, -np.inf).max(1).min())
    overlap = []
    for old, upper in covered:
        if upper >= full or not (box & old).any(1).all():
            continue
        outside = box & ~old
        if not outside.any():
            full = min(full, upper)
        else:
            overlap.append((outside, upper))
            full = min(full, max(upper, float(conditional[outside].max())))
    if len(overlap) == 2:
        (a, ua), (b, ub) = overlap
        # An assignment leaves both boxes at one vertex, or at two distinct
        # vertices. For the latter, use the largest eligible price in another row.
        same = conditional[a & b].max(initial=-np.inf)
        first = np.where(a, conditional, -np.inf).max(1)
        second = np.where(b, conditional, -np.inf).max(1)
        best = second.argmax()
        other = np.full(len(box), second[best])
        other[best] = np.delete(second, best).max(initial=-np.inf)
        exterior = max(same, np.minimum(first, other).max())
        full = min(full, max(ua, ub, exterior))
    return full


def first_escape_boxes(box, covered, target, upper):
    choice = None
    for old, old_upper in covered:
        if old_upper > target or not (box & old).any(1).all():
            continue
        possible = np.flatnonzero((box & ~old).any(1))
        if len(possible) <= 6 and (choice is None or len(possible) < len(choice[0])):
            choice = possible, old, min(upper, old_upper)
    if choice is None:
        return None
    possible, old, inside_upper = choice
    children = []
    rest = box.copy()
    for i in possible:
        child = rest.copy()
        child[i] &= ~old[i]
        children.append(child)
        rest[i] &= old[i]
    return children, rest, inside_upper


def transfer_dual(old_domain, dual, domain):
    """Embed the common label coordinates of a previous symmetric multiplier."""
    old = np.full(old_domain.shape, -1, dtype=int)
    old[old_domain] = np.arange(int(old_domain.sum()))
    source = old[domain]
    shared = np.flatnonzero(source >= 0)
    warm = np.zeros((len(source), len(source)))
    warm[np.ix_(shared, shared)] = dual[np.ix_(source[shared], source[shared])]
    return warm



def lift_repair_dual(c, old_domain, dual, domain, top):
    """Lift an old multiplier by repairing each new coordinate to a retained one."""
    from .repair import repair_bounds

    index = np.full(old_domain.shape, -1, dtype=int)
    index[old_domain] = np.arange(old_domain.sum())
    v, a = np.where(domain)
    source = index[v, a]
    missing = source < 0
    for i in np.unique(v[missing]):
        choices = missing & (v == i)
        _, b = repair_bounds(c, old_domain, i, a[choices])
        source[choices] = index[i, b]
    # M maps a physical one-hot vector to the repaired one. Both squared
    # norms are n, so adding top*(I-M.T@M) preserves its quadratic value.
    warm = dual[np.ix_(source, source)] - top*(source[:, None] == source)
    warm.flat[::len(warm)+1] += top
    return warm


class _MomentProjection:
    """Propose PSD projections, reusing the spectral derivative between eigensolves."""

    def __init__(self, period):
        self.period = period
        self.basis = self.slopes = None

    def positive_part(self, matrix, iteration, deadline):
        import torch

        if self.period > 1 and iteration > 3 and (iteration - 3) % self.period:
            coordinates = self.basis.T @ (matrix @ self.basis)
            q = self.basis @ ((self.slopes * coordinates) @ self.basis.T)
            return 0.5 * (q + q.T)

        try:
            values, basis = torch.linalg.eigh(matrix)
        except torch.linalg.LinAlgError:
            from scipy.linalg import eigh

            cpu = matrix.double().cpu().numpy()
            if not np.isfinite(cpu).all() or time.perf_counter() >= deadline:
                return None
            try:
                ev, vectors = eigh(cpu, driver="evd", check_finite=False)
            except np.linalg.LinAlgError:
                return None
            values = torch.as_tensor(ev, device=matrix.device, dtype=matrix.dtype)
            basis = torch.as_tensor(vectors, device=matrix.device, dtype=matrix.dtype)
        if self.period > 1:
            # Divided differences of f(t)=max(0,t) give the derivative in
            # this eigenbasis. The CPU bound accepts arbitrary multipliers.
            positive = values.clamp_min(0)
            differences = values[:, None] - values
            self.slopes = torch.where(
                differences.abs() > 1e-6,
                (positive[:, None] - positive) / differences,
                (values > 0).to(matrix.dtype),
            )
            self.basis = basis
        selected = values > 1e-8
        return (basis[:, selected] * values[selected]) @ basis[:, selected].T


class RetainedBox:
    """Coordinates of (1, onehot(x_1), ..., onehot(x_{n-1})), with x_0=0."""

    def __init__(self, c, domain):
        c = np.asarray(c, dtype=np.float64)
        domain = np.asarray(domain)
        if (
            c.ndim != 3
            or c.shape[0] != c.shape[1]
            or c.shape[0] < 2
            or domain.dtype != np.bool_
            or domain.shape != c.shape[1:]
            or not domain.any(1).all()
            or domain[0].sum() != 1
            or not domain[0, 0]
            or not np.isfinite(c).all()
        ):
            raise ValueError("expected finite coefficients and nonempty domains with gauge zero")
        self.domain = domain.copy()
        self.owner, self.labels = np.nonzero(domain[1:])
        self.size = size = domain[1:].sum(1)
        self.offset = np.r_[0, size.cumsum()]
        node, label = self.owner + 1, self.labels
        count, n, k = len(node), len(domain), domain.shape[1]
        self.cost = np.zeros((1 + count, 1 + count))
        self.cost[0, 0] = np.trace(c[:, :, 0])
        self.cost[0, 1:] = self.cost[1:, 0] = 0.5 * (c[0, node, label] + c[node, 0, -label % k])
        body = c[node[:, None], node, (label[None] - label[:, None]) % k]
        self.cost[1:, 1:] = 0.5 * (body + body.T) * (node[None] != node[:, None])
        # Fold fixed vertices into the constant and unfixed unary rewards.
        # Their incident terms then enter each neighboring unary jointly.
        fixed = np.flatnonzero(size[self.owner] == 1) + 1
        if len(fixed):
            active = np.setdiff1d(np.arange(1, count + 1), fixed)
            self.cost[0, 0] += 2 * self.cost[0, fixed].sum() + self.cost[np.ix_(fixed, fixed)].sum()
            self.cost[0, active] += self.cost[np.ix_(active, fixed)].sum(1)
            self.cost[active, 0] = self.cost[0, active]
            self.cost[fixed, :] = 0.0
            self.cost[:, fixed] = 0.0
        # V[:,i] = e_0 - sum_a e_(i,a), so V.T @ v vanishes for every labeling.
        self.normal = np.zeros((count + 1, n - 1))
        self.normal[0] = 1
        self.normal[1 + np.arange(count), self.owner] = -1
        self.inverse = np.diag(1 / size) - np.outer(1 / size, 1 / size) / (1 + (1 / size).sum())

    def _spectral_terms(self, dual):
        """Remove normal terms and bound the largest eigenvalue in double precision."""
        from scipy.linalg import eigh

        y = np.asarray(dual, dtype=np.float64)
        if y.shape != self.cost.shape or not np.isfinite(y).all():
            raise ValueError("invalid retained moment dual")
        y = (y + y.T) * 0.5
        v = self.normal
        s, m = np.abs(v).sum(1).max(), len(y)
        # The explicit normal terms have zero value even for an approximate z.
        z = self.inverse @ (v.T @ y)
        z -= 0.5 * ((z @ v) @ self.inverse) @ v.T
        normal = v @ z
        projected = y - normal - normal.T
        eps = np.finfo(float).eps
        if y.any():
            try:
                top = eigh(
                    projected, subset_by_index=[m - 1, m - 1], eigvals_only=True, check_finite=False
                )[0]
            except np.linalg.LinAlgError:
                diagonal = projected.diagonal()
                top = np.max(diagonal + abs(projected).sum(1) - abs(diagonal))
        else:
            top = 0.0
        eig_guard = (
            128 * eps * m * (1 + np.linalg.norm(projected, "fro") + s * abs(z).max() + abs(y).max())
        )
        return y, projected, top + eig_guard

    def _residual_factors(self, y):
        """Reparameterize the residual into a constant, unary and pair factors."""
        # Allocate part of every edge reward to each endpoint. The remaining
        # factors and the accumulated unary factors still sum to v.T (C-Y) v.
        r = self.cost - y
        edges = 2 * r[1:, 1:]
        starts = self.offset[:-1]
        owner, m = self.owner, len(y)
        prices = 0.5 * np.maximum.reduceat(edges, starts, axis=1).T
        prices[owner, np.arange(m - 1)] = 0
        edges = edges - prices.T[:, owner] - prices[owner, :]
        maxima = np.maximum.reduceat(np.maximum.reduceat(edges, starts, axis=1), starts, axis=0)
        unary = r.diagonal()[1:] + 2 * r[0, 1:] + prices.sum(0)
        guard = (
            1024 * np.finfo(float).eps * len(self.domain) ** 2
            * (1 + abs(r).max() + abs(y).max() + abs(prices).max() + abs(unary).max())
        )
        return r[0, 0], unary, edges, maxima, guard

    def support(self, dual):
        """Return the box bound and every fixed-label bound for any symmetric dual."""
        y, _, top = self._spectral_terms(dual)
        constant, unary, edges, maxima, guard = self._residual_factors(y)
        owner, starts = self.owner, self.offset[:-1]
        peaks = np.maximum.reduceat(unary, starts)
        upper = constant + peaks.sum() + np.triu(maxima, 1).sum() + len(self.domain) * top
        # Fix (i,a). Each incident edge can now be maximized jointly with
        # the unary of its other endpoint. All other edge factors stay free.
        gains = np.maximum.reduceat(edges + unary[None], starts, axis=1) - peaks - maxima[owner]
        gains[np.arange(len(owner)), owner] = 0
        conditional = upper + unary - peaks[owner] + gains.sum(1)
        upper = float(min(upper, np.maximum.reduceat(conditional, starts).min()) + guard)
        caps = np.full(self.domain.shape, -np.inf)
        caps[0, 0] = upper
        caps[1:][self.domain[1:]] = np.minimum(upper, conditional + guard)
        return upper, caps

    def fit(self, x, *, deadline, target, device="cuda", warm=None, max_iterations=800, rho=0.35,
            covered=(), portable_dual=False, keep_moment=False, initial_moment=None):
        """Fit duals. In portable mode the upper bound comes from one checked FP32 multiplier."""
        import torch
        from .joint import _Anderson

        x = np.asarray(x, dtype=int)
        n, k = self.domain.shape
        if (
            x.shape != (n,)
            or np.any((x < 0) | (x >= k))
            or not self.domain[np.arange(n), x].all()
            or max_iterations < 0
            or rho <= 0
        ):
            raise ValueError("invalid retained witness or fitting settings")
        if warm is None:
            warm = np.zeros_like(self.cost, dtype=np.float32 if portable_dual else self.cost.dtype)
        elif portable_dual:
            warm = np.asarray(warm, dtype=np.float32)
        upper, caps = self.support(warm)
        best_single = upper
        if covered and not portable_dual:
            upper = min(upper, covered_box_upper(self.domain, caps, covered))
        probabilities = np.zeros(self.domain.shape)
        probabilities[np.arange(n), x] = 1.0
        best = BoxBound(upper, caps, warm, probabilities)
        if upper <= target or not max_iterations or time.perf_counter() >= deadline:
            return best

        s, m = n - 1, len(self.owner)
        real = torch.float32 if str(device).startswith("cuda") else torch.float64

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=real)

        owner = torch.as_tensor(self.owner, device=device)
        different = owner[:, None] != owner
        counts = tensor(self.size)
        area = (counts[:, None] * counts).reshape(-1)
        groups = None
        allowed = None
        pair_projector = None
        if hasattr(self, "excluded_pairs"):
            groups = (owner[:, None] * s + owner).reshape(-1)
            allowed = ~torch.as_tensor(self.excluded_pairs.reshape(-1), device=device)
            area = area.new_zeros(len(area)).scatter_add_(0, groups, allowed.to(real))
        elif (real == torch.float32 and torch.version.cuda and m >= 1024 and self.size.max() <= 64
              and torch.cuda.get_device_capability(device)[0] >= 7):
            try:
                from .pair_simplices import PairSimplices
            except ImportError:
                pass
            else:
                pair_projector = PairSimplices(self.size, device)
        index = torch.arange(m, device=device)
        cost = tensor(self.cost)
        normal = torch.linalg.qr(tensor(self.normal)).Q

        def simplex(values, group, lengths, mask=None):
            def total(values):
                return values.new_zeros(len(lengths)).scatter_add_(0, group, values)

            threshold = (total(values if mask is None else values.masked_fill(~mask, 0)) - 1) / lengths
            for _ in range(7):
                active = values > threshold[group]
                if mask is not None:
                    active &= mask
                threshold = (total(torch.where(active, values, 0)) - 1) / total(
                    active.to(real)
                ).clamp_min(1)
            result = (values - threshold[group]).clamp_min(0)
            return result if mask is None else result.masked_fill(~mask, 0)

        def project_local(a):
            nonlocal groups, pair_projector
            unary = simplex((2 * a[0, 1:] + a.diagonal()[1:]) / 3, owner, counts)
            if pair_projector is not None:
                output = torch.zeros_like(a)
                if not pair_projector.apply(a, output):
                    pair_projector = None
            if pair_projector is None:
                if groups is None:
                    groups = (owner[:, None] * s + owner).reshape(-1)
                pairs = simplex(a[1:, 1:].reshape(-1), groups, area, allowed).reshape(m, m)
                output = torch.empty_like(a)
                output[1:, 1:] = pairs * different
            output[0, 0] = 1
            output[0, 1:] = output[1:, 0] = unary
            output[1:, 1:][index, index] = unary
            return output

        if initial_moment is None:
            vector = tensor(np.r_[1, self.labels == x[self.owner + 1]])
            state = vector[:, None] * vector + tensor(warm) / rho
        else:
            if initial_moment.shape != self.cost.shape or not np.isfinite(initial_moment).all():
                raise ValueError("invalid initial one-hot moment")
            state = tensor(initial_moment) + tensor(warm) / rho
        accelerator = _Anderson(5)
        projection = _MomentProjection(6 if str(device).startswith("cuda") and m + 1 >= 250 else 1)
        for it in range(1, max_iterations + 1):
            symmetric = 0.5 * (state + state.T)
            left = normal.T @ symmetric
            part = normal @ (left - 0.5 * ((left @ normal) @ normal.T))
            projected = symmetric - part - part.T
            q = projection.positive_part(projected, it, deadline)
            if q is None:
                break
            u = state - q
            local = project_local(2 * q - state + cost / rho)
            state = accelerator.update(state, state + 1.6 * (local - q))
            if str(device).startswith("cuda"):
                torch.cuda.synchronize(device)
            expired = time.perf_counter() >= deadline
            if it in (12, 32, 65) or it % 100 == 0 or expired or it == max_iterations:
                archive_type = torch.float32 if portable_dual else torch.float64
                proposal = (0.5 * rho * (u + u.T)).to(archive_type).cpu().numpy()
                if not np.isfinite(proposal).all() or not torch.isfinite(local).all().item():
                    break
                checked, conditional = self.support(proposal)
                best.conditional = np.minimum(best.conditional, conditional)
                if checked < best_single:
                    best.dual, best_single = proposal, checked
                if portable_dual:
                    best.upper = best_single
                else:
                    best.upper = min(best.upper, float(best.conditional.max(axis=1).min()))
                    if covered:
                        best.upper = min(best.upper, covered_box_upper(self.domain, best.conditional, covered))
                best.probabilities[1:][self.domain[1:]] = local[0, 1:].double().cpu().numpy()
                best.iterations = it
                checked_local = local
                if best.upper <= target or expired:
                    break
        if best.iterations:
            if keep_moment:
                best.moment = checked_local.detach().cpu().numpy()
            # Prefer a split that predicts the other vertices. A vertex with
            # many uninformative outlier labels can have high marginal entropy.
            p = checked_local[0, 1:]
            covariance = checked_local[1:, 1:] - p[:, None] * p
            influence = (covariance.square() * different).sum(1) / (p * (1 - p)).clamp_min(0.015)
            split = np.full(self.domain.shape, -np.inf)
            split[1:][self.domain[1:]] = influence.double().cpu().numpy()
            best.split_scores = split
        return best


def certify_retained(
    c,
    domain,
    witness,
    *,
    deadline,
    tolerance=0.01,
    device="cuda",
    root_iterations=400,
    child_iterations=220,
    progress=None,
    external_score=None,
    score_allowance=0.0,
    inherited_upper=np.inf,
    previous_roots=(),
    save_root=None,
    save_box=None,
    save_branching=None,
    extra_witness=None,
    covered=(),
    return_conditional=False,
):
    """Cover the retained box and optionally bound each fixed label throughout the tree."""
    import heapq
    import torch

    n, k = domain.shape
    nodes = np.arange(n)

    def energy(x):
        return labeling_score(c, x, score_allowance)

    x = np.array(witness, dtype=int)
    lower = energy(x)

    def collect_witness(wait=False):
        nonlocal extra_witness, x, lower
        if extra_witness is None or (not wait and not extra_witness.done()):
            return
        candidate = np.asarray(extra_witness.result(), dtype=int)
        extra_witness = None
        if (
            candidate.shape != x.shape
            or np.any((candidate < 0) | (candidate >= k))
            or not domain[nodes, candidate].all()
        ):
            raise ValueError("additional witness outside the original retained box")
        value = energy(candidate)
        if value > lower:
            x, lower = candidate, value

    def threshold():
        collect_witness()
        reference = lower if external_score is None else max(lower, external_score)
        return max(reference + 1e-6, reference / (1 - tolerance) if reference > 0 else reference)

    original = RetainedBox(c, domain)
    initial_upper, initial_caps = original.support(np.zeros_like(original.cost))
    if covered:
        initial_upper = min(initial_upper, covered_box_upper(domain, initial_caps, covered))
    warm_upper = initial_upper
    if np.isnan(inherited_upper) or inherited_upper < lower - 1e-8:
        raise ValueError("inherited upper bound below retained witness")
    initial_upper = min(initial_upper, inherited_upper)
    root_warm = None
    # A dense CPU eigenvalue check is indivisible. A late shell keeps its
    # checked inherited bound instead of starting several such checks.
    check_seconds = .08 + 1.2 * (len(original.cost) / 1500) ** 3
    for old_domain, old_dual in previous_roots:
        if time.perf_counter() + check_seconds >= deadline:
            break
        begin = time.perf_counter()
        proposal = transfer_dual(old_domain, old_dual, domain)
        cap, conditional = original.support(proposal)
        if covered or return_conditional:
            initial_caps = np.minimum(initial_caps, conditional)
        if covered:
            cap = min(cap, covered_box_upper(domain, initial_caps, covered))
        check_seconds = max(.08, 1.3 * (time.perf_counter() - begin))
        # An inherited certificate can be tighter than every root multiplier.
        # The best checked root still supplies a starting point for the fit.
        if cap < warm_upper:
            warm_upper, root_warm = cap, proposal
        initial_upper = min(initial_upper, cap)
    # A queued child inherits its parent's valid bound until it is processed.
    root_caps = initial_caps if return_conditional else None
    queue = [(-initial_upper, 0, domain.copy(), None, None, -1, root_caps)]
    sibling_duals = {}
    sibling_counts = {}
    retired = -np.inf
    label_upper = np.full(domain.shape, -np.inf) if return_conditional else None

    def retire(value, box, conditional):
        nonlocal retired
        retired = max(retired, value)
        if return_conditional:
            np.maximum(label_upper, np.minimum(value, conditional), out=label_upper, where=box)

    serial = processed = rounds = eliminated = 0
    if (covered and all(v is None for v in (save_root, save_box, save_branching, extra_witness)) and
            initial_upper > threshold()):
        escape = first_escape_boxes(domain, covered, threshold(), initial_upper)
        if escape is not None:
            children, overlap, old_upper = escape
            retire(old_upper, overlap, initial_caps)
            queue.clear()
            for child in children:
                serial += 1
                child_cap = min(initial_upper, covered_box_upper(child, initial_caps, covered))
                heapq.heappush(queue, (-child_cap, serial, child, domain, root_warm, -1, root_caps))
            rounds += int(len(children) > 1)
    start = time.perf_counter()
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        while queue and time.perf_counter() < deadline:
            target = threshold()
            if -queue[0][0] <= target:
                break
            neg, box_id, box, parent, dual, family, parent_caps = heapq.heappop(queue)
            previous = -neg
            model = original if box_id == 0 else RetainedBox(c, box)
            center = x.copy()
            for i in np.flatnonzero(~box[nodes, center]):
                a = np.flatnonzero(box[i])
                center[i] = a[np.argmin(abs((a - x[i] + k // 2) % k - k // 2))]
            warm = root_warm if not processed else None
            if parent is not None and dual is not None:
                subset = np.r_[True, box[1:][parent[1:]]]
                warm = dual[np.ix_(subset, subset)]
            sibling = sibling_duals.get(family)
            if sibling is not None and sibling.shape == model.cost.shape:
                shared_cap, conditional = model.support(sibling)
                if return_conditional:
                    parent_caps = np.minimum(parent_caps, conditional)
                if covered:
                    shared_cap = min(shared_cap, covered_box_upper(box, conditional, covered))
                if shared_cap < previous:
                    previous = shared_cap
                    warm = sibling
            if family in sibling_counts:
                sibling_counts[family] -= 1
                if not sibling_counts[family]:
                    sibling_counts.pop(family)
                    sibling_duals.pop(family, None)
            if previous <= target:
                processed += 1
                retire(previous, box, parent_caps)
                continue
            fit = model.fit(
                center,
                deadline=deadline,
                target=target,
                device=device,
                warm=warm,
                max_iterations=root_iterations if not processed else child_iterations,
                covered=covered,
            )
            if not processed and save_root is not None:
                save_root(domain, fit.dual)
            if not processed and save_branching is not None and fit.split_scores is not None:
                save_branching(fit.split_scores)
            if save_box is not None:
                save_box(box, fit.dual)
            processed += 1
            if family in sibling_counts:
                sibling_duals[family] = fit.dual
            for proposed in (center, fit.probabilities.argmax(1)):
                if not box[nodes, proposed].all():
                    continue
                # Restricted coordinate ascent can recover a better witness from
                # the relaxation's node marginals, including on a disjoint branch.
                a = proposed.copy()
                for _ in range(5):
                    changed = False
                    for i in range(1, n):
                        choices = np.flatnonzero(box[i])
                        diff = (a[None] - choices[:, None]) % k
                        scores = (c[i, nodes, diff] + c[nodes, i, -diff % k]).sum(1)
                        scores -= c[i, i, diff[:, i]] + c[i, i, -diff[:, i] % k]
                        best = int(choices[scores.argmax()])
                        if (
                            best != a[i]
                            and scores.max() > scores[np.searchsorted(choices, a[i])] + 1e-11
                        ):
                            a[i] = best
                            changed = True
                    if not changed:
                        break
                val = energy(a)
                if val > lower:
                    lower, x = val, a
            target = threshold()
            ub = min(previous, fit.upper)
            caps = np.minimum(ub, fit.conditional)
            if return_conditional:
                caps = np.minimum(caps, parent_caps)
            if progress is not None:
                progress(
                    dict(
                        box=processed,
                        choices=int(box.sum()),
                        lower=lower,
                        upper=ub,
                        queued=len(queue),
                        elapsed_s=time.perf_counter() - start,
                    )
                )
            if ub <= target:
                retire(ub, box, caps)
                continue
            # Retiring a label for the requested tolerance only retires its
            # conditional upper bound. It makes no strict optimum-preservation claim.
            keep = box & (caps > target)
            keep[0] = box[0]
            removed = box & ~keep
            if removed.any():
                removed_upper = float(caps[removed].max())
                retired_caps = caps
                if return_conditional:
                    # Fixing a surviving value at i means the removed choice
                    # must occur at some other vertex in this retired region.
                    peaks = np.where(removed, caps, -np.inf).max(1)
                    peak_vertex = peaks.argmax()
                    other = np.full(n, removed_upper)
                    other[peak_vertex] = np.delete(peaks, peak_vertex).max()
                    retired_caps = np.where(removed, caps, np.minimum(caps, other[:, None]))
                retire(removed_upper, box, retired_caps)
                eliminated += int(removed.sum())
            if not keep.any(axis=1).all():
                continue
            escape = first_escape_boxes(keep, covered, target, ub) if covered else None
            if escape is not None:
                children, overlap, old_upper = escape
                retire(old_upper, overlap, caps)
                if not children:
                    continue
                rounds += int(len(children) > 1)
            elif keep.sum() == n:
                a = keep.argmax(axis=1)
                val = energy(a)
                if val > lower:
                    x, lower = a, val
                guard = score_allowance + 32 * np.finfo(float).eps * (n + 1) * (1 + abs(c).sum())
                retire(val + guard, keep, caps)
                continue
            elif keep.sum() < 0.86 * box.sum():
                children = [keep]
            else:
                p = np.where(keep, fit.probabilities, 0.0)
                p /= np.maximum(p.sum(1, keepdims=True), 1e-20)
                uncertainty = 1 - np.square(p).sum(1)
                valid = keep.sum(1) > 1
                if fit.split_scores is not None:
                    influence = np.where(keep & valid[:, None], fit.split_scores, -np.inf)
                    pivot, informative = np.unravel_index(influence.argmax(), influence.shape)
                else:
                    pivot = int(np.argmax(np.where(valid, uncertainty, -np.inf)))
                    informative = None
                choices = np.flatnonzero(keep[pivot])
                order = choices[np.argsort(-p[pivot, choices], kind="stable")]
                split = int(
                    np.clip(1 + np.searchsorted(np.cumsum(p[pivot, order]), 0.5), 1, len(order) - 1)
                )
                if informative is None:
                    groups = (order[:split], order[split:])
                elif len(order) <= (16 if k >= 128 else 6):
                    groups = ([a] for a in order)
                else:
                    groups = ([informative], order[order != informative])
                children = []
                for group in groups:
                    child = keep.copy()
                    child[pivot] = False
                    child[pivot, group] = True
                    children.append(child)
                rounds += 1
            if len(children) > 1:
                sibling_counts[box_id] = len(children)
            for child in children:
                serial += 1
                cap = min(ub, float(np.where(child, caps, -np.inf).max(1).min()))
                if covered:
                    cap = min(cap, covered_box_upper(child, caps, covered))
                heapq.heappush(queue, (-cap, serial, child, box, fit.dual, box_id,
                                       caps if return_conditional else None))
    finally:
        torch.set_float32_matmul_precision(old_precision)
    collect_witness(wait=True)
    upper = max(lower, retired, -queue[0][0] if queue else -np.inf)
    result = dict(
        labels=x,
        score=lower,
        upper=upper,
        certified=bool(upper - lower <= 1e-6 or lower >= (1 - tolerance) * upper),
        boxes=processed,
        splits=rounds,
        retired_labels=eliminated,
        open_boxes=len(queue),
        wall_s=time.perf_counter() - start,
    )
    if return_conditional:
        # Each assignment is either retired above or covered by a queued leaf.
        # Conditional bounds from different leaves combine by maximum.
        for neg, _, box, _, _, _, parent_caps in queue:
            np.maximum(label_upper, np.minimum(-neg, parent_caps), out=label_upper, where=box)
        result["conditional_upper_bounds"] = np.minimum(upper, label_upper)
    return result
