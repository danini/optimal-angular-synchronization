"""Prune physical labels conditional on one difference between two anchors."""
import time
from functools import lru_cache

import numpy as np
import torch

from .retained import certify_retained


def pinned_coefficients(centered, phase):
    """Fold the second anchor, fixed at phase, into the gauge and its incident rewards."""
    nodes = np.r_[0, np.arange(2, len(centered))]
    c = centered[nodes][:, nodes].copy()
    c[0, 0, 0] += centered[1, 1, 0] + centered[0, 1, phase] + centered[1, 0, -phase]
    c[0, 1:] += np.roll(centered[1, 2:], phase, axis=1)
    c[1:, 0] += np.roll(centered[2:, 1], -phase, axis=1)
    # Each entry above represents the sum of at most four original entries.
    eps = np.finfo(float).eps
    c[0, 0, 0] += 32*eps*len(c)*(1+abs(centered).max()+abs(c[0, 0, 0]))
    return c


class LabelScreen:
    """A separate tangent to both negative Gram quadratics for each proposed label."""

    def __init__(self, models, factors, constant, phase, messages=None, reference_stars=()):
        (r0, u0, p0), (r1, u1, p1) = models
        s, k = u0.shape
        self.shape = s, k
        self.device = u0.device
        self.i, self.j = torch.triu_indices(s, s, 1, device=self.device)
        self.constant = float(constant) + .5*(r0+r1)
        self.unary = .5*(u0 + u1.roll(phase, 1))
        self.pair = .5*(p0 + p1.roll((phase, phase), (1, 2)))
        mass = self.unary.abs().amax(1).sum() + self.pair.abs().amax((1, 2)).sum()
        if messages is not None:
            left, right = (torch.as_tensor(msg, dtype=torch.float64, device=self.device) for msg in messages)
            self.unary.index_add_(0, self.i, left).index_add_(0, self.j, right)
            self.pair -= left[:, :, None] + right[:, None, :]
            mass += 4*(left.abs().amax(1)+right.abs().amax(1)).sum()
        self.eps = np.finfo(float).eps
        # Messages cancel exactly on a labeling. Include the errors from the
        # reparameterization, endpoint maxima and final addition of node fields.
        self.guard = 256*self.eps*(s*s+1)*(1+abs(self.constant)+float(mass))
        self.factors = []
        self.linear = torch.zeros_like(self.unary, dtype=torch.float32)
        self.hessian = None
        for a, b in enumerate(factors):
            base = b[0].double()
            body = b[1:].double().reshape(s, k, -1).roll(a*phase, 1).reshape(s*k, -1)
            norms = torch.linalg.vector_norm(body, dim=1).reshape(s, k)
            radius = float(torch.linalg.vector_norm(base)+norms.amax(1).sum())
            self.factors.append((base, body, radius))
            rows = body.float()
            gram = rows @ rows.T
            self.hessian = gram if self.hessian is None else self.hessian.add_(gram)
            self.linear += (rows @ base.float()).reshape(s, k)
        self.reference_stars = []
        for anchor, star in enumerate(reference_stars):
            # In anchor A's frame, a label at bin j relative to B is at j+d.
            i = star.indices
            indices = (i//k)*k + (i%k+anchor*phase)%k
            fixed, slots = star.fixed[phase], star.slots
            self.reference_stars.append((star, fixed, indices))
            self.hessian[indices[:, None], indices] += 2*star.hessian32[slots[:, None], slots]
            self.linear.view(-1)[indices] += 2*(star.hessian32 @ fixed.float())[slots]
        # Step sizes affect proposals. Every returned bound uses explicit
        # translations evaluated against the original double-precision factors.
        v = torch.linspace(-1., 1., k, device=self.device).repeat(s)
        for _ in range(14):
            v = v.view(s, k)
            v = self.hessian @ (v-v.mean(1, keepdim=True)).flatten()
            v /= v.norm().clamp_min(1e-18)
        self.lipschitz = max(1e-7, 1.15*float(v @ (self.hessian @ v)))

    def field(self, mask):
        """A separable upper envelope, with the entire pair residual available for a fixed pivot."""
        left_domain, right_domain = mask[self.i, :, None], mask[self.j, None, :]
        l = self.pair.masked_fill(~right_domain, -torch.inf).amax(2)
        r = self.pair.masked_fill(~left_domain, -torch.inf).amax(1)
        left = .5*(l+(self.pair-r[:, None, :]).masked_fill(~right_domain, -torch.inf).amax(2))
        right = .5*(r+(self.pair-l[:, :, None]).masked_fill(~left_domain, -torch.inf).amax(1))
        unary = self.unary.clone().index_add_(0, self.i, left).index_add_(0, self.j, right)
        return unary, self.pair-left[:, :, None]-right[:, None, :]

    def children(self, field, residual, mask, v):
        s, k = self.shape
        labels = torch.nonzero(mask[v]).flatten()
        h = field.expand(len(labels), s, k).clone()
        allowed = mask.expand_as(h).clone()
        allowed[:, v] = torch.arange(k, device=self.device) == labels[:, None]
        left, right = self.i == v, self.j == v
        h[:, self.j[left]] += residual[left][:, labels, :].transpose(0, 1)
        h[:, self.i[right]] += residual[right][:, :, labels].permute(2, 0, 1)
        return labels, h, allowed

    def checked(self, fields, masks, z):
        """Bound every listed box for any proposed unary marginals, including an unfinished fit."""
        s, k = self.shape
        z = z.reshape(len(fields), s*k).double()
        h = fields.clone()
        base = h.new_full((len(z),), self.constant+self.guard)
        for fixed, rows, radius in self.factors:
            t = fixed + z @ rows
            # -||B'v||²/2 <= ||t||²/2 - t'B'v for every t and v.
            norm2 = t.square().sum(1)
            base += .5*norm2-t @ fixed
            h -= (t @ rows.T).reshape_as(h)
            base += 128*self.eps*(rows.shape[1]+s+2)*(1+norm2+2*norm2.sqrt()*radius)
        for star, fixed, indices in self.reference_stars:
            t = fixed.expand(len(z), -1).clone()
            t[:, star.slots] += z[:, indices]
            constant, ht = star.checked_affine(t, fixed, h.shape)
            h.flatten(1)[:, indices] -= 2*ht[:, star.slots]
            base += constant
        base += 16*self.eps*(s+1)*(1+base.abs()+h.abs().amax(2).sum(1))
        result = base + h.masked_fill(~masks, -torch.inf).amax(2).sum(1)
        if not result.isfinite().all():
            raise ValueError("nonfinite branch certificate")
        return result.cpu().numpy()

    def propose(self, fields, masks, initial, steps, deadline):
        s, k = self.shape
        count = masks.sum(2, keepdim=True)
        def project(x):
            x = x.masked_fill(~masks, 0.)
            threshold = (x.sum(2, keepdim=True)-1)/count
            for _ in range(7):
                active = masks & (x > threshold)
                threshold = (torch.where(active, x, 0.).sum(2, keepdim=True)-1)/active.sum(2, keepdim=True).clamp_min(1)
            return (x-threshold).clamp_min(0.).masked_fill(~masks, 0.)

        h = fields.float()-self.linear
        p = project(initial.expand_as(h))
        q = p
        for step in range(steps):
            gradient = h-(q.reshape(len(q), s*k) @ self.hessian).view_as(q)
            new = project(q+(gradient-gradient.mean(2, keepdim=True))/self.lipschitz)
            q, p = new+(step/(step+3.))*(new-p), new
            if step % 16 == 15 and time.perf_counter() >= deadline:
                break
        return p

    def price(self, fields, masks, initial, steps, deadline):
        return self.checked(fields, masks, self.propose(fields, masks, initial, steps, deadline))


def price_pivot_labels(model, batch, vertices, p, steps, deadline, target, pivot_star, phase):
    """Price each fixed label, including the remainder at its newly fixed vertex."""
    fields = torch.cat([item[1] for item in batch])
    masks = torch.cat([item[2] for item in batch])
    sizes = [len(item[0]) for item in batch]
    stops = np.cumsum(sizes)[:-1]
    fit_steps = steps if pivot_star is None else max(64, 2*steps//3)
    point = model.propose(fields, masks, p, fit_steps, deadline)
    bounds = model.checked(fields, masks, point)
    if (pivot_star is None or time.perf_counter() >= deadline-.1
            or any(row.max() <= target for row in np.split(bounds, stops))):
        return np.split(bounds, stops), 0, 0

    terms = [pivot_star(int(v)).terms(phase, item[0], p, .22) for v, item in zip(vertices, batch)]
    constant = torch.cat([item[0] for item in terms])
    adjustment = torch.cat([item[1] for item in terms])
    adjusted = fields+adjustment
    scale = 1+constant.abs()+(fields.abs()+adjustment.abs()).amax(2).sum(1)
    constant += 64*model.eps*(model.shape[0]+2)*scale
    q = model.propose(adjusted, masks, point, max(64, steps//2), deadline)
    candidate = np.nextafter(model.checked(adjusted, masks, q)+constant.cpu().numpy(), np.inf)
    improved = int(np.count_nonzero(candidate < bounds))
    return np.split(np.minimum(bounds, candidate), stops), len(bounds), improved


def price_level_box(raw, active, conditional, initial, target, limit, deadline, device):
    """Solve the product of high-priced labels and retain the bound on its complement."""
    values = conditional[active]
    if not 0 < limit < len(values) or time.perf_counter() >= deadline:
        return None
    level = max(target, np.partition(values, len(values)-limit-1)[len(values)-limit-1])
    core = active & (conditional > level)
    if not core.any(1).all() or not (active & ~core).any():
        return None
    exterior = float(conditional[active & ~core].max())
    # Outside the product at least one selected node-label event has the
    # recorded conditional bound. Every other assignment uses the raw objective here.
    domain = np.vstack((np.arange(core.shape[1]) == 0, core))
    seed = np.r_[0, np.where(core[:, 0], 0, np.where(core, initial, -np.inf).argmax(1))]
    fit = certify_retained(raw, domain, seed, deadline=deadline, device=device, tolerance=0.,
                           external_score=max(target, exterior)-2e-6)
    return dict(parent_choices=int(active.sum()), choices=int(core.sum()), exterior_upper=exterior,
                inside_upper=float(fit['upper']), upper=max(exterior, float(fit['upper'])))


def screen_phase(model, raw, domain, initial, prior, target, deadline, *, raw_device, group=4, steps=160,
                 pivot_star=None, phase=0):
    """Retire whole label events and solve the surviving product on the original objective."""
    start = time.perf_counter()
    s, k = model.shape
    original_size = int(domain.sum())
    mask = torch.as_tensor(domain, dtype=torch.bool, device=model.device).clone()
    p = torch.as_tensor(initial, dtype=torch.float32, device=model.device)
    energy = (raw[:, :, 0]+raw[:, :, 0].T).sum(1)[1:]
    ranking = np.argsort(-energy, kind='stable')
    retired, inside = -np.inf, float(prior)
    conditional = np.full(domain.shape, float(prior))
    priced = star_labels = star_improved = 0
    fit_limit = 3150 if deadline-start >= 16. else 2100
    tested = []
    level_boxes = []
    begin = 0
    pass_size = original_size
    field_size = original_size
    while time.perf_counter() < deadline-.25 and inside > target:
        size = int(mask.sum())
        if begin == 0 or size < .90*field_size:
            # The same envelope and nonpositive pair residuals still bound
            # every assignment on a smaller mask between these updates.
            field, residual = model.field(mask)
            field_size = size
        if begin == 0:
            p = model.propose(field[None], mask[None], p, 2*steps, deadline-.1)
        vertices = ranking[begin:begin+group]
        batch = [model.children(field, residual, mask, int(v)) for v in vertices]
        bounds, count, better = price_pivot_labels(model, batch, vertices, p, steps, deadline-.1,
                                                  target, pivot_star, phase)
        star_labels += count
        star_improved += better
        for v, (labels, _, _), values in zip(vertices, batch, bounds):
            priced += len(values)
            coords = labels.cpu().numpy()
            conditional[v, coords] = np.minimum(conditional[v, coords], values)
            inside = min(inside, float(values.max()))
            remove = values <= target
            if remove.any():
                retired = max(retired, float(values[remove].max()))
                mask[v, labels[torch.as_tensor(remove, device=model.device)]] = False
        if not mask.any(1).all():
            inside = -np.inf
            break
        size = int(mask.sum())
        begin += group
        stalled = begin >= s and size >= .98*pass_size
        fit_seconds = 4.8*(size/2200.)**3
        ready = size < fit_limit or (stalled and size < 3600 and not tested)
        if ready and deadline-time.perf_counter() > .35+.55*fit_seconds:
            d = np.vstack((np.arange(k) == 0, mask.cpu().numpy()))
            seed = np.r_[0, np.where(d[1:, 0], 0, np.where(d[1:], initial, -np.inf).argmax(1))]
            until = min(deadline-.1, time.perf_counter()+max(3., fit_seconds))
            raw_fit = certify_retained(raw, d, seed, deadline=until, device=raw_device, tolerance=0.,
                                       external_score=target-2e-6, inherited_upper=np.inf)
            inside = min(inside, raw_fit['upper'])
            tested.append(dict(choices=size, upper=float(raw_fit['upper'])))
            fit_limit = int(.80*size)
        if stalled:
            break
        if begin >= s and size >= 3600 and size > .80*pass_size:
            break
        if begin >= s:
            begin, pass_size = 0, size
    remaining = deadline-time.perf_counter()
    if inside > target and int(mask.sum()) >= 1600 and remaining > 1.4:
        limit = min(2500, int(1850*(remaining/3.)**(1./3.)))
        level = price_level_box(raw, mask.cpu().numpy(), conditional, initial, target, limit, deadline, raw_device)
        if level is not None:
            level_boxes.append(level)
            inside = min(inside, level["upper"])
    upper = min(float(prior), max(retired, inside))
    info = dict(priced=priced, initial_choices=original_size, remaining_choices=int(mask.sum()),
                retired_upper=retired if np.isfinite(retired) else None,
                surviving_upper=inside if np.isfinite(inside) else None, box_fits=tested,
                upper=upper, wall_s=time.perf_counter()-start)
    if level_boxes:
        info["level_boxes"] = level_boxes
    if star_labels:
        info.update(pivot_star_labels=star_labels, improved_by_pivot_stars=star_improved)
    return upper, info


def screen_pair_proof(proof, upper, effective, original, guide, probabilities, shift, cutoff, deadline, device,
                      *, reference=None, use_pivot_stars=False):
    """Re-use a pair certificate to price omitted bins and verify the remaining raw boxes."""
    from .split import _constants, _reindex, _residual, _subproblem

    order = proof['order']
    s, k = len(order)-2, original.shape[-1]
    relative = int(guide[order[1]])-int(guide[order[0]])
    pending = np.flatnonzero(upper > cutoff)
    if not len(pending) or time.perf_counter() > deadline-2.:
        return []
    centered = _reindex(effective, guide, order)
    raw = _reindex(original, guide, order)
    probabilities = _reindex(probabilities, guide, order)
    constant = _constants(centered) + shift
    factors, models = [], []
    for a in range(2):
        b = torch.as_tensor(proof[f'b{a}'], device=device)
        normal = torch.as_tensor(proof[f'z{a}'], device=device)
        factors.append(b)
        models.append(_residual(torch.as_tensor(_subproblem(centered, a), device=device), normal, b))
    stars = []
    pivot_star = None
    if reference is not None:
        from .reference_stars import AnchorStar, PivotStar

        stars = [AnchorStar(*reference, guide, order, k, a, device) for a in range(2)]

        if use_pivot_stars:
            @lru_cache(maxsize=None)
            def pivot_star(v):
                return PivotStar(*reference, guide, order, k, v+2, device)
    records = []
    pending = pending[np.argsort(upper[pending])]
    for pos, delta in enumerate(pending):
        now = time.perf_counter()
        if now >= deadline-1.:
            break
        phase = (int(delta)-relative) % k
        left = len(pending)-pos
        until = min(deadline, now+max(.8, (deadline-now)/left))
        initial = .5*(probabilities[0, 2:]+np.roll(probabilities[1, 2:], phase, axis=1))
        messages = None
        if f'left_{phase}' in proof:
            messages = proof[f'left_{phase}'], proof[f'right_{phase}']
        branch = LabelScreen(models, factors, constant[phase], phase, messages, stars)
        domain = np.ones((s, k), dtype=bool)
        before = float(upper[delta])
        upper[delta], record = screen_phase(branch, pinned_coefficients(raw, phase), domain, initial,
                                            before, cutoff, until, raw_device=device, steps=96 if left > 8 else 160,
                                            pivot_star=pivot_star, phase=phase)
        records.append(dict(record, difference=int(delta), previous_upper=before))
        del branch
    return records
