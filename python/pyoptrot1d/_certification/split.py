"""Full-grid upper bounds conditional on the rotation of a pair of nodes.

Fix reference A at zero and B at d. The ordinary nodes have body objective
J(x), invariant to a common rotation, and anchor fields g_A(x), g_B(x-d).
The two subproblems H_a = J + 2g_a share that body. Each branch equals its
anchor-to-anchor reward plus [H_A(x) + H_B(x-d)] / 2. All K differences
cover the original grid. A strict conditional upper bound below the feasible
score excludes that difference from every global maximizer.
"""
from dataclasses import dataclass
import time
from typing import Optional

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .fourier_gpu import fourier_bound_gpu
from .joint import _certificate_residual, _simplex, dense_coefficients, joint_bound


@dataclass
class DifferenceBound:
    anchors: tuple
    upper_bounds: np.ndarray  # indexed by (label[B] - label[A]) % K
    iterations: tuple
    proof: Optional[dict] = None
    refined_bins: tuple = ()
    # Prices for the original objective minus the reference majorant's offset.
    # upper_bounds always prices the supplied coefficient table itself.
    reference_upper_bounds: Optional[np.ndarray] = None


def _reindex(c, labels, order):
    x = labels[order]
    delta = (x[None, :, None] - x[:, None, None] + np.arange(c.shape[2])) % c.shape[2]
    return np.take_along_axis(c[order][:, order], delta, axis=2)


def _subproblem(c, anchor):
    """Attach one reference to the common body, doubling that reference's field."""
    sub = c[1:, 1:].copy()
    sub[0, 0] = 0
    sub[0, 1:] = 2*c[anchor, 2:]
    sub[1:, 0] = 2*c[2:, anchor]
    return sub


def _constants(c):
    k = c.shape[-1]
    return c[0, 0, 0] + c[1, 1, 0] + c[0, 1] + c[1, 0, -np.arange(k) % k]


def _residual(c, multipliers, factor):
    """R supplies the quadratic part in H = v' R v - ||B'v||² for one-hots v."""
    s, k = c.shape[0]-1, c.shape[2]
    z, b = multipliers.double(), factor.double()
    r = _certificate_residual(dense_coefficients(c.double()), z, b, s, k)
    unary = (r.diagonal()[1:] + 2*r[0, 1:]).reshape(s, k)
    i, j = torch.triu_indices(s, s, offset=1, device=r.device)
    pairs = 2*r[1:, 1:].reshape(s, k, s, k).permute(0, 2, 1, 3)[i, j]
    norms = torch.linalg.vector_norm(b, dim=1)
    mass = float(norms[0] + norms[1:].reshape(s, k).amax(1).sum())
    eps = np.finfo(float).eps
    gamma = b.shape[1]*eps / (1-b.shape[1]*eps)
    guard = gamma*mass**2 + 256*eps*(s+1)**2*(
        1 + float(r.abs().max()) + 2*s*float(z.abs().max()) + float(norms.max())**2)
    return float(r[0, 0]) + guard, unary, pairs


def _pair_shares(pair):
    rows, cols = pair.amax(-1), pair.amax(-2)
    left = .5*(rows + (pair-cols[:, None, :]).amax(-1))
    right = .5*(cols + (pair-rows[:, :, None]).amax(-2))
    return left, right


def _branch_support(pair, unary, i, j):
    left, right = _pair_shares(pair)
    stars = unary.clone().index_add_(0, i, left).index_add_(0, j, right)
    maxima = stars.amax(-1)
    # The residual of each pair after its two unary shares is nonpositive.
    # Conditional on i=a, its incident residuals can be kept at each neighbor.
    rem = pair - left[:, :, None] - right[:, None, :]
    fixed = stars - maxima[:, None]
    fixed.index_add_(0, i, (rem + stars[j, None, :]).amax(-1) - maxima[j, None])
    fixed.index_add_(0, j, (rem + stars[i, :, None]).amax(-2) - maxima[i, None])
    return maxima.sum() + fixed.amax(-1).amin(), stars


def _combine(c, models, upper, deadline):
    """Align both factors to each branch, taking maxima after averaging."""
    n, _, k = c.shape
    (v0, u0, p0), (v1, u1, p1) = models
    i, j = torch.triu_indices(n-2, n-2, offset=1, device=p0.device)
    constants = _constants(c) + .5*(v0+v1)
    scale = max(1., float(np.abs(c).max()), abs(v0), abs(v1), float(u0.abs().max()),
                float(u1.abs().max()), float(p0.abs().max()), float(p1.abs().max()))
    constants += 256*np.finfo(float).eps*n**3*scale
    rewards = []
    for d in range(k):
        if time.perf_counter() >= deadline:
            return None, None
        pair = .5*(p0 + torch.roll(p1, (d, d), (1, 2)))
        unary = .5*(u0 + torch.roll(u1, d, 1))
        value, stars = _branch_support(pair, unary, i, j)
        upper[d] = min(upper[d], float(value) + constants[d])
        rewards.append(stars)
    return torch.stack(rewards), torch.as_tensor(constants, device=p0.device)


def _translation_terms(stars, offsets, factors, vectors):
    """Check each proposed translation using full-precision Gram products."""
    k, s, _ = stars.shape
    bins = torch.arange(k, device=stars.device)
    down = ((bins[None]-bins[:, None]) % k)[:, None, :].expand(k, s, k)
    unary, constant = stars.clone(), offsets.clone()
    eps = np.finfo(float).eps
    for index, (b, t) in enumerate(zip(factors, vectors)):
        b, t = b.double(), t.double()
        effect = (t @ b[1:].T).reshape(k, s, k)
        unary -= effect if index == 0 else effect.gather(2, down)
        constant += .5*t.square().sum(1) - t @ b[0]
        norms = torch.linalg.vector_norm(b, dim=1)
        mass = norms[0] + norms[1:].reshape(s, k).amax(1).sum()
        tn = torch.linalg.vector_norm(t, dim=1)
        constant += 64*eps*(b.shape[1]+s+1)*(1 + tn.square() + 2*tn*mass)
    return constant, unary


def _translated(stars, offsets, factors, vectors, reference_stars=()):
    constant, unary = _translation_terms(stars, offsets, factors, vectors)
    if reference_stars:
        k, s, _ = stars.shape
        bins = torch.arange(k, device=stars.device)
        down = ((bins[None]-bins[:, None]) % k)[:, None, :].expand(k, s, k)
        for a, (star, t) in enumerate(zip(reference_stars, vectors[2:])):
            extra, field = star.checked_terms(t, unary.shape)
            # Include rounding in adding these terms and taking the final sum.
            scale = 1+constant.abs()+extra.abs()+unary.abs().amax(2).sum(1)+field.abs().amax(2).sum(1)
            constant += extra + 64*np.finfo(float).eps*(s+2)*scale
            unary += field if a == 0 else field.gather(2, down)
    return (constant + unary.amax(-1).sum(1)).cpu().numpy()


def _diffuse_pairs(pair, unary, deadline, target, *, steps=192):
    """Fit edge-to-node messages and check the pairwise LP bound in float64."""
    n, k = unary.shape
    i, j = torch.triu_indices(n, n, offset=1, device=unary.device)
    cost, field = pair.float(), unary.float()
    left, right = _pair_shares(cost)
    best, messages = np.inf, None
    eps = np.finfo(float).eps
    magnitude = 1+float(unary.abs().amax(1).sum()+pair.abs().amax((1, 2)).sum())
    for step in range(steps+1):
        expired = time.perf_counter() >= deadline
        if step % 8 == 0 or expired or step == steps:
            # Subtract exactly the same messages from their pair as we add
            # to the two endpoints. Any proposals give a valid upper bound.
            l, r = left.double(), right.double()
            nodes = unary.clone().index_add_(0, i, l).index_add_(0, j, r)
            residual = (pair-l[:, :, None]-r[:, None, :]).amax((1, 2))
            scale = magnitude+4*float(l.abs().amax(1).sum()+r.abs().amax(1).sum())
            trial = float(nodes.amax(1).sum()+residual.sum())+128*eps*(n*n+1)*scale
            if trial < best:
                best, messages = trial, (left.clone(), right.clone())
            if expired or step == steps or best <= target:
                break
        nodes = field.clone().index_add_(0, i, left).index_add_(0, j, right)
        residual = cost-left[:, :, None]-right[:, None, :]
        rows, cols = residual.amax(2), residual.amax(1)
        share = nodes.index_add_(0, i, rows).index_add_(0, j, cols)/n
        left += .5*(rows-share[i])
        right += .5*(cols-share[j])
        if field.is_cuda:
            torch.cuda.synchronize(field.device)
    return best, messages


def _translations(stars, offsets, factors, upper, deadline, sufficient, max_steps=10000,
                  retain_vectors=False, reference_stars=()):
    """Propose translations with accelerated projected gradient on node marginals."""
    k, s, _ = stars.shape
    device = stars.device
    basis = [b[1:].float() for b in factors]
    lipschitz = 1e-8
    for b in basis:
        v = torch.ones(len(b), device=device, dtype=b.dtype)
        for _ in range(16):
            v = b @ (b.T @ v)
            v /= v.norm().clamp_min(1e-20)
        lipschitz = max(lipschitz, 2.1*float((b.T @ v).square().sum()))
    lipschitz += 2*sum(star.spectral for star in reference_stars)
    bins = torch.arange(k, device=device)
    up = ((bins[None]+bins[:, None]) % k)[:, None, :].expand(k, s, k)
    down = ((bins[None]-bins[:, None]) % k)[:, None, :].expand(k, s, k)
    rewards = stars.float()
    p = torch.full_like(rewards, 1/k)
    y, momentum = p, 1.
    saved = [b.new_zeros((k, b.shape[1])) for b in basis] if retain_vectors else None
    if retain_vectors:
        saved.extend(torch.zeros_like(star.fixed32) for star in reference_stars)
    for step in range(1, max_steps+1):
        if time.perf_counter() >= deadline:
            break
        t0 = factors[0][0].float() + y.reshape(k, -1) @ basis[0]
        shifted = y.gather(2, up)
        t1 = factors[1][0].float() + shifted.reshape(k, -1) @ basis[1]
        g0 = (t0 @ basis[0].T).reshape(k, s, k)
        g1 = (t1 @ basis[1].T).reshape(k, s, k).gather(2, down)
        gradient = rewards-g0-g1
        vectors = [t0, t1]
        for a, (star, point) in enumerate(zip(reference_stars, (y, shifted))):
            t = star.propose(point)
            vectors.append(t)
            field = star.unary(t @ star.hessian32, y.shape)
            gradient += field if a == 0 else field.gather(2, down)
        if reference_stars:
            gradient -= gradient.mean(2, keepdim=True)
        proposal = _simplex(y + gradient/lipschitz)
        next_momentum = (1 + np.sqrt(1+4*momentum**2))/2
        y = proposal + ((momentum-1)/next_momentum)*(proposal-p)
        p, momentum = proposal, next_momentum
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        if step % 50 == 0 or step == max_steps or time.perf_counter() >= deadline or (step == 1 and reference_stars):
            candidate = _translated(stars, offsets, factors, vectors, reference_stars)
            if retain_vectors:
                improved = torch.as_tensor(candidate < upper, device=device)
                for record, t in zip(saved, vectors):
                    record[improved] = t[improved]
            np.minimum(upper, candidate, out=upper)
            if sufficient(upper.max()):
                break
    return saved


def price_reference_pair(majorant, reference, guide, cutoff, seconds, device, workers, *, original=None):
    """Price all physical differences of a pair using an existing global majorant."""
    perm, cost, shift, proposal = majorant
    deadline = time.perf_counter()+seconds
    screen = (original is not None and str(device).startswith('cuda') and seconds >= 65.
              and (len(cost)-2)*cost.shape[-1] <= 7000)
    reserve = 0.
    near = False
    if screen:
        gap = proposal.upper_bound+shift-cutoff
        near = 0 < gap <= .025*max(1., abs(cutoff))
        if near:
            reserve = .43*seconds
        elif gap > 0 and seconds >= 110.:
            reserve = min(38., .22*seconds)
    screen = reserve > 0
    split_seconds = seconds-reserve
    split = split_bound(cost, guide[perm], budget_s=split_seconds, device=device, workers=workers,
                        upper_target=cutoff-shift, initial_dual=proposal.dual,
                        initial_probabilities=proposal.probabilities, refine_survivors=True,
                        reference_remainder=reference, retain_factors=screen)
    if split.anchors is None:
        return None
    bins = np.nextafter(split.upper_bounds+shift, np.inf)
    pair = dict(vertices=perm[list(split.anchors)].tolist())
    if split.reference_upper_bounds is not None:
        refined = np.nextafter(split.reference_upper_bounds+shift, np.inf)
        pair.update(upper_before_reference_stars=float(bins.max()),
                    improved_by_reference_stars=int(np.count_nonzero(refined < bins)))
        bins = np.minimum(bins, refined)
    if split.refined_bins:
        pair["refined_bins"] = list(split.refined_bins)
    if screen and split.proof and 'order' in split.proof and bins.max() > cutoff:
        from .split_pruning import screen_pair_proof

        working_cutoff = cutoff
        before = bins.copy()
        if not near:
            # Untested rotations retain their checked prices. Focus the
            # remaining time on the rotations that determine the global bound.
            count = min(len(bins)-1, max(1, int(reserve/3.)))
            working_cutoff = max(cutoff, float(np.partition(bins, -count-1)[-count-1]))
            working_cutoff = min(working_cutoff, np.nextafter(bins.max(), -np.inf))
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('high')
            with threadpool_limits(limits=max(1, min(6, workers)), user_api='blas'), torch.no_grad():
                records = screen_pair_proof(split.proof, bins, cost, original[perm][:, perm], guide[perm],
                                            proposal.probabilities, shift, working_cutoff, deadline, device,
                                            reference=reference, use_pivot_stars=near)
        finally:
            torch.set_float32_matmul_precision(precision)
        if records:
            pair['label_screen'] = records
            pair['screening_cutoff'] = cutoff
            if working_cutoff > cutoff:
                pair['intermediate_screening_cutoff'] = working_cutoff
                pair['upper_before_label_screen'] = before.tolist()
    return dict(pair, upper_bounds=bins.tolist())


def pair_box_upper(pair, domains):
    """Use only differences realized by the two physical label sets in this box."""
    a, b = pair["vertices"]
    bounds = np.asarray(pair["upper_bounds"])
    delta = (np.flatnonzero(domains[b])[None, :]-np.flatnonzero(domains[a])[:, None]) % len(bounds)
    return float(bounds[delta].max(initial=-np.inf))


def split_bound(c, labels, *, budget_s=300., device='cuda', workers=8, relative_gap_tolerance=.01,
                retain_factors=False, upper_target=None, initial_dual=None, initial_probabilities=None, anchors=None,
                refine_survivors=False, reference_remainder=None):
    """Bound every relative rotation, optionally retaining its factors for replay.

    For a reference majorant c, reference_remainder contains the feature labels,
    projected matrices, and affine direction (or None) used to construct c.
    Adding that majorant's offset to reference_upper_bounds prices the original
    objective. The ordinary upper_bounds price c directly in every mode.
    """
    start = time.perf_counter()
    c, labels = np.asarray(c, dtype=float), np.asarray(labels)
    if (c.ndim != 3 or c.shape[0] != c.shape[1] or min(c.shape) < 2
            or not np.isfinite(c).all() or labels.shape != (len(c),) or labels.dtype.kind not in 'iu'
            or np.any((labels < 0) | (labels >= c.shape[2]))):
        raise ValueError('invalid full-grid coefficients or labels')
    labels = labels.astype(np.intp, copy=False)
    if (not np.isfinite(budget_s) or budget_s < 0 or workers < 1
            or not np.isfinite(relative_gap_tolerance) or not 0 <= relative_gap_tolerance < 1
            or (upper_target is not None and not np.isfinite(upper_target))):
        raise ValueError('invalid certification budget, worker count, or relative tolerance')
    n, _, k = c.shape
    scores = c[np.arange(n)[:, None], np.arange(n)[None], (labels[None]-labels[:, None]) % k]
    energy = float(scores.sum())
    # Both references have strong incident evidence at the primal witness.
    evidence = (scores + scores.T).sum(1)
    if anchors is None:
        a = int(evidence.argmax())
        evidence[a] = -np.inf
        b = int(evidence.argmax())
    else:
        anchors = np.asarray(anchors)
        if anchors.shape != (2,) or anchors.dtype.kind not in 'iu' or np.any((anchors < 0) | (anchors >= n)) or anchors[0] == anchors[1]:
            raise ValueError('expected two distinct reference vertices')
        a, b = map(int, anchors)
    order = np.r_[a, b, np.setdiff1d(np.arange(n), [a, b])]
    centered = _reindex(c, labels, order)
    iterations = []
    proof = None
    refined = []
    reference_upper = None
    def result(upper):
        shift = int(labels[b])-int(labels[a])
        return DifferenceBound((a, b), np.roll(upper, shift), tuple(iterations), proof,
                               tuple((d+shift) % k for d in refined),
                               None if reference_upper is None else np.roll(reference_upper, shift))

    constant = _constants(centered)
    eps = np.finfo(float).eps
    if n <= 3:
        # With at most one ordinary node, enumerate its K labels per branch.
        if n == 3:
            bins = np.arange(k)
            ua = centered[0, 2] + centered[2, 0, -bins % k]
            ub = centered[1, 2] + centered[2, 1, -bins % k]
            constant += centered[2, 2, 0] + (ua[None] + ub[(bins[None]-bins[:, None]) % k]).max(1)
        return result(constant + 64*eps*(1+abs(c).max())*n**2)

    def sufficient(bound):
        if upper_target is not None:
            return bound <= upper_target
        return bound-energy <= 1e-6 or energy >= (1-relative_gap_tolerance)*bound

    deadline = start + budget_s
    with threadpool_limits(limits=1, user_api='blas'), torch.no_grad():
        root = fourier_bound_gpu(c, labels, budget_s=min(8., .1*budget_s), device=device,
                                 workers=workers, relative_gap_tolerance=relative_gap_tolerance,
                                 initial_dual=initial_dual, initial_probabilities=initial_probabilities,
                                 upper_target=upper_target)
        if retain_factors:
            proof = dict(root_dual=root.dual)
        upper = np.full(k, root.upper_bound)
        if sufficient(root.upper_bound) or time.perf_counter() >= deadline:
            return result(upper)
        dual = _reindex(root.dual, labels, order)
        prob = _reindex(root.probabilities, labels, order)
        models, factors, sub_uppers = [], [], []
        normals = []
        reserve = min(50., .18*(deadline-time.perf_counter()))
        for anchor in range(2):
            if time.perf_counter() >= deadline:
                return result(upper)
            body = np.r_[anchor, np.arange(2, n)]
            sub = _subproblem(centered, anchor)
            remaining = max(0., deadline-time.perf_counter()-reserve)/(2-anchor)
            target = None
            if anchor == 1:
                # The verified first bound and the largest anchor edge give a
                # sufficient stopping target for the second optimizer. The
                # returned branch bounds are still assembled and checked below.
                goal = upper_target if upper_target is not None else max(energy+1e-6, energy/(1-relative_gap_tolerance))
                margin = 256*eps*n*n*(1+abs(goal)+abs(sub_uppers[0])+np.max(np.abs(c)))
                target = 2*(goal-constant.max()-margin) - sub_uppers[0]
            depth = 5
            if str(device).startswith('cuda') and remaining > 0:
                # Two dense float32 matrices per Anderson history entry. At
                # 128 bins they compete with the float64 certificate check.
                free, _ = torch.cuda.mem_get_info(device)
                available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                matrix_bytes = 4*(1+(n-2)*k)**2
                depth = min(depth, max(0, (int(.8*available/matrix_bytes)-24)//2-1))
            run = joint_bound(sub, np.zeros(n-1, dtype=int), dual=_subproblem(dual, anchor),
                              probabilities=prob[body][:, body], budget_s=remaining, device=device,
                              workers=workers, anchor=0, rho=5., relative_gap_tolerance=0.,
                              projection_method='rational', anderson_depth=depth, upper_target=target)
            iterations.append(run.iterations)
            sub_uppers.append(run.upper_bound)
            if run.normal_multipliers is not None and time.perf_counter() < deadline:
                factor = torch.as_tensor(run.negative_factor, device=device)
                z = torch.as_tensor(run.normal_multipliers, device=device)
                models.append(_residual(torch.as_tensor(sub, device=device), z, factor))
                factors.append(factor)
                if retain_factors:
                    normals.append(run.normal_multipliers)
        scale = 1 + max(map(abs, sub_uppers)) + np.abs(c).max()
        np.minimum(upper, .5*sum(sub_uppers)+constant+64*eps*n*n*scale, out=upper)
        if len(models) == 2 and time.perf_counter() < deadline and not sufficient(upper.max()):
            stars, offsets = _combine(centered, models, upper, deadline)
            if stars is not None and time.perf_counter() < deadline:
                if retain_factors or refine_survivors or reference_remainder is not None:
                    # Store the best translation for each branch, including ones
                    # for which another independent bound is already stronger.
                    translated = np.full(k, np.inf)
                    remaining = max(0., deadline-time.perf_counter())
                    reserve = min(4., .22*remaining) if refine_survivors else 0.
                    if reference_remainder is not None:
                        reserve = max(reserve, min(4., .4*remaining))
                    vectors = _translations(stars, offsets, factors, translated, deadline-reserve,
                                            lambda _: sufficient(np.minimum(upper, translated).max()),
                                            retain_vectors=True)
                    np.minimum(upper, translated, out=upper)
                    if retain_factors:
                        proof['order'] = order.copy()
                        for index, (factor, normal, t) in enumerate(zip(factors, normals, vectors)):
                            proof[f'b{index}'] = factor.cpu().numpy()
                            proof[f'z{index}'] = np.asarray(normal)
                            proof[f't{index}'] = t.cpu().numpy()
                    pending = [int(d) for d in np.argsort(-upper) if not sufficient(upper[d])]
                    if reference_remainder is not None and pending and time.perf_counter() < deadline-.25:
                        from .reference_stars import AnchorStar

                        star_deadline = deadline
                        if refine_survivors and len(pending) <= 8:
                            star_deadline -= .5*max(0., deadline-time.perf_counter())
                        anchor_stars = [AnchorStar(*reference_remainder, labels, order, k, a, stars.device)
                                        for a in range(2)]
                        prices = np.full(k, np.inf)
                        precision = torch.get_float32_matmul_precision()
                        try:
                            if stars.is_cuda:
                                torch.set_float32_matmul_precision('high')
                            directions = _translations(stars, offsets, factors, prices, star_deadline,
                                                       lambda _: sufficient(np.minimum(upper, prices).max()),
                                                       max_steps=768, retain_vectors=retain_factors,
                                                       reference_stars=anchor_stars)
                        finally:
                            if stars.is_cuda:
                                torch.set_float32_matmul_precision(precision)
                        if np.isfinite(prices).all():
                            reference_upper = prices
                            pending = [d for d in pending if not sufficient(prices[d])]
                            if retain_factors:
                                for key, t in zip(('reference_t0', 'reference_t1', 'star_t0', 'star_t1'), directions):
                                    proof[key] = t.cpu().numpy()
                    if refine_survivors and 0 < len(pending) <= 8 and time.perf_counter() < deadline-.2:
                        constant, adjustment = _translation_terms(torch.zeros_like(stars), offsets, factors, vectors)
                        (_, u0, p0), (_, u1, p1) = models
                        target = upper_target if upper_target is not None else max(energy+1e-6, energy/(1-relative_gap_tolerance))
                        for remaining, d in enumerate(pending):
                            now = time.perf_counter()
                            if now >= deadline-.15:
                                break
                            pair = .5*(p0+torch.roll(p1, (d, d), (1, 2)))
                            unary = .5*(u0+torch.roll(u1, d, 1))+adjustment[d]
                            bound, messages = _diffuse_pairs(pair, unary, now+(deadline-now)/(len(pending)-remaining),
                                                             target-float(constant[d]))
                            value = np.nextafter(bound+float(constant[d]), np.inf)
                            if value < upper[d]:
                                upper[d] = value
                                refined.append(d)
                                if retain_factors:
                                    for key, msg in zip(('left', 'right'), messages):
                                        proof[f'{key}_{d}'] = msg.cpu().numpy()
                else:
                    _translations(stars, offsets, factors, upper, deadline, sufficient)
        return result(upper)
