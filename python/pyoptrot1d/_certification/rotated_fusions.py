"""Certify binary recombinations of two body labelings at every independent rotation."""
import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh

from .retained import incident_label_scores, labeling_score


def fit_spin_diagonal(lap, h, base, cutoff, deadline):
    """Propose a diagonal for base + (2 h·s − sᵀL s)/4 on binary spins."""
    n = len(h)
    if not lap.any() and not h.any():
        return np.zeros(n+1)
    identity = np.eye(n)
    try:
        bottom = eigh(lap, subset_by_index=[0, 0], eigvals_only=True, check_finite=False)[0]
    except np.linalg.LinAlgError:
        return None
    d = np.full(n, max(1., 1.-bottom))
    best, proposal = np.inf, None
    for barrier in (1., .2, .04, .008, .0016):
        for _ in range(12):
            if time.perf_counter() >= deadline:
                return proposal
            try:
                factor = cho_factor(lap+np.diag(d), check_finite=False)
            except np.linalg.LinAlgError:
                return proposal
            inverse = cho_solve(factor, identity, check_finite=False)
            x = inverse @ h
            value = d.sum()+h@x
            if value < best:
                best, proposal = value, np.r_[h@x, d]
                if base+best/4 < cutoff-1e-5:
                    return proposal
            gradient = 1-x*x-barrier*np.diag(inverse)
            if abs(gradient).max() < .1:
                break
            cost = value-2*barrier*np.log(np.diag(factor[0])).sum()
            hessian = 2*np.outer(x, x)*inverse+barrier*inverse**2
            try:
                step = cho_solve(cho_factor(hessian, check_finite=False), -gradient, check_finite=False)
            except np.linalg.LinAlgError:
                return proposal
            decrease = .01*(gradient@step)
            for attempt in range(24):
                length = .5**attempt
                trial = d+length*step
                try:
                    fresh = cho_factor(lap+np.diag(trial), check_finite=False)
                except np.linalg.LinAlgError:
                    continue
                objective = trial.sum()+h@cho_solve(fresh, h, check_finite=False)
                objective -= 2*barrier*np.log(np.diag(fresh[0])).sum()
                if objective <= cost+length*decrease:
                    d = trial
                    break
            else:
                break
    return proposal


def exterior_pattern(c, guide, kept, prices, pair=None):
    """Choose a dispersed labeling attaining the node and optional pair prices."""
    from scipy.optimize import linear_sum_assignment

    n, _, k = c.shape
    bins = np.arange(k)
    caps = np.array(prices, dtype=float, copy=True)
    caps[0, 1:] = -np.inf
    level = float(caps.max(1).min())
    fields = incident_label_scores(c, guide)
    fixed = np.zeros(n, dtype=bool)
    x = np.zeros(n, dtype=np.intp)
    fixed[0] = True
    if pair is not None:
        i, j = pair["vertices"]
        rotations = np.asarray(pair["upper_bounds"])[(bins[None]-bins[:, None]) % k]
        joint = np.minimum(np.minimum(caps[i, :, None], caps[j]), rotations)
        level = min(level, float(joint.max()))
        reward = fields[i, :, None]+fields[j]
        x[i], x[j] = np.unravel_index(np.where(joint >= level, reward, -np.inf).argmax(), joint.shape)
        fixed[[i, j]] = True
    free = np.flatnonzero(~fixed)
    if not len(free):
        return x
    # When prices tie, prefer original omitted choices. Match distinct offsets
    # to different vertices, paying their lost incident reward relative to g.
    priority = fields[free] + (~kept[free])*(1+2*abs(fields[free]).max())
    eligible = caps[free] >= level
    scores = np.where(eligible, priority, -np.inf)
    x[free] = scores.argmax(1)
    taken = (x[fixed & (np.arange(n) != 0)]-guide[fixed & (np.arange(n) != 0)]) % k
    missing = np.setdiff1d(bins, taken)
    if len(missing):
        choice = (guide[free, None]+missing) % k
        loss = scores.max(1)[:, None]-np.take_along_axis(scores, choice, axis=1)
        forbidden = (len(free)+1)*(2+2*abs(priority).max())
        i, j = linear_sum_assignment(np.where(np.isfinite(loss), loss, forbidden))
        possible = np.isfinite(loss[i, j])
        x[free[i[possible]]] = choice[i[possible], j[possible]]
    return x


def _spin_tables(w, loops, g, h, delta):
    """Return C, l, J with score C + l·s + sᵀJ s for spins in {-1,+1}."""
    k = w.shape[-1]
    primary, secondary = g[1:], (h[1:]+delta) % k
    m = len(primary)
    i, j = np.triu_indices(m, 1)
    a = w[i+1, j+1, (primary[j]-primary[i]) % k]
    b = w[i+1, j+1, (secondary[j]-primary[i]) % k]
    c = w[i+1, j+1, (primary[j]-secondary[i]) % k]
    d = w[i+1, j+1, (secondary[j]-secondary[i]) % k]
    matrix = np.zeros((m, m))
    matrix[i, j] = matrix[j, i] = (a-b-c+d)/8
    field = np.bincount(i, (-a-b+c+d)/4, minlength=m) + np.bincount(j, (-a+b-c+d)/4, minlength=m)
    shifts = np.arange(k)[:, None]
    first = w[0, np.arange(1, m+1), (primary+shifts) % k]
    second = w[0, np.arange(1, m+1), (secondary+shifts) % k]
    return (loops+(a+b+c+d).sum()/4+(first+second).sum(1)/2,
            field+(second-first)/2, matrix)


def _spin_proposal(field, matrix, start=-1.):
    spins = np.full_like(field, start)
    slope = field+2*spins@matrix
    rows = np.arange(len(spins))
    for _ in range(3*len(matrix)):
        gains = -2*spins*slope
        pivot = gains.argmax(1)
        move = gains[rows, pivot] > 0
        if not move.any():
            break
        i, j = rows[move], pivot[move]
        spins[i, j] *= -1
        slope[i] += 4*spins[i, j, None]*matrix[j]
    return spins


def _checked_spin_upper(base, field, matrix, diagonal):
    """Bound the homogeneous spin form using an exactly checked dyadic Gram matrix."""
    # Rewards have denominator 2^24, so every homogeneous coefficient has
    # denominator at most 2^27. A proposed diagonal can be rounded arbitrarily.
    m = len(field)+1
    step = 1 << 27
    if not np.isfinite(diagonal).all() or np.max(abs(diagonal), initial=0.)*step >= 2**48/m:
        return np.inf
    diag = np.rint(diagonal*step)/step
    q = np.diag(diag)
    q[0, 1:] = q[1:, 0] = -.5*field
    q[1:, 1:] -= matrix
    pad = 1e-10*(1+abs(q).max())*m
    try:
        try:
            factor = cholesky(q+pad*np.eye(m), lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            low = eigh(q, subset_by_index=(0, 0), eigvals_only=True, check_finite=False)[0]
            factor = cholesky(q+(pad-low)*np.eye(m), lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        factor = np.zeros_like(q)
    # Products and all their partial sums are exact binary64 integers under
    # this entry bound. Subtraction and the Gershgorin row sums use int64.
    bits = 20
    while bits >= 14:
        r = np.rint(np.ldexp(factor, bits))
        if m*float(np.max(abs(r), initial=0.))**2 < 2**51 and np.max(abs(q))*2**(2*bits) < 2**51:
            break
        bits -= 1
    if bits < 14 or m >= 1024:
        return np.inf
    residual = np.ldexp(q, 2*bits).astype(np.int64) - (r@r.T).astype(np.int64)
    lower = int((2*residual.diagonal()-abs(residual).sum(1)).min())
    # Form the numerator with Python integers before rounding outward.
    numerator = (int(round(base*step))+int(np.rint(diag*step).astype(np.int64).sum())) << (2*bits-27)
    numerator -= m*min(0, lower)
    return float(np.nextafter(numerator/(1 << (2*bits)), np.inf))


def _price_spin(base, field, matrix, spins, cutoff, deadline, nodes):
    """A child fixes one spin. Unvisited children inherit the checked parent bound."""
    nodes[0] += 1
    if not len(field):
        return base
    diagonal = np.r_[.5*(field@spins), spins*(matrix@spins+.5*field)]
    upper = _checked_spin_upper(base, field, matrix, diagonal)
    if upper <= cutoff or time.perf_counter() >= deadline:
        return upper
    stationary = base+spins@(field+matrix@spins)
    if stationary > cutoff:
        return upper
    proposal = fit_spin_diagonal(-4*matrix, 2*field, base, cutoff-1e-3, deadline)
    if proposal is not None:
        upper = min(upper, _checked_spin_upper(base, field, matrix, proposal/4))
    if upper <= cutoff or time.perf_counter() >= deadline or nodes[0] >= 1024:
        return upper
    # The relaxed null direction highlights a spin whose integrality matters.
    q = np.diag(diagonal[1:])-matrix
    try:
        direction = eigh(q, subset_by_index=(0, 0), check_finite=False)[1][:, 0]
        pivot = int(np.argmax(abs(direction)))
    except np.linalg.LinAlgError:
        pivot = int(np.argmax(abs(matrix).sum(1)))
    rest = np.arange(len(field)) != pivot
    body = matrix[rest][:, rest]
    children = []
    for sign in (spins[pivot], -spins[pivot]):
        if time.perf_counter() >= deadline or nodes[0] >= 1024:
            return upper
        linear = field[rest]+2*sign*matrix[pivot, rest]
        children.append(_price_spin(base+sign*field[pivot], linear, body,
                                    spins[rest], cutoff, deadline, nodes))
        if children[-1] >= upper:
            return upper
    return min(upper, max(children))


def certify_fusions(coefficients, guide, other, cutoff, *, deadline=np.inf):
    """Bound every fusion of g+s and h+t on the free body, keeping vertex zero fixed.

    For each relative shift t-s only the gauge field changes with s. Tables
    returned at timeout include an unconditional edge bound for unvisited cells.
    """
    c = np.asarray(coefficients)
    n, _, k = c.shape
    g, h = np.asarray(guide), np.asarray(other)
    if (n < 2 or c.shape != (n, n, k) or not np.isfinite(c).all() or
            any(x.shape != (n,) or x.dtype.kind not in "iu" or x[0] != 0 or
                np.any((x < 0) | (x >= k)) for x in (g, h))):
        raise ValueError("invalid fusion coefficients or labels")
    g, h = g.astype(np.intp), h.astype(np.intp)
    unit = 1 << 24
    rounded = np.ceil(c*unit)
    if abs(rounded).max(2).sum(dtype=np.longdouble) >= 2**46:
        raise ValueError("coefficients exceed the dyadic spin check range")
    raw = rounded.astype(float)/unit
    w = raw+raw.transpose(1, 0, 2)[:, :, -np.arange(k) % k]
    loops = np.trace(raw[:, :, 0])
    edge_upper = loops+np.triu(w.max(2), 1).sum()
    caps = np.full((k, k), edge_upper)
    witness = g.copy()
    best = labeling_score(c, g)
    states = np.arange(1, n)
    visits = 0
    for delta in range(k):
        if time.perf_counter() >= deadline:
            break
        constant, unary, matrix = _spin_tables(w, loops, g, h, delta)
        # Variables without a pair term optimize independently at each shift.
        active = matrix.any(1)
        body = matrix[active][:, active]
        linear = unary[:, active]
        base = constant+abs(unary[:, ~active]).sum(1)
        spins = np.where(unary > 0, 1., -1.)
        if len(body):
            spins[:, active] = _spin_proposal(linear, body)
        witness_spins = spins
        values = constant+(spins*(unary+spins@matrix)).sum(1)
        if len(body) and time.perf_counter() < deadline:
            alternate = spins.copy()
            alternate[:, active] = _spin_proposal(linear, body, start=1.)
            other_values = constant+(alternate*(unary+alternate@matrix)).sum(1)
            if other_values.max() > values.max():
                witness_spins, values = alternate, other_values
        s = int(values.argmax())
        y = np.r_[0, (np.where(witness_spins[s] > 0, h[states]+delta, g[states])+s) % k]
        measured = labeling_score(c, y)
        if measured > best:
            best, witness = measured, y
        for s in range(k):
            if time.perf_counter() >= deadline:
                break
            count = [0]
            bound = _price_spin(base[s], linear[s], body, spins[s, active], cutoff, deadline, count)
            caps[s, (s+delta) % k] = min(edge_upper, bound)
            visits += count[0]
    return caps, witness, visits


def covered_count(guide, other, bins, cells):
    """Count distinct assignments for templates whose differences take at least three values."""
    shifts = (np.asarray(other, dtype=np.intp)[1:]-np.asarray(guide, dtype=np.intp)[1:]) % bins
    if len(np.unique(shifts)) < 3:
        return None
    pairs = np.argwhere(cells)
    sizes = np.bincount(shifts, minlength=bins)
    total = sum(1 << int(len(shifts)-sizes[(s-t) % bins]) for s, t in pairs)
    # Cells in a common row/column share only the corresponding pure labeling.
    # Cells with different rows and columns cannot meet at three different offsets.
    return total-2*len(pairs)+np.count_nonzero(cells.any(0))+np.count_nonzero(cells.any(1))


def count_price_ties(prices, level, pair=None):
    """Count gauge-fixed assignments attaining a trial level in the recorded event prices."""
    ok = np.asarray(prices) >= level
    n, k = ok.shape
    ok[0, 1:] = False
    counts = list(map(int, ok.sum(1)))
    if pair is not None:
        i, j = pair["vertices"]
        bins = np.arange(k)
        rotations = np.asarray(pair["upper_bounds"])[(bins[None]-bins[:, None]) % k]
        counts[i] = int(np.count_nonzero(ok[i, :, None] & ok[j] & (rotations >= level)))
        counts[j] = 1
    return math.prod(counts)


def fusion_cover_upper(prices, guide, other, regions, kept, kept_upper, prior, *, pair=None,
                       expanded=None, conflicts=(), deadline=np.inf):
    """Maximize the minimum applicable price, including the full remaining exterior.

    At a trial threshold all surviving labels must have individual prices above
    it. A search finds a labeling outside every box already below the threshold,
    or proves the complement empty. Interrupted searches retain the last upper.
    """
    prices = np.array(prices, dtype=float, copy=True)
    n, k = prices.shape
    if (np.shape(regions) != (k, k) or np.shape(kept) != (n, k) or
            np.isnan(prices).any() or not np.isfinite(regions).all() or not np.isfinite(prior)):
        raise ValueError("invalid inputs to the fusion cover")
    if expanded is not None and (np.shape(expanded)!=(k,k) or not np.isfinite(expanded).all()):
        raise ValueError("invalid one-exception rotation table")
    prices[0, 1:] = -np.inf
    initial = min(float(prior), float(prices.max(1).min()))
    order = list(range(n))
    relative = None
    if pair is not None:
        i, j = map(int, pair["vertices"])
        relative = np.asarray(pair["upper_bounds"])
        if i == j or min(i,j) < 0 or max(i,j) >= n or relative.shape != (k,) or np.isnan(relative).any():
            raise ValueError("invalid relative rotation prices")
        order = [i, j]+[v for v in order if v not in (i, j)]
        initial = min(initial, float(relative.max()))
    binary = [1 << j for j in range(k*k)]
    row = [sum(binary[s*k:(s+1)*k]) for s in range(k)]
    col = [sum(binary[t::k]) for t in range(k)]
    cartesian = 1 << (k*k)
    every = (cartesian << (1+k*len(conflicts)))-1
    allowed = [[(cartesian-1 if v == 0 else row[(a-int(guide[v])) % k] | col[(a-int(other[v])) % k])
                | (cartesian if kept[v, a] else 0) for a in range(k)] for v in order]
    conflict_masks = []
    for ix,record in enumerate(conflicts):
        start = k*k+1+ix*k
        full_mask = ((1<<k)-1)<<start
        anchors = dict(zip(record["anchors"],record["anchor_labels"]))
        choices = record.get("anchor_domains", [[a] for a in record["anchor_labels"]])
        costs = np.asarray(record["upper_bounds"])
        pivot = record["vertex"]
        if (len(anchors)!=len(record["anchors"]) or not anchors or pivot in anchors or pivot not in order
                or any(i not in order or not 0<=a<k for i,a in anchors.items()) or costs.shape!=(k,)
                or not np.isfinite(costs).all()):
            raise ValueError("invalid conditional conflict prices")
        if (len(choices) != len(anchors) or len(choices[0]) != 1 or
                any(a not in ds or len(set(ds)) != len(ds) or any(not 0 <= b < k for b in ds)
                    for a, ds in zip(anchors.values(), choices))):
            raise ValueError("invalid relative anchor domains")
        choices = dict(zip(anchors, choices))
        for pos,v in enumerate(order):
            if v in anchors:
                for a in range(k):
                    allowed[pos][a] |= sum(1<<(start+(a-int(b)) % k) for b in choices[v])
            else:
                for a in range(k):
                    allowed[pos][a] |= full_mask
        conflict_masks.append((start,full_mask,order.index(pivot),costs))

    def search(level):
        live = (cartesian if kept_upper <= level else 0) | sum(
            binary[j] for j in np.flatnonzero(np.ravel(regions) <= level))
        # A phase in spare can absorb one physical vertex outside its binary
        # choices. Once used it has exactly the same obligations as a core box.
        spare = 0 if expanded is None else sum(binary[j] for j in np.flatnonzero(np.ravel(expanded)<=level))
        masks = allowed.copy()
        for start,full_mask,pos,costs in conflict_masks:
            certified = np.flatnonzero(costs<=level)
            if len(certified):
                live |= full_mask
            if 0<len(certified)<k:
                # At phase s the priced vertex has physical label a iff its
                # reduced label is a-s. All other unselected vertices are free.
                masks[pos] = [(mask & ~full_mask) | sum(1<<(start+(a-int(b)) % k) for b in certified)
                              for a,mask in enumerate(masks[pos])]
        domains = [np.flatnonzero(prices[v] > level).tolist() for v in order]
        if not all(domains):
            return None
        suffix = [every]*(n+1)
        suffix_one = [every]*(n+1)
        for pos in reversed(range(n)):
            guaranteed = every
            for a in domains[pos]:
                guaranteed &= masks[pos][a]
            suffix[pos] = guaranteed & suffix[pos+1]
            suffix_one[pos] = (guaranteed & suffix_one[pos+1]) | suffix[pos+1]
        x = np.zeros(n, dtype=np.intp)

        def visit(pos, remaining, spare):
            if time.perf_counter() >= deadline:
                raise TimeoutError
            if remaining & suffix[pos] or spare & suffix_one[pos]:
                return False
            if pos == n:
                return True
            choices = domains[pos]
            if relative is not None and pos == 1:
                choices = [a for a in choices if relative[(a-int(x[order[0]])) % k] > level]
            # The first endpoint also selects the second endpoint's eligible
            # labels. Subsequent labels giving identical box masks are equivalent.
            branches = []
            for a in choices:
                mask = masks[pos][a]
                must_match, may_miss = (remaining & mask) | (spare & ~mask), spare & mask
                branches.append((must_match,may_miss,a))
            seen = set()
            for hard,soft,a in sorted(branches,key=lambda item: item[0].bit_count()+item[1].bit_count()):
                if (relative is None or pos != 0) and (hard,soft) in seen:
                    continue
                seen.add((hard,soft))
                x[order[pos]] = a
                if visit(pos+1, hard, soft):
                    return True
            return False

        return x if visit(0, live, spare) else None

    parts = [prices.ravel(), np.ravel(regions), [kept_upper, initial]]
    if expanded is not None:
        parts.append(np.ravel(expanded))
    parts.extend(costs for _,_,_,costs in conflict_masks)
    if relative is not None:
        parts.append(relative)
    levels = np.unique(np.concatenate(parts))
    levels = levels[np.isfinite(levels) & (levels <= initial)]
    if not len(levels):
        return initial, None
    low, high = -1, len(levels)-1
    witness = None
    while high-low > 1:
        mid = high-1 if low == -1 and high == len(levels)-1 else (high+low)//2
        try:
            found = search(levels[mid])
        except TimeoutError:
            break
        if found is None:
            high = mid
        else:
            low, witness = mid, found
    return float(levels[high]), witness
