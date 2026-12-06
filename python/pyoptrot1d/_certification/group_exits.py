"""Price single substitutions in three translated groups on the original score."""
import heapq
import time

import numpy as np

from .retained import incident_label_scores, labeling_score


def balanced_groups(n, count):
    """Partition the non-gauge vertices into balanced deterministic groups."""
    groups = np.zeros(n, dtype=int)
    perm = np.random.default_rng(104).permutation(np.arange(1, n))
    for group, vertices in enumerate(np.array_split(perm, count)):
        groups[vertices] = group
    return groups


def lift_template(c, template, witness):
    """Embed the physical witness using the fewest additions to the template."""
    n, _, k = c.shape
    bins = np.arange(k)
    candidates = (witness[1:, None] - bins) % k
    missing = ~template[1:][np.arange(n - 1)[:, None], candidates]
    shift = int(missing.sum(0).argmin())
    additions = np.flatnonzero(missing[:, shift]) + 1
    # A disconnected, fixed dummy vertex leaves the original gauge vertex free.
    cost = np.zeros((n + 1, n + 1, k))
    cost[1:, 1:] = c
    domain = np.vstack((template[0], template))
    domain[1] = True
    domain[additions + 1, (witness[additions] - shift) % k] = True
    lifted = np.r_[0, (witness - shift) % k]
    return cost, domain, lifted, shift, additions


def multiple_change_upper(conditional, groups, guide):
    """Price assignments with two changes in some group at every body rotation."""
    groups, guide = np.asarray(groups)[1:], np.asarray(guide)[1:]
    caps = np.asarray(conditional)
    if caps.ndim != 2 or caps.shape[0] != len(guide) or groups.shape != guide.shape or np.isnan(caps).any():
        raise ValueError("invalid physical conditional bounds")
    k = caps.shape[1]
    bins = np.arange(k)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    members = [vertices for vertices in members if len(vertices) >= 2]
    if not members:
        return -np.inf
    upper = np.inf
    for shift in bins:
        different = bins != (guide[:, None]+shift) % k
        prices = np.where(different, caps, -np.inf).max(1)
        two = max(np.partition(prices[vertices], -2)[-2] for vertices in members)
        upper = min(upper, two)
    return float(upper)


def _exit_choices(template, vertices, guide):
    """All one-vertex substitutions that break every translation of this group."""
    k = template.shape[1]
    shift = np.arange(k)
    represented = template[vertices[:, None], (guide[vertices, None]-shift) % k]
    failures = (~represented).sum(0)
    result = []
    for i, compatible in zip(vertices, represented):
        possible = shift[failures-(~compatible) == 0]
        restored = template[i, (shift[:, None]-possible) % k].any(1)
        choices = shift[(~restored) & (shift != guide[i])]
        result.extend((i, a) for a in choices)
    return np.asarray(result, dtype=np.intp).reshape(-1, 2)


def price_group_exits(c, kept, template, groups, guide, count, *, deadline=np.inf):
    """Rank exterior assignments until count label additions or exhaustion.

    In each of three groups exactly one vertex changes from the guide and
    breaks every translated template for that group. The entire free body can
    then rotate by any angle. Every unfixed vertex belongs to one group.
    The upper bound covers every member of this family. Each returned
    proposal has more than two distinct body offsets and admits a new label
    to the running Cartesian product. The count includes all representations
    by a rotation and three edits. A group of at least three vertices
    determines the common rotation uniquely.
    """
    n, _, k = c.shape
    guide = np.asarray(guide)
    groups = np.asarray(groups)
    if (n < 4 or c.shape != (n, n, k) or not np.isfinite(c).all()
            or kept.shape != (n, k) or template.shape != kept.shape
            or kept.dtype != bool or template.dtype != bool or groups.shape != (n,)
            or guide.shape != (n,) or guide.dtype.kind not in "iu" or guide[0] != 0
            or np.any((guide < 0) | (guide >= k)) or count < 1):
        raise ValueError("invalid group pricing problem")
    guide = guide.astype(np.intp)
    nodes, bins = np.arange(n), np.arange(k)
    ids = np.unique(groups[1:])
    if len(ids) != 3:
        raise ValueError("group pricing requires three nonempty groups")
    choices = [_exit_choices(template, nodes[1:][groups[1:] == g], guide) for g in ids]
    if any(not len(row) for row in choices):
        return np.empty((0, n), dtype=np.intp), dict(assignments=0, upper=None, best=None)

    # Fix a common body rotation s. All changes in the gauge star are unary,
    # and mixed differences between two substitutions are independent of s.
    choices.sort(key=len)
    w = c+c.transpose(1, 0, 2)[:, :, -bins % k]
    star = w[0]
    base = (labeling_score(c, guide)
            + (star[nodes[1:, None], (guide[1:, None]+bins) % k]
               - star[nodes[1:], guide[1:]][:, None]).sum(0))
    incident = incident_label_scores(c, guide)
    single = []
    for i, a in (row.T for row in choices):
        single.append((incident[i, a]-incident[i, guide[i]]-star[i, a]+star[i, guide[i]])[:, None]
                      + star[i[:, None], (a[:, None]+bins) % k]
                      - star[i[:, None], (guide[i, None]+bins) % k])

    def interaction(left, right):
        i, a = left.T[:, :, None]
        j, b = right.T
        return (w[i, j, (b-a) % k]-w[i, j, (guide[j]-a) % k]
                - w[i, j, (b-guide[i]) % k]+w[i, j, (guide[j]-guide[i]) % k])

    ab = interaction(choices[0], choices[1])
    ac = interaction(choices[0], choices[2])
    bc = interaction(choices[1], choices[2])
    # Any split with left[q]+right[r] >= bc[q,r] is sufficient. Tighten
    # both row-first and column-first envelopes and average their shares.
    left, right = bc.max(1), bc.max(0)
    left, right = .5*(left+(bc-right).max(1)), .5*(right+(bc-left[:, None]).max(0))
    residual = bc-left[:, None]-right
    # Retain the largest positive residual, including roundoff in the shares.
    slack = max(0., float(residual.max()))
    magnitude = 1+np.abs(c).max(2).sum(dtype=np.longdouble)
    guard = float(128*np.finfo(float).eps*(n+4)**2*magnitude)
    fringe = []
    for s in bins:
        bounds = (base[s]+single[0][:, s]+(ab+single[1][:, s]+left).max(1)
                  +(ac+single[2][:, s]+right).max(1)+slack)
        fringe.extend((-float(value), int(s), p, -1, -1) for p, value in enumerate(bounds))
    heapq.heapify(fringe)
    # Each partial node bounds all its completions. A leaf at the top prices
    # a whole labeling. Its score plus guard bounds every still-unseen leaf.
    proposals = []
    domain = kept.copy()
    best = None
    inspected = 0
    upper = -fringe[0][0]+guard
    shifts = (guide[1:, None]+bins) % k
    offsets = [np.unique((a-guide[i]) % k) for i, a in (row.T for row in choices)]
    multiple_offsets = any(len(np.union1d(offsets[i], offsets[j])) > 1
                           for i, j in ((0, 1), (0, 2), (1, 2)))

    def can_expand():
        # If a guide row or any permitted substitution uses an omitted choice,
        # this orientation may still add a physical label.
        missing = (~domain[nodes[1:, None], shifts]).any(0)
        for row in choices:
            i, a = row.T
            missing |= (~domain[i[:, None], (a[:, None]+bins) % k]).any(0)
        return missing

    open_shifts = can_expand()
    while fringe and len(proposals) < count and time.perf_counter() < deadline:
        entry = heapq.heappop(fringe)
        neg, s, p, q, r = entry[:5]
        if best is not None and not open_shifts[s]:
            continue
        if len(entry) == 6:
            sibling = next(entry[5], None)
            if sibling is not None:
                index, value = sibling
                next_q, next_r = (int(index), -1) if r < 0 else (q, int(index))
                heapq.heappush(fringe, (-float(value), s, p, next_q, next_r, entry[5]))
        prefix = base[s]+single[0][p, s]
        if q < 0:
            last = (single[2][:, s]+ac[p]+right).max()
            values = prefix+single[1][:, s]+ab[p]+left+last+slack
            order = np.argsort(-values, kind="stable")
            j = int(order[0])
            heapq.heappush(fringe, (-float(values[j]), s, p, j, -1, iter(zip(order[1:], values[order[1:]]))))
        elif r < 0:
            scores = prefix+single[1][q, s]+ab[p, q]+single[2][:, s]+ac[p]+bc[q]
            # A sorted row needs only one heap entry at a time.
            if best is None:
                indices = np.arange(len(scores))
            else:
                partial = (guide+s) % k
                partial[0] = 0
                for row, index in zip(choices, (p, q)):
                    i, a = row[index]
                    partial[i] = (a+s) % k
                missing = ~domain[nodes, partial]
                i, a = choices[2].T
                indices = np.flatnonzero(missing.sum()-missing[i]+(~domain[i, (a+s) % k]) > 0)
                if not len(indices):
                    continue
            order = indices[np.argsort(-scores[indices], kind="stable")]
            j = int(order[0])
            row = iter(zip(order[1:], scores[order[1:]]))
            heapq.heappush(fringe, (-float(scores[j]), s, p, q, j, row))
        else:
            y = (guide+s) % k
            y[0] = 0
            for group, index in zip(choices, (p, q, r)):
                i, a = group[index]
                y[i] = (a+s) % k
            inspected += 1
            if best is None:
                best = labeling_score(c, y)
                if abs(best+neg) > guard:
                    raise ValueError("substitution scores disagree with the original objective")
                upper = min(upper, -neg+guard)
            if not domain[nodes, y].all() and np.unique((y[1:]-guide[1:]) % k).size > 2:
                proposals.append(y)
                domain[nodes, y] = True
                open_shifts = can_expand()
            if not multiple_offsets or not open_shifts.any():
                break
    return np.asarray(proposals, dtype=np.intp).reshape(-1, n), dict(
        assignments=k*len(choices[0])*len(choices[1])*len(choices[2]),
        upper=upper, best=best, inspected=inspected)
