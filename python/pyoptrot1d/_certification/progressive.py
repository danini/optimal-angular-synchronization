"""Certify a retained label box, then cover its complement during expansion."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from .retained import certify_retained, icm_domains, incident_label_scores, labeling_score
from .repair import adaptive_repair_bounds, admit_dominated, repair_bounds


def _within_gap(bounds, value, tolerance):
    return (bounds - value <= 1e-6) | ((value > 0) & (value >= (1 - tolerance) * bounds))


def _groups(allowed, center):
    """Partition the complete incoming domain, including the opposite rotation."""
    labels = np.flatnonzero(allowed)
    if len(labels) <= 7:
        return [np.array([value]) for value in labels]
    k = len(allowed)
    delta = (labels - center + k // 2) % k - k // 2
    pieces = [labels[abs(delta) <= 4]]
    for low, high in ((5, 12), (13, 28), (29, k // 2)):
        for sign in (-1, 1):
            pieces.append(labels[(sign * delta >= low) & (sign * delta <= high)])
    pieces = [part for part in pieces if len(part)]
    return pieces if len(pieces) > 1 else np.array_split(labels, 2)


def leading_omitted(c, kept, guide, width, *, skip_guide=False):
    """Select the highest-scoring omitted alternatives at each nongauge vertex."""
    if not 1 <= width < c.shape[2]:
        raise ValueError("invalid number of omitted labels per vertex")
    eligible = ~kept
    if skip_guide:
        eligible[np.arange(len(guide)), guide] = False
    score = np.where(eligible, incident_label_scores(c, guide), -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")[:, :width]
    selected = np.zeros_like(kept)
    np.put_along_axis(selected, order, True, axis=1)
    selected &= eligible
    selected[0] = False
    return selected


def conditional_caps(f, offset, order, groups, evaluate, root_upper):
    """Combine independent pivot slices into unconditional per-node label bounds."""
    n, _, k = f.shape
    caps = np.full((n, k), -np.inf)
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(k)):
        raise ValueError("pivot slices do not partition the full grid")
    for group in groups:
        result = evaluate(group)
        if result is None:
            upper, pivot, body = (
                root_upper,
                np.full(len(group), root_upper),
                np.full((n - 2, k), root_upper),
            )
        else:
            whole, pivot, body = result
            upper = min(root_upper, whole + offset)
            pivot = np.minimum(upper, pivot + offset)
            body = np.minimum(upper, body + offset)
        caps[order[0], 0] = max(caps[order[0], 0], upper)
        caps[order[1], group] = pivot
        caps[order[2:]] = np.maximum(caps[order[2:]], body)
    # Any valid label at any other vertex also implies this full-domain bound.
    return np.minimum(caps, caps.max(axis=1).min())


def expand_shells(
    c,
    retained,
    witness,
    inside_upper,
    caps,
    *,
    deadline,
    tolerance=0.01,
    strict=False,
    batch=8,
    bound_shell,
    score_allowance=0.0,
    global_witness=None,
    universe=None,
    outside_bound=None,
    safe_repairs=False,
    price_shell=None,
    price_batch=None,
    price_exterior=None,
    price_interactions=None,
    price_corners=None,
    price_history=None,
):
    """Grow a certified Cartesian product while bounding every exterior assignment."""
    n, _, k = c.shape
    nodes = np.arange(n)
    retained = np.asarray(retained, dtype=bool)
    kept = retained.copy()
    x = np.asarray(witness, dtype=int).copy()
    if universe is None:
        universe = np.ones_like(kept)
        universe[0] = kept[0]
    if (
        kept.shape != (n, k)
        or caps.shape != (n, k)
        or not np.isfinite(caps[1:]).all()
        or x.shape != (n,)
        or np.any((x < 0) | (x >= k))
        or not kept[nodes, x].all()
        or kept[0].sum() != 1
        or not kept[0, 0]
        or universe.shape != kept.shape
        or universe.dtype != np.bool_
        or np.any(kept & ~universe)
        or not 0 <= tolerance < 1
        or batch < 1
    ):
        raise ValueError("invalid domains, conditional bounds, witness, or expansion settings")

    def score(labels):
        return labeling_score(c, labels, score_allowance)

    lower = score(x)
    best_x, best_value = x, lower
    if global_witness is not None:
        candidate = np.asarray(global_witness)
        if (
            candidate.shape != x.shape
            or candidate.dtype.kind not in "iu"
            or candidate[0] != 0
            or np.any((candidate < 0) | (candidate >= k))
        ):
            raise ValueError("invalid full-grid witness")
        candidate_value = score(candidate)
        if candidate_value > best_value:
            best_x, best_value = candidate, candidate_value
    upper = float(inside_upper)
    if not np.isfinite(upper) or upper < lower - 1e-8:
        raise ValueError("invalid retained upper bound")
    history = []
    deferred = np.zeros_like(kept)
    open_trials = []
    retry_at_end = final_pass = repairs_attempted = False
    shell_exterior = np.inf
    vertex_batch = None
    exterior_batches = []
    exterior_width = 4
    interactions_attempted = False
    corners_attempted = False
    checkpoints = []
    history_boxes = None
    step = {}
    start = time.perf_counter()
    guide_scores = incident_label_scores(c, x)
    support = guide_scores[nodes, x] - np.where(universe & ~kept, guide_scores, -np.inf).max(1)

    def closed(u, value):
        return bool(_within_gap(u, value, tolerance))

    def transferred(prices, old, pivot):
        # An assignment in an old shell either still has all its other
        # coordinates in the old box or uses a newly admitted choice.
        extra = kept & ~old
        extra[pivot] = False
        return np.maximum(prices, caps[extra].max(initial=-np.inf))

    while True:
        outside = universe & ~kept
        unresolved = outside & (caps >= lower - 1e-6)
        out_upper = min(float(caps[outside].max()), shell_exterior) if outside.any() else None
        if out_upper is not None and outside_bound is not None:
            regional_upper = outside_bound(kept)
            out_upper = None if regional_upper is None else min(out_upper, regional_upper)
        full = max(upper, out_upper) if out_upper is not None else upper
        if best_value > full + 1e-8:
            raise RuntimeError("full-grid upper bound below a feasible witness")
        proved = bool(out_upper is not None and out_upper < lower - 1e-6)
        if proved:
            unresolved[:] = False
        row = dict(
            inside_labels=int(kept.sum()),
            outside_labels=int(outside.sum()),
            score=lower,
            global_score=best_value,
            inside_upper=upper,
            outside_upper=out_upper,
            upper=full,
            strict_exclusions=int(outside.sum() - unresolved.sum()),
            unresolved=int(unresolved.sum()),
            strict_pruning_proved=proved,
            all_labels_readmitted=not outside.any(),
            complete_coverage=out_upper is None,
            retained_certified=closed(upper, lower),
            full_certified=closed(full, best_value),
            retained_exact=bool(upper - lower <= 1e-6),
            full_exact=bool(full - best_value <= 1e-6),
            wall_s=time.perf_counter() - start,
            **step,
        )
        history.append(row)
        if (
            proved
            or out_upper is None
            or (row["full_certified"] and not strict)
            or not row["retained_certified"]
        ):
            break
        if time.perf_counter() >= deadline:
            break
        if price_history is not None and not corners_attempted:
            if not checkpoints or row["inside_labels"] != checkpoints[-1][0]:
                checkpoints.append((row["inside_labels"], kept.copy()))
        if safe_repairs and not repairs_attempted:
            repairs_attempted = True
            enlarged, repairs = admit_dominated(
                c, kept, min(deadline, time.perf_counter() + 1.0), score_allowance,
                universe=kept | unresolved,
            )
            if repairs:
                kept = enlarged
                step = dict(repair_steps=repairs)
                continue
        needs_admission = unresolved if strict else outside & ~_within_gap(caps, best_value, tolerance)
        eligible = needs_admission & ~deferred
        if not eligible.any():
            if final_pass or not retry_at_end or not needs_admission.any():
                break
            final_pass = True
            deferred.fill(False)
            eligible = needs_admission
        i, a = np.nonzero(eligible)
        # Prioritize the full-domain bottleneck. At tied prices, strong
        # guide support favors vertices whose alternatives cost more to use.
        distance = np.abs((a - x[i] + k // 2) % k - k // 2)
        order = np.lexsort((a, i, distance, -support[i], -caps[i, a]))
        if (price_corners is not None and not corners_attempted and "interaction_partition" in step
                and deadline-time.perf_counter() >= 24.):
            corners_attempted = True
            previous = kept.copy()
            previous[step["vertex"], step["added"]] = False
            ranked = i[order]
            ranked = ranked[ranked != step["vertex"]]
            _, first = np.unique(ranked, return_index=True)
            vertices = ranked[np.sort(first)[:min(3, k-1)]]
            if len(vertices):
                trial = kept.copy()
                for v in vertices:
                    trial[v, a[order[i[order] == v]][:batch]] = True
                cutoff = max(lower+1e-6, lower/(1-tolerance) if lower > 0 else lower)
                proof = price_corners(previous, kept, trial, x, upper, cutoff, full,
                                      min(deadline, time.perf_counter()+35.))
                if proof is not None:
                    expanded, x, upper, exterior = admit_priced_box(
                        c, kept, x, upper, trial, proof, caps, tolerance, score_allowance
                    )
                    additions = expanded & ~kept
                    shell_exterior = min(shell_exterior, exterior)
                    lower = score(x)
                    if lower > best_value:
                        best_x, best_value = x, lower
                    if additions.any():
                        if price_history is not None:
                            # Keep one earlier, cheaper subdivision of the box on
                            # which the vertex proof and the new joint proof rest.
                            limit = retained.sum() + (2./3.)*(kept.sum()-retained.sum())
                            middle = next(box for size, box in reversed(checkpoints) if size <= limit)
                            history_boxes = [retained]
                            for box in (middle, kept, expanded):
                                if not np.array_equal(box, history_boxes[-1]):
                                    history_boxes.append(box.copy())
                            checkpoints.clear()
                        kept = expanded
                        step = dict(admission_corners=proof["record"], corner_additions=[
                            dict(vertex=int(v), added=np.flatnonzero(additions[v]).tolist())
                            for v in vertices if additions[v].any()
                        ])
                    else:
                        history.pop()
                    continue
        follow_on = vertex_batch is not None
        price_group = price_exterior if follow_on else price_batch
        if price_group is not None and deadline-time.perf_counter() >= 20.:
            # Try the same priority order at several vertices before fitting
            # separate shells. Each price must cover the whole trial product.
            first = np.unique(i[order], return_index=True)[1]
            vertices = i[order[np.sort(first)[:exterior_width if follow_on else 8]]]
            if len(vertices) >= 2:
                trial = kept.copy()
                for v in vertices:
                    trial[v, a[order[i[order] == v]][:batch]] = True
                begin = time.perf_counter()
                until = min(begin + (21. if follow_on else 16.), begin + .30*(deadline-begin))
                cutoff = max(lower+1e-6, lower/(1-tolerance))
                proof = price_group(kept, trial, x, upper, cutoff, until)
                if proof is not None:
                    expanded, x, upper, exterior = admit_priced_box(
                        c, kept, x, upper, trial, proof, caps, tolerance, score_allowance
                    )
                    additions = expanded & ~kept
                    lower = score(x)
                    candidate_value = score(proof["labels"])
                    if candidate_value > best_value:
                        best_x, best_value = proof["labels"], candidate_value
                    shell_exterior = min(shell_exterior, exterior)
                    record = dict(
                        vertices=vertices.tolist(), proposed=int((trial & ~kept).sum()),
                        added=int(additions.sum()), trial_upper=proof["upper"],
                        inside_upper=upper, wall_s=time.perf_counter()-begin,
                    )
                    if follow_on:
                        exterior_batches.append(dict(record, exterior_upper=proof["exterior_upper"]))
                        incomplete = record["added"] < record["proposed"]
                        # After an open four-vertex exterior, try its first two
                        # vertices before falling back to individual shells.
                        first_trial_open = vertex_batch["added"] < vertex_batch["proposed"]
                        if (incomplete and len(vertices) == 2) or (first_trial_open and not incomplete):
                            # Once a smaller group recovers part of the open
                            # initial trial, price its remaining vertices individually.
                            price_exterior = None
                        if incomplete or record["wall_s"] >= .60*(until-begin):
                            exterior_width = 2
                    else:
                        # A smaller positive-count exterior can certify even
                        # when the first eight-vertex trial admits no labels.
                        vertex_batch = dict(record, bonus=proof["bonus"])
                    if additions.any():
                        kept = expanded
                        step = dict(joint_additions=[
                            dict(vertex=int(v), added=np.flatnonzero(additions[v]).tolist())
                            for v in vertices if additions[v].any()
                        ])
                        if follow_on:
                            step["exterior_batch"] = len(exterior_batches)-1
                        continue
                    # Refresh the bound even when no choice enters the box.
                    history.pop()
                    continue
                price_batch = price_exterior = None
        pivot = int(i[order[0]])
        added = a[order[i[order] == pivot]][:batch]
        prices = np.asarray(caps[pivot, added], dtype=float)
        if final_pass:
            for vertex, scope, saved, _, _ in open_trials:
                if vertex == pivot:
                    prices = np.minimum(prices, transferred(saved[added], scope, pivot))
        if safe_repairs and not closed(float(prices.max()), lower):
            gain, replacements = repair_bounds(c, kept, pivot, added, score_allowance)
            target = max(lower + 1e-6, lower / (1 - tolerance) if lower > 0 else lower)
            gain = adaptive_repair_bounds(
                c, kept, pivot, added, gain, target - upper,
                min(deadline, time.perf_counter() + 0.20), score_allowance,
            )
            prices = np.minimum(prices, upper + gain)
            hard = prices > target
            if price_shell is not None and hard.any() and time.perf_counter() < deadline:
                transported = price_shell(kept, x, pivot, added[hard], replacements[hard], target, deadline)
                if transported is not None:
                    prices[hard] = np.minimum(prices[hard], transported)
        priced = {}
        if history_boxes is not None:
            hard = ~_within_gap(prices, lower, tolerance)
            now = time.perf_counter()
            if hard.any() and np.array_equal(history_boxes[-1], kept) and deadline-now >= 15.:
                cutoff = max(lower+1e-6, lower/(1-tolerance) if lower > 0 else lower)
                selected = np.sort(added[hard])
                part = price_history(history_boxes, pivot, selected, x, cutoff, min(deadline, now+26.))
                if part is not None:
                    if part["pivot"] != pivot or not np.array_equal(selected, part["labels"]):
                        raise RuntimeError("historical prices must cover the unresolved pivot labels")
                    lookup = np.full(k, np.inf)
                    lookup[selected] = part["prices"]
                    prices = np.minimum(prices, lookup[added])
                    priced["shell_history"] = part
            history_boxes = None
        shell_upper = float(prices.max())
        shell_boxes = 0
        if not closed(shell_upper, lower):
            hard = ~_within_gap(prices, lower, tolerance)
            remaining = added[hard]
            if not hard.all():
                priced.update(priced_labels=added[~hard].tolist(), priced_upper=float(prices[~hard].max()))
            shell = kept.copy()
            shell[pivot] = False
            shell[pivot, remaining] = True
            seed = x.copy()
            seed[pivot] = remaining[np.argmin(abs((remaining - x[pivot] + k // 2) % k - k // 2))]
            now = time.perf_counter()
            until = deadline
            if not final_pass and np.isfinite(deadline) and (i != pivot).any():
                until = min(deadline, now + max(3., min(15., (deadline-now)/3)))
            # Once many vertices have regained most of their grid, a single
            # shell relaxation can mix changes made at different stages.
            # Reserve one four-case check for a shell the direct fit leaves open.
            check_interactions = (price_interactions is not None and not interactions_attempted
                                  and deadline-now >= 29.
                                  and np.count_nonzero((kept & ~retained).sum(1) >= max(1, k//4)) >= 12)
            if check_interactions:
                until = min(until, now+6.5)
            if now < deadline:
                result = bound_shell(shell, seed, until, lower)
            else:
                result = dict(labels=seed, upper=shell_upper)
            candidate = np.asarray(result["labels"], dtype=int)
            if (candidate.shape != x.shape or np.any((candidate < 0) | (candidate >= k))
                    or not shell[nodes, candidate].all()):
                raise RuntimeError("shell solver returned an infeasible witness")
            lower_shell = score(candidate)
            if lower_shell > best_value:
                best_x, best_value = candidate, lower_shell
            prices[hard] = np.minimum(prices[hard], result["upper"])
            if "conditional_upper_bounds" in result:
                prices[hard] = np.minimum(prices[hard], result["conditional_upper_bounds"][pivot, remaining])
            open_here = ~_within_gap(prices, lower, tolerance)
            if check_interactions and open_here.any():
                interactions_attempted = True
                sub = kept.copy()
                sub[pivot] = False
                sub[pivot, added[open_here]] = True
                probe = candidate.copy()
                if not sub[pivot, probe[pivot]]:
                    probe[pivot] = added[open_here][0]
                cutoff = max(lower+1e-6, lower/(1-tolerance) if lower > 0 else lower)
                part = price_interactions(sub, probe, cutoff, min(deadline, now+36.))
                if part is not None:
                    selected = np.asarray(part["labels"])
                    if part["pivot"] != pivot or not np.array_equal(selected, np.flatnonzero(sub[pivot])):
                        raise RuntimeError("interaction prices must cover the unresolved shell labels")
                    lookup = np.full(k, np.inf)
                    lookup[selected] = part["prices"]
                    prices = np.minimum(prices, lookup[added])
                    priced["interaction_partition"] = dict(part, cutoff=cutoff, previous_choices=int(kept.sum()))
            candidate_upper = float(prices[added == candidate[pivot]].item())
            if candidate_upper < lower_shell - 1e-8:
                raise RuntimeError("shell upper bound below its witness")
            shell_boxes = result.get("boxes", 0)
            # A stronger witness can justify admissions only if its own label
            # enters the box. Distinct values at this pivot give disjoint shells.
            if lower_shell > lower and closed(candidate_upper, lower_shell):
                x, lower = candidate, lower_shell
                retry_at_end |= bool(open_trials)
            accepted = _within_gap(prices, lower, tolerance)
            if not accepted.all():
                open_labels = added[~accepted]
                pending_x = candidate.copy()
                if candidate[pivot] not in open_labels:
                    pending_x[pivot] = open_labels[0]
                pending_score = score(pending_x)
                if float(prices[added == pending_x[pivot]].item()) < pending_score - 1e-8:
                    raise RuntimeError("pending shell upper bound below its witness")
                if pending_score > best_value:
                    best_x, best_value = pending_x, pending_score
                saved = np.full(k, np.inf)
                saved[open_labels] = prices[~accepted]
                open_trials.append((pivot, kept.copy(), saved, pending_x, shell_boxes))
                deferred[pivot, open_labels] = True
                retry_at_end |= until < deadline
                # A remaining assignment either uses an untested outside choice,
                # or differs from the enlarged box only at this pivot. The latter
                # lies in the priced shell, where the other vertices were retained.
                untested = outside.copy()
                untested[pivot, added] = False
                shell_exterior = min(shell_exterior, max(float(caps[untested].max(initial=-np.inf)),
                                                        float(prices[~accepted].max())))
                if not accepted.any():
                    history.pop()  # Refresh the same box with its improved exterior and witness.
                    continue
            added = added[accepted]
            shell_upper = float(prices[accepted].max())
        kept[pivot, added] = True
        upper = max(upper, shell_upper, lower)
        step = dict(
            vertex=pivot, added=added.tolist(), shell_upper=shell_upper, shell_boxes=shell_boxes, **priced
        )
    final = history[-1]
    pending = None
    open_choices = np.zeros_like(kept)
    for pivot, scope, saved, candidate, boxes in reversed(open_trials):
        remain = ~kept[pivot] & np.isfinite(saved)
        open_choices[pivot] |= remain
        if pending is not None or not remain.any():
            continue
        prices = np.minimum(caps[pivot, remain], transferred(saved[remain], scope, pivot))
        cap = min(final["upper"], float(prices.max()))
        if final["outside_upper"] is not None:
            cap = min(cap, final["outside_upper"])
        pending_x = candidate.copy()
        if not remain[pending_x[pivot]]:
            pending_x[pivot] = np.flatnonzero(remain)[0]
        pending_score = score(pending_x)
        if cap < pending_score - 1e-8:
            raise RuntimeError("transferred shell bound below its witness")
        if pending_score > best_value:
            best_x, best_value = pending_x, pending_score
        pending = dict(vertex=pivot, added=np.flatnonzero(remain).tolist(), shell_upper=cap,
                       shell_score=pending_score, labels=pending_x.tolist(), shell_boxes=boxes)
    final.update(
        global_score=best_value,
        full_certified=closed(final["upper"], best_value),
        full_exact=bool(final["upper"] - best_value <= 1e-6),
    )
    return dict(
        labels=x,
        domains=kept,
        rounds=history,
        pending_shell=pending,
        deferred_choices=int(open_choices.sum()),
        vertex_batch=vertex_batch,
        exterior_batches=exterior_batches,
        best_feasible_labels=best_x,
        best_feasible_score=best_value,
    )


def price_from_retained(c, roots, domain, witness, vertex, added, replacements, target, deadline):
    """Use a previous compact multiplier to bound only this new disjoint shell."""
    from .retained import transfer_dual
    from .shell_transport import ShellTransport

    start = time.perf_counter()
    if not roots or domain.sum() > 2200 or deadline - start < 1:
        return None
    source, dual = max(roots, key=lambda pair: np.count_nonzero(domain & pair[0]))
    if not np.any(dual):
        return None
    if not np.array_equal(domain, source):
        dual = transfer_dual(source, dual, domain)
    checker = ShellTransport(c, domain, dual)
    queries = np.column_stack((np.full(len(added), vertex), added, replacements))
    return checker.bounds(queries, witness, target=target, deadline=min(deadline, start + 1.2))


def outside_caps(
    c, retained, x, native_upper, *, deadline, workers, device, early_target=None,
    score_allowance=0.0, require_global_target=False, survivor_deadline=None, relative_cut_trace=None,
    save_majorant=None, save_reference=None,
):
    """Price omitted labels by conditioning on a disjoint cover of pivot rotations."""
    from .displacement import fit_displacement
    from .fourier_gpu import fourier_bound_gpu
    from .reference import layout, _fit_duals
    from .reference_tables import ReferenceCorrection, reference_majorant

    n, _, k = c.shape
    start = time.perf_counter()
    budget = deadline - start
    fallback = np.full((n, k), native_upper, dtype=float)
    if budget < 2 or n < 4 or (early_target is not None and native_upper <= early_target):
        return fallback
    nodes = np.arange(n)
    score = c[nodes[:, None], nodes, (x[None] - x[:, None]) % k]
    value = labeling_score(c, x, score_allowance)
    target = value - 1e-6 if early_target is None else early_target
    rank = np.argsort(-(score + score.T).sum(1), kind="stable")
    order = np.r_[0, rank[rank != 0]]
    inverse = np.argsort(order)
    omitted = ~retained[order[1:]]

    def sufficient(prices):
        if early_target is None:
            return False
        if prices.max(1).min() <= early_target:
            return True
        return not require_global_target and np.all(prices[1:][omitted] <= early_target)

    def original_order(prices):
        # Any node's row maximum bounds the full problem, including every
        # event in every other row.
        return np.minimum(prices, prices.max(1).min())[inverse]

    def competitive(prices):
        if early_target is None:
            return prices >= value - 1e-6
        return prices > early_target

    # Permute vertices only. The released node-zero gauge remains fixed.
    c = c[order][:, order]
    x = x[order]
    root = fourier_bound_gpu(
        c,
        x,
        budget_s=max(0.0, min(7.0, 0.13 * budget)),
        workers=workers,
        device=device,
        upper_target=target,
    )
    root_upper = min(native_upper, root.upper_bound)
    if early_target is not None and root_upper <= early_target:
        return np.full((n, k), root_upper)
    c_majorant, offset, proposal = c, 0.0, root
    reference_features = None
    reference_direction = None
    def fit_reference(features, stages):
        nonlocal c_majorant, offset, proposal, root_upper, reference_features
        m = layout(c, root.probabilities, features)
        if not m["width"]:
            return
        stream = _fit_duals(c, root, m, deadline - 8, device, stages)
        try:
            for (y, z, prices, mass), _ in stream:
                projected = []
                try:
                    # The later pair split needs precisely the matrices used to
                    # construct this majorant, including their numerical projection.
                    coeff, shift = reference_majorant(
                        c, m["labels"], z, prices, mass, workers=workers, deadline=deadline - 3,
                        save_projection=projected.append,
                    )
                except TimeoutError:
                    break
                cand = fourier_bound_gpu(
                    coeff, x, budget_s=max(0.0, min(5.0, deadline - time.perf_counter() - 2)),
                    initial_dual=y, initial_probabilities=root.probabilities, workers=workers,
                    device=device, upper_target=target - shift,
                )
                if cand.upper_bound + shift < root_upper:
                    c_majorant, offset, proposal = coeff, shift, cand
                    root_upper = cand.upper_bound + shift
                    reference_features = (m["labels"], projected[0]) if projected else None
                if early_target is not None and root_upper <= early_target:
                    break
        finally:
            stream.close()

    if deadline - time.perf_counter() > 25:
        features = min(8, max(4, k // 16))
        reference_seconds = min(66.0, 0.3 * budget)
        if early_target is not None and root_upper > 1.08 * early_target:
            reference_seconds = min(reference_seconds, 16.0)
        stages = [reference_seconds]
        if early_target is not None and root_upper <= 1.08 * early_target and reference_seconds > 16:
            stages = [6.0, 10.0, reference_seconds - 16.0]
        fit_reference(features, stages)
        if (early_target is not None and survivor_deadline is not None and
                early_target < root_upper <= 1.015 * early_target):
            deadline = max(deadline, survivor_deadline)
        if (early_target is not None and early_target < root_upper <= 1.01 * early_target
                and features < min(8, k) and deadline - time.perf_counter() > 45):
            # Add neighboring difference features when the first star relaxation
            # is just above the requested cutoff. Each proposal is checked anew.
            fit_reference(min(8, k, features + 2), [12.0, 24.0])
        if early_target is not None and root_upper <= early_target:
            return np.full((n, k), root_upper)
        if (early_target is not None and reference_features is not None
                and root_upper <= 1.015 * early_target and deadline - time.perf_counter() > 12):
            correction = ReferenceCorrection(n, k, *reference_features, project=False)
            base, shift = c_majorant, offset
            warm = proposal
            u = correction.moment(warm.probabilities)
            for scale in (.5, 1.0, 1.0, 1.0):
                if deadline - time.perf_counter() < 6:
                    break
                f, b = correction.apply(base, shift, scale * u)
                warm = fourier_bound_gpu(
                    f, x, budget_s=min(6.0, deadline - time.perf_counter() - 3), workers=workers,
                    device=device, upper_target=target - b, initial_dual=warm.dual,
                    initial_probabilities=warm.probabilities,
                )
                if warm.upper_bound + b < root_upper:
                    c_majorant, offset, proposal = f, b, warm
                    root_upper = warm.upper_bound + b
                    reference_direction = scale * u
                if root_upper <= early_target:
                    return np.full((n, k), root_upper)
                u = .65 * u + .35 * correction.moment(warm.probabilities)
    if save_majorant is not None:
        save_majorant(order, c_majorant, offset, proposal)
    if save_reference is not None and reference_features is not None:
        save_reference(*reference_features, reference_direction)
    from .conditional_labels import label_caps

    # Explicitly carry the upper bound on assignments removed in earlier
    # passes. Conditional proofs on the surviving box then apply globally.
    with ThreadPoolExecutor(workers) as pricing:
        mapper = pricing.map if workers > 1 else map

        def propagate(caps):
            active = np.ones((n, k), bool)
            active[0] = False
            active[0, 0] = True
            for _ in range(4):
                if time.perf_counter() > deadline - 2:
                    break
                lifted = label_caps(c_majorant, proposal.dual, map_fn=mapper, domains=active) + offset
                pruned = (~active).copy()
                pruned[0] = False
                retired = float(caps[pruned].max()) if pruned.any() else -np.inf
                caps = np.minimum(caps, np.maximum(lifted, retired))
                if sufficient(caps):
                    break
                next_active = active & competitive(caps)
                next_active[0] = active[0]
                if not next_active.any(1).all() or np.array_equal(active, next_active):
                    break
                active = next_active
            return caps

        cheap = propagate(np.full((n, k), root_upper))
    if sufficient(cheap):
        return original_order(cheap)
    if early_target is not None and root_upper <= 1.015 * early_target and deadline - time.perf_counter() > 12:
        from .event_tangents import price_events

        active = competitive(cheap)
        active[0] = False
        active[0, 0] = True
        candidates = active.copy()
        candidates[0] = False
        if not require_global_target:
            candidates[1:] &= omitted
        if candidates.any() and active.any(1).all():
            trial = price_events(
                c_majorant, proposal.dual, proposal.probabilities, active, candidates, early_target - offset,
                min(deadline - 4, time.perf_counter() + 16), device,
            )
            gone = ~active
            gone[0] = False
            retired = float(cheap[gone].max()) if gone.any() else -np.inf
            cheap = np.minimum(cheap, np.maximum(retired, trial + offset))
            if sufficient(cheap):
                return original_order(cheap)
            promoted = retained[order].copy()
            promoted[1:] |= competitive(cheap[1:])
            if not require_global_target and promoted.sum() <= 2600 and promoted.sum() < n * k * .6:
                return original_order(cheap)
    if (early_target is not None and root_upper <= 1.005 * early_target
            and deadline - time.perf_counter() > 32):
        from .event_tangents import price_relative_cuts

        trace = []
        cheap = price_relative_cuts(
            c_majorant, offset, proposal, x, cheap, early_target,
            min(deadline-2, time.perf_counter()+110), device, workers, retained=retained[order], trace=trace,
        )
        if relative_cut_trace is not None:
            relative_cut_trace.extend(dict(row, pivot=int(order[row["pivot"]])) for row in trace)
        if sufficient(cheap):
            return original_order(cheap)
    if early_target is not None and root_upper <= 1.015 * early_target and deadline - time.perf_counter() > 9:
        from .conditional_labels import pivot_tangent_caps

        active = competitive(cheap)
        active[0] = False
        active[0, 0] = True
        pivot = int(active[1:].sum(1).argmin()) + 1
        if active.any(1).all():
            trial = pivot_tangent_caps(c_majorant, proposal.dual, active, pivot,
                                       deadline=min(deadline - 3, time.perf_counter() + 3.5),
                                       target=early_target - offset)
            gone = ~active
            gone[0] = False
            retired = float(cheap[gone].max()) if gone.any() else -np.inf
            cheap = np.minimum(cheap, np.maximum(retired, trial + offset))
            if sufficient(cheap):
                return original_order(cheap)
    if (
        early_target is not None
        and omitted.any()
        and root_upper > 1.08 * early_target
        and np.all(cheap[1:][omitted] >= value - 1e-6)
    ):
        # Initially loose prices with no strict exclusions get a short probe.
        # Unfinished slices inherit the checked upper bound. The remaining
        # time goes to certifying larger retained boxes.
        deadline = min(deadline, time.perf_counter() + 16.0)
    pivot = order[1]
    groups = []
    for band in _groups(np.ones(k, bool), x[1]):
        for part in (band[~retained[pivot, band]], band[retained[pivot, band]]):
            if part.size:
                groups.append(part)
    with ThreadPoolExecutor(workers) as pool:
        remaining = len(groups)
        slice_deadline = deadline
        if early_target is not None and root_upper <= 1.015 * early_target:
            # First price the pivot slices, then fit one dual directly on the
            # surviving labels. Both parts carry a bound for unfinished work.
            slice_deadline -= 0.45 * max(0.0, deadline - time.perf_counter())

        def evaluate(group):
            nonlocal remaining
            time_left = slice_deadline - time.perf_counter()
            allocation = min(12.0, (time_left - 0.6) / remaining)
            remaining -= 1
            if allocation < 1.2:
                return None
            dom = np.ones((n, k), bool)
            dom[0] = False
            dom[0, 0] = True
            dom[1] = False
            dom[1, group] = True
            checked, _, _ = fit_displacement(
                c_majorant,
                dom,
                proposal.dual,
                proposal.probabilities,
                time.perf_counter() + allocation - 0.45,
                1.5,
                target - offset,
                device,
                pool.map if workers > 1 else map,
                price_labels=True,
            )
            return checked

        slices = conditional_caps(c_majorant, offset, np.arange(n), groups, evaluate, root_upper)
        combined = np.minimum(cheap, slices)
        if early_target is not None and not sufficient(combined):
            active = competitive(combined)
            active[0] = False
            active[0, 0] = True
            gone = ~active
            gone[0] = False
            remaining_s = deadline - time.perf_counter()
            if gone.any() and active.any(1).all() and remaining_s > 4:
                pivot = int(active[1:].sum(1).argmin()) + 1
                perm = np.r_[0, pivot, np.flatnonzero((nodes != pivot) & (nodes != 0))]
                result, _, _ = fit_displacement(
                    c_majorant[perm][:, perm], active[perm], proposal.dual[perm][:, perm],
                    proposal.probabilities[perm][:, perm], time.perf_counter() + min(36.0, remaining_s - 1.2),
                    1.5, target - offset, device, pool.map if workers > 1 else map, price_labels=True,
                )
                whole, piv, body = result
                restricted = np.full_like(combined, -np.inf)
                restricted[0, 0] = whole
                restricted[pivot, active[pivot]] = piv
                restricted[perm[2:]] = body
                retired = float(combined[gone].max())
                combined = np.minimum(combined, np.maximum(retired, np.minimum(whole, restricted) + offset))
        # If a prefix already excludes some labels strictly, all optima lie
        # in a smaller box. Price later omitted labels in that box. Carry
        # the largest removed cap to cover every assignment outside it.
        close_root = early_target is not None and root_upper <= 1.015 * early_target
        for p in range(2, n):
            remaining_s = deadline - time.perf_counter() - (5.0 if close_root else 0.0)
            if remaining_s < 3 or sufficient(combined):
                break
            active = competitive(combined)
            active[0] = False
            active[0, 0] = True
            gone = ~active
            gone[0] = False
            if not gone.any() or not active.any(1).all():
                break
            ambiguous = np.flatnonzero(active[p] & ~retained[order[p]])
            if not len(ambiguous):
                continue
            retired = float(combined[gone].max())
            perm = np.r_[0, p, np.arange(1, n)[np.arange(1, n) != p]]
            dom = active[perm].copy()
            dom[1] = False
            dom[1, ambiguous] = True
            allocation = min(6.0, remaining_s - 1.0)
            result, _, _ = fit_displacement(
                c_majorant[perm][:, perm],
                dom,
                proposal.dual[perm][:, perm],
                proposal.probabilities[perm][:, perm],
                time.perf_counter() + allocation - 0.6,
                1.5,
                target - offset,
                device,
                pool.map if workers > 1 else map,
            )
            combined[p, ambiguous] = np.minimum(
                combined[p, ambiguous], np.maximum(retired, result[1] + offset)
            )
        if close_root and not sufficient(combined) and deadline - time.perf_counter() > 1.0:
            from .event_tangents import price_partition

            active = competitive(combined)
            active[0] = False
            active[0, 0] = True
            removed = ~active
            removed[0] = False
            if removed.any() and active.any(1).all():
                part = price_partition(c_majorant, proposal.dual, proposal.probabilities, active,
                                       early_target-offset, deadline-.5, device)
                combined = np.minimum(combined, np.maximum(combined[removed].max(), part+offset))
        return original_order(combined)


def admit_witness(
    c, kept, labels, upper, candidate, *, tolerance, deadline, bound_box, score_allowance=0.0
):
    """Certify the Cartesian enlargement needed to admit a better feasible witness."""
    nodes = np.arange(len(kept))
    candidate = np.asarray(candidate, dtype=int)
    if (
        candidate.shape != labels.shape
        or np.any((candidate < 0) | (candidate >= kept.shape[1]))
        or candidate[0] != 0
    ):
        raise ValueError("invalid proposed exterior witness")
    lower = labeling_score(c, labels, score_allowance)
    proposed = labeling_score(c, candidate, score_allowance)
    missing = np.flatnonzero(~kept[nodes, candidate])
    info = dict(
        score=proposed,
        missing_nodes=missing.tolist(),
        missing_labels=candidate[missing].tolist(),
        labels=candidate.tolist(),
        original_box_provably_suboptimal=bool(proposed > upper + 1e-6),
        accepted=False,
    )
    if proposed <= lower + 1e-9:
        return kept, labels, upper, info
    if len(missing) == 0:
        info["accepted"] = True
        return kept, candidate, upper, info
    expanded = kept.copy()
    expanded[missing, candidate[missing]] = True
    if time.perf_counter() < deadline:
        result = bound_box(expanded, candidate, deadline)
        improved = np.asarray(result["labels"], dtype=int)
        if not expanded[nodes, improved].all():
            raise RuntimeError("expanded solver returned an infeasible witness")
        score = labeling_score(c, improved, score_allowance)
        value = float(result["upper"])
        if score < proposed - 1e-8 or value < score - 1e-8:
            raise RuntimeError("invalid witness enlargement bounds")
        info.update(expanded_score=score, expanded_upper=value, expanded_boxes=result.get("boxes", 0))
        if value - score <= 1e-6 or score >= (1 - tolerance) * value:
            info["accepted"] = True
            return expanded, improved, value, info
    return kept, labels, upper, info


def admit_priced_box(c, kept, witness, inside_upper, trial, proof, global_caps, tolerance, score_allowance=0.):
    """Admit choices priced on the whole trial product, including all cross combinations."""
    nodes = np.arange(len(c))
    candidate = np.asarray(proof["labels"], dtype=int)
    if (np.any(kept & ~trial) or candidate.shape != witness.shape
            or np.any((candidate < 0) | (candidate >= trial.shape[1])) or not trial[nodes, candidate].all()):
        raise ValueError("invalid trial enlargement or witness")
    prices = np.minimum(proof["conditional_upper_bounds"], proof["upper"])
    lower = labeling_score(c, witness, score_allowance)
    value = labeling_score(c, candidate, score_allowance)
    candidate_prices = prices[nodes, candidate]
    if np.any(candidate_prices < value - 1e-8):
        raise RuntimeError("conditional trial bound below its witness")
    missing = ~kept[nodes, candidate]
    if value > lower and _within_gap(candidate_prices[missing], value, tolerance).all():
        witness, lower = candidate, value
    added = trial & ~kept & _within_gap(prices, lower, tolerance)
    expanded = kept | added
    # An assignment in the enlargement belongs to the previous box or uses
    # at least one added choice. Inside the trial every such price is valid.
    upper = min(proof["upper"], max(inside_upper, float(prices[added].max(initial=-np.inf))))
    if upper < lower - 1e-8:
        raise RuntimeError("enlarged box upper bound below its witness")
    # Outside the enlargement, either a vertex leaves the trial altogether,
    # or every vertex is in the trial and one uses an unadmitted choice.
    outside = max(float(global_caps[1:][~trial[1:]].max(initial=-np.inf)),
                  float(prices[trial & ~expanded].max(initial=-np.inf)))
    return expanded, witness, max(lower, upper), outside


def price_vertex_batch(c, kept, trial, witness, inside_upper, cutoff, deadline, device, *, exterior=False):
    """Price new choices on the joint trial, optionally enforcing at least one escape."""
    import torch
    from .retained import RetainedBox

    added = trial & ~kept
    if np.any(kept & ~trial) or not added.any() or added[0].any():
        raise ValueError("expected an enlargement in the same physical gauge")
    # Leave time for a checked dense CPU bound at this size.
    if deadline - time.perf_counter() < .25 + 2.4*(trial.sum()/1500.)**3:
        return None
    seed = witness
    if exterior:
        from .layers import PositiveEscapeBox

        model = PositiveEscapeBox(c, trial, kept)
        scores = incident_label_scores(c, witness)
        gains = scores-scores[np.arange(len(c)), witness, None]
        v, a = np.unravel_index(np.where(added, gains, -np.inf).argmax(), added.shape)
        seed = witness.copy()
        seed[v] = a
        fit_seed = model.lift_labels(seed)
        bonus = 0.
    else:
        lower = labeling_score(c, witness)
        bonus = .2 * max(0., cutoff - lower)
        tilted = np.asarray(c, dtype=np.float64).copy()
        tilted[0][added] = np.nextafter(tilted[0][added] + bonus, np.inf)
        model = RetainedBox(tilted, trial)
        fit_seed = seed
    # The exterior Fourier fit uses TF32. Restoring FP32 accuracy here
    # resolves conditional prices near the one-percent cutoff.
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        fit = model.fit(fit_seed, deadline=deadline, target=np.nextafter(cutoff+bonus, -np.inf),
                        device=device, max_iterations=1500 if exterior else 800)
    finally:
        torch.set_float32_matmul_precision(precision)
    # For r new coordinates the tilted score is at least F(x) + r*bonus.
    # One subtraction is valid for every assignment that uses a new choice.
    prices = np.minimum(fit.conditional[:len(c)], fit.upper)
    if exterior:
        # Old choices occur both inside and outside the proven box. A new
        # choice can occur only in the positive-count part of the trial.
        prices[kept] = np.maximum(prices[kept], inside_upper)
        return dict(labels=seed, upper=max(inside_upper, fit.upper), conditional_upper_bounds=prices,
                    exterior_upper=fit.upper)
    prices[added] = np.nextafter(prices[added] - bonus, np.inf)
    upper = min(fit.upper, max(inside_upper, float(prices[added].max())))
    return dict(labels=witness, upper=upper, conditional_upper_bounds=prices, bonus=bonus)


def progressive_bound(
    c,
    labels,
    native_upper,
    *,
    budget_s,
    device="cuda",
    workers=8,
    relative_gap_tolerance=0.01,
    strict=False,
    batch=None,
    retained_only=False,
    score_allowance=0.0,
    propose=None,
    polish_retained=None,
    save_omitted_proof=None,
):
    """Return the retained proof, disjoint shell proofs, and a full-domain cover."""
    start = time.perf_counter()
    import torch
    from threadpoolctl import threadpool_limits

    kept = icm_domains(c, labels)
    shell_batch = c.shape[2] if batch is None else batch
    # The final dense CPU check can outlast a GPU iteration. Allow for its
    # cubic dependence on the number of retained choices in larger instances.
    check_reserve = min(6., 2. + 2.*(kept.sum()/1000.)**3)
    deadline = start + budget_s - min(check_reserve, .02*budget_s)
    precision = torch.get_float32_matmul_precision()
    primary_root = []
    recent_shell = []

    def remember_primary(domain, dual):
        primary_root[:] = [(domain, dual)]

    def remember_shell(domain, dual):
        recent_shell[:] = [(domain, dual)]

    with threadpool_limits(limits=max(1, min(workers, 6)), user_api="blas"), torch.no_grad():
        try:
            with ThreadPoolExecutor(max_workers=1) as primal:
                job = None
                seconds = min(6.0, 0.03 * max(0.0, deadline - time.perf_counter()))
                if polish_retained is not None and kept.sum() > 6 * len(kept) and seconds >= 0.25:
                    job = primal.submit(polish_retained, kept, labels, seconds)
                first = certify_retained(
                    c,
                    kept,
                    labels,
                    deadline=deadline,
                    device=device,
                    tolerance=relative_gap_tolerance,
                    score_allowance=score_allowance,
                    inherited_upper=native_upper,
                    save_root=None if retained_only else remember_primary,
                    extra_witness=job,
                )
            first["upper"] = min(first["upper"], float(native_upper))
            first["certified"] = bool(
                first["upper"] - first["score"] <= 1e-6
                or first["score"] >= (1 - relative_gap_tolerance) * first["upper"]
            )
            first["completed_s"] = time.perf_counter() - start
            if retained_only:
                return dict(initial=first, initial_domains=kept, wall_s=time.perf_counter() - start)
            x = first["labels"]
            current = kept
            current_upper = first["upper"]
            admission = None
            global_candidate = x
            full_already_closed = (
                native_upper - first["score"] <= 1e-6
                or first["score"] >= (1 - relative_gap_tolerance) * native_upper
            )
            if (
                propose is not None
                and first["certified"]
                and (strict or not full_already_closed)
                and time.perf_counter() < deadline - 0.2
            ):
                # The released domains were formed and certified before using
                # this full-grid primal. A proposal by itself excludes no label.
                candidate = propose(x, min(1.0, max(0.0, deadline - time.perf_counter())))

                def check_enlargement(domain, witness, until):
                    return certify_retained(
                        c,
                        domain,
                        witness,
                        deadline=until,
                        device=device,
                        tolerance=relative_gap_tolerance,
                        score_allowance=score_allowance,
                        inherited_upper=native_upper,
                        previous_roots=primary_root,
                        save_root=remember_primary,
                        covered=[(kept, first["upper"])],
                    )

                # A witness above the whole first box proves that its missing
                # labels matter. Prioritize certifying their joint enlargement.
                fraction = (
                    0.75 if labeling_score(c, candidate, score_allowance) > current_upper else 0.45
                )
                current, x, current_upper, admission = admit_witness(
                    c,
                    kept,
                    x,
                    current_upper,
                    candidate,
                    tolerance=relative_gap_tolerance,
                    deadline=time.perf_counter() + fraction * max(0.0, deadline - time.perf_counter()),
                    bound_box=check_enlargement,
                    score_allowance=score_allowance,
                )
                if labeling_score(c, candidate) > labeling_score(c, x):
                    global_candidate = candidate
                else:
                    global_candidate = x
            caps = np.full(kept.shape, native_upper, dtype=float)
            priced_admission = None
            ranked_admission = None
            relative_cuts = []
            pair = None
            if (
                first["certified"]
                and (strict or not full_already_closed)
                and time.perf_counter() < deadline
            ):
                torch.set_float32_matmul_precision("high")
                remainder = deadline - time.perf_counter()
                saved, references = [], []
                value = labeling_score(c, global_candidate, score_allowance)
                cutoff = max(value+1e-6, value/(1-relative_gap_tolerance))
                with threadpool_limits(limits=1, user_api="blas"):
                    caps = outside_caps(
                        c,
                        current,
                        x,
                        native_upper,
                        deadline=time.perf_counter() + (0.84 if strict else 0.65) * remainder,
                        workers=workers,
                        device=device,
                        early_target=np.nextafter(value-1e-6, -np.inf) if strict else cutoff,
                        score_allowance=score_allowance,
                        survivor_deadline=deadline - min(12.0, .1 * remainder),
                        relative_cut_trace=relative_cuts,
                        save_majorant=lambda *args: saved.append(args),
                        save_reference=lambda *args: references.append(args),
                    )
                remaining = deadline-time.perf_counter()
                if saved and remaining > 65. and caps.max(1).min() > cutoff:
                    from .split import pair_box_upper, price_reference_pair

                    # Every assignment has one of these physical differences,
                    # including assignments using any number of omitted labels.
                    _, _, shift, proposal = saved[-1]
                    near = 0 < proposal.upper_bound+shift-cutoff <= .025*max(1., abs(cutoff))
                    pair_seconds = min(120., .72*remaining) if near else min(55., .40*remaining)
                    pair = price_reference_pair(saved[-1], references[-1] if references else None,
                                                x, cutoff, pair_seconds, device, workers, original=c)
                    if pair is not None:
                        prices = np.asarray(pair["upper_bounds"])
                        caps = np.minimum(caps, prices.max())
                        a, b = pair["vertices"]
                        if a == 0:
                            caps[b] = np.minimum(caps[b], prices)
                        elif b == 0:
                            caps[a] = np.minimum(caps[a], prices[-np.arange(len(prices)) % len(prices)])
                if not strict:
                    promoted = current.copy()
                    promoted[1:] |= caps[1:] > value / (1 - relative_gap_tolerance)
                    count = int(promoted.sum() - current.sum())
                    if (count and promoted.sum() <= 2600 and promoted.sum() < len(c) * c.shape[2] * .6
                            and deadline - time.perf_counter() > 5):
                        proof = certify_retained(
                            c, promoted, x, deadline=deadline, device=device, tolerance=relative_gap_tolerance,
                            external_score=value, score_allowance=score_allowance, previous_roots=primary_root,
                            save_root=remember_primary, inherited_upper=float(caps[1:].max(1).min()),
                            covered=[(current, current_upper)],
                        )
                        outside = ~promoted[1:]
                        full = max(proof["upper"], float(caps[1:][outside].max(initial=-np.inf)))
                        caps = np.minimum(caps, full)
                        if proof["score"] > value:
                            global_candidate = proof["labels"]
                        if proof["certified"]:
                            current, x, current_upper = promoted, proof["labels"], proof["upper"]
                        priced_admission = dict(added_choices=count, upper=proof["upper"], score=proof["score"],
                                                accepted=proof["certified"], boxes=proof["boxes"])
            pricing_s = time.perf_counter() - start - first["completed_s"]
            now = time.perf_counter()
            global_score = labeling_score(c, global_candidate, score_allowance)
            outside_price = caps[1:][~current[1:]].max(initial=-np.inf)
            fusion = None
            peak_pricing = None
            conflicts = []
            if (first["certified"] and deadline-now >= 35. and 2 <= len(c) <= 128 and c.shape[2] <= 64
                    and outside_price*(1-relative_gap_tolerance) > 1.08*max(1., global_score)):
                from .rotated_fusions import (
                    certify_fusions, count_price_ties, covered_count, exterior_pattern, fusion_cover_upper,
                )

                g = np.asarray(global_candidate)
                h = exterior_pattern(c, g, current, caps, pair)
                cutoff = max(global_score+1e-6, global_score/(1-relative_gap_tolerance))
                prior = float(caps.max(1).min())
                if pair is not None:
                    prior = min(prior, max(pair["upper_bounds"]))
                with threadpool_limits(limits=1, user_api="blas"):
                    regions, candidate, visits = certify_fusions(
                        c, g, h, cutoff, deadline=now+min(8., .12*(deadline-now)))
                from .fusion_escapes import certify_one_exception

                expansion_start = time.perf_counter()
                expanded = certify_one_exception(
                    c,g,h,regions,cutoff,deadline=expansion_start+min(20.,.35*(deadline-expansion_start)),
                    workers=workers)
                conflict_start = time.perf_counter()
                if deadline-conflict_start>=35. and len(c)>=8:
                    from .omitted_conflicts import price_omitted_conflicts
                    with threadpool_limits(limits=1,user_api="blas"):
                        conflicts = price_omitted_conflicts(
                            c,g,h,kept,global_score,cutoff,conflict_start+min(22.,.15*(deadline-conflict_start)),
                            device,workers,save_proof=save_omitted_proof)
                conflict_seconds = time.perf_counter()-conflict_start
                full, unresolved = fusion_cover_upper(
                    caps, g, h, regions, current, current_upper, prior, pair=pair,
                    expanded=expanded["phase_upper"],conflicts=conflicts,deadline=min(deadline,time.perf_counter()+.8))
                ties = count_price_ties(caps, prior, pair)
                size = covered_count(g, h, c.shape[2], np.ones_like(regions, dtype=bool))
                fusion = dict(guide=g.tolist(), other=h.tolist(), cutoff=cutoff, reference_score=global_score,
                              phase_upper=regions.tolist(), certified_cells=int((regions <= cutoff).sum()),
                              strict_cells=int((regions < global_score).sum()), checked_nodes=visits,
                              certified_assignments=covered_count(g, h, c.shape[2], regions <= cutoff),
                              price_ties=ties, initial_product_size=int(np.prod(current.sum(1), dtype=object)),
                              peak_label_masks=[sum(1 << int(a) for a in np.flatnonzero(row >= prior))
                                                for row in caps],
                              previous_upper=prior, full_upper=full, kept_upper=float(current_upper),
                              wall_s=time.perf_counter()-now)
                expanded["remaining_price_ties_lower"] = max(0,ties-expanded["union_size_upper"]-
                                                              fusion["initial_product_size"])
                fusion["one_exception"] = expanded
                if conflicts:
                    from .omitted_windows import domain_multiplier

                    fusion["omitted_conflicts"] = conflicts
                    fusion["omitted_conflicts_s"] = conflict_seconds
                    # Even counting all 64 branches of each conditional table
                    # and ignoring overlaps leaves this many peak-price ties.
                    fusion["remaining_after_conflicts_lower"] = max(0, expanded["remaining_price_ties_lower"]-
                        sum(domain_multiplier(row)*c.shape[2]**(len(c)-len(row["anchors"])) for row in conflicts))
                if size is not None:
                    fusion["remaining_price_ties_lower"] = max(0, ties-size-fusion["initial_product_size"])
                if unresolved is not None:
                    fusion["remaining_labels"] = unresolved.tolist()
                    fusion["remaining_score"] = labeling_score(c, unresolved, score_allowance)
                if full < prior:
                    fusion["input_prices"] = [[float(a) if np.isfinite(a) else None for a in row] for row in caps]
                    fusion["input_domains"] = [np.flatnonzero(row).tolist() for row in current]
                    caps = np.minimum(caps, full)
                candidate_score = labeling_score(c, candidate, score_allowance)
                if candidate_score > global_score:
                    global_candidate, global_score = candidate, candidate_score
                now = time.perf_counter()
                outside_price = caps[1:][~current[1:]].max(initial=-np.inf)
                if (pair is not None and str(device).startswith("cuda") and c.shape[2] >= 4
                        and size is not None and ties > size+fusion["initial_product_size"]
                        and outside_price*(1-relative_gap_tolerance) > 1.08*max(1., global_score)
                        and deadline-now >= 65.):
                    from .sibling_cuts import price_peak_rotations

                    phases, checks = price_peak_rotations(
                        c, global_candidate, pair, now+min(77., .49*(deadline-now)), device, workers)
                    if checks:
                        peak_pricing = dict(vertices=pair["vertices"], groups=checks,
                                            upper_bounds=phases.tolist(), full_upper=float(phases.max()))
                        a, b = pair["vertices"]
                        caps = np.minimum(caps, phases.max())
                        if a == 0:
                            caps[b] = np.minimum(caps[b], phases)
                        elif b == 0:
                            caps[a] = np.minimum(caps[a], phases[-np.arange(len(phases)) % len(phases)])
                    now = time.perf_counter()
                    outside_price = caps[1:][~current[1:]].max(initial=-np.inf)
            if (first["certified"] and deadline-now >= 12. and current.sum()+2*len(c) <= 2400
                    and not _within_gap(outside_price, global_score, relative_gap_tolerance)):
                nodes = np.arange(len(c))
                trial = current.copy()
                trial[nodes, global_candidate] = True
                group_price = None
                used = 0
                # The three pair tables have a quadratic memory cost in the
                # number of substitutions per group. Use the joint score to
                # choose additions when individual prices leave a wide gap.
                group_size = (len(c)+1)//3
                if (len(c) >= 7 and c.shape[2] >= 3 and (group_size*c.shape[2])**2 <= 5_000_000
                        and deadline-now >= 25. and
                        outside_price*(1-relative_gap_tolerance) > 1.08*max(1., global_score)):
                    from .group_exits import balanced_groups, lift_template, price_group_exits

                    _, lifted, _, _, _ = lift_template(c, current, global_candidate)
                    template = lifted[1:]
                    candidates, group_price = price_group_exits(
                        c, current, template, balanced_groups(len(c), 3), global_candidate, 128,
                        deadline=now+min(6., .14*(deadline-now)))
                    for candidate in candidates:
                        new_choices = np.count_nonzero(~trial[nodes, candidate])
                        if not new_choices:
                            continue
                        if trial.sum()+new_choices > 2400:
                            break
                        trial[nodes, candidate] = True
                        used += 1
                    group_price.update(guide_labels=global_candidate.tolist(),
                                       template_domains=[np.flatnonzero(row).tolist() for row in template],
                                       proposals=used, strictly_below_witness=bool(
                                           group_price["upper"] is None or group_price["upper"] < global_score))
                if not used:
                    trial |= leading_omitted(c, current, global_candidate, 1, skip_guide=True)
                if np.any(trial & ~current):
                    seed = global_candidate
                    until = min(deadline-4., now + max(8., min(15., .35*(deadline-now))))
                    if polish_retained is not None:
                        polished = np.asarray(polish_retained(trial, seed, min(.35, (until-now)*.05)))
                        if labeling_score(c, polished, score_allowance) > global_score:
                            seed = polished
                    proof = certify_retained(c, trial, seed, deadline=until, device=device,
                                             tolerance=relative_gap_tolerance, score_allowance=score_allowance,
                                             save_root=remember_shell,
                                             covered=[(current, current_upper)], return_conditional=True)
                    old = current
                    current, x, current_upper, outside = admit_priced_box(
                        c, old, x, current_upper, trial, proof, caps, relative_gap_tolerance, score_allowance)
                    full = max(current_upper, outside)
                    caps = np.minimum(caps, full)
                    if proof["score"] > global_score:
                        global_candidate = proof["labels"]
                    ranked_admission = dict(proposed=int((trial & ~old).sum()), added=int((current & ~old).sum()),
                                            trial_upper=proof["upper"], inside_upper=current_upper,
                                            outside_upper=outside if np.isfinite(outside) else None,
                                            boxes=proof["boxes"], wall_s=time.perf_counter()-now)
                    if group_price is not None:
                        ranked_admission["group_pricing"] = group_price

            def bound_shell(domain, witness, until, threshold):
                inherited = float(np.where(domain[1:], caps[1:], -np.inf).max(1).min())
                if conflicts:
                    from .omitted_conflicts import conflict_box_upper
                    inherited = min(inherited,conflict_box_upper(conflicts,domain))
                if peak_pricing is not None:
                    from .sibling_cuts import rotation_tree_box_upper
                    inherited = min(inherited, rotation_tree_box_upper(peak_pricing, domain))
                elif pair is not None:
                    inherited = min(inherited, pair_box_upper(pair, domain))
                return certify_retained(
                    c,
                    domain,
                    witness,
                    deadline=until,
                    device=device,
                    tolerance=relative_gap_tolerance,
                    external_score=threshold,
                    score_allowance=score_allowance,
                    previous_roots=primary_root + recent_shell,
                    save_root=remember_shell,
                    inherited_upper=inherited,
                    return_conditional=True,
                )

            def bound_vertices(old, trial, witness, upper, cutoff, until):
                return price_vertex_batch(c, old, trial, witness, upper, cutoff, until, device)

            def bound_exterior(old, trial, witness, upper, cutoff, until):
                return price_vertex_batch(c, old, trial, witness, upper, cutoff, until, device, exterior=True)

            def full_precision(fn, *args, **kwargs):
                prior_precision = torch.get_float32_matmul_precision()
                try:
                    torch.set_float32_matmul_precision("highest")
                    return fn(*args, **kwargs)
                finally:
                    torch.set_float32_matmul_precision(prior_precision)

            def bound_interactions(domain, witness, cutoff, until):
                from .layers import price_restored_interactions

                return full_precision(price_restored_interactions, c, domain, kept, witness, cutoff, until, device)

            def bound_corners(previous, domain, trial, witness, upper, cutoff, fallback, until):
                from .layers import price_admission_corners

                return full_precision(price_admission_corners, c, previous, domain, trial, witness, upper, cutoff,
                                      fallback, until, device, roots=recent_shell)

            def bound_history(boxes, pivot, labels, witness, cutoff, until):
                from .layers import price_shell_history

                return full_precision(price_shell_history, c, boxes, pivot, labels, witness, cutoff, until, device)

            result = expand_shells(
                c,
                current,
                x,
                min(current_upper, float(caps[1:].max(axis=1).min())),
                caps,
                deadline=deadline,
                tolerance=relative_gap_tolerance,
                strict=strict,
                batch=shell_batch,
                bound_shell=bound_shell,
                score_allowance=score_allowance,
                global_witness=global_candidate,
                outside_bound=(lambda _: ranked_admission["outside_upper"]) if ranked_admission else None,
                safe_repairs=first["certified"],
                price_shell=lambda *args: price_from_retained(c, primary_root + recent_shell, *args),
                price_batch=bound_vertices if batch is None else None,
                price_exterior=bound_exterior if batch is None else None,
                price_interactions=bound_interactions if batch is None and str(device).startswith("cuda") else None,
                price_corners=bound_corners if batch is None and str(device).startswith("cuda") else None,
                price_history=bound_history if batch is None and str(device).startswith("cuda") else None,
            )
            final = result["rounds"][-1]
            caps = np.minimum(caps, final["upper"])
            if final["outside_upper"] is not None:
                # A global assignment using any still omitted label is in the
                # final exterior, even if other vertices also use omitted labels.
                outside = ~result["domains"]
                outside[0] = False
                caps[outside] = np.minimum(caps[outside], final["outside_upper"])
        finally:
            torch.set_float32_matmul_precision(precision)
    return dict(
        **result,
        initial=first,
        witness_admission=admission,
        priced_admission=priced_admission,
        ranked_admission=ranked_admission,
        rotated_fusions=fusion,
        peak_rotation_pricing=peak_pricing,
        relative_pair=pair,
        initial_domains=kept,
        conditional_upper_bounds=caps,
        relative_cuts=relative_cuts,
        wall_s=time.perf_counter() - start,
        pricing_s=pricing_s,
        termination=_termination(result, first, strict),
    )


def _termination(result, initial, strict):
    final = result["rounds"][-1]
    if final["strict_pruning_proved"]:
        return "strict_pruning"
    if final["all_labels_readmitted"]:
        return "all_labels_readmitted"
    if final["complete_coverage"]:
        return "complete_coverage"
    if final["full_certified"] and not strict:
        return "tolerance"
    if not initial["certified"]:
        return "initial_retained_open"
    if result["pending_shell"] is not None or not final["retained_certified"]:
        return "shell_open"
    return "time_limit"
