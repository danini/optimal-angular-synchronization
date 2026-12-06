"""Prove one-coordinate repairs uniformly over a Cartesian neighbor domain."""

import time

import numpy as np


def _incident_tables(c, domain, node):
    n, k = domain.shape
    tables = []
    magnitude = 0.0
    for j in range(n):
        if node == j or not (np.any(c[node, j]) or np.any(c[j, node])):
            continue
        other = np.flatnonzero(domain[j])
        diff = (other[None] - np.arange(k)[:, None]) % k
        tables.append(c[node, j, diff] + c[j, node, -diff % k])
        magnitude += abs(c[node, j]).max() + abs(c[j, node]).max()
    return tables, 128 * np.finfo(float).eps * n * (1 + magnitude)


def repair_bounds(c, domain, node, added, score_allowance=0.0):
    """For each new label, bound its score gain over a specific retained replacement."""
    retained = np.flatnonzero(domain[node])
    tables, guard = _incident_tables(c, domain, node)
    gains = np.zeros((len(added), len(retained)))
    for rewards in tables:
        gains += (rewards[added, None, :] - rewards[None, retained, :]).max(2)
    choices = gains.argmin(1)
    # One score may have been rounded upwards in the coefficient table.
    guard += score_allowance
    return gains[np.arange(len(added)), choices] + guard, retained[choices]


def adaptive_repair_bounds(
    c, domain, node, added, initial, target, deadline, score_allowance=0.0, state_limit=2048
):
    """Bound the gain when the retained replacement can depend on all neighbor labels."""
    retained = np.flatnonzero(domain[node])
    tables, guard = _incident_tables(c, domain, node)
    guard += score_allowance
    bounds = np.array(initial, dtype=float)
    for idx in np.flatnonzero(bounds > target):
        if time.perf_counter() >= deadline:
            break
        a = added[idx]
        factors = [(w[a] - w[retained]).T for w in tables]
        # A concrete context already beating the cutoff makes this repair
        # unhelpful. Skipping it preserves the previous checked upper bound.
        context = sum((f[f.mean(1).argmax()] for f in factors), np.zeros(len(retained)))
        if context.min() >= target:
            continue
        fixed = np.zeros(len(retained))
        choices = []
        for f in factors:
            vectors = np.unique(f, axis=0)
            dominated = (vectors[:, None] <= vectors).all(2) & (vectors[:, None] < vectors).any(2)
            maximal = vectors[~dominated.any(1)]
            if len(maximal) == 1:
                fixed += maximal[0]
            else:
                choices.append(maximal)
        states = np.zeros((1, len(retained)))
        for options in sorted(choices, key=len):
            if len(states) * len(options) <= state_limit:
                states = (states[:, None] + options).reshape(-1, len(retained))
            else:
                # Independent maxima for this neighbor bound every completion.
                fixed += options.max(0)
        checked = (states + fixed).min(1).max()
        bounds[idx] = min(bounds[idx], checked + guard)
    return bounds


def admit_dominated(c, domain, deadline, score_allowance=0.0, universe=None):
    """Enlarge the box using changes that preserve all of its exact optimizers."""
    kept = domain.copy()
    if universe is None:
        universe = np.ones_like(kept)
        universe[0] = kept[0]
    steps = []
    for node in range(1, len(kept)):
        if time.perf_counter() >= deadline:
            break
        added = np.flatnonzero(universe[node] & ~kept[node])
        if not len(added):
            continue
        delta, replacement = repair_bounds(c, kept, node, added, score_allowance)
        safe = delta < -1.0e-6
        if safe.any():
            kept[node, added[safe]] = True
            steps.append(
                dict(
                    vertex=node,
                    added=added[safe].tolist(),
                    replacements=replacement[safe].tolist(),
                    max_gain=float(delta[safe].max()),
                )
            )
    return kept, steps
