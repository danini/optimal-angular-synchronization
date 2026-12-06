"""Peak-rotation conditioning and Fourier sibling tangents."""
import time

import numpy as np


def rotation_group_problem(c, pair, phases):
    """Upper coefficient table when the second anchor has a rotation in phases."""
    n, _, k = c.shape
    a, b = pair
    phases = np.asarray(phases, dtype=np.intp)
    if a == b or not len(phases) or np.any((phases < 0) | (phases >= k)):
        raise ValueError("invalid group of anchor rotations")
    body = np.delete(np.arange(n), sorted(pair))
    order = np.r_[a, body]
    bins = np.arange(k)
    sub = c[order][:, order].copy()
    # With a as gauge, both directions incident to b are unary in the
    # neighbor's label. Each maximum runs over every rotation in the group.
    field = np.nextafter(c[b, body] + c[body, b][:, -bins % k], np.inf)
    envelope = field[:, (bins[None] - phases[:, None]) % k].max(1)
    sub[0, 1:] = np.nextafter(sub[0, 1:] + envelope, np.inf)
    edge = np.nextafter(c[a, b, phases] + c[b, a, -phases % k], np.inf).max()
    loops = np.nextafter(c[a, a, 0] + c[b, b, 0], np.inf)
    sub[0, 0, 0] = np.nextafter(loops + edge, np.inf)
    return sub, order


def price_peak_rotations(c, guide, pair, deadline, device, workers):
    """Reprice the most expensive physical rotations, retaining every untested branch."""
    from .reference import reference_bound

    bins = np.asarray(pair["upper_bounds"], dtype=float).copy()
    vertices = pair["vertices"]
    records, attempted = [], set()
    while deadline - time.perf_counter() >= 24.:
        peak = int(np.argmax(bins))
        if peak in attempted:
            break
        k = len(bins)
        # Adjacent angular bins often set the next-highest price as well.
        neighbor = max(((peak - 1) % k, (peak + 1) % k), key=lambda d: bins[d])
        phases = [peak]
        if not records and k >= 3 and neighbor != peak and bins[neighbor] >= np.partition(bins, -3)[-3]:
            phases.append(neighbor)
        now = time.perf_counter()
        seconds = min(37., deadline - now - .8)
        sub, order = rotation_group_problem(c, vertices, phases)
        x = (guide[order] - guide[order[0]]) % k
        run = reference_bound(sub, x, budget_s=seconds, device=device, workers=workers,
                              reference_seconds=.22 * seconds, relative_gap_tolerance=0.)
        price = float(np.nextafter(run.upper_bounds.max(), np.inf))
        before = float(bins.max())
        bins[phases] = np.minimum(bins[phases], price)
        record = dict(phases=phases, upper=price, before=before, after=float(bins.max()),
                      seconds=time.perf_counter() - now)
        if run.anchors is not None:
            record["conditional_pair"] = dict(vertices=order[list(run.anchors)].tolist(),
                                              upper_bounds=np.nextafter(run.upper_bounds, np.inf).tolist())
        records.append(record)
        if len(phases) == 1 or bins[peak] < before:
            attempted.update(phases)
    return bins, records


def rotation_tree_box_upper(pricing, domain):
    """Retain conditional prices at both measured pairs on a restricted product."""
    from .split import pair_box_upper

    a, b = pricing["vertices"]
    upper = np.asarray(pricing["upper_bounds"], dtype=float).copy()
    for record in pricing["groups"]:
        if "conditional_pair" in record:
            bound = pair_box_upper(record["conditional_pair"], domain)
            phases = record["phases"]
            upper[phases] = np.minimum(upper[phases], bound)
    first, second = np.flatnonzero(domain[a]), np.flatnonzero(domain[b])
    return float(upper[(second[None] - first[:, None]) % len(upper)].max(initial=-np.inf))


def fourier_sibling_caps(sub, constant, unary, dual, guard, deadline, *, iterations=120, target=-np.inf,
                         completed=None):
    """Price all sibling rotations with the Fourier dual of one contracted problem.

    Only the rewards at the fixed anchor change between siblings. Keep the
    Fourier multiplier on the free vertices and maximize their anchored unary
    rewards jointly across frequencies. A tangent at any array of phase means
    bounds every physical labeling, even if optimization stops immediately.
    """
    n, _, k = sub.shape
    m = n - 1
    bins = np.arange(k)
    residual = sub[1:, 1:] - dual[1:, 1:]
    pairs = residual + residual.transpose(1, 0, 2)[:, :, -bins % k]
    body = np.trace(residual[:, :, 0]) + np.triu(pairs.max(2), 1).sum()
    fields = sub[0, 1:] + sub[1:, 0][:, -bins % k] + unary
    # Node-major layout lets each frequency multiply all sibling phase means.
    fields = fields.transpose(1, 2, 0)
    h = np.fft.rfft(dual[1:, 1:], axis=2, norm="ortho").transpose(2, 0, 1)
    h = (h + h.conj().transpose(0, 2, 1)) * .5
    # At DC the phase vector is exactly the all-ones vector.
    offsets = sub[0, 0, 0] + constant + body + h[0].real.sum() / np.sqrt(k)
    h[0] = 0.
    eps = np.finfo(float).eps
    spectral_guard = 256 * eps * m * (1 + np.linalg.norm(h, axis=(1, 2)))
    try:
        spectrum = np.linalg.eigvalsh(h)
        low, high = spectrum[:, 0], spectrum[:, -1]
    except np.linalg.LinAlgError:
        high = np.abs(h).sum(2).max(1)
        low = -high
    tau = high + spectral_guard
    tau[0] = 0.
    weight = np.full(len(h), 2 / np.sqrt(k))
    weight[0] = 0.
    if k % 2 == 0:
        weight[-1] *= .5
    offsets = offsets + m * (weight @ tau)
    q = -h
    i = np.arange(m)
    q[:, i, i] += tau[:, None]
    # For each h the negative term is -v'*Q_h*v. Its tangent at z has
    # constant z'*Q_h*z and linear term -2 Re(v'*Q_h*z).
    lipschitz = 2 * np.sqrt(k) * float((tau - low + spectral_guard).max())
    step = 1 / max(1e-12, lipschitz)
    mass = 1 + np.abs(sub).sum() + np.abs(dual).sum() + np.abs(fields).max() * m + np.abs(offsets).max()
    qnorm = m * (weight @ np.abs(q).sum(2).max(1))
    denominator = np.arange(1, k + 1)[None, :, None]
    p = np.full_like(fields, 1 / k)
    z = p
    best = np.full(len(constant), np.inf)
    for it in range(iterations + 1):
        phase = np.fft.rfft(z, axis=1).conj().transpose(1, 0, 2)
        product = q @ phase
        slope = fields - 2 * np.fft.irfft(product.conj(), n=k, axis=0, norm="ortho").transpose(1, 0, 2)
        if it % 8 == 0 or it == iterations or time.perf_counter() >= deadline:
            quadratic = weight @ (phase.conj() * product).real.sum(1)
            allowance = guard + 2048 * eps * (n + k + 1) * (mass + qnorm * (1 + np.abs(phase).max()) ** 2)
            best = np.minimum(best, np.nextafter(offsets + quadratic + slope.max(1).sum(0) + allowance, np.inf))
            if best.max() <= target or it == iterations or time.perf_counter() >= deadline:
                if completed is not None:
                    completed.append(it)
                break
        proposal = z + step * slope
        sorted_p = np.sort(proposal, axis=1)[:, ::-1]
        level = ((sorted_p.cumsum(1) - 1) / denominator).max(1, keepdims=True)
        trial = np.maximum(proposal - level, 0.)
        z, p = trial + it / (it + 3) * (trial - p), trial
    return best
