"""Price every node label from one Fourier dual with a fixed gauge."""

import numpy as np
import time


def pivot_tangent_caps(c, dual, domains, pivot, *, deadline, target=-np.inf, iterations=144):
    """Price all surviving labels with a common physical label across Fourier frequencies."""
    n, _, k = c.shape
    bins = np.arange(k)
    if (domains.dtype != np.bool_ or domains.shape != (n, k) or not domains.any(1).all()
            or domains[0].sum() != 1 or not domains[0, 0] or not 0 < pivot < n):
        raise ValueError("expected nonempty domains, a fixed gauge and a distinct pivot")
    angles = np.flatnonzero(domains[pivot])
    columns = np.arange(len(angles))
    body = np.flatnonzero((np.arange(n) != 0) & (np.arange(n) != pivot))
    residual = c - dual
    w = residual + residual.transpose(1, 0, 2)[:, :, -bins % k]
    pair_max = w[np.ix_(body, body, bins)].max(2)
    base = np.triu(pair_max, 1).sum() + np.trace(residual[:, :, 0]) + w[0, pivot, angles]
    differences = (bins[:, None] - angles) % k
    linear = w[0, :, :, None] + w[pivot, :, differences].transpose(2, 0, 1)
    linear[[0, pivot]] = 0

    h = np.fft.rfft(dual, axis=2, norm="ortho").transpose(2, 0, 1)
    h = (h + h.conj().transpose(0, 2, 1)) * 0.5
    try:
        spectrum = np.linalg.eigvalsh(h)
        low, high = spectrum[:, 0], spectrum[:, -1]
    except np.linalg.LinAlgError:
        high = abs(h).sum(2).max(1)
        low = -high
    eps = np.finfo(float).eps
    tau = high + 256 * eps * n * (1 + np.linalg.norm(h, axis=(1, 2)))
    weights = np.full(len(h), 2.0 / np.sqrt(k))
    weights[0] *= 0.5
    if k % 2 == 0:
        weights[-1] *= 0.5
    base += n * (tau @ weights)
    q = -h
    idx = np.arange(n)
    q[:, idx, idx] += tau[:, None]
    norm = n * (weights @ abs(q).sum(2).max(1))
    step = 0.5 / max(1e-8, np.sqrt(k) * (tau - low).max())
    magnitude = 1 + abs(c).sum() + abs(dual).sum() + abs(base).max()
    best = np.full((len(body), k, len(angles)), np.inf)
    pivot_caps = np.full(len(angles), np.inf)

    def project(p):
        allowed = domains[:, :, None]
        ordered = np.sort(np.where(allowed, p, -np.inf), axis=1)[:, ::-1]
        level = (ordered.cumsum(1) - 1) / np.arange(1, k + 1)[None, :, None]
        result = np.where(allowed, np.maximum(p - level.max(1, keepdims=True), 0), 0)
        result[pivot] = 0
        result[pivot, angles, columns] = 1
        return result

    p = project(np.zeros_like(linear))
    z = p.copy()
    for it in range(iterations + 1):
        # With Z=0 the initial check gives the original spectral bound with
        # the residual conditioned on the pivot. Every later Z is valid too.
        zhat = np.zeros((len(h), n, len(angles)), complex) if it == 0 else np.fft.rfft(
            z, axis=1
        ).conj().transpose(1, 0, 2)
        qz = q @ zhat
        slope = linear - 2 * np.fft.irfft(qz.conj(), axis=0, n=k, norm="ortho").transpose(1, 0, 2)
        if it in (0, 5, 12, 24) or it % 12 == 0 or it == iterations:
            guard = 2048 * eps * (n + k + 1) * (magnitude + norm * (1 + abs(zhat).max())**2)
            unary = np.where(domains[body, :, None], slope[body], -np.inf)
            peaks = unary.max(1)
            quadratic = ((zhat.conj() * qz).real.sum(1) * weights[:, None]).sum(0)
            value = base + quadratic + slope[0, 0] + slope[pivot, angles, columns] + peaks.sum(0) + guard
            pivot_caps = np.minimum(pivot_caps, value)
            best = np.minimum(best, value + unary - peaks[:, None] + guard)
            if pivot_caps.max() <= target:
                break
        if time.perf_counter() >= deadline or it == iterations:
            break
        if it:
            trial = project(z + step * slope)
            z, p = trial + (it / (it + 3)) * (trial - p), trial
    caps = np.full(domains.shape, -np.inf)
    caps[0, 0] = pivot_caps.max()
    caps[pivot, angles] = pivot_caps
    caps[body] = best.max(2)
    return np.minimum(caps, caps.max(1).min())


def spectral_pairs(matrix, frequency, grid):
    """Bound the phase quadratic with v[0]=1 and v[i] fixed at every grid angle."""
    n = len(matrix)
    eps = np.finfo(float).eps
    matrix = (matrix + matrix.conj().T) * 0.5
    eig, Q = np.linalg.eigh(matrix)
    scale = 1 + np.linalg.norm(matrix, "fro")
    residual = np.linalg.norm(matrix @ Q - Q * eig, "fro") + 128 * eps * n * scale
    orth = np.linalg.norm(Q.conj().T @ Q - np.eye(n), "fro") + 128 * eps * n
    if orth >= 0.5:
        return np.full((n - 1, grid), n * scale)
    error = residual / np.sqrt(1 - orth)
    bound = np.full((n - 1, grid), n * (eig[-1] + error))
    phase = np.exp(2j * np.pi * frequency * np.arange(grid) / grid)
    for multiplier in (1e-5, 1e-4, 0.001, 0.004, 0.016, 0.064, 0.25, 1.0):
        delta = max(32 * error, multiplier * scale / np.sqrt(n))
        tau = eig[-1] + delta
        mu = tau - eig[-1] - error
        if mu <= 0:
            continue
        inv = 1 / (tau - eig)
        # For G=Q diag(inv) Q*, ||I-(tau I-H)G|| <= orth +
        # residual*||Q||*max(inv). A scalar inflation therefore makes the
        # two-by-two block of G an upper bound on the true inverse block.
        infl = (orth + residual * np.sqrt(1 + orth) * inv.max()) / mu + 128 * eps * n * (1 + inv.max())
        diag = (np.abs(Q) ** 2) @ inv + infl
        col = Q[1:] @ (Q[0].conj() * inv)
        a = diag[0]
        b = diag[1:, None]
        v = col[:, None]
        det = a * b - abs(v) ** 2
        safe = det > 64 * eps * (1 + a * b)
        denom = np.where(safe, det, 1.0)
        u0 = np.where(safe, (b - v.conj() * phase) / denom, 0.0)
        ui = np.where(safe, (a * phase - v) / denom, 0.0)
        # Any proposed vector u gives a lower bound on w*G^{-1}w via
        # 2 Re(u*w)-u*Gu. Inverting the 2x2 matrix only proposes u.
        loss = 2 * (u0.conj() + ui.conj() * phase).real - (
            a * abs(u0) ** 2 + b * abs(ui) ** 2 + 2 * (ui.conj() * v * u0).real
        )
        guard = (
            512 * eps * (1 + n + grid) * (1 + n * abs(tau) + (1 + a + b) * (1 + abs(u0) + abs(ui)) ** 2)
        )
        bound = np.minimum(bound, n * tau - loss + guard)
    return bound


def label_caps(c, dual, *, map_fn=map, domains=None):
    """Bound all scores with x[0]=0, x[i]=a, optionally inside a Cartesian box."""
    c = np.asarray(c, float)
    dual = np.asarray(dual, float)
    if (
        c.ndim != 3
        or c.shape[0] != c.shape[1]
        or c.shape != dual.shape
        or not all(np.isfinite(v).all() for v in (c, dual))
    ):
        raise ValueError("invalid finite Fourier coefficient or dual tables")
    n, _, k = c.shape
    if domains is None:
        domains = np.ones((n, k), bool)
        domains[0] = False
        domains[0, 0] = True
    if (
        domains.shape != (n, k)
        or not domains.any(1).all()
        or domains[0].sum() != 1
        or not domains[0, 0]
    ):
        raise ValueError("invalid domains in the fixed gauge")
    bins = np.arange(k)
    r = c - dual
    w = r + r.transpose(1, 0, 2)[:, :, -bins % k]
    maximum = w.max(2)
    np.fill_diagonal(maximum, 0)
    # If both endpoints have restrictions, use their actual possible differences.
    limited = np.flatnonzero(~domains.all(1))
    for pos, i in enumerate(limited):
        ids = np.flatnonzero(domains[i])
        for j in limited[pos + 1 :]:
            js = np.flatnonzero(domains[j])
            maximum[i, j] = maximum[j, i] = w[i, j, (js[None] - ids[:, None]) % k].max()
    base = np.triu(maximum[1:, 1:], 1).sum() + np.trace(r[:, :, 0])
    local = np.empty((n - 1, k))
    difference = (bins[None] - bins[:, None]) % k
    for i in range(1, n):
        # For each ordinary j, combine (0,j) and (i,j) before maximizing b=x[j].
        nearby = w[0, :, None, :] + w[i, :, difference].transpose(2, 0, 1)
        owned = np.where(domains[:, None, :], nearby, -np.inf).max(-1)
        owned[[0, i]] = 0
        local[i - 1] = base - maximum[i, 1:].sum() + w[0, i] + owned.sum(0)
    transform = np.fft.rfft(dual, axis=-1, norm="ortho").transpose(2, 0, 1)

    def one(h):
        mul = 1 if h == 0 or 2 * h == k else 2
        return mul / np.sqrt(k) * spectral_pairs(transform[h], h, k)

    for term in map_fn(one, range(len(transform))):
        local += term
    local += 1024 * np.finfo(float).eps * (n + k + 1) * (1 + abs(c).sum() + abs(dual).sum())
    local = np.where(domains[1:], local, -np.inf)
    upper = float(local.max(1).min())
    out = np.full((n, k), -np.inf)
    out[0, 0] = upper
    out[1:] = np.minimum(upper, local)
    return out
