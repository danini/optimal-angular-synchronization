"""Bound every relative rotation at a branch using full-frequency Gram matrices.

Fix x[0] = 0 and append rho * 1[x[1] = d] to the phase vector for each
permitted d. Every labeling has squared norm N + rho² at each frequency.
The optimization proposes multipliers. CPU support functions check their
bounds globally, at each displacement d, and at each other vertex label.
"""

import time

import numpy as np
import torch

from .fourier_gpu import _polynomial_psd_projection


def pair_masks(domains, left, right):
    """The exact set of possible differences for each pair of vertex domains."""
    k = domains.shape[1]
    masks = np.ones((len(left), k), dtype=bool)
    restricted = ~domains.all(axis=1)
    for edge in np.flatnonzero(restricted[left] & restricted[right]):
        a = np.flatnonzero(domains[left[edge]])
        b = np.flatnonzero(domains[right[edge]])
        masks[edge] = False
        masks[edge, (b[None, :] - a[:, None]) % k] = True
    return masks


def _eigen(matrices, map_fn):
    if map_fn is map or len(matrices) < 8 or matrices.shape[1] < 64:
        return np.linalg.eigh(matrices)
    systems = list(map_fn(np.linalg.eigh, matrices))
    return np.stack([v for v, _ in systems]), np.stack([q for _, q in systems])


def weights(k):
    """Multiplicity of each real-FFT block in the full Fourier sum."""
    m = np.full(k // 2 + 1, 2.0)
    m[0] = 1.0
    if k % 2 == 0:
        m[-1] = 1.0
    return m


def decoded(z, n, k, ds, rho):
    z = (z + z.conj().transpose(0, 2, 1)) * 0.5
    y = np.fft.irfft(z[:, :n, :n], n=k, axis=0, norm="ortho").transpose(1, 2, 0)
    cross = 2 * rho * np.fft.irfft(z[:, :n, n:].conj(), n=k, axis=0, norm="ortho").transpose(1, 2, 0)
    s = np.arange(len(ds))
    mult = weights(k)
    event = rho**2 * (mult @ z[:, n + s, n + s].real) / np.sqrt(k) + cross[0, :, 0] + cross[1, s, ds]
    cross = cross[2:]
    return y, event, cross, z


def spherical(z, n, k, ds, rho, map_fn):
    """Bound the spectral contribution separately for each displacement."""
    nf = len(z)
    m = n - 2
    h = np.arange(nf)
    s = np.arange(len(ds))
    bs = z[:, 2:n, 2:n]
    phase = np.exp(2j * np.pi * h[:, None] * ds[None] / k)
    cols = z[:, 2:n, 0, None] + z[:, 2:n, 1, None] * phase[:, None] + rho * z[:, 2:n, n:]
    # Evaluate the fixed-fixed part of the form in the actual branch.
    fixed = (
        z[:, 0, 0, None].real
        + z[:, 1, 1, None].real
        + rho**2 * z[:, n + s, n + s].real
        + 2 * (z[:, 0, 1, None] * phase + rho * z[:, 0, n:] + rho * phase.conj() * z[:, 1, n:]).real
    )
    vals, vec = _eigen(bs, map_fn)
    weights_sq = abs(vec.conj().transpose(0, 2, 1) @ cols) ** 2
    eps = np.finfo(float).eps
    guard = 256 * eps * (1 + m) * (1 + np.linalg.norm(bs, axis=(1, 2)))
    low = np.broadcast_to((vals[:, -1] + guard + 1.0e-9)[:, None], phase.shape).copy()
    high = low + np.linalg.norm(cols, axis=1) / np.sqrt(m) + 1.0e-9
    for _ in range(31):
        mid = 0.5 * (low + high)
        den = mid[:, None] - vals[:, :, None]
        excess = (weights_sq / np.square(den)).sum(1) > m
        low = np.where(excess, mid, low)
        high = np.where(excess, high, mid)
    tau = high
    r = vec @ ((vec.conj().transpose(0, 2, 1) @ cols) / (tau[:, None] - vals[:, :, None]))
    product = tau[:, None] * r - bs @ r
    # For any translation r and tau above the checked top eigenvalue,
    # complete the square and use |v_i| = 1 on the linear residual.
    cap = m * tau + fixed + (r.conj() * product).sum(1).real + 2 * abs(cols - product).sum(1)
    bound_scale = (1 + abs(z).sum((1, 2))[:, None] + abs(tau)) * np.square(
        1 + np.linalg.norm(r, axis=1) + np.sqrt(m)
    )
    cap += 1024 * eps * (1 + n + k + len(ds)) * bound_scale
    return weights(k) @ cap / np.sqrt(k)


def displacement_bounds(c, domain, z, mu, rho, *, map_fn=map, pricing_target=None):
    """Return a box bound, the conditional bounds on x[1], and on x[2:]."""
    z = np.asarray(z, dtype=np.complex128)
    mu = np.asarray(mu, dtype=np.float64)
    n, _, k = c.shape
    if not domain.any(1).all() or not domain[0, 0] or domain[0].sum() != 1:
        raise ValueError("invalid gauge or domains")
    ds = np.flatnonzero(domain[1])
    s = len(ds)
    bins = np.arange(k)
    if (
        z.shape != (k // 2 + 1, n + s, n + s)
        or mu.shape != (n - 2, 3, k)
        or any(not np.isfinite(v).all() for v in (c, z, mu))
    ):
        raise ValueError("invalid displacement-partition certificate")
    y, event, cross, z = decoded(z, n, k, ds, rho)
    e, j = np.triu_indices(n, 1)
    index = np.zeros((n, n), int)
    index[e, j] = np.arange(len(e))
    i = np.arange(2, n)
    edges = index[0, i], index[1, i]
    b01 = index[0, 1]
    w = c - y
    v = w[e, j] + w[j, e][:, (-bins) % k]
    v[b01, ds] -= event
    v[b01] += mu[:, 0].sum(0)
    v[edges[0]] += mu[:, 1]
    v[edges[1]] += mu[:, 2]
    delta = (bins[None] - ds[:, None]) % k
    joint = -cross - mu[:, 0, ds, None] - mu[:, 1, None, :] - mu[:, 2, delta]
    mask = pair_masks(domain, e, j)
    local = np.where(mask, v, -np.inf).max(1)
    residual = np.where(domain[2:, None, :], joint, -np.inf).reshape(n - 2, -1).max(1)
    eig = _eigen(z, map_fn)[0][:, -1]
    m = weights(k)
    norm = n + rho**2
    constant = float(np.trace(w[:, :, 0]) + norm / np.sqrt(k) * (m @ eig))
    mag = (
        1
        + abs(c).sum()
        + abs(y).sum()
        + abs(mu).sum()
        + abs(cross).sum()
        + abs(z).sum()
        + abs(constant)
    )
    guard = 1024 * np.finfo(float).eps * (n + s + k + 1) * mag
    upper = float(constant + local.sum() + residual.sum() + guard)
    # Joint support conditioned on a reference difference. The spectral
    # support still covers each separate assignment in this slice.
    cand = v[edges[0]][:, None, :] + v[edges[1]][:, delta] + joint
    cand = np.where(domain[2:, None, :], cand, -np.inf)
    maxima = cand.max(2)
    remaining = local[e >= 2].sum() + np.trace(w[:, :, 0])
    spectral = np.minimum(spherical(z, n, k, ds, rho, map_fn), norm / np.sqrt(k) * (m @ eig) + guard)
    caps = spectral + remaining + v[b01, ds] + maxima.sum(0) + guard
    conditional = caps[None,:,None] - maxima[:,:,None] + cand
    if pricing_target is not None:
        # Only slices still capable of beating the witness need additional
        # pricing. All the other slices keep their previous valid bounds.
        active=np.flatnonzero(caps>=pricing_target)
        if len(active):
            from .pivot_prices import body_spectral
            sh=body_spectral(z,n,k,ds,rho,active)
            conditional[:,active]+=np.minimum(0.,sh-spectral[None,active,None])
            shift=(bins[None]-bins[:,None])%k
            for pos in active:
                unary=cand[:,pos]
                for ii in range(2,n):
                    neighbors=np.arange(2,n)
                    neighbors=neighbors[neighbors!=ii]
                    if not len(neighbors):
                        continue
                    idx=index[np.minimum(ii,neighbors),np.maximum(ii,neighbors)]
                    tables=np.where((neighbors>ii)[:,None],v[idx],v[idx][:,(-bins)%k])
                    joint=(tables[:,shift]+unary[neighbors-2,None,:]).max(2)
                    delta=(joint-maxima[neighbors-2,pos,None]-local[idx,None]).sum(0)
                    conditional[ii-2,pos]+=np.minimum(0.,delta+guard)
    body = conditional.max(1) + guard
    return (
        min(upper, float(caps.max())),
        np.minimum(upper, caps + guard),
        np.where(domain[2:], np.minimum(upper, body), -np.inf),
    )


def gram(p, q, n, k, ds, rho):
    device = p.device
    e, j = torch.triu_indices(n, n, offset=1, device=device)
    bins = torch.arange(k, device=device)
    dtype = torch.complex64 if p.dtype == torch.float32 else torch.complex128
    y = p.new_zeros((n, n, k))
    y[e, j] = p
    y[j, e] = p[:, (-bins) % k]
    nodes = torch.arange(n, device=device)
    y[nodes, nodes, 0] = 1
    body = torch.fft.rfft(y, dim=-1, norm="ortho").permute(2, 0, 1)
    phases = torch.exp(
        2j * torch.pi * torch.arange(k // 2 + 1, device=device)[:, None].to(p.dtype) * ds[None] / k
    ).to(dtype)
    s = len(ds)
    idx = torch.arange(s, device=device)
    b = p[0, ds] / np.sqrt(k)
    out = torch.zeros((len(body), n + s, n + s), device=device, dtype=dtype)
    out[:, :n, :n] = body
    out[:, 0, n:] = rho * b
    out[:, 1, n:] = rho * b * phases
    out[:, 2:n, n:] = rho * torch.fft.rfft(q, dim=-1, norm="ortho").conj().permute(2, 0, 1)
    out[:, n:, :n] = out[:, :n, n:].mH
    out[:, n + idx, n + idx] = rho**2 * b.to(dtype)
    return out


def raw_terms(z, n, k, ds, rho, m):
    y = torch.fft.irfft(z[:, :n, :n].permute(1, 2, 0), n=k, dim=-1, norm="ortho")
    cross = 2 * rho * torch.fft.irfft(z[:, :n, n:].conj().permute(1, 2, 0), n=k, dim=-1, norm="ortho")
    s = torch.arange(len(ds), device=z.device)
    event = (
        rho**2 * (z[:, n + s, n + s].real * m[:, None]).sum(0) / np.sqrt(k)
        + cross[0, :, 0]
        + cross[1, s, ds]
    )
    return y, event, cross[2:]


def fit_displacement(c, domain, y0, p0, deadline, rho, target, device, map_fn, *,
                     price_labels=False, save_dual=None):
    """Fit a triangle for each ordinary vertex and check the full Gram support."""
    n, _, k = c.shape
    e, j = np.triu_indices(n, 1)
    bins = np.arange(k)
    idx = np.zeros((n, n), int)
    idx[e, j] = np.arange(len(e))
    nodes = np.arange(2, n)
    ds = np.flatnonzero(domain[1])
    s = len(ds)
    mask_np = pair_masks(domain, e, j)
    real = torch.float32 if device.startswith("cuda") else torch.float64
    com = torch.complex64 if real == torch.float32 else torch.complex128
    fl = lambda v: torch.as_tensor(v, device=device, dtype=real)
    ix = lambda v: torch.as_tensor(v, device=device, dtype=torch.long)
    mask = torch.as_tensor(mask_np, device=device)
    valid = torch.as_tensor(domain[2:, None, :], device=device)
    zz = np.zeros((k // 2 + 1, n + s, n + s), dtype=np.complex128)
    zz[:, :n, :n] = np.fft.rfft(y0, axis=-1, norm="ortho").transpose(2, 0, 1)
    mm = np.zeros((n - 2, 3, k))
    z = torch.as_tensor(zz, device=device, dtype=com)
    mu = fl(mm)
    raw = np.maximum(p0[e, j], 1.0e-12) * mask_np
    raw /= raw.sum(1, keepdims=True)
    p = fl(raw)
    v = ix(ds)
    rev = ix((-bins) % k)
    delta = ix((bins[None] - ds[:, None]) % k)
    aa, bb = ix(idx[0, nodes]), ix(idx[1, nodes])
    ii, jj = ix(e), ix(j)
    q = (p[0, v][None, :, None] * p[aa, None, :] * p[bb][:, delta]).clamp_min(1.0e-30) * valid
    q /= q.sum((1, 2), keepdim=True)
    prev_p = p
    prev_q = q
    rounds = 0
    mh = fl(weights(k))
    pair = fl(c[e, j] + c[j, e][:, (-bins) % k])
    shift = ix((ds[:, None] + bins[None]) % k)
    ss = ix(np.arange(s))[:, None]
    srow = 0.83 / np.sqrt(k * (n - 2))
    scol = 0.70 / np.sqrt(s)
    pstep = np.full(len(e), 0.58)
    pstep[idx[0, nodes]] = pstep[idx[1, nodes]] = 0.73 / (1.5 + scol)
    pstep[0] = 0.74 / (2.0 + rho**4 + 4 * rho**2 + srow * (n - 2))
    tp = fl(pstep)[:, None]
    tq = 0.78 / (1.4 * rho**2 + srow * k + 2 * scol * s)
    den = fl(np.arange(1, k + 1))

    def simplex(v, mask, fast=False):
        value = torch.where(mask, v, -torch.inf)
        if fast:
            hi = value.amax(-1, keepdim=True)
            cut = torch.maximum(
                hi - 1.0,
                (torch.where(mask, v, 0.0).sum(-1, keepdim=True) - 1)
                / mask.sum(-1, keepdim=True).clamp_min(1),
            )
            for _ in range(7):
                active = value > cut
                cut = (torch.where(active, value, 0.0).sum(-1, keepdim=True) - 1) / active.sum(
                    -1, keepdim=True
                ).clamp_min(1)
        else:
            order = value.sort(-1, descending=True).values
            level = (order.cumsum(-1) - 1) / den
            cut = level.gather(-1, (order > level).sum(-1, keepdim=True).clamp_min(1) - 1)
        return (value - cut).clamp_min(0)

    validq = valid.expand(-1, s, -1).reshape(n - 2, s * k)
    # Keep the warm start at the precision actually proposed to Torch.
    best_z = z.cpu().numpy().copy()
    best = displacement_bounds(c, domain, best_z, mm, rho, map_fn=map_fn)
    best_mu = mm
    checkpoints = (42, 88, 156, 255, 390, 555, 800, 1100)
    while best[0] > target and time.perf_counter() < deadline:
        pb, qb = 2 * p - prev_p, 2 * q - prev_q
        G = gram(pb, qb, n, k, v, rho)
        trial = z + 0.72 * G
        z = -_polynomial_psd_projection(-0.5 * (trial + trial.mH), 22, torch)
        mu[:, 0, v] += srow * (qb.sum(2) - pb[0, v][None])
        mu[:, 1] += scol * (qb.sum(1) - pb[aa])
        mu[:, 2] += scol * (qb[:, ss, shift].sum(1) - pb[bb])
        y, ev, cross = raw_terms(z, n, k, v, rho, mh)
        gp = (pair - y[ii, jj] - y[jj, ii][:, rev]).contiguous()
        gp[0] += mu[:, 0].sum(0)
        gp[0, v] -= ev
        gp[aa] += mu[:, 1]
        gp[bb] += mu[:, 2]
        gq = -cross - mu[:, 0, v, None] - mu[:, 1, None, :] - mu[:, 2, delta]
        prev_p, p = p, simplex(p + tp * gp, mask)
        prev_q, q = q, simplex((q + tq * gq).reshape(n - 2, -1), validq, True).reshape_as(q)
        rounds += 1
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        if rounds in checkpoints or rounds % 700 == 0 or time.perf_counter() >= deadline:
            proposal = z.cpu().numpy()
            caps = displacement_bounds(c, domain, proposal, mu.cpu().numpy(), rho, map_fn=map_fn)
            if caps[0] < best[0]:
                best, best_z = caps, proposal.copy()
                if price_labels or save_dual is not None:
                    best_mu = mu.cpu().numpy().copy()
    if price_labels and best[0]>=target:
        detailed=displacement_bounds(c,domain,best_z,best_mu,rho,map_fn=map_fn,pricing_target=target)
        best=tuple(np.minimum(a,b) for a,b in zip(best,detailed))
    if save_dual is not None:
        save_dual(best_z, best_mu)
    return best, best_z, rounds
