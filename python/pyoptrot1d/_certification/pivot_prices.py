"""Fixed-pivot Fourier support conditioned on every ordinary vertex."""

import numpy as np

from .displacement import weights


def body_spectral(z, n, k, ds, rho, selected):
    """Bound the Gram term at fixed pivot d, body vertex i, and body label b."""
    ds = ds[selected]
    m = n - 2
    nf = len(z)
    bins = np.arange(k)
    out = np.zeros((m, len(ds), k))
    eps = np.finfo(float).eps
    for h in range(nf):
        B = z[h, 2:n, 2:n]
        eig, Q = np.linalg.eigh(B)
        phase = np.exp(2j * np.pi * h * ds / k)
        body_phase = np.exp(2j * np.pi * h * bins / k)
        t = z[h, 2:n, 0, None] + z[h, 2:n, 1, None] * phase + rho * z[h, 2:n, :][:, n + selected]
        fixed = (
            z[h, 0, 0].real
            + z[h, 1, 1].real
            + rho**2 * z[h, n + selected, n + selected].real
            + 2
            * (
                z[h, 0, 1] * phase
                + rho * z[h, 0, n + selected]
                + rho * phase.conj() * z[h, 1, n + selected]
            ).real
        )
        transformed = Q.conj().T @ t
        norm = 1 + np.linalg.norm(B, "fro")
        residual = np.linalg.norm(B @ Q - Q * eig, "fro") + 128 * eps * m * norm
        orth = np.linalg.norm(Q.conj().T @ Q - np.eye(m), "fro") + 128 * eps * m
        error = residual / np.sqrt(max(0.5, 1 - orth))
        low = np.full(len(ds), eig[-1] + error + 1e-10)
        high = low + np.linalg.norm(t, axis=0) / np.sqrt(m) + 1e-9
        for _ in range(25):
            tau = (high + low) * 0.5
            excess = (abs(transformed / (tau[None] - eig[:, None])) ** 2).sum(0) > m
            low, high = np.where(excess, tau, low), np.where(excess, high, tau)
        best = np.full(out.shape, np.inf)
        for add in (2e-6, 0.0002, 0.004, 0.04, 0.25):
            tau = high + add * norm / np.sqrt(m) + 4 * error
            inv = 1 / (tau[None] - eig[:, None])
            r = Q @ (inv * transformed)
            mr = tau[None] * r - B @ r
            mu = tau - eig[-1] - error
            inflation = (orth + residual * np.sqrt(1 + orth) * inv.max(0)) / mu + 128 * eps * m * (
                1 + inv.max(0)
            )
            inverse_diag = (abs(Q) ** 2) @ inv + inflation
            base = m * tau + fixed + (r.conj() * mr).real.sum(0) + 2 * abs(t - mr).sum(0)
            loss = abs(body_phase[None, None] - r[:, :, None]) ** 2 / inverse_diag[:, :, None]
            scale = (1 + abs(z[h]).sum() + abs(tau)) * (1 + np.linalg.norm(r, axis=0) + np.sqrt(m)) ** 2
            guard = 1024 * eps * (n + k + z.shape[1]) * scale
            best = np.minimum(best, base[None, :, None] - loss + guard[None, :, None])
        out += weights(k)[h] / np.sqrt(k) * best
    return out
