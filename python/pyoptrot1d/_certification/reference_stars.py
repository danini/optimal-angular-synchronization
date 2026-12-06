"""Quadratic remainders of the reference majorant at fixed vertices.

For a fixed anchor difference, each tracked incident-edge indicator is a
constant or a single ordinary node's label indicator. In its anchor frame,
the centered star vector is therefore w = c + A p. For any direction t,

    -w' H w <= t' H t - 2 t' H (c + A p) + e ||w - t||²,

where e bounds the negative part of H. The right-hand side, after bounding
the last norm, contributes only a constant and ordinary node unaries. These
terms bound the original objective together with the matching majorant.
"""
import numpy as np
import torch


class _ReferenceStar:
    def __init__(self, features, projected, direction, center, order, k, position, device):
        pivot = order[position]
        edges = np.stack(np.triu_indices(len(center), 1), axis=1)
        incident = np.flatnonzero((edges == pivot).any(1) & (features[:, 0] >= 0))
        neighbors = edges[incident].sum(1) - pivot
        width = features.shape[1]
        slots = 1 + width*np.arange(len(incident))[:, None] + np.arange(width)
        # Features store x[j]-x[i] for i<j. Express the ordinary node's
        # label relative to this anchor after subtracting the witness center.
        bins = (features[incident]*np.sign(neighbors-pivot)[:, None]
                + center[pivot] - center[neighbors, None]) % k
        positions = np.argsort(order)[neighbors]
        body = positions >= 2
        indices = (positions[body, None]-2)*k + bins[body]
        h = -projected[pivot]
        origin = np.zeros(len(h))
        origin[0] = 1.
        if direction is not None:
            origin -= direction[pivot]
        self.origin = torch.as_tensor(origin, device=device)
        self.anchor_slots = torch.as_tensor(slots[~body].ravel(), device=device)
        self.anchor_bins = torch.as_tensor(bins[~body].ravel(), device=device)
        self.anchor_positions = torch.as_tensor(np.repeat(positions[~body], width), device=device)
        self.slots = torch.as_tensor(slots[body].ravel(), device=device)
        self.indices = torch.as_tensor(indices.ravel(), device=device)
        self.hessian = torch.as_tensor(h, dtype=torch.float64, device=device)
        self.magnitude = np.linalg.norm(h)
        eigenvalues = np.linalg.eigvalsh(h)
        self.spectral = max(abs(eigenvalues[0]), abs(eigenvalues[-1]))
        eps = np.finfo(float).eps
        self.negative = max(0., -eigenvalues[0] + 256*eps*len(h)*(1+self.magnitude))
        self.radius = np.sqrt(1+len(incident)) + (0. if direction is None else np.linalg.norm(direction[pivot]))

    def checked_affine(self, t, fixed, shape):
        """Constant and Ht for a batch sharing either one or several anchor phases."""
        t = t.double()
        ht = t @ self.hessian
        length = self.radius + torch.linalg.vector_norm(t, dim=1)
        dimension = self.hessian.shape[0]
        guard = (self.negative*length.square() + 1024*np.finfo(float).eps*(dimension+sum(shape[1:]))
                 *(1+self.magnitude)*(1+length).square())
        return (t*ht).sum(1) - 2*(ht*fixed).sum(1) + guard, ht


class AnchorStar(_ReferenceStar):
    def __init__(self, features, projected, direction, center, order, k, anchor, device):
        super().__init__(features, projected, direction, center, order, k, anchor, device)
        relative = ((1-2*anchor)*torch.arange(k, device=device)) % k
        self.fixed = self.origin.expand(k, -1).clone()
        self.fixed[:, self.anchor_slots] += relative[:, None] == self.anchor_bins
        self.fixed32, self.hessian32 = self.fixed.float(), self.hessian.float()

    def propose(self, probabilities):
        t = self.fixed32.clone()
        t[:, self.slots] += probabilities.flatten(1)[:, self.indices]
        return t

    def unary(self, ht, shape):
        fields = ht.new_zeros(shape).flatten(1)
        # The retained bins of a given neighbor are distinct, so every
        # (ordinary vertex, label) index receives at most one coefficient.
        fields[:, self.indices] = -2*ht[:, self.slots]
        return fields.reshape(shape)

    def checked_terms(self, t, shape):
        constant, ht = self.checked_affine(t, self.fixed, shape)
        return constant, self.unary(ht, shape)


class PivotStar(_ReferenceStar):
    def terms(self, phase, labels, probabilities, scale):
        """Linearize the pivot remainder separately at each of its physical labels."""
        s, k = probabilities.shape[-2:]
        fixed = self.origin.expand(len(labels), -1).clone()
        relative = (phase*self.anchor_positions-labels[:, None]) % k
        fixed[:, self.anchor_slots] += relative == self.anchor_bins
        # In the first anchor's frame the pivot is at a. A neighbor at
        # offset b relative to the pivot is therefore at a+b modulo K.
        indices = (self.indices//k)*k + (self.indices%k+labels[:, None])%k
        t = fixed.clone()
        t[:, self.slots] += probabilities.expand(len(labels), s, k).flatten(1).gather(1, indices)
        shape = (len(labels), s, k)
        constant, ht = self.checked_affine(scale*t, fixed, shape)
        unary = ht.new_zeros((len(labels), s*k))
        unary.scatter_(1, indices, -2*ht[:, self.slots])
        return constant, unary.view(shape)
