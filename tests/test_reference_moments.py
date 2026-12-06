"""Check shared reference products on signed costs and arbitrary duals."""
import itertools

import numpy as np
import pytest

from pyoptrot1d._certification.reference_tables import ReferenceCorrection, _structure, _triple_tables, reference_majorant


@pytest.mark.parametrize('features,passes,project', [(1, 0, False), (2, 2, True), (5, 1, True)])
def test_reference_majorant_covers_every_assignment(features, passes, project):
    rng = np.random.default_rng(35 + features)
    n, k = 5, 5
    edges = np.stack(np.triu_indices(n, 1), axis=1)
    labels = np.array([rng.choice(k, features, replace=False) for _ in edges])
    labels[[1, 3, 7]] = -1
    _, active, offsets, degrees, triples, sides = _structure(n, k, labels)
    size = 1 + features * max(degrees)
    z = rng.normal(size=(n, size, size))
    z = (z + z.transpose(0, 2, 1)) / 2
    table, used = _triple_tables(triples, sides, labels, active, offsets, z, k)
    prices = rng.normal(size=np.count_nonzero(used))
    mass = rng.normal(size=len(triples))
    c = rng.normal(size=(n, n, k))
    f, b = reference_majorant(c, labels, z, prices, mass, passes=passes, project=project, chunk=2)
    native_f, native_b = reference_majorant(c, labels, z, prices, mass, passes=passes, project=project,
                                           chunk=3, workers=2)
    if project:
        correction = ReferenceCorrection(n, k, labels, z)
        u = correction.moment(rng.normal(size=c.shape))
        corrected_f, corrected_b = correction.apply(f, b, u)
    np.testing.assert_allclose(native_f, f, atol=1e-12, rtol=1e-12)
    assert native_b == pytest.approx(b, abs=1e-11, rel=1e-12)
    nodes = np.arange(n)
    for tail in itertools.product(range(k), repeat=n-1):
        x = np.array((0, *tail))
        diff = (x[None, :] - x[:, None]) % k
        energy = c[nodes[:, None], nodes[None], diff].sum()
        assert energy <= f[nodes[:, None], nodes[None], diff].sum() + b
        assert energy <= native_f[nodes[:, None], nodes[None], diff].sum() + native_b
        if project:
            assert energy <= corrected_f[nodes[:, None], nodes[None], diff].sum() + corrected_b

        # Directly check the shared triple table against all one-hot Gram
        # products. A common sign or orientation error could otherwise cancel.
        feature = labels == diff[edges[:, 0], edges[:, 1], None]
        direct = 0.
        for u in range(n):
            incident, slot = np.nonzero(feature & np.any(edges == u, axis=1)[:, None])
            chosen = offsets[u, edges[incident].sum(1)-u] + slot
            gram = z[u][np.ix_(chosen, chosen)]
            direct -= gram.sum() - np.trace(gram)
        triple_sum = table[np.arange(len(sides)), diff[triples[:, 0], triples[:, 1]],
                           diff[triples[:, 0], triples[:, 2]]].sum()
        assert triple_sum == pytest.approx(direct, abs=1e-10)


def test_no_adjacent_features_and_invalid_proof():
    c = np.zeros((4, 4, 5))
    labels = np.full((6, 1), -1)
    labels[[0, 5]] = 2
    z = np.zeros((4, 2, 2))
    f, b = reference_majorant(c, labels, z, np.empty(0), np.empty(0))
    np.testing.assert_equal(f, c)
    assert 0 <= b < 1e-9
    with pytest.raises(ValueError, match="unexpected triangle prices"):
        reference_majorant(c, labels, z, np.ones(1), np.empty(0))


def test_reference_bound_covers_every_assignment_without_pair_split(monkeypatch):
    torch = pytest.importorskip('torch')
    pytest.importorskip('threadpoolctl')
    from types import SimpleNamespace
    from pyoptrot1d._certification import reference
    from pyoptrot1d._certification.fourier import coefficients

    rng = np.random.default_rng(223)
    n, k = 5, 8
    edges = np.stack(np.triu_indices(n, 1), axis=1)
    angles = rng.uniform(-np.pi, np.pi, len(edges))
    c = coefficients(n, k, edges, angles, 28.)

    def root(c, labels, **kwargs):
        return SimpleNamespace(upper_bound=1.e4, dual=np.zeros_like(c),
                               probabilities=np.full_like(c, 1./k))

    monkeypatch.setattr(reference, 'fourier_bound_gpu', root)
    x = np.zeros(n, dtype=int)
    original_precision = torch.get_float32_matmul_precision()
    run = reference.reference_bound(c, x, budget_s=3, workers=1, device='cpu',
                                    reference_seconds=.12, features=2, retain_proof=True)
    assert torch.get_float32_matmul_precision() == original_precision
    assert run.iterations > 0
    nodes = np.arange(n)
    for tail in itertools.product(range(k), repeat=n - 1):
        labels = np.array((0, *tail))
        score = c[nodes[:, None], nodes[None], (labels[None] - labels[:, None]) % k].sum()
        assert score <= run.upper_bounds.max()


@pytest.mark.parametrize('shifts,expected_stages', [((.8,), 1), ((1.8, .7), 2), ((1.8, 1.6, .7), 3)])
def test_adaptive_fit_stops_or_resumes_at_checked_bound(monkeypatch, shifts, expected_stages):
    pytest.importorskip('torch')
    pytest.importorskip('threadpoolctl')
    from types import SimpleNamespace
    from pyoptrot1d._certification import reference

    c = np.zeros((4, 4, 8))
    c[0, 0, 0] = 100.
    x = np.zeros(4, dtype=int)
    stages = []

    def fourier(cost, labels, **options):
        value = 100. if 'initial_dual' in options else 110.
        return SimpleNamespace(upper_bound=value, dual=np.zeros_like(c), probabilities=np.full_like(c, 1/8))

    def fit(cost, root, layout, deadline, device, fit_times):
        for seconds, shift in zip(fit_times, shifts):
            stages.append(seconds)
            yield (root.dual, shift, None, None), len(stages)

    monkeypatch.setattr(reference, 'fourier_bound_gpu', fourier)
    monkeypatch.setattr(reference, 'layout', lambda *args: dict(width=1, labels=None))
    monkeypatch.setattr(reference, '_fit_duals', fit)
    monkeypatch.setattr(reference, 'reference_majorant',
                        lambda cost, labels, shift, *args, **kwargs: (cost.copy(), shift))
    result = reference.reference_bound(c, x, budget_s=20., device='cpu', workers=1, retain_proof=True)
    assert len(stages) == expected_stages
    assert result.anchors is None
    assert result.upper_bounds.max() == pytest.approx(100. + result.proof['offset'])
    assert result.upper_bounds.max() <= 100./.99
