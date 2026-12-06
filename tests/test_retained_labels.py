import itertools
import time

import numpy as np
import pytest

from pyoptrot1d._certification.retained import (
    RetainedBox,
    best_body_shift,
    certify_retained,
    icm_domains,
    labeling_score as score,
    transfer_dual,
)


def test_released_icm_cutoff_fallback_and_gauge():
    k = 12
    c = np.zeros((5, 5, k))
    c[0, 1, [0, 3, 5, 8]] = [10, 3, 2.99, 4]
    c[2, 0, [0, 11]] = [10, 1]
    c[0, 3, [0, 4, 7]] = [5, 6, 7]
    c[3, 0, (-np.array([0, 4, 7])) % k] = [5, 2, 1]
    x = np.array([0, 5, 0, 6, 3])
    keep = icm_domains(c, x)
    assert np.array_equal(np.flatnonzero(keep[0]), [0])
    assert np.array_equal(np.flatnonzero(keep[1]), [0, 3, 5, 8])
    assert np.array_equal(np.flatnonzero(keep[2]), [0, 1, 2, 10, 11])
    assert np.array_equal(np.flatnonzero(keep[3]), [0, 4, 6, 7])
    assert keep[4].all()


def test_cuda_pair_simplices_match_sorted_projection_on_ragged_blocks():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.version.cuda or torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("requires a CUDA device supported by Triton")
    pytest.importorskip("triton.errors")
    from pyoptrot1d._certification.pair_simplices import PairSimplices

    sizes = np.array([1, 3, 8, 31, 64])
    starts = np.r_[1, 1 + sizes.cumsum()]
    rng = np.random.default_rng(390)
    inputs = rng.integers(-8, 10, (starts[-1],) * 2).astype(np.float32) / 4
    values = torch.tensor(inputs.T, device="cuda")
    output = torch.zeros_like(values).contiguous()
    assert PairSimplices(sizes, "cuda").apply(values, output)
    result = output.cpu().numpy()
    for i, j in itertools.product(range(len(sizes)), repeat=2):
        block = np.s_[starts[i]:starts[i+1], starts[j]:starts[j+1]]
        if i == j:
            assert not result[block].any()
            continue
        raw = inputs.T[block].astype(float)
        ordered = np.sort(raw, axis=None)[::-1]
        level = ((ordered.cumsum() - 1) / np.arange(1, len(ordered) + 1)).max()
        np.testing.assert_allclose(result[block], np.maximum(raw - level, 0), atol=1e-6)
        assert result[block].sum(dtype=float) == pytest.approx(1., abs=2e-6)


def test_optimized_common_body_shift_matches_full_scores():
    rng = np.random.default_rng(762)
    c = rng.normal(size=(6, 6, 8))
    x = np.r_[0, rng.integers(0, 8, 5)]
    proposed = best_body_shift(c, x)
    opt = max(score(c, np.r_[0, (x[1:] + shift) % 8]) for shift in range(8))
    assert proposed[0] == 0 and score(c, proposed) == pytest.approx(opt)


def test_native_retained_search_preserves_each_mask_and_improves_witness():
    from pyoptrot1d._core import polish_retained_witness

    edges = [(0, 1), (0, 2), (0, 3)]
    angles = np.arange(1, 4) * np.pi / 4
    allowed = [[0], [0, 1], [0, 2], [0, 3]]
    x = polish_retained_witness(4, 8, edges, angles, allowed, [0] * 4, 20.0, 0.03)
    assert x == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="outside"):
        polish_retained_witness(4, 8, edges, angles, allowed, [0, 3, 2, 1], 20.0, 0.0)


def test_cached_spectral_proposal_for_a_commuting_perturbation():
    torch = pytest.importorskip("torch")
    from pyoptrot1d._certification.retained import _MomentProjection

    projection = _MomentProjection(6)
    a = torch.diag(torch.tensor([-3.0, -0.4, 0.2, 2.0], dtype=torch.float64))
    projection.positive_part(a, 3, time.perf_counter() + 5)
    b = a + 0.1 * torch.eye(4, dtype=a.dtype)
    q = projection.positive_part(b, 4, time.perf_counter() + 5)
    assert torch.allclose(q, torch.diag(b.diagonal().clamp_min(0)))


@pytest.mark.parametrize("seed", range(6))
def test_ragged_conditional_moment_bounds_cover_every_assignment(seed):
    rng = np.random.default_rng(seed)
    n, k = 5, 6
    c = rng.normal(size=(n, n, k))
    dom = rng.random((n, k)) < 0.45
    dom[:, 2] = True
    dom[0] = False
    dom[0, 0] = True
    g = RetainedBox(c, dom)
    y = rng.normal(size=g.cost.shape)
    upper, caps = g.support(y)
    for state in itertools.product(*(np.flatnonzero(row) for row in dom)):
        x = np.array(state)
        v = np.r_[1, g.labels == x[1 + g.owner]]
        assert np.allclose(v @ g.normal, 0)
        assert v @ g.cost @ v == pytest.approx(score(c, x))
        assert upper >= score(c, x) and (caps[np.arange(n), x] >= score(c, x)).all()


def test_fitted_branched_bound_and_actual_witness_are_valid():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(24)
    c = rng.uniform(size=(5, 5, 5))
    dom = rng.random((5, 5)) > 0.35
    dom[:, 0] = True
    dom[0, 1:] = False
    target = max(
        score(c, np.array(x)) for x in itertools.product(*(np.flatnonzero(row) for row in dom))
    )
    with torch.no_grad():
        r = certify_retained(
            c,
            dom,
            np.zeros(5, int),
            deadline=time.perf_counter() + 2,
            device="cpu",
            root_iterations=2,
            child_iterations=2,
        )
    assert r["upper"] + 1e-10 >= target
    assert r["score"] == pytest.approx(score(c, r["labels"]))
    assert dom[np.arange(5), r["labels"]].all()
    assert not r["certified"] or r["score"] >= 0.99 * target - 1e-6


@pytest.mark.parametrize("box_limit", [0, 1, 2, None])
def test_conditional_tree_bounds_cover_every_label_at_interruption(monkeypatch, box_limit):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from pyoptrot1d._certification import retained

    rng = np.random.default_rng(18)
    n, k = 6, 5
    c = rng.normal(size=(n, n, k))
    domain = rng.random((n, k)) < .8
    domain[:, 0] = True
    domain[0, 1:] = False
    states = np.array(list(itertools.product(*(np.flatnonzero(d) for d in domain))))
    scores = np.array([score(c, x) for x in states])
    visited = []
    def clock():
        return float(box_limit is not None and len(visited) >= box_limit)

    monkeypatch.setattr(retained, "time", SimpleNamespace(perf_counter=clock))
    result = certify_retained(c, domain, np.zeros(n, int), deadline=.5, device="cpu", tolerance=0.,
                              root_iterations=0, child_iterations=0, progress=visited.append,
                              return_conditional=True)
    caps = result["conditional_upper_bounds"]
    assert np.all(caps[np.arange(n), states] >= scores[:, None] - 1e-10)
    assert np.isneginf(caps[~domain]).all() and np.all(caps <= result["upper"])
    assert caps[domain].min() < result["upper"] - .01
    if box_limit is not None:
        assert len(visited) == box_limit and result["open_boxes"] > 0
    else:
        assert result["certified"] and result["score"] == pytest.approx(scores.max())


def test_conditional_cover_with_an_already_certified_overlap_at_timeout():
    pytest.importorskip("torch")
    rng = np.random.default_rng(105)
    n, k = 5, 4
    c = rng.uniform(size=(n, n, k))
    domain = np.ones((n, k), dtype=bool)
    domain[0, 1:] = False
    old = domain.copy()
    old[1:4, 2:] = False
    states = np.array(list(itertools.product(*(np.flatnonzero(row) for row in domain))))
    values = np.array([score(c, x) for x in states])
    inside = old[np.arange(n), states].all(1)
    x = states[inside][values[inside].argmax()]
    result = certify_retained(c, domain, x, deadline=0., device="cpu", tolerance=0.,
                              covered=[(old, float(values[inside].max()))], return_conditional=True)
    assert result["boxes"] == 0 and result["open_boxes"] == 3
    assert np.all(result["conditional_upper_bounds"][np.arange(n), states] >= values[:, None] - 1e-10)


def test_portable_fit_prices_the_stored_multiplier_including_a_rounded_start():
    pytest.importorskip("torch")
    rng = np.random.default_rng(572)
    domain = np.ones((5, 4), bool)
    domain[0, 1:] = False
    model = RetainedBox(rng.normal(size=(5, 5, 4)), domain)
    warm = rng.normal(size=model.cost.shape)
    warm = .5 * (warm + warm.T)
    for steps in (0, 15):
        fit = model.fit(np.zeros(len(domain), int), warm=warm, device="cpu", portable_dual=True,
                        target=-np.inf, deadline=time.perf_counter()+5., max_iterations=steps)
        assert fit.dual.dtype == np.float32
        assert fit.upper == pytest.approx(model.support(fit.dual)[0], abs=1e-10, rel=0)


def test_fitting_survives_unconverged_projection(monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(881)
    c = rng.uniform(size=(4, 4, 3))
    domain = np.ones((4, 3), bool)
    domain[0, 1:] = False
    m = RetainedBox(c, domain)

    def fail(*args, **kwargs):
        raise torch.linalg.LinAlgError("projection failed to converge")

    monkeypatch.setattr(torch.linalg, "eigh", fail)
    fit = m.fit(
        np.zeros(4, int),
        device="cpu",
        target=-np.inf,
        deadline=time.perf_counter() + 5,
        max_iterations=2,
    )
    assert fit.iterations == 2
    for body in itertools.product(range(3), repeat=3):
        x = np.r_[0, body]
        assert np.min(fit.conditional[np.arange(4), x]) >= score(c, x)


def test_transferred_dual_uses_common_label_coordinates():
    old = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]], dtype=bool)
    new = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0]], dtype=bool)
    dual = np.arange(36).reshape(6, 6)
    dual = dual + dual.T
    warm = transfer_dual(old, dual, new)
    saved, restored = [0, 2, 4], [0, 2, 4]
    assert np.array_equal(warm[np.ix_(restored, restored)], dual[np.ix_(saved, saved)])
    assert not warm[[1, 3]].any()


@pytest.mark.parametrize("k", [4, 5, 8])
def test_all_node_schur_bounds_cover_each_conditioning_and_restricted_domain(k):
    from pyoptrot1d._certification.conditional_labels import label_caps

    rng = np.random.default_rng(182 + k)
    c = rng.normal(size=(5, 5, k))
    dual = rng.normal(size=c.shape)
    for mask in (None, rng.random((5, k)) < 0.5):
        if mask is not None:
            mask[:, 0] = True
            mask[0, 1:] = False
        caps = label_caps(c, dual, domains=mask)
        for rest in itertools.product(range(k), repeat=4):
            x = np.r_[0, rest]
            if mask is None or mask[np.arange(5), x].all():
                assert caps[np.arange(5), x].min() >= score(c, x) - 1e-10


@pytest.mark.parametrize("k", [4, 5])
def test_pricing_every_body_label_on_a_pivot_slice(k):
    pytest.importorskip("torch")
    from pyoptrot1d._certification.displacement import displacement_bounds

    n = 5
    rng = np.random.default_rng(k + 81)
    c = rng.normal(size=(n, n, k))
    dom = rng.random((n, k)) > 0.3
    dom[:, 0] = True
    dom[0, 1:] = False
    s = dom[1].sum()
    z = rng.normal(size=(k // 2 + 1, n + s, n + s)) + 1j * rng.normal(size=(k // 2 + 1, n + s, n + s))
    mu = rng.normal(size=(n - 2, 3, k))
    _, _, base = displacement_bounds(c, dom, z, mu, 1.3)
    whole, pivot, body = displacement_bounds(c, dom, z, mu, 1.3, pricing_target=-np.inf)
    assert (body <= base + 1e-7).all()
    for state in itertools.product(*(np.flatnonzero(row) for row in dom)):
        a = np.array(state)
        val = score(c, a)
        assert val <= whole and val <= pivot[np.searchsorted(np.flatnonzero(dom[1]), a[1])]
        assert val <= body[np.arange(n - 2), a[2:]].min()


def test_pivot_spectral_charge_alone_bounds_every_discrete_phase_vector():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.pivot_prices import body_spectral
    from pyoptrot1d._certification.displacement import weights

    n, k = 5, 6
    ds = np.array([0, 2, 5])
    selected = np.array([0, 2])
    rho = 1.3
    rng = np.random.default_rng(78)
    z = rng.normal(size=(k // 2 + 1, n + len(ds), n + len(ds))) + 1j * rng.normal(
        size=(k // 2 + 1, n + len(ds), n + len(ds))
    )
    z = 0.5 * (z + z.conj().transpose(0, 2, 1))
    bounds = body_spectral(z, n, k, ds, rho, selected)
    for pos, index in enumerate(selected):
        for body in itertools.product(range(k), repeat=n - 2):
            x = np.r_[0, ds[index], body]
            phases = np.exp(2j * np.pi * np.arange(len(z))[:, None] * x / k)
            indicator = np.zeros((len(z), len(ds)))
            indicator[:, index] = rho
            vector = np.column_stack([phases, indicator])
            val = (weights(k) / np.sqrt(k)) @ np.einsum("hi,hij,hj->h", vector.conj(), z, vector).real
            assert bounds[np.arange(n - 2), pos, body].min() >= val - 1e-9
