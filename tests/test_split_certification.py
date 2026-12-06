"""Check full-domain split certificates, including relative differences and ties."""
import itertools
from types import SimpleNamespace
import time

import numpy as np
import pytest

import pyoptrot1d

torch = pytest.importorskip('torch')
pytest.importorskip('threadpoolctl')
from pyoptrot1d._certification.fourier import coefficients
from pyoptrot1d._certification.split import (
    _combine, _constants, _diffuse_pairs, _reindex, _residual, _subproblem, _translated,
    _translation_terms, _translations, split_bound,
)


def assignments(c):
    n, _, k = c.shape
    nodes = np.arange(n)
    for tail in itertools.product(range(k), repeat=n-1):
        x = np.array((0, *tail))
        yield x, c[nodes[:, None], nodes[None], (x[None]-x[:, None]) % k].sum()


def test_conditioned_label_screen_covers_every_assignment_of_each_pruned_bin():
    from pyoptrot1d._certification.split_pruning import LabelScreen, pinned_coefficients

    rng = np.random.default_rng(346)
    n, k = 5, 4
    s = n-2
    c = rng.normal(size=(n, n, k))
    guide = np.array([0, 1, 3, 2, 2])
    order = np.array([2, 4, 0, 1, 3])
    centered = _reindex(c, guide, order)
    factors = [torch.tensor(rng.normal(size=(1+s*k, r))) for r in (4, 7)]
    models = [_residual(torch.tensor(_subproblem(centered, a)),
                        torch.tensor(rng.normal(size=(s, 1+s*k))), b) for a, b in enumerate(factors)]
    pairs = s*(s-1)//2
    messages = rng.normal(size=(2, pairs, k))
    mask = torch.tensor([[True, False, True, False], [False, True, True, True], [True]*4])
    for phase in range(k):
        folded = pinned_coefficients(centered, phase)
        screen = LabelScreen(models, factors, _constants(centered)[phase], phase, messages)
        fields, residual = screen.field(mask)
        limits = []
        for pivot in range(s):
            ids, h, allowed = screen.children(fields, residual, mask, pivot)
            z = torch.tensor(rng.normal(size=h.shape))
            bounds = screen.checked(h, allowed, z)
            bounds = np.minimum(bounds, screen.price(h, allowed, torch.rand(s, k), 12, np.inf))
            limits.append(dict(zip(ids.tolist(), bounds)))
        for x, value in assignments(c):
            v = (x[order]-guide[order]) % k
            v = (v-v[0]) % k
            if v[1] != phase or not mask[np.arange(s), v[2:]].all():
                continue
            y = np.r_[0, v[2:]]
            idx = np.arange(len(y))
            raw = folded[idx[:, None], idx, (y[None]-y[:, None]) % k].sum()
            assert raw >= value-1e-12 and abs(raw-value) < 1e-9
            assert all(limits[i][label] >= value for i, label in enumerate(v[2:]))


def test_survivor_box_uses_the_original_objective_and_keeps_every_retired_bound():
    from pyoptrot1d._certification.split_pruning import screen_pair_proof

    n, k = 5, 4
    s = n-2
    raw = np.zeros((n, n, k))
    raw[0, 1] = [3., -2., 0., 1.]
    raw[1, 3] = [1., 2., 1., 0.]
    majorant = raw.copy()
    majorant[0, 2] = [3., 0., 0., 0.]
    guide, order = np.array([0, 1, 2, 3, 1]), np.array([3, 1, 0, 4, 2])
    proof = dict(order=order)
    for a in range(2):
        proof[f'b{a}'] = np.zeros((1+s*k, 2))
        proof[f'z{a}'] = np.zeros((s, 1+s*k))
    caps = np.full(k, 12.)
    cutoff = 5.1
    records = screen_pair_proof(proof, caps, majorant, raw, guide, np.full_like(raw, 1/k), 0.,
                                cutoff, time.perf_counter()+10., 'cpu')
    assert len(records) == k and np.max(caps) <= cutoff
    assert any(r['box_fits'] and r['retired_upper'] is not None for r in records)
    for x, value in assignments(raw):
        assert value <= caps[(x[order[1]]-x[order[0]]) % k]


def test_intermediate_cutoff_covers_both_sides_of_a_raw_label_product():
    from pyoptrot1d._certification.split_pruning import price_level_box

    rng = np.random.default_rng(317)
    n, k = 5, 4
    raw = rng.normal(size=(n, n, k))
    active = np.ones((n-1, k), dtype=bool)
    active[1, 3] = False
    states = [(x, v) for x, v in assignments(raw) if active[np.arange(n-1), x[1:]].all()]
    conditional = np.full(active.shape, -np.inf)
    for x, val in states:
        a = x[1:]
        conditional[np.arange(n-1), a] = np.maximum(conditional[np.arange(n-1), a], val)
    conditional[:, 0] += 100.
    conditional[:, 1] += 50.
    initial = np.ones_like(conditional)
    target = -500.
    box = price_level_box(raw, active, conditional, initial, target, 2*(n-1), time.perf_counter()+5., 'cpu')
    assert box["parent_choices"] == active.sum() and box["choices"] == 2*(n-1)
    assert box["exterior_upper"] == max(conditional[active & (np.arange(k) >= 2)]) > target
    assert box["upper"] == max(box["exterior_upper"], box["inside_upper"])
    for x, val in states:
        part = "inside_upper" if np.all(x[1:] < 2) else "exterior_upper"
        assert val <= box[part]+1e-9
    conditional[active] = 100.
    assert price_level_box(raw, active, conditional, initial, target, 6, time.perf_counter()+1., 'cpu') is None
    assert price_level_box(raw, active, conditional, initial, target, 6, 0., 'cpu') is None


def test_label_screen_can_close_more_than_eight_initially_open_rotations():
    from pyoptrot1d._certification.split_pruning import screen_pair_proof

    n, k = 4, 12
    raw = np.zeros((n, n, k))
    raw[2, 0] = np.arange(k)/k
    raw[1, 3] = 2.
    guide = np.array([0, 3, 8, 2])
    order = np.array([2, 0, 3, 1])
    s = n-2
    proof = dict(order=order)
    for a in range(2):
        proof[f'b{a}'] = np.zeros((1+s*k, 1))
        proof[f'z{a}'] = np.zeros((s, 1+s*k))
    caps = np.full(k, 5.)
    rows = screen_pair_proof(proof, caps, raw, raw, guide, np.full_like(raw, 1/k), 0.,
                             3., time.perf_counter()+15., 'cpu')
    assert {row['difference'] for row in rows} == set(range(k))
    assert all(row['priced'] > 0 for row in rows)
    assert np.all(caps <= 3.) and np.all(caps >= 2.+np.arange(k)/k)


def test_reusing_a_permuted_reference_pair_inside_a_physical_box():
    from pyoptrot1d._certification.split import pair_box_upper, price_reference_pair

    rng = np.random.default_rng(825)
    n, k = 3, 5
    c = rng.normal(size=(n, n, k))
    perm = np.array([2, 0, 1])
    guide = np.array([0, 3, 1])
    shift = 4.3
    saved = perm, c[perm][:, perm], shift, SimpleNamespace(dual=None, probabilities=None)
    pair = price_reference_pair(saved, None, guide, 0., 0., "cpu", 1)
    a, b = pair["vertices"]
    exact = np.full(k, -np.inf)
    for x, score in assignments(c):
        delta = (x[b]-x[a]) % k
        exact[delta] = max(exact[delta], score+shift)
    np.testing.assert_allclose(pair["upper_bounds"], exact, atol=1e-10, rtol=0.)
    domain = np.ones((n, k), dtype=bool)
    domain[a] = np.isin(np.arange(k), [0, 2])
    domain[b] = np.arange(k) == 1
    assert pair_box_upper(pair, domain) == max(np.asarray(pair["upper_bounds"])[[1, k-1]])


def test_rotated_bounds_on_arbitrary_factors():
    rng = np.random.default_rng(457)
    n, k = 5, 4
    s = n-2
    c = rng.normal(size=(n, n, k))
    labels, order = np.array([3, 0, 1, 3, 2]), np.array([4, 2, 3, 0, 1])
    centered = _reindex(c, labels, order)
    factors = [rng.normal(size=(1+s*k, r)) for r in (7, 9)]
    normals = [rng.normal(size=(s, 1+s*k)) for _ in range(2)]
    b = [torch.tensor(x) for x in factors]
    models = [_residual(torch.tensor(_subproblem(centered, a)), torch.tensor(normals[a]), b[a]) for a in range(2)]
    fixed_bound = np.full(k, np.inf)
    stars, offsets = _combine(centered, models, fixed_bound, np.inf)
    vectors = [rng.normal(size=(k, f.shape[1])) for f in factors]
    translated = _translated(stars, offsets, b, [torch.tensor(v) for v in vectors])
    proposed = np.full(k, np.inf)
    _translations(stars, offsets, b, proposed, time.perf_counter()+20.,
                  lambda _: False, max_steps=2, retain_vectors=True)
    const, correction = _translation_terms(torch.zeros_like(stars), offsets, b, [torch.tensor(v) for v in vectors])
    checked = []
    (_, u0, p0), (_, u1, p1) = models
    for d in range(k):
        pair = .5*(p0+torch.roll(p1, (d, d), (1, 2)))
        unary = correction[d]+.5*(u0+torch.roll(u1, d, 1))
        bound, _ = _diffuse_pairs(pair, unary, np.inf, -np.inf, steps=32)
        checked.append(float(const[d])+bound)
    assert np.min(np.asarray(checked)-translated) < -.01
    for x, energy in assignments(c):
        z = (x[order]-labels[order]) % k
        d = (z[1]-z[0]) % k
        sub_scores = []
        for a in range(2):
            sub = _subproblem(centered, a)
            y = np.r_[0, (z[2:]-z[a]) % k]
            idx = np.arange(n-1)
            sub_scores.append(sub[idx[:, None], idx[None], (y[None]-y[:, None]) % k].sum())
        assert .5*sum(sub_scores) + _constants(centered)[d] == pytest.approx(energy)
        assert energy <= min(translated[d], fixed_bound[d], proposed[d], checked[d])


@pytest.mark.parametrize('n,k', [(2, 8), (3, 5), (4, 4)])
def test_all_absolute_differences_cover_original_labels(n, k):
    rng = np.random.default_rng(n)
    c = rng.normal(size=(n, n, k))
    center = rng.integers(k, size=n, dtype=np.uint8)
    bound = split_bound(c, center, device='cpu', budget_s=0, workers=1)
    a, b = bound.anchors
    optimum = np.full(k, -np.inf)
    for x, score in assignments(c):
        d = (x[b]-x[a]) % k
        optimum[d] = max(optimum[d], score)
    assert np.all(bound.upper_bounds >= optimum-1e-12)
    if n <= 3:
        np.testing.assert_allclose(bound.upper_bounds, optimum, atol=1e-9)
    ties = split_bound(np.zeros_like(c), center, device='cpu', budget_s=0, workers=1)
    assert np.all(ties.upper_bounds >= 0)


def test_split_bound_matches_native_witness_on_parallel_and_reversed_edges():
    n, k = 3, 8
    edges = [(0, 1), (0, 1), (1, 0), (2, 1), (0, 2), (0, 2)]
    rel = np.array([.23, 1.05, .27, 2.81, .74, 4.52])
    cfg = dict(num_bins=k, num_levels=3, inlier_threshold_deg=28., sigma_deg=25.,
               num_threads=1, use_irls=False, relative_gap_tolerance=0.)
    initial = pyoptrot1d.solve(n, edges, rel, skip_bnb=True, **cfg)
    c = coefficients(n, k, edges, rel, 25.)
    bound = split_bound(c, initial.coarse_labels, budget_s=5., device='cpu', workers=1,
                        relative_gap_tolerance=0.)
    a, b = bound.anchors
    for x, energy in assignments(c):
        assert energy <= bound.upper_bounds[(x[b]-x[a]) % k]+1e-10
    assert bound.upper_bounds.max() == pytest.approx(initial.energy, abs=1e-8)


def test_native_kernel_respects_strict_truncation_at_one_bin():
    k = 64
    step = 2*np.pi/k
    c = coefficients(2, k, [(0, 1)], [np.nextafter(step, 0.)], sigma_deg=1.)
    assert c[0, 1, 0] > 0
    c = coefficients(2, k, [(0, 1)], [step], sigma_deg=1.)
    assert c[0, 1, 0] == 0


def test_coherent_shifts_improve_the_128_bin_witness_and_restore_its_gauge():
    from pyoptrot1d.synthetic import generate_problem
    p = generate_problem(50, 'sparse', 2., .73, seed=1000)
    options = dict(skip_bnb=True, initial_bits_override=7, num_levels=7,
                   num_threads=1, use_irls=False, bnb_time_budget_s=300.)
    baseline = pyoptrot1d._core.solve_1d_rotation_averaging(50, p.edges, p.rel_angles, **options)[3]
    polished = pyoptrot1d._core.solve_1d_rotation_averaging(
        50, p.edges, p.rel_angles, polish_coarse=True, **options)[3]
    x = np.asarray(polished['coarse_labels'])
    c = coefficients(50, 128, p.edges, p.rel_angles)
    nodes = np.arange(50)
    score = c[nodes[:, None], nodes[None], (x[None]-x[:, None]) % 128].sum()
    assert x[0] == baseline['coarse_labels'][0]
    assert polished['energy'] == pytest.approx(score, abs=1e-9)
    assert score > baseline['energy'] + .4


def test_retained_factors_preserve_selected_anchors(monkeypatch):
    from pyoptrot1d._certification import split

    rng = np.random.default_rng(811)
    n, k = 5, 4
    c = rng.normal(size=(n, n, k))
    x = np.array([2, 1, 0, 3, 0])
    scores = c[np.arange(n)[:, None], np.arange(n)[None], (x[None]-x[:, None]) % k]
    expected = np.argsort(-(scores+scores.T).sum(1))[:2]
    monkeypatch.setattr(split, 'fourier_bound_gpu', lambda *args, **kwargs: SimpleNamespace(
        upper_bound=1e5, dual=np.zeros_like(c), probabilities=np.full_like(c, 1/k)))
    size = 1+(n-2)*k
    monkeypatch.setattr(split, 'joint_bound', lambda *args, **kwargs: SimpleNamespace(
        upper_bound=1e4, iterations=1, negative_factor=np.zeros((size, 2)),
        normal_multipliers=np.zeros((n-2, size))))
    optimize = split._translations
    monkeypatch.setattr(split, '_translations', lambda *args, **kwargs: optimize(*args, **kwargs, max_steps=2))
    result = split.split_bound(c, x, budget_s=5., device='cpu', workers=1, retain_factors=True,
                               upper_target=-1e4, refine_survivors=True)
    np.testing.assert_array_equal(result.anchors, expected)
    np.testing.assert_array_equal(result.proof['order'][:2], expected)
    assert result.refined_bins
    for labels, score in assignments(c):
        branch = (labels[expected[1]]-labels[expected[0]]) % k
        assert score <= result.upper_bounds[branch]


@pytest.mark.parametrize('shifted,anchor_edge', [(False, True), (True, True), (True, False)])
def test_reference_star_split_prices_original_objective(monkeypatch, shifted, anchor_edge):
    from pyoptrot1d._certification import split
    from pyoptrot1d._certification.reference_stars import AnchorStar, PivotStar
    from pyoptrot1d._certification.reference_tables import (
        ReferenceCorrection, _structure, _triple_tables, reference_majorant,
    )

    rng = np.random.default_rng(751)
    n, k = 5, 4
    edges = np.stack(np.triu_indices(n, 1), 1)
    features = np.array([rng.choice(k, 2, replace=False) for _ in edges])
    features[1] = -1
    if not anchor_edge:
        features[np.all(edges == [1, 4], axis=1)] = -1
    _, active, slots, degrees, triples, sides = _structure(n, k, features)
    hsize = 1+features.shape[1]*max(degrees)
    z = rng.normal(size=(n, hsize, hsize))
    _, used = _triple_tables(triples, sides, features, active, slots, z, k)
    c = rng.normal(size=(n, n, k))
    projected = []
    majorant, shift = reference_majorant(c, features, z, rng.normal(size=used.sum()),
                                         rng.normal(size=len(triples)), save_projection=projected.append)
    direction = rng.normal(size=(n, hsize)) if shifted else None
    if shifted:
        majorant, shift = ReferenceCorrection(n, k, features, projected[0], project=False).apply(
            majorant, shift, direction)
    center = np.array([2, 0, 1, 3, 3])
    anchors = (4, 1)
    order = np.r_[anchors, [0, 2, 3]]
    remainder = (features, projected[0], direction)
    stars = [AnchorStar(*remainder, center, order, k, a, 'cpu') for a in range(2)]
    for x, _ in assignments(c):
        phases = (x-center) % k
        d = (phases[anchors[1]]-phases[anchors[0]]) % k
        for pivot, star in zip(anchors, stars):
            state = (phases[order[2:]]-phases[pivot]) % k
            point = torch.eye(k)[state].expand(k, -1, -1)
            expected = np.zeros(hsize)
            expected[0] = 1.
            for e in np.flatnonzero(active & (edges == pivot).any(1)):
                i, j = edges[e]
                which = features[e] == (x[j]-x[i]) % k
                expected[slots[pivot, i+j-pivot]+np.flatnonzero(which)] = 1.
            if shifted:
                expected -= direction[pivot]
            np.testing.assert_allclose(star.propose(point)[d].numpy(), expected, atol=3e-7)

    monkeypatch.setattr(split, 'fourier_bound_gpu', lambda *a, **kw: SimpleNamespace(
        upper_bound=1e5, dual=np.zeros_like(c), probabilities=np.full_like(c, 1/k)))
    size = 1+(n-2)*k
    monkeypatch.setattr(split, 'joint_bound', lambda *a, **kw: SimpleNamespace(
        upper_bound=1e4, iterations=1, negative_factor=.1*rng.normal(size=(size, 3)),
        normal_multipliers=.1*rng.normal(size=(n-2, size))))
    optimize = split._translations
    def short_fit(*args, **kwargs):
        kwargs['max_steps'] = 12
        return optimize(*args, **kwargs)
    monkeypatch.setattr(split, '_translations', short_fit)
    run = split.split_bound(majorant, center, anchors=anchors, reference_remainder=remainder,
                            budget_s=5., device='cpu', workers=1, upper_target=-1e4, retain_factors=True)
    proof = run.proof
    def pair(key):
        return [proof[f'{key}{a}'] for a in range(2)]
    from pyoptrot1d._certification.split_pruning import LabelScreen, price_pivot_labels

    centered = _reindex(majorant, center, order)
    factors = [torch.tensor(b) for b in pair('b')]
    models = [_residual(torch.tensor(_subproblem(centered, a)), torch.tensor(z), factors[a])
              for a, z in enumerate(pair('z'))]
    mask = torch.ones((n-2, k), dtype=torch.bool)
    pivot = int(order[3])
    pivot_star = PivotStar(*remainder, center, order, k, 3, 'cpu')
    limits = []
    for phase in range(k):
        screen = LabelScreen(models, factors, _constants(centered)[phase]+shift, phase, reference_stars=stars)
        field, residual = screen.field(mask)
        labels, fields, allowed = screen.children(field, residual, mask, 1)
        point = torch.tensor(rng.normal(size=(len(labels), n-2, k)))
        bounds, count, _ = price_pivot_labels(screen, [(labels, fields, allowed)], [1],
                                              torch.zeros(1, n-2, k), 64, np.inf, -np.inf,
                                              lambda _: pivot_star, phase)
        assert count == k
        limits.append(np.minimum(screen.checked(fields, allowed, point), bounds[0]))
        plain = LabelScreen(models, factors, _constants(centered)[phase]+shift, phase)
        body = rng.integers(k, size=n-2)
        fixed = torch.eye(k, dtype=torch.float64)[body][None]
        before = plain.checked(field[None], fixed.bool(), fixed)[0]
        after = screen.checked(field[None], fixed.bool(), fixed)[0]
        quadratic = 0.
        for a, star in enumerate(stars):
            p = torch.eye(k)[(body-a*phase) % k].expand(k, -1, -1)
            w = star.fixed[phase].clone()
            w[star.slots] += p[phase].flatten()[star.indices].double()
            quadratic -= float(w @ star.hessian @ w)
        assert after-before == pytest.approx(quadratic, abs=1e-7)
        physically = (center[order]+np.r_[0, phase, body]) % k
        x = physically[np.argsort(order)]
        w = np.zeros(hsize)
        w[0] = 1.
        for e in np.flatnonzero(active & (edges == pivot).any(1)):
            i, j = edges[e]
            which = features[e] == (x[j]-x[i]) % k
            w[slots[pivot, i+j-pivot]+np.flatnonzero(which)] = 1.
        if shifted:
            w -= direction[pivot]
        constant, unary = pivot_star.terms(phase, torch.tensor([body[1]]), fixed, 1.)
        assert float(constant + (unary*fixed).sum()) == pytest.approx(w @ projected[0][pivot] @ w, abs=1e-7)
    for (x, raw), (_, majorized) in zip(assignments(c), assignments(majorant)):
        d = (x[anchors[1]]-x[anchors[0]]) % k
        assert raw <= run.reference_upper_bounds[d]+shift
        assert majorized <= run.upper_bounds[d]
        v = (x[order]-center[order]) % k
        v = (v-v[0]) % k
        assert raw <= limits[v[1]][v[3]]
