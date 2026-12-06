import itertools
import time

import numpy as np
import pytest

from pyoptrot1d._certification.progressive import conditional_caps, expand_shells
from pyoptrot1d._certification.retained import certify_retained


def test_reusing_two_cartesian_certificates_bounds_all_new_combinations():
    from pyoptrot1d._certification.retained import covered_box_upper

    rng = np.random.default_rng(1402)
    n, k = 4, 5
    rows = np.arange(n)
    x = np.array([(0, *tail) for tail in itertools.product(range(k), repeat=n-1)])
    for _ in range(40):
        box = rng.random((n, k)) < .8
        box[:, 0] = True
        box[0, 1:] = False
        old = [box & (rng.random(box.shape) < .7) for _ in range(2)]
        for d in old:
            d[:, 0] = True
        cap = rng.integers(5, 20, size=(n, k)).astype(float)
        cap[0, 0] = 100
        inside = [d[rows, x].all(1) for d in old]
        exact = np.minimum.reduce([cap[rows, x].min(1), np.where(inside[0], 3., np.inf),
                                   np.where(inside[1], 4., np.inf)])
        upper = covered_box_upper(box, cap, list(zip(old, [3., 4.])))
        assert upper >= exact[box[rows, x].all(1)].max()
        outside = box[rows, x].all(1) & ~inside[0] & ~inside[1]
        if outside.any():
            assert upper == exact[outside].max()


def test_relative_difference_cuts_cover_retired_and_surviving_assignments():
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from pyoptrot1d._certification.event_tangents import price_relative_cuts
    from pyoptrot1d._certification.retained import labeling_score

    rng = np.random.default_rng(489)
    n, k = 5, 5
    c = rng.normal(size=(n, n, k))
    labels = np.array([(0, *tail) for tail in itertools.product(range(k), repeat=n-1)])
    scores = np.array([labeling_score(c, x) for x in labels])
    witness, target = labels[scores.argmax()], scores.max() - .3
    truth = np.full((n, k), -np.inf)
    for x, value in zip(labels, scores):
        np.maximum.at(truth, (np.arange(n), x), value)
    caps = np.full((n, k), scores.max()+9.)
    caps[2] = truth[2] + 1e-8
    proposal = SimpleNamespace(dual=np.zeros_like(c), probabilities=np.eye(k)[(witness-witness[:, None]) % k])
    trace = []
    prices = price_relative_cuts(c, 0., proposal, witness, caps, target, time.perf_counter()+15,
                                 "cpu", 1, trace=trace)
    assert trace and trace[0]["excluded_differences"] > 0
    assert np.all(prices >= truth - 1e-8)
    assert np.all(prices <= caps)


def test_pricing_stops_on_the_first_checked_reference_majorant(monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from pyoptrot1d._certification import conditional_labels, fourier_gpu, progressive, reference, reference_tables

    c = np.zeros((5, 5, 4))
    closed = []
    calls = iter([105.0, 97.0])
    monkeypatch.setattr(fourier_gpu, "fourier_bound_gpu", lambda *a, **kw: SimpleNamespace(
        upper_bound=next(calls), probabilities=c, dual=c,
    ))
    monkeypatch.setattr(reference, "layout", lambda *a: {"width": 1, "labels": []})

    def stages(c, root, m, deadline, device, seconds):
        assert seconds[:2] == [6.0, 10.0]
        try:
            yield (c, None, None, None), 1
            pytest.fail("the first checked majorant already met the cutoff")
        finally:
            closed.append(True)

    monkeypatch.setattr(reference, "_fit_duals", stages)
    monkeypatch.setattr(reference_tables, "reference_majorant", lambda *a, **kw: (c, 2.0))
    monkeypatch.setattr(conditional_labels, "label_caps", lambda *a, **kw: pytest.fail("cutoff reached"))
    result = progressive.outside_caps(
        c, np.zeros((5, 4), bool), np.zeros(5, int), 120.0, deadline=time.perf_counter() + 120,
        workers=1, device="cpu", early_target=100.0,
    )
    assert np.all(result == 99.0) and closed == [True]


def test_relative_envelope_requires_a_whole_grid_early_stop(monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from pyoptrot1d._certification import conditional_labels, displacement, fourier_gpu, progressive

    c = np.zeros((5, 5, 4))
    domain = np.zeros((5, 4), bool)
    domain[:, 0] = True
    caps = np.where(domain, 100.0, 80.0)
    monkeypatch.setattr(fourier_gpu, "fourier_bound_gpu", lambda *a, **kw: SimpleNamespace(
        upper_bound=100.0, probabilities=c, dual=c,
    ))
    monkeypatch.setattr(conditional_labels, "label_caps", lambda *a, **kw: caps)
    used_slices = []

    def slices(*args):
        used_slices.append(True)
        return np.full_like(caps, 100.0)

    monkeypatch.setattr(progressive, "conditional_caps", slices)
    def survivors(c, active, *args, **kwargs):
        assert np.all(active.sum(1) == 1)
        return (75., np.array([75.]), np.full((3, 4), 75.)), None, 0

    monkeypatch.setattr(displacement, "fit_displacement", survivors)
    for global_only in (False, True):
        checked = progressive.outside_caps(
            c, domain, np.zeros(5, int), 150.0, deadline=time.perf_counter() + 10, workers=1,
            device="cpu", early_target=90.0, require_global_target=global_only,
        )
        assert np.all(checked[~domain] == 80.0)
        if global_only:
            assert np.all(checked[1:] == 80.0)
        assert len(used_slices) == int(global_only)


def score(c, x):
    i = np.arange(len(x))
    return c[i[:, None], i, (x[None] - x[:, None]) % c.shape[-1]].sum()


def test_box_scores_and_bound_with_ragged_wrapping_labels():
    pytest.importorskip("torch")
    rng = np.random.default_rng(1721)
    c = rng.normal(size=(5, 5, 6))
    dom = rng.random((5, 6)) > 0.4
    dom[:, 0] = True
    dom[0, 1:] = False
    oracle = max(
        score(c, np.array(x)) for x in itertools.product(*(np.flatnonzero(row) for row in dom))
    )
    result = certify_retained(
        c, dom, np.zeros(5, dtype=int), deadline=time.perf_counter() + 0.15, device="cpu"
    )
    x, value, upper = result["labels"], result["score"], result["upper"]
    assert dom[np.arange(5), x].all()
    assert value == pytest.approx(score(c, x))
    assert value <= oracle + 1e-10 and upper >= oracle


def test_add_back_ambiguous_label_proves_remaining_exclusions():
    c = np.zeros((3, 3, 8))
    c[0, 1] = [99.5, 100.0, 100.0, 83.0, 12.0, 8.0, 73.0, 98.0]
    keep = np.ones((3, 8), bool)
    keep[0, 1:] = False
    keep[1, 2:] = False
    caps = np.full((3, 8), 101.0)
    caps[1] = c[0, 1]
    x = np.array([0, 1, 2])

    def covered(*args):
        raise AssertionError("the old cap already covers the new shell")

    r = expand_shells(
        c,
        keep,
        x,
        100.0,
        caps,
        deadline=time.perf_counter() + 1,
        batch=1,
        strict=True,
        bound_shell=covered,
    )
    a, b = r["rounds"]
    assert a["full_certified"] and not a["strict_pruning_proved"] and a["unresolved"] == 1
    assert b["strict_pruning_proved"] and b["strict_exclusions"] == 5
    assert np.array_equal(np.flatnonzero(r["domains"][1]), [0, 1, 2])
    early = expand_shells(
        c, keep, x, 100.0, caps, deadline=time.perf_counter() + 1, batch=1, bound_shell=covered
    )
    assert len(early["rounds"]) == 1 and not early["rounds"][0]["strict_pruning_proved"]


def test_readmitting_every_label_is_reported_separately():
    c = np.zeros((3, 3, 4))
    c[0, 1] = 1.0
    keep = np.eye(4, dtype=bool)[[0, 0, 0]]
    r = expand_shells(
        c,
        keep,
        np.zeros(3, int),
        1.0,
        np.ones((3, 4)),
        deadline=time.perf_counter() + 1,
        batch=2,
        strict=True,
        bound_shell=None,
    )
    assert r["rounds"][-1]["all_labels_readmitted"]
    assert not r["rounds"][-1]["strict_pruning_proved"]


def test_pivot_cover_safely_includes_skipped_slices():
    n, k = 4, 4
    rng = np.random.default_rng(116)
    c = rng.normal(size=(n, n, k))
    order = np.array([2, 3, 0, 1])
    groups = [np.array([0, 2]), np.array([1, 3])]
    all_x = [
        np.asarray(x)[np.argsort(order)] for x in itertools.product([0], range(k), range(k), range(k))
    ]
    upper = max(score(c, x) for x in all_x) + 1e-8

    def evaluate(group):
        if 0 in group:
            return None
        options = [x for x in all_x if x[order[1]] in group]
        p = np.array([max(score(c, x) for x in options if x[order[1]] == d) for d in group])
        b = np.array(
            [[max(score(c, x) for x in options if x[i] == d) for d in range(k)] for i in order[2:]]
        )
        return p.max(), p, b

    caps = conditional_caps(c, 0.0, order, groups, evaluate, upper)
    for x in all_x:
        assert min(caps[np.arange(n), x]) >= score(c, x) - 1e-10
    with pytest.raises(ValueError, match="partition"):
        conditional_caps(c, 0.0, order, groups[:1], evaluate, upper)


def test_shell_adds_a_better_label_and_only_solves_new_assignments():
    c = np.zeros((3, 3, 4))
    c[0, 1] = [10, 12, 6, 4]
    keep = np.ones((3, 4), bool)
    keep[0, 1:] = False
    keep[1, 1:] = False
    caps = np.full((3, 4), 12.0)
    caps[1] = c[0, 1]
    seen = []

    def oracle(domain, witness, deadline, threshold):
        seen.append(domain.copy())
        assert threshold == 10 and not domain[1, 0]
        best = max(
            (score(c, np.array(x)), x) for x in itertools.product(*(np.flatnonzero(d) for d in domain))
        )
        return dict(labels=best[1], upper=best[0])

    r = expand_shells(
        c,
        keep,
        np.zeros(3, int),
        10.0,
        caps,
        deadline=time.perf_counter() + 1,
        strict=True,
        batch=1,
        bound_shell=oracle,
    )
    assert len(seen) == 1 and r["rounds"][-1]["strict_pruning_proved"]
    assert r["rounds"][-1]["score"] == r["rounds"][-1]["upper"] == 12
    assert np.array_equal(np.flatnonzero(r["domains"][1]), [0, 1])


def test_progressive_cover_on_every_round_with_interacting_added_labels():
    rng = np.random.default_rng(93)
    c = rng.uniform(size=(4, 4, 5))
    grid = np.arange(5)
    states = np.array(list(itertools.product([0], grid, grid, grid)))
    vals = np.array([score(c, x) for x in states])
    caps = np.full((4, 5), vals.max() + 0.1)
    keep = np.ones((4, 5), bool)
    keep[0, 1:] = False
    keep[1:, 2:] = False
    ins = keep[np.arange(4), states].all(1)
    x = states[ins][vals[ins].argmax()]

    def oracle(d, witness, deadline, threshold):
        subset = d[np.arange(4), states].all(1)
        j = np.flatnonzero(subset)[vals[subset].argmax()]
        return dict(labels=states[j], upper=vals[j])

    r = expand_shells(
        c,
        keep,
        x,
        vals[ins].max(),
        caps,
        deadline=time.perf_counter() + 2,
        strict=True,
        batch=2,
        bound_shell=oracle,
    )
    cur = keep.copy()
    for row in r["rounds"]:
        if "added" in row:
            cur[row["vertex"], row["added"]] = True
        active = cur[np.arange(4), states].all(1)
        assert vals[active].max() <= row["inside_upper"] + 1e-7
        assert vals.max() <= row["upper"] + 1e-7
        if not active.all():
            assert vals[~active].max() <= row["outside_upper"] + 1e-7
    assert r["rounds"][-1]["all_labels_readmitted"]
    assert not r["rounds"][-1]["strict_pruning_proved"]


def test_public_progressive_api_keeps_restricted_scope_and_gauge():
    pytest.importorskip("torch")
    pytest.importorskip("threadpoolctl")
    from pyoptrot1d import certify_progressive

    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    angles = [0.2, 0.31, 0.1, -0.61]
    opts = dict(num_bins=32, budget_s=0, device="cpu", num_threads=1)
    inside = certify_progressive(4, edges, angles, retained_only=True, **opts)
    assert "rounds" not in inside
    assert inside["initial_domains"][0].sum() == 1 and inside["initial_domains"][0, 0]
    full = certify_progressive(4, edges, angles, **opts)
    r = full["rounds"][-1]
    assert r["upper"] >= r["inside_upper"] >= r["score"] - 1e-8
    assert r["full_certified"] == (
        r["upper"] - r["global_score"] <= 1e-6 or r["global_score"] >= 0.99 * r["upper"]
    )


def test_incomplete_new_shell_preserves_last_certified_box():
    c = np.zeros((3, 3, 4))
    c[0, 1] = [10.0, 11.0, 6.0, 4.0]
    keep = np.ones((3, 4), bool)
    keep[0, 1:] = False
    keep[1, 1:] = False
    caps = np.full((3, 4), 25.0)
    caps[1] = [10.0, 20.0, 6.0, 4.0]

    def timeout(domain, initial, deadline, threshold):
        return dict(labels=initial, score=11.0, upper=20.0, boxes=1)

    result = expand_shells(
        c,
        keep,
        np.zeros(3, int),
        10.0,
        caps,
        deadline=time.perf_counter() + 1,
        strict=True,
        batch=1,
        bound_shell=timeout,
    )
    assert np.array_equal(result["domains"], keep)
    assert result["rounds"][-1]["retained_certified"]
    assert not result["rounds"][-1]["full_certified"]
    assert result["pending_shell"]["shell_score"] == 11.0
    assert result["pending_shell"]["shell_upper"] == 20.0


@pytest.mark.parametrize("improves_inside", [False, True])
def test_unfinished_batch_admits_every_individually_certified_label(improves_inside):
    c = np.zeros((2, 2, 4))
    c[0, 1] = [10, 10.04, 11.2, 9.8]
    kept = np.zeros((2, 4), dtype=bool)
    kept[:, 0] = True
    caps = np.full((2, 4), 20.)
    caps[1, 1] = 10.06

    def partial(shell, seed, deadline, cutoff):
        assert np.flatnonzero(shell[1]).tolist() == [2, 3]
        conditional = np.full_like(caps, -np.inf)
        conditional[1, [2, 3]] = [11.3, 18.] if improves_inside else [18., 10.09]
        return dict(labels=[0, 2], upper=18., conditional_upper_bounds=conditional)

    result = expand_shells(c, kept, np.zeros(2, int), 10., caps, deadline=np.inf,
                           strict=True, batch=3, bound_shell=partial)
    final = result["rounds"][-1]
    pending = result["pending_shell"]
    admitted, left = ([1, 2], 3) if improves_inside else ([1, 3], 2)
    assert sorted(final["added"]) == admitted
    assert np.flatnonzero(result["domains"][1]).tolist() == [0, *admitted]
    assert final["retained_certified"] and not final["full_certified"]
    assert final["score"] == (11.2 if improves_inside else 10.)
    assert final["inside_upper"] == (11.3 if improves_inside else 10.09)
    assert final["global_score"] == 11.2
    assert final["outside_upper"] == final["upper"] == 18.
    assert pending["added"] == [left] and pending["labels"] == [0, left]
    assert pending["shell_score"] == c[0, 1, left] and pending["shell_upper"] == 18.


@pytest.mark.parametrize("allow_retry", [False, True])
def test_open_shell_allows_other_pivots_and_keeps_cross_combinations_covered(allow_retry):
    c = np.zeros((3, 3, 2))
    c[0, 0, 0] = 7
    c[1, 2] = [3, -3]
    c[0, 1, 1] = c[0, 2, 1] = 4
    kept = np.array([[True, False]]*3)
    caps = np.array([[25., 25.], [20., 25.], [20., 24.]])
    states = np.array(list(itertools.product([0], range(2), range(2))))
    values = np.array([score(c, x) for x in states])
    deadline = time.perf_counter()+60. if allow_retry else np.inf
    seen = []

    def solve(shell, seed, until, cutoff):
        seen.append(shell.copy())
        mask = shell[np.arange(3), states].all(1)
        index = np.flatnonzero(mask)[values[mask].argmax()]
        if len(seen) == 1:
            assert values[index] == 8. and (not allow_retry or until < deadline)
            return dict(labels=states[index], upper=14.)
        return dict(labels=states[index], upper=values[index])

    result = expand_shells(c, kept, np.zeros(3, int), 10., caps, deadline=deadline,
                           strict=True, batch=1, bound_shell=solve)
    assert len(seen) == (3 if allow_retry else 2)
    assert result["domains"][2, 1] and result["rounds"][-1]["upper"] >= values.max()
    if allow_retry:
        assert result["rounds"][-1]["full_exact"] and result["best_feasible_score"] == 18.
        assert result["deferred_choices"] == 0 and result["pending_shell"] is None
    else:
        pending = result["pending_shell"]
        assert pending["vertex"] == 1 and pending["shell_upper"] == 24.
        assert pending["shell_score"] == 8. and result["deferred_choices"] == 1


def test_restoring_a_coordinated_exterior_witness_certifies_all_cross_combinations():
    from pyoptrot1d._certification.progressive import admit_witness

    c = np.zeros((3, 3, 4))
    c[1, 2, 0] = 10
    c[0, 1, 2] = c[0, 2, 2] = 2
    x = np.zeros(3, dtype=int)
    candidate = np.array([0, 2, 2])
    old = np.zeros((3, 4), bool)
    old[:, 0] = True

    def oracle(domain, seed, deadline):
        assert np.all(domain[np.arange(3), candidate]) and np.all(domain[np.arange(3), x])
        assert domain.sum() == 5
        vals = [
            score(c, np.array(v)) for v in itertools.product(*(np.flatnonzero(row) for row in domain))
        ]
        return dict(labels=seed, upper=max(vals))

    d, xx, upper, info = admit_witness(
        c, old, x, 10.0, candidate, tolerance=0.01, deadline=time.perf_counter() + 1, bound_box=oracle
    )
    assert info["original_box_provably_suboptimal"] and info["accepted"]
    assert info["missing_nodes"] == [1, 2] and upper == 14 and np.array_equal(candidate, xx)
    assert np.array_equal(d.sum(1), [1, 2, 2])


@pytest.mark.parametrize("admit_witness", [False, True])
def test_ranked_trial_admits_cartesian_combinations_and_bounds_the_full_exterior(admit_witness):
    from pyoptrot1d._certification.progressive import admit_priced_box

    n, k = 4, 4
    c = np.zeros((n, n, k))
    c[0, 0, 0], c[1, 2, 0] = 5., 3.
    c[0, 1] = c[0, 2] = [1., 3., 0., 0.]
    c[0, 3] = [0., -6., -7., 4.]
    original = np.zeros((n, k), dtype=bool)
    original[:, 0] = True
    trial = original.copy()
    trial[1:, 1:3] = True
    nodes = np.arange(n)
    states = np.array(list(itertools.product([0], *([range(k)]*(n-1)))))
    scores = np.array([score(c, x) for x in states])
    in_trial = trial[nodes, states].all(1)
    prices = np.full((n, k), -np.inf)
    global_caps = prices.copy()
    for x, value, inside in zip(states, scores, in_trial):
        global_caps[nodes, x] = np.maximum(global_caps[nodes, x], value)
        if inside:
            prices[nodes, x] = np.maximum(prices[nodes, x], value)
    prices[1, 2], prices[2, 1] = 16., 14. if admit_witness else 16.
    proof = dict(upper=16., labels=[0, 1, 1, 0], conditional_upper_bounds=prices)
    expanded, x, upper, exterior = admit_priced_box(
        c, original, np.zeros(n, int), 10., trial, proof, global_caps, .01)
    active = expanded[nodes, states].all(1)
    assert expanded.sum() > original.sum() and np.any(trial & ~expanded)
    assert expanded[nodes, x].all() and np.array_equal(x, [0, 1, 1, 0] if admit_witness else [0]*4)
    assert scores[active].max() <= upper <= score(c, x)/.99
    assert scores[~active].max() <= exterior


@pytest.mark.parametrize("new_reward", [-2., 2.])
def test_joint_vertex_prices_cover_both_the_old_box_and_simultaneous_changes(new_reward):
    pytest.importorskip("torch")
    from pyoptrot1d._certification.progressive import price_vertex_batch

    n, k = 4, 4
    c = np.zeros((n, n, k))
    c[0, 0, 0] = 10.
    c[1, 2] = [3., -.2, -.6, -1.]
    c[0, 1, 1] = c[0, 2, 1] = new_reward
    c[3, 0] = [1., -2., -1., -.5]
    kept = np.zeros((n, k), dtype=bool)
    kept[:, 0] = True
    kept[3, 2] = True
    trial = kept.copy()
    trial[1:, 1:3] = True
    witness = np.zeros(n, dtype=int)
    states = np.array(list(itertools.product(*(np.flatnonzero(row) for row in trial))))
    energies = np.array([score(c, state) for state in states])
    nodes = np.arange(n)
    inside = kept[nodes, states].all(1)
    old_upper = energies[inside].max()
    proof = price_vertex_batch(c, kept, trial, witness, old_upper, old_upper/.99,
                               time.perf_counter()+5, "cpu")
    assert proof["bonus"] > 0.
    assert proof["upper"] >= energies.max()-1e-9
    assert np.all(proof["conditional_upper_bounds"][nodes, states] >= energies[:, None]-1e-9)
    if new_reward > 0:
        assert (~kept[nodes, states[energies.argmax()]]).sum() == 2


def test_joint_restoration_certifies_all_cross_combinations_in_one_step(monkeypatch):
    torch = pytest.importorskip("torch")
    from pyoptrot1d._certification.progressive import price_vertex_batch
    from pyoptrot1d._certification.retained import RetainedBox

    original_fit = RetainedBox.fit

    def check_precision(model, *args, **kwargs):
        assert torch.get_float32_matmul_precision() == "highest"
        return original_fit(model, *args, **kwargs)

    monkeypatch.setattr(RetainedBox, "fit", check_precision)

    n, k = 4, 4
    c = np.zeros((n, n, k))
    c[0, 0, 0] = 5.
    c[0, 1:, 1:] = -1.
    kept = np.zeros((n, k), dtype=bool)
    kept[:, 0] = True
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        result = expand_shells(
            c, kept, np.zeros(n, dtype=int), 5., np.full((n, k), 10.), batch=k, strict=True,
            deadline=time.perf_counter()+40,
            price_batch=lambda *args: price_vertex_batch(c, *args, device="cpu"),
            bound_shell=lambda *args: pytest.fail("all choices fit the joint certificate"),
        )
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(precision)
    info = result["vertex_batch"]
    assert info["proposed"] == info["added"] == (n-1)*(k-1)
    assert len(result["rounds"]) == 2
    assert len(result["rounds"][-1]["joint_additions"]) == n-1
    assert result["rounds"][-1]["all_labels_readmitted"] and result["rounds"][-1]["full_exact"]


def test_positive_escape_lift_covers_exactly_the_trial_minus_the_old_product():
    from pyoptrot1d._certification.layers import PositiveEscapeBox

    rng = np.random.default_rng(718)
    n, k = 5, 4
    c = rng.normal(size=(n, n, k))
    old = np.zeros((n, k), dtype=bool)
    old[:, 0] = old[1:3, 1] = True
    trial = old.copy()
    trial[1:, 2:] = True
    model = PositiveEscapeBox(c, trial, old)
    dual = rng.normal(size=model.cost.shape)
    upper, prices = model.support(dual)
    max_count = (trial & ~old).any(1).sum()
    for values in itertools.product(*(np.flatnonzero(row) for row in trial)):
        x = np.array(values)
        count = (~old[np.arange(n), x]).sum()
        if count:
            assert model.lift_labels(x)[-1] == count-1
        else:
            with pytest.raises(ValueError):
                model.lift_labels(x)
        for tag in range(max_count):
            lifted = np.r_[x, tag]
            vec = np.r_[1., model.labels == lifted[model.owner+1]]
            assert (np.max(abs(vec @ model.normal)) == 0) == (tag == count-1)
            if tag == count-1:
                val = score(c, x)
                assert np.isclose(vec @ model.cost @ vec, val)
                assert upper >= val and np.all(prices[np.arange(n+1), lifted] >= val)


def test_partition_of_restored_labels_bounds_every_state_and_enforces_both_counts():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.layers import price_restored_interactions

    rng = np.random.default_rng(567)
    n, k = 6, 4
    c = rng.normal(size=(n, n, k))
    original = np.zeros((n, k), dtype=bool)
    original[:, 0] = original[1:5, 1] = True
    shell = original.copy()
    shell[1:5, 3] = True
    shell[5] = [False, True, True, False]
    seed = np.array([0, 3, 0, 3, 1, 2])
    models = {}
    proof = price_restored_interactions(c, shell, original, seed, 1e4, time.perf_counter()+10., "cpu",
                                       save=lambda case, model, dual: models.update({case: model}))
    assert proof["pivot"] == 5 and proof["labels"] == [1, 2]
    assert proof["groups"] == [[1, 2], [3, 4]]
    assert [case["positive_groups"] for case in proof["cases"]] == [[], [0], [1], [0, 1]]
    assert np.allclose(proof["prices"], np.max([case["prices"] for case in proof["cases"]], axis=0))
    for state in itertools.product(*(np.flatnonzero(row) for row in shell)):
        x = np.array(state)
        counts = [np.count_nonzero(~original[g, x[g]]) for g in proof["groups"]]
        active = tuple(i for i, count in enumerate(counts) if count)
        ix = x[5]-1
        memberships = 0
        for case in proof["cases"]:
            key = tuple(case["positive_groups"])
            model = models[key]
            if not model.domain[np.arange(n), x].all():
                continue
            if any(counts[j] == 0 for j in key):
                with pytest.raises(ValueError):
                    model.lift_labels(x)
                continue
            memberships += 1
            assert key == active
            lifted = model.lift_labels(x) if key else x
            assert np.array_equal(lifted[n:], [counts[j]-1 for j in key])
            vec = np.r_[1., model.labels == lifted[model.owner+1]]
            assert (vec @ model.normal == 0).all()
            assert np.isclose(vec @ model.cost @ vec, score(c, x))
            assert score(c, x) <= case["prices"][ix] <= proof["prices"][ix]
        assert memberships == 1
    assert price_restored_interactions(c, shell, original, seed, 1e4, 0., "cpu") is None


def test_reusing_a_vertex_proof_covers_all_simultaneous_new_choices():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.layers import price_admission_corners

    n, k = 6, 4
    rng = np.random.default_rng(609)
    c = rng.normal(size=(n, n, k))
    previous = np.zeros((n, k), dtype=bool)
    previous[:, 0] = previous[1:, 1] = True
    current = previous.copy()
    current[1, 2:] = True
    trial = current.copy()
    trial[2:5, 2:] = True
    witness = np.array([0, 3, 0, 1, 0, 0])
    inside = max(score(c, np.asarray(state)) for state in itertools.product(*(np.flatnonzero(r) for r in current)))
    models = {}
    proof = price_admission_corners(c, previous, current, trial, witness, inside, 500., 1000.,
                                    time.perf_counter()+20., "cpu", save=lambda key, model, dual: models.update({key: model}))
    stage = proof["record"]
    assert stage["previous_vertex"] == 1 and stage["previous_added"] == [2, 3]
    cases = {row["vertex"]: row for row in stage["cases"]}
    multiple = models["multiple"]
    for values in itertools.product(*(np.flatnonzero(r) for r in trial)):
        x = np.array(values)
        count = (~previous[np.arange(n), x]).sum()
        if count >= 2:
            lifted = multiple.lift_labels(x)
            assert lifted[-1] == count-2
            vector = np.r_[1., multiple.labels == lifted[multiple.owner+1]]
            assert np.all(vector @ multiple.normal == 0)
            assert np.isclose(vector @ multiple.cost @ vector, score(c, x))
        else:
            with pytest.raises(ValueError):
                multiple.lift_labels(x)
        actual = score(c, x)
        assert proof["upper"] >= actual and (proof["conditional_upper_bounds"][np.arange(n), x] >= actual).all()
        for v in cases:
            if not current[v, x[v]]:
                row = cases[v]
                i = row["labels"].index(x[v])
                assert row["single" if count == 1 else "multiple"][i] >= actual
                assert row["prices"][i] >= actual
    assert price_admission_corners(c, previous, current, trial, witness, inside, 500., 1000., 0., "cpu") is None


def test_historical_shell_regions_partition_every_assignment_at_each_proposed_label():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.layers import price_shell_history

    n, k, pivot = 6, 5, 4
    rng = np.random.default_rng(735)
    c = rng.normal(size=(n, n, k))
    base = np.zeros((n, k), dtype=bool)
    base[:, 0] = base[1:, 1] = True
    pair = base.copy()
    pair[1:3, 2] = True
    last = pair.copy()
    last[3, 3] = True
    pivot_change = last.copy()
    pivot_change[pivot, 2] = True
    boxes = [base, pair, last, pivot_change]
    labels = np.array([3, 4])
    witness = np.zeros(n, dtype=int)
    models = []
    proof = price_shell_history(c, boxes, pivot, labels, witness, 500., time.perf_counter()+20., "cpu",
                                save=lambda i, model, dual: models.append(model))
    assert [r["changed"] for r in proof["regions"]] == [[], [1, 2], [3]]
    assert proof["box_choices"] == [int(d.sum()) for d in boxes]
    assert np.array_equal(proof["prices"], np.max([r["prices"] for r in proof["regions"]], axis=0))
    shell = pivot_change.copy()
    shell[pivot] = False
    shell[pivot, labels] = True
    for state in itertools.product(*(np.flatnonzero(r) for r in shell)):
        x = np.array(state)
        hits = []
        for i, model in enumerate(models):
            if not model.domain[np.arange(n), x].all():
                continue
            if i == 1 and base[1, x[1]] and base[2, x[2]]:
                with pytest.raises(ValueError):
                    model.lift_labels(x)
                continue
            lifted = model.lift_labels(x) if i == 1 else x
            one_hot = np.r_[1., model.labels == lifted[model.owner+1]]
            assert (one_hot @ model.normal == 0).all()
            assert np.isclose(one_hot @ model.cost @ one_hot, score(c, x))
            j = np.searchsorted(labels, x[pivot])
            assert score(c, x) <= proof["regions"][i]["prices"][j] <= proof["prices"][j]
            hits.append(i)
        assert hits == [2 if not pair[3, x[3]] else int(not base[1, x[1]] or not base[2, x[2]])]
    assert price_shell_history(c, boxes, pivot, labels, witness, 500., 0., "cpu") is None
    with pytest.raises(ValueError):
        price_shell_history(c, [pair, base], pivot, labels, witness, 500., 0., "cpu")


def test_historical_shell_runs_after_a_certified_joint_expansion():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.layers import price_admission_corners, price_shell_history

    n, k = 20, 10
    c = np.zeros((n, n, k))
    c[0, 0, 0] = 10.
    c[0, 1:, 1:] = -1.
    original = np.zeros((n, k), dtype=bool)
    original[:, 0] = True
    universe = original.copy()
    universe[1:, 1:3] = True

    def bound(domain, seed, until, lower):
        pivot = int(np.flatnonzero(~domain[:, 0])[0])
        assert pivot != 17
        return dict(labels=seed, upper=11. if pivot == 13 else 9.)

    def partition(shell, seed, cutoff, until):
        assert not shell[13, 0]
        return dict(pivot=13, labels=[1, 2], prices=[9., 9.])

    report = expand_shells(c, original, np.zeros(n, dtype=int), 10., np.full((n, k), 12.),
                           deadline=time.perf_counter()+60., batch=k, universe=universe, bound_shell=bound,
                           strict=True, price_interactions=partition,
                           price_corners=lambda *args: price_admission_corners(c, *args, device="cpu"),
                           price_history=lambda *args: price_shell_history(c, *args, device="cpu"))
    history, = [row["shell_history"] for row in report["rounds"] if "shell_history" in row]
    assert history["pivot"] == 17 and history["labels"] == [1, 2]
    assert history["box_choices"] == [20, 36, 46, 52]
    assert [r["changed"] for r in history["regions"]] == [
        [], list(range(1, 9)), list(range(9, 14)), [14, 15, 16]]
    assert report["rounds"][-1]["full_certified"] and np.array_equal(report["domains"], universe)


def test_follow_on_exterior_admission_preserves_the_stronger_inside_witness():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.progressive import price_vertex_batch

    n, k = 12, 4
    c = np.zeros((n, n, k))
    c[0, 0, 0] = 9.
    c[0, 1:, 1:] = -2.
    old = np.zeros((n, k), dtype=bool)
    old[:, 0] = True
    report = expand_shells(
        c, old, np.zeros(n, dtype=int), 9., np.full((n, k), 15.), strict=True, batch=k,
        deadline=time.perf_counter()+60.,
        price_batch=lambda *args: price_vertex_batch(c, *args, device="cpu"),
        price_exterior=lambda *args: price_vertex_batch(c, *args, device="cpu", exterior=True),
        bound_shell=lambda *args: pytest.fail("both joint trials should certify"),
    )
    assert report["vertex_batch"]["added"] == 8*(k-1)
    stage, = report["exterior_batches"]
    assert stage["added"] == stage["proposed"] == (n-9)*(k-1)
    assert stage["trial_upper"] >= 9. and stage["exterior_upper"] >= 7.
    end = report["rounds"][-1]
    assert end["exterior_batch"] == 0 and end["full_exact"] and end["all_labels_readmitted"]
    assert np.array_equal(report["best_feasible_labels"], np.zeros(n))


def test_an_open_wide_trial_retries_smaller_positive_count_exteriors():
    n, k = 9, 3
    c = np.zeros((n, n, k))
    c[0, 0, 0] = 9.
    c[0, 1:, 1:] = -2.
    old = np.zeros((n, k), dtype=bool)
    old[:, 0] = True
    calls = []

    def price(kept, trial, witness, inside, cutoff, deadline):
        vertices = np.flatnonzero((trial & ~kept).any(1))
        calls.append(len(vertices))
        # Every escape loses at least two. Supply a valid loose bound for
        # the wider trials and the attained exterior bound on two vertices.
        exterior = 14. if len(vertices) > 2 else 7.
        prices = np.where(kept, max(inside, exterior), exterior)
        return dict(labels=witness, upper=max(inside, exterior), conditional_upper_bounds=prices,
                    bonus=0., exterior_upper=exterior)

    report = expand_shells(
        c, old, np.zeros(n, dtype=int), 9., np.full((n, k), 15.),
        deadline=time.perf_counter()+60., strict=True, batch=k, price_batch=price, price_exterior=price,
        bound_shell=lambda domain, seed, deadline, lower: dict(labels=seed, upper=7.),
    )
    assert calls == [8, 4, 2]
    assert report["vertex_batch"]["added"] == report["exterior_batches"][0]["added"] == 0
    assert [r["inside_labels"] for r in report["rounds"]] == [9, 13, 15, 17, 19, 21, 23, 25]
    assert report["rounds"][-1]["full_exact"] and report["rounds"][-1]["all_labels_readmitted"]


def test_late_shell_partition_only_admits_choices_with_complete_bounds():
    n, k = 15, 3
    c = np.zeros((n, n, k))
    c[0, 0, 0] = 10.
    c[0, 1:, 1:] = -1.
    original = np.zeros((n, k), dtype=bool)
    original[:, 0] = True
    calls = []

    def bound(domain, seed, deadline, lower):
        pivot = int(np.flatnonzero(~domain[:, 0])[0])
        return dict(labels=seed, upper=11. if pivot == 13 else 9.)

    def partition(shell, seed, cutoff, until):
        pivot = int(np.flatnonzero(~shell[:, 0])[0])
        calls.append(pivot)
        assert (shell[:pivot].sum(1) == [1]+[3]*12).all()
        assert np.array_equal(shell[pivot], [False, True, True])
        return dict(pivot=pivot, labels=[1, 2], prices=[9., 11.])

    report = expand_shells(c, original, np.zeros(n, dtype=int), 10., np.full((n, k), 12.),
                           deadline=time.perf_counter()+60., batch=k, bound_shell=bound,
                           strict=True, price_interactions=partition)
    assert calls == [13]
    assert np.array_equal(report["domains"][13], [True, True, False])
    row, = [r for r in report["rounds"] if "interaction_partition" in r]
    assert row["added"] == [1] and row["interaction_partition"]["previous_choices"] == n+24
    assert row["retained_certified"] and not report["rounds"][-1]["full_certified"]


def test_external_witness_can_close_global_tolerance_while_the_box_stays_certified():
    c = np.zeros((2, 2, 3))
    c[0, 1] = [9, 10, 4]
    kept = np.array([[1, 0, 0], [1, 0, 0]], dtype=bool)
    caps = np.full((2, 3), 10.05)
    r = expand_shells(
        c,
        kept,
        np.array([0, 0]),
        9.0,
        caps,
        deadline=time.perf_counter() + 1,
        global_witness=np.array([0, 1]),
        bound_shell=lambda *a: pytest.fail("global tolerance already closed"),
    )
    row = r["rounds"][-1]
    assert row["score"] == 9 and row["global_score"] == 10
    assert row["full_certified"] and not row["strict_pruning_proved"]
    assert np.array_equal(r["domains"], kept)
def test_repair_bound_includes_all_neighbor_labelings():
    from pyoptrot1d._certification.repair import repair_bounds
    from pyoptrot1d._certification.retained import labeling_score

    n, k = 4, 5
    rng = np.random.default_rng(51)
    c = rng.normal(size=(n, n, k))
    domain = rng.random((n, k)) < .45
    domain[:, 0] = True
    domain[0, 1:] = False
    for i in range(1, n):
        added = np.flatnonzero(~domain[i])
        gains, replacements = repair_bounds(c, domain, i, added)
        for a, b, gain in zip(added, replacements, gains):
            for labels in itertools.product(*(np.flatnonzero(d) for d in domain)):
                x = np.array(labels)
                x[i] = a
                value = labeling_score(c, x)
                x[i] = b
                assert value - labeling_score(c, x) <= gain


def test_sequential_repairs_preserve_every_optimizer_during_expansion():
    from pyoptrot1d._certification.repair import admit_dominated
    from pyoptrot1d._certification.retained import labeling_score

    # Both single-vertex changes lose the edge. Changing both vertices ties.
    c = np.zeros((3, 3, 2))
    c[1, 2, 0] = 1
    domain = np.array([[True, False]] * 3)
    expanded, steps = admit_dominated(c, domain, np.inf)
    assert [(r["vertex"], r["added"], r["replacements"]) for r in steps] == [(1, [1], [0])]
    assert expanded.sum() == 4
    assert labeling_score(c, np.array([0, 1, 1])) == labeling_score(c, np.zeros(3, dtype=int))
    assert not expanded[np.arange(3), [0, 1, 1]].all()


def test_repair_and_partial_shell_prices_cover_every_admitted_label():
    c = np.zeros((2, 2, 4))
    c[0, 1] = [10, 9, 10.05, 12]
    keep = np.zeros((2, 4), dtype=bool)
    keep[:, 0] = True
    visited = []

    def solve_remaining(domain, witness, deadline, cutoff):
        visited.append(np.flatnonzero(domain[1]).tolist())
        return dict(labels=np.array([0, 3]), upper=12.)

    result = expand_shells(
        c, keep, np.array([0, 0]), 10., np.full((2, 4), 20.), deadline=np.inf,
        batch=4, bound_shell=solve_remaining, safe_repairs=True,
    )
    assert visited == [[3]]
    assert result["rounds"][1]["repair_steps"][0]["added"] == [1]
    assert result["domains"][1].all() and result["rounds"][-1]["full_exact"]


def test_adaptive_replacement_proves_a_label_that_no_fixed_replacement_dominates():
    from pyoptrot1d._certification.repair import adaptive_repair_bounds, repair_bounds

    c = np.zeros((3, 3, 6))
    c[1, 2] = [1., 0., 0., .4, .4, 0.]
    domain = np.zeros((3, 6), bool)
    domain[:, 0] = True
    domain[1:, 1] = True
    added = np.array([3])
    pure, _ = repair_bounds(c, domain, 1, added)
    assert pure[0] == pytest.approx(.4)
    precise = adaptive_repair_bounds(c, domain, 1, added, pure, 0., np.inf)
    coarse = adaptive_repair_bounds(c, domain, 1, added, pure, 0., np.inf, state_limit=1)
    assert precise[0] == pytest.approx(-.6)
    assert coarse[0] >= precise[0]




def test_path_exclusions_preserve_every_above_threshold_rotation():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.event_tangents import propagate_difference_cuts

    rng = np.random.default_rng(351)
    n, k = 5, 7
    x = np.array([(0, *tail) for tail in itertools.product(range(k), repeat=n-1)])
    values = rng.normal(size=len(x))
    values[[2, 33]] = [8., 9.]
    truth = np.full((n, n, k), -np.inf)
    for i, j in itertools.permutations(range(n), 2):
        np.maximum.at(truth[i, j], (x[:, j]-x[:, i]) % k, values)
    seed = np.full_like(truth, 20.)
    seed[0, 1:] = truth[0, 1:]+1e-8
    seed[1:, 0] = seed[0, 1:][:, -np.arange(k) % k]
    checked = seed.copy()
    propagate_difference_cuts(checked, 7., [0, 1, 2])
    assert np.all(checked >= truth)
    assert (checked[1, 2] <= 7.).any()


@pytest.mark.parametrize("seed", [11, 934, 1002])
def test_every_tangent_bounds_the_physical_shell(seed):
    pytest.importorskip("torch")
    from pyoptrot1d._certification.retained import RetainedBox, labeling_score
    from pyoptrot1d._certification.shell_transport import ShellTransport

    rng = np.random.default_rng(seed)
    n, k = 5, 6
    c = rng.normal(size=(n, n, k))
    d = rng.random((n, k)) > .5
    d[:, 0] = True
    d[0, 1:] = False
    d[3] = False
    d[3, 4] = True
    center = d.argmax(1)
    model = RetainedBox(c, d)
    dual = rng.normal(size=model.cost.shape)
    checker = ShellTransport(c, d, dual)
    queries, truth = [], []
    for vertex in range(1, n):
        for a in np.flatnonzero(~d[vertex]):
            shell = d.copy()
            shell[vertex] = False
            shell[vertex, a] = True
            value = max(labeling_score(c, np.array(x)) for x in itertools.product(*map(np.flatnonzero, shell)))
            for b in np.flatnonzero(d[vertex]):
                queries.append((vertex, a, b))
                truth.append(value)
    before = checker.bounds(queries, center, target=-np.inf, deadline=-np.inf)
    after = checker.bounds(queries, center, target=-np.inf, deadline=np.inf, iterations=24)
    assert np.all(after >= truth)
    assert np.all(after <= before)
    proposed = checker.gpu_bounds(queries, center, target=-np.inf, deadline=np.inf, device="cpu", iterations=12)
    assert np.all(proposed >= truth)
    assert np.all(proposed <= before)


@pytest.mark.parametrize("k", [3, 4, 5, 8])
def test_fourier_tangent_prices_bound_every_surviving_assignment(k):
    from pyoptrot1d._certification.conditional_labels import pivot_tangent_caps
    from pyoptrot1d._certification.retained import labeling_score

    rng = np.random.default_rng(140 + k)
    n = 5
    c = rng.normal(size=(n, n, k))
    y = rng.normal(size=c.shape)
    d = rng.random((n, k)) > .4
    d[:, 0] = True
    d[0, 1:] = False
    exact = np.full((n, k), -np.inf)
    for labels in itertools.product(*map(np.flatnonzero, d)):
        x = np.asarray(labels)
        value = labeling_score(c, x)
        exact[np.arange(n), x] = np.maximum(exact[np.arange(n), x], value)
    for pivot in (1, n - 1):
        checked = pivot_tangent_caps(c, y, d, pivot, deadline=np.inf, iterations=24)
        assert np.all(checked[d] >= exact[d])
        assert np.all(np.isneginf(checked[~d]))


def test_batch_label_prices_use_only_the_checked_physical_events():
    pytest.importorskip("torch")
    from pyoptrot1d._certification.event_tangents import EventTangents, price_events, price_partition
    from pyoptrot1d._certification.retained import labeling_score

    rng = np.random.default_rng(606)
    n, k = 5, 5
    c, y = rng.normal(size=(2, n, n, k))
    d = rng.random((n, k)) > .35
    d[:, 0] = True
    d[0, 1:] = False
    exact = np.full((n, k), -np.inf)
    for x in itertools.product(*map(np.flatnonzero, d)):
        x = np.asarray(x)
        exact[np.arange(n), x] = np.maximum(exact[np.arange(n), x], labeling_score(c, x))
    candidates = d.copy()
    candidates[0] = False
    i, a = np.where(candidates)
    model = EventTangents(c, y, d)
    free = rng.normal(size=(len(i), n, k))
    assert np.all(model.check(i, a, free) >= exact[i, a])
    caps = price_events(c, y, rng.random(c.shape), d, candidates, np.inf, np.inf, "cpu")
    assert np.all(caps[candidates] >= exact[candidates])
    assert np.all(np.isposinf(caps[~candidates]))
    bound = price_partition(c, y, rng.random(c.shape), d, np.inf, np.inf, "cpu", max_branches=24)
    assert np.isfinite(bound[d]).all() and np.all(bound[d] >= exact[d])
    fixed = np.array([[1, 3], [3, 2]])
    a = np.array([[np.flatnonzero(d[v])[-1] for v in row] for row in fixed])
    estimates = model.check(fixed, a, rng.normal(size=(2, n, k)))
    zeros = model.check(fixed, a, np.zeros((2, n, k)))
    for row, (pivots, angles) in enumerate(zip(fixed, a)):
        sub = d.copy()
        sub[pivots] = False
        sub[pivots, angles] = True
        truth = max(labeling_score(c, np.array(x)) for x in itertools.product(*map(np.flatnonzero, sub)))
        assert min(estimates[row], zeros[row]) >= truth


def test_lift_of_repaired_multiplier_preserves_each_quadratic_value():
    from pyoptrot1d._certification.repair import repair_bounds
    from pyoptrot1d._certification.retained import RetainedBox, lift_repair_dual

    rng = np.random.default_rng(872)
    n, k = 4, 5
    c = rng.normal(size=(n, n, k))
    old = rng.random((n, k)) > .55
    old[:, 0] = True
    old[0, 1:] = False
    new = rng.random((n, k)) > .35
    new[:, 0] = True
    new[0] = old[0]
    y = rng.normal(size=RetainedBox(c, old).cost.shape)
    lifted = lift_repair_dual(c, old, y, new, 2.3)
    v, a = np.where(new)
    i, b = np.where(old)
    mapped = np.tile(np.arange(k), (n, 1))
    for j in range(1, n):
        missing = np.flatnonzero(new[j] & ~old[j])
        if len(missing):
            _, mapped[j, missing] = repair_bounds(c, old, j, missing)
    for x in itertools.product(*map(np.flatnonzero, new)):
        x = np.array(x)
        physical, virtual = x[v] == a, mapped[i, x[i]] == b
        assert physical @ lifted @ physical == pytest.approx(virtual @ y @ virtual)
