import itertools
import time

import numpy as np
import pytest

from pyoptrot1d._certification.retained import labeling_score
from pyoptrot1d._certification.rotated_fusions import (
    _checked_spin_upper, _price_spin, certify_fusions, count_price_ties, covered_count, exterior_pattern,
    fusion_cover_upper,
)


def test_all_binary_fusions_and_union_sizes_on_original_directed_scores():
    rng = np.random.default_rng(1206)
    n, k = 6, 4
    g = np.r_[0, rng.integers(k, size=n-1)]
    h = (g+np.arange(n)) % k
    c = rng.normal(size=(n, n, k))
    c[2, 3, :] = 0
    u, witness, visited = certify_fusions(c, g, h, 50.)
    covered, exact = set(), np.full((k,k), -np.inf)
    selected = rng.random((k,k)) < .6
    for s, t in itertools.product(range(k), repeat=2):
        for a in itertools.product(*[{(i+s) % k, (j+t) % k} for i,j in zip(g[1:], h[1:])]):
            val = labeling_score(c, np.r_[0,a])
            exact[s,t] = max(exact[s,t], val)
            if selected[s,t]:
                covered.add(a)
    assert np.all(exact <= u)
    assert visited >= k*k and labeling_score(c, witness) <= u.max()
    assert covered_count(g.astype('uint8'), h.astype('uint8'), k, selected) == len(covered)
    fallback, _, visits = certify_fusions(c, g, g, 0., deadline=time.perf_counter()-1)
    assert visits == 0 and np.all(fallback >= exact)
    assert covered_count(g, g, k, selected) is None


def test_dyadic_gram_and_branch_include_every_spin():
    rng = np.random.default_rng(81)
    m = 9
    mat = np.triu(rng.integers(-18, 25, size=(m,m)), 1)/8
    mat += mat.T.copy()
    field = rng.integers(-12, 9, size=m)/4
    spin = np.array(list(itertools.product((-1,1), repeat=m)))
    value = (spin*(field+spin@mat)).sum(1)
    assert _checked_spin_upper(0., field, mat, rng.normal(size=m+1)) >= value.max()
    count = [0]
    bound = _price_spin(0., field, mat, spin[0].astype(float), value.max()-.01, np.inf, count)
    assert count[0] > 1 and bound >= value.max()


@pytest.mark.parametrize('pair_vertices', [None, [0,4], [3,0], [2,4]])
def test_price_cover_matches_exhaustive_maximum(pair_vertices):
    rng = np.random.default_rng(1208)
    n, k = 6, 4
    g = np.r_[0,rng.integers(k,size=n-1)]
    h = (g+np.arange(n)) % k
    cap = rng.integers(6,14,(n,k)).astype(float)
    cap[0,0] = 13
    region = rng.integers(3,11,(k,k)).astype(float)
    kept = rng.random((n,k))<.55
    kept[np.arange(n),g] = True
    kept[0,1:] = False
    pair = None if pair_vertices is None else dict(vertices=pair_vertices, upper_bounds=[9., 6., 10., 12.])
    def price(x):
        val = min(13., cap[np.arange(n),x].min())
        if kept[np.arange(n),x].all():
            val = min(val, 8.)
        if pair:
            i,j = pair_vertices
            val = min(val,pair['upper_bounds'][(x[j]-x[i]) % k])
        for s,t in itertools.product(range(k),repeat=2):
            if np.all(((x[1:]-g[1:]) % k == s) | ((x[1:]-h[1:]) % k == t)):
                val = min(val,region[s,t])
        return val
    full, x = fusion_cover_upper(cap,g,h,region,kept,8.,13.,pair=pair)
    assert full == max(price(np.r_[0,tail]) for tail in itertools.product(range(k),repeat=n-1))
    if x is not None:
        assert price(x) == full
    assert fusion_cover_upper(cap,g,h,region,kept,8.,13.,pair=pair,deadline=0.)[0] >= full
    eligible = 0
    for tail in itertools.product(range(k),repeat=n-1):
        x = np.r_[0,tail]
        allowed = cap[np.arange(n),x].min() >= 9.
        if pair:
            i,j = pair_vertices
            allowed &= pair["upper_bounds"][(x[j]-x[i]) % k] >= 9.
        eligible += int(allowed)
    assert count_price_ties(cap,9.,pair) == eligible


def test_cover_closes_when_high_prices_require_two_rotated_patterns():
    g = np.array([0,1,0,2,2]); h = np.array([0,3,3,1,0]); k = 4
    nodes = np.arange(len(g)); prices = np.full((len(g),k), 6.)
    prices[nodes,g] = prices[nodes,h] = 20.
    regions = np.full((k,k),20.)
    regions[0,0] = 8.
    kept = np.zeros_like(prices,bool)
    assert fusion_cover_upper(prices,g,h,regions,kept,5.,20.)[0] == 8.
    rng = np.random.default_rng(45)
    c = rng.normal(size=(len(g), len(g), k))
    pair = dict(vertices=[0,2],upper_bounds=[9.,10.,11.,12.])
    x = exterior_pattern(c,g,kept,prices,pair)
    assert x[0] == 0 and min(prices[nodes,x].min(),pair['upper_bounds'][x[2]]) == 12.


def test_expanding_one_vertex_closes_the_exterior_price_disjunction():
    n,k=5,4
    g=np.array([0,0,1,2,3])
    h=np.array([0,2,0,1,1])
    cap=np.full((n,k),2.)
    cap[np.arange(n),g]=cap[np.arange(n),h]=12.
    cap[3,:]=12.
    core=np.full((k,k),12.)
    core[0,0]=7.
    expanded=np.full_like(core,12.)
    expanded[0,0]=8.
    kept=np.zeros_like(cap,bool)
    assert fusion_cover_upper(cap,g,h,core,kept,2.,12.)[0]==12.
    assert fusion_cover_upper(cap,g,h,core,kept,2.,12.,expanded=expanded)[0]==8.
    # A second exception is still a physical completion.
    cap[1,:]=12.
    assert fusion_cover_upper(cap,g,h,core,kept,2.,12.,expanded=expanded)[0]==12.


def test_every_exception_upper_bounds_the_rounded_directed_measurements():
    from pyoptrot1d._certification.fusion_escapes import _EdgePrices, _UNIT, certify_one_exception
    from pyoptrot1d._core import _fusion_escape_upper

    n,k=6,4
    rng=np.random.default_rng(4501)
    c=rng.normal(size=(n,n,k))
    c[2,3]=-c[3,2,(-np.arange(k)) % k]+2**-29
    g=np.r_[0,rng.integers(k,size=n-1)]
    h=np.r_[0,rng.integers(k,size=n-1)]
    core=np.zeros((k,k))
    exact=np.full_like(core,-np.inf)
    distinct=set()
    data=_EdgePrices(c,g)
    raw=np.ceil(c*_UNIT)/_UNIT
    for delta in range(k):
        secondary=(h[1:]+delta) % k
        for s in range(k):
            t=(s+delta) % k
            choices=[{a,b} for a,b in zip((g[1:]+s)%k,(secondary+s)%k)]
            core[s,t]=max(labeling_score(c,np.r_[0,tail]) for tail in itertools.product(*choices))+1e-10
        col=(np.arange(k)+delta) % k
        repaired,to_h=data.repair(secondary,core[np.arange(k),col])
        pair,fields,constants,corrections=data.binary_tables(secondary,to_h)
        qs=np.array(list(itertools.product(range(k),range(n-1),range(k))),dtype=np.int64)
        prices=_fusion_escape_upper(pair,fields,constants,corrections,qs,-(1 << 40),10.,1)
        for (s,v,q),price in zip(qs,prices):
            t=(s+delta) % k
            maximum=-np.inf
            for tail in itertools.product((0,1),repeat=n-2):
                y=np.insert(np.asarray(tail),v,0)
                x=np.r_[0,(np.where(y,secondary,g[1:])+s) % k]
                x[v+1]=(q+s) % k
                value=labeling_score(c,x)
                predicted=constants[s,v,q]+(fields[s]+corrections[v,q])@y+(y@pair@y)//2
                # Binary coefficients were formed with v removed.
                assert abs(predicted/_UNIT-labeling_score(raw,x))<1e-10
                assert value<=repaired[s,v,q]+1e-12
                exact[s,t]=max(exact[s,t],value)
                maximum=max(maximum,predicted)
                distinct.add(tuple(x))
            assert price==maximum
    result=certify_one_exception(c,g,h,core,13.)
    assert np.all(np.array(result["phase_upper"])>=exact-1e-12)
    assert result["union_size_upper"]>=len(distinct)
    fallback=certify_one_exception(c,g,h,core,0.,deadline=time.perf_counter()-1)
    assert np.all(np.array(fallback["phase_upper"])>=exact-1e-12)
    assert fallback["total_cases"]==(n-1)*(k*k*(k-2)+k)


def test_signed_integer_graph_cut_equals_exhaustive_branch_optimum():
    from pyoptrot1d._core import _fusion_escape_upper

    n,k=12,4
    rng=np.random.default_rng(8392)
    pair=np.triu(rng.integers(-70,70,size=(n,n)),1)
    pair+=pair.T.copy()
    fields=rng.integers(-50,50,size=(k,n))
    constants=rng.integers(-150,150,size=(k,n,k))
    corrections=rng.integers(-9,9,size=(n,k,n))
    queries=np.array(list(itertools.product(range(k),[3],range(k))),dtype=np.int64)
    y=np.insert(np.array(list(itertools.product((0,1),repeat=n-1))),3,0,axis=1)
    bilinear=((y@pair)*y).sum(1)//2
    exact=np.array([(constants[s,v,q]+y@(fields[s]+corrections[v,q])+bilinear).max() for s,v,q in queries])
    def priced(cutoff,seconds):
        return _fusion_escape_upper(pair,fields,constants,corrections,queries,cutoff,seconds,2)
    assert np.array_equal(priced(-10000,10.),exact)
    assert (priced(10000,10.)>=exact).all()
    assert (priced(0,0.)==np.iinfo(np.int64).max).all()


def test_number_of_distinct_expanded_assignments():
    from pyoptrot1d._certification.fusion_escapes import expansion_volume

    k=5
    g=np.array([0,1,0,2,3,4,1])
    h=(g+np.array([0,0,0,1,2,3,4])) % k
    tails=np.array(list(itertools.product(range(k),repeat=len(g)-1)))
    covered=np.zeros(len(tails),bool)
    for s,t in itertools.product(range(k),repeat=2):
        errors=(tails!=(g[1:]+s)%k)&(tails!=(h[1:]+t)%k)
        covered |= errors.sum(1)<=1
    upper,volume=expansion_volume(g,h,k)
    assert volume==covered.sum()<=upper
    assert expansion_volume(g,g,k)[1] is None


@pytest.mark.parametrize('anchors', [(1,3), (2,0)])
def test_merged_anchor_envelope_bounds_every_original_assignment(anchors):
    from pyoptrot1d._certification.sibling_cuts import rotation_group_problem

    n,k = 5,4
    c = np.random.default_rng(1012).normal(size=(n,n,k))
    for phases in ([1],[0,1,3]):
        sub, order = rotation_group_problem(c,anchors,phases)
        for tail in itertools.product(range(k),repeat=n-1):
            x = np.r_[0,tail]
            a,b = anchors
            if (x[b]-x[a]) % k not in phases:
                continue
            value = labeling_score(c,x)
            merged = labeling_score(sub,(x[order]-x[a]) % k)
            assert merged >= value-2e-14
            if len(phases)==1:
                assert abs(merged-value)<1e-12


def test_scope_of_peak_rotation_pricing(monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from pyoptrot1d._certification import reference
    from pyoptrot1d._certification.sibling_cuts import price_peak_rotations

    n,k=5,4
    c=np.random.default_rng(183).normal(size=(n,n,k))
    g=np.arange(n)%k
    pair=dict(vertices=[2,3],upper_bounds=[71.,73.,72.,70.])
    def brute(sub, labels, **kwargs):
        exact=max(labeling_score(sub,np.r_[0,tail]) for tail in itertools.product(range(k),repeat=len(sub)-1))
        return SimpleNamespace(upper_bounds=np.full(k,exact),anchors=(0,1))
    monkeypatch.setattr(reference,'reference_bound',brute)
    upper,groups=price_peak_rotations(c,g,pair,time.perf_counter()+30,'cpu',1)
    assert groups[0]['phases']==[1,2]
    assert upper.max()<70.
    from pyoptrot1d._certification.sibling_cuts import rotation_tree_box_upper
    assert groups[0]["conditional_pair"]["vertices"] == [2,0]
    pricing=dict(vertices=pair["vertices"],upper_bounds=upper,groups=groups)
    for tail in itertools.product(range(k),repeat=n-1):
        x=np.r_[0,tail]
        domain=np.zeros((n,k),bool)
        domain[np.arange(n),x]=True
        assert rotation_tree_box_upper(pricing,domain) >= labeling_score(c,x)-1e-12


def test_omitted_conflict_prices_every_label_with_the_rest_unrestricted():
    from pyoptrot1d._certification.omitted_conflicts import ConflictPrices, conflict_box_upper
    from pyoptrot1d._certification.sibling_cuts import fourier_sibling_caps

    n, k = 6, 4
    rng = np.random.default_rng(2105)
    c = rng.normal(size=(n, n, k))
    anchors, v, h = [2, 4], 1, [3, 0]
    model = ConflictPrices(c, anchors, h, v)
    row = dict(anchors=anchors, anchor_labels=h, vertex=v, fit_label=2, tangent_steps=8)
    dual = rng.normal(size=model.table(2).shape)
    sibling = fourier_sibling_caps(
        model.table(2), model.offset - model.offset[2],
        model.fields - model.fields[2], dual, 0., np.inf, iterations=8,
    )
    upper = np.minimum(model.upper(dual), sibling)
    row['upper_bounds'] = upper
    for tail in itertools.product(range(k), repeat=n - 1):
        x = np.r_[0, tail]
        s = (x[anchors] - h) % k
        mask = np.eye(k, dtype=bool)[x]
        if s[0] != s[1]:
            assert conflict_box_upper([row], mask) == np.inf
            continue
        a = (x[v] - s[0]) % k
        y = np.r_[0, (x[model.free] - s[0]) % k]
        physical = labeling_score(c, x)
        reduced = labeling_score(model.table(a), y)
        assert physical <= reduced + 1e-12 <= physical + 1e-5
        assert min(upper[a], conflict_box_upper([row], mask)) >= physical


def test_full_cover_uses_all_common_rotations_of_a_conditional_conflict():
    n,k=5,4
    g=np.zeros(n,dtype=int)
    cap=np.full((n,k),7.)
    cap[1,2]=cap[3,0]=cap[2,1]=15.
    cap[0,0]=15.
    cap[4,:]=15.
    core=np.full((k,k),15.)
    kept=np.zeros_like(cap,bool)
    conflict=dict(anchors=[1,3],anchor_labels=[1,3],vertex=2,upper_bounds=[9.,11.,13.,14.])
    # The only peak labels at the anchors give a common rotation of +1.
    assert fusion_cover_upper(cap,g,g,core,kept,0.,15.,conflicts=[conflict])[0]==9.
    cap[3,2]=15.
    assert fusion_cover_upper(cap,g,g,core,kept,0.,15.,conflicts=[conflict])[0]==15.
    widened=dict(conflict,anchor_domains=[[1],[1,3]])
    assert fusion_cover_upper(cap,g,g,core,kept,0.,15.,conflicts=[widened])[0]==9.

    rng=np.random.default_rng(81914)
    cap=rng.integers(7,15,(n,k)).astype(float)
    extra=dict(anchors=[4],anchor_labels=[3],vertex=2,upper_bounds=[8.,6.,10.,11.])
    def price(x):
        bound=cap[np.arange(n),x].min()
        for r in (conflict,extra):
            shift=(x[r['anchors']]-r['anchor_labels']) % k
            if (shift==shift[0]).all():
                bound=min(bound,r['upper_bounds'][(x[r['vertex']]-shift[0]) % k])
        return bound
    exact=max(price(np.r_[0,t]) for t in itertools.product(range(k),repeat=n-1))
    assert fusion_cover_upper(cap,g,g,core,kept,0.,15.,conflicts=[conflict,extra])[0]==exact


def test_cpu_conflict_strictly_excludes_a_joint_assignment_of_omitted_labels():
    from pyoptrot1d._certification.omitted_conflicts import price_omitted_conflicts

    n, k = 8, 4
    g = np.zeros(n, dtype=np.intp)
    h = np.arange(n) % k
    h[h == 0] = 1
    h[0] = 0
    c = np.zeros((n, n, k))
    i, j = np.triu_indices(n, 1)
    c[i, j, 0] = 1
    kept = np.eye(k, dtype=bool)[g]
    lower = labeling_score(c, g) - 1e-8
    grid = price_omitted_conflicts(c, g, h, kept, lower, lower / .99, time.perf_counter() + 10., "cpu", 1)
    assert len(grid) == 1
    row = grid[0]
    assert row["strict_labels"] > 0 and row["upper_bounds"][row["fit_label"]] < lower
    assert not price_omitted_conflicts(c, g, h, kept, lower, lower / .99, 0., "cpu", 1)


def test_joint_window_admissions_cover_every_combination_and_common_shift():
    from pyoptrot1d._certification.omitted_windows import OmittedWindows

    n, k = 6, 4
    rng = np.random.default_rng(741)
    c = rng.normal(size=(n, n, k))
    anchors = np.array([3, 4, 1])
    h = np.array([0, 3, 1, 2, 0, 3])
    fixed = OmittedWindows(c, anchors, h)
    fields = rng.normal(size=(len(fixed.free), k))
    original = fixed.field.sum(0)
    for i, a in [(1, 2), (2, 0), (1, 1)]:
        before = fields + fixed.field.sum(0) - original
        caps = fixed.addition_prices(0., before, ~fixed.allowed)
        fixed.admit(i, a)
        table = fixed.table()
        direct = table[0, 0, 0] + (fields + 2 * table[0, 1:] - original).max(1).sum()
        np.testing.assert_allclose(caps[i, a], direct, atol=1e-12, rtol=0.)
    matched = 0
    for tail in itertools.product(range(k), repeat=n - 1):
        x = np.r_[0, tail]
        s = (x[anchors[0]] - h[anchors[0]]) % k
        inside = fixed.allowed[np.arange(len(anchors)), (x[anchors] - s) % k].all()
        if inside:
            y = np.r_[0, (x[fixed.free] - s) % k]
            assert labeling_score(c, x) <= labeling_score(table, y) + 1e-12
            matched += 1
    assert matched == np.prod(fixed.allowed.sum(1)) * k ** (n - len(anchors))


def test_repriced_negative_gram_tangent_bounds_each_admitted_product():
    torch=pytest.importorskip("torch")
    from pyoptrot1d._certification.omitted_windows import WindowTangents

    rng=np.random.default_rng(634)
    m,k=4,3
    b=rng.normal(size=(1+m*k,5))
    field=rng.normal(size=(3,m,k))
    const=rng.normal(size=3)
    with torch.no_grad():
        tangent=WindowTangents(b,m,k,"cpu")
        upper,directions=tangent.fit(const,field,-np.inf,time.perf_counter()+10.)
        extra,linear=tangent.terms(directions)
    reconstructed=const+extra.numpy()+(field+linear.numpy()).max(2).sum(1)
    np.testing.assert_allclose(upper,reconstructed,rtol=1e-10,atol=1e-10)
    for a in itertools.product(range(k),repeat=m):
        labels=np.array(a)
        gram=b[0]+b[1+np.arange(m)*k+labels].sum(0)
        scores=const+field[:,np.arange(m),labels].sum(1)-gram@gram
        assert np.all(scores<=upper)


@pytest.mark.parametrize("seed", [18, 52, 101])
def test_ranked_group_exit_substitutions_match_raw_enumeration(seed):
    from pyoptrot1d._certification.group_exits import price_group_exits

    n, k = 7, 4
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(n, n, k))
    guide = np.r_[0, rng.integers(k, size=n - 1)]
    groups = np.r_[0, np.repeat(np.arange(3), 2)]
    mask = rng.random((n, k)) < .12
    mask[np.arange(n), guide] = True
    mask[0] = np.arange(k) == 0
    members = [np.flatnonzero((groups == g) & (np.arange(n) > 0)) for g in range(3)]
    options = []
    for group in members:
        row = []
        for i in group:
            for a in range(k):
                y = guide.copy()
                y[i] = a
                if a != guide[i] and not any(mask[group, (y[group] - s) % k].all() for s in range(k)):
                    row.append((i, a))
        options.append(row)
    family = []
    for edits in itertools.product(*options):
        for shift in range(k):
            y = guide.copy()
            for i, a in edits:
                y[i] = a
            y[1:] = (y[1:] + shift) % k
            family.append((labeling_score(c, y), y))
    family.sort(key=lambda row: -row[0])
    domain = mask.copy()
    expected = []
    for score, y in family:
        if not domain[np.arange(n), y].all() and len(set((y[1:] - guide[1:]) % k)) > 2:
            expected.append(y)
            domain[np.arange(n), y] = True
    proposals, info = price_group_exits(c, mask, mask, groups, guide, 100)
    assert info["assignments"] == len(family)
    assert np.array_equal(proposals, np.asarray(expected).reshape(-1, n))
    if family:
        assert info["best"] == pytest.approx(family[0][0], abs=1e-10)
        assert family[0][0] <= info["upper"] < family[0][0] + 1e-6
        _, early = price_group_exits(c, mask, mask, groups, guide, 1, deadline=-np.inf)
        assert early["best"] is None and early["upper"] >= family[0][0]


def test_fully_translatable_group_has_no_exits():
    from pyoptrot1d._certification.group_exits import price_group_exits

    c = np.ones((7, 7, 4))
    mask = np.ones((7, 4), dtype=bool)
    groups = np.r_[0, np.repeat(np.arange(3), 2)]
    guide = np.zeros(7, dtype=int)
    x, info = price_group_exits(c, mask, mask, groups, guide, 10)
    assert x.shape == (0, 7) and info["assignments"] == 0 and info["upper"] is None
