"""JC02 observable row validity, numerical boundaries and native ownership."""

import copy
import math
from fractions import Fraction as F
from itertools import product

import pytest
from discopt._relax import path_cuts as pc


def fixture(bounds=((0, 1),) * 4):
    spec = dict(
        n_orig=4,
        n_cols=11,
        term_kind=[1] * 4,
        term_i=list(range(4)),
        term_out=[4, 5, 6, 7],
        term_p=[2] * 4,
        blf_w=[8, 9, 10],
        blf_a_ptr=[0, 1, 2, 3],
        blf_b_ptr=[0, 1, 2, 3],
        blf_a_cols=[0, 1, 2],
        blf_b_cols=[1, 2, 3],
        blf_a_coeffs=[1] * 3,
        blf_b_coeffs=[1] * 3,
        blf_a_const=[0] * 3,
        blf_b_const=[0] * 3,
        global_lo=[a for a, b in bounds] + [0] * 7,
        global_hi=[b for a, b in bounds] + [100] * 7,
        integrality=[0] * 11,
    )
    # Strict all-triple/PSD/RLT witness from the released component, then mixed
    # with atom (1/2,...,1/2). This is independent of the native baseline.
    m = [F(21, 200), F(69, 250), F(69, 250), F(21, 200)]
    q = [F(3, 50), F(181, 1000), F(181, 1000), F(3, 50)]
    p = [F(19, 200), F(0), F(19, 200)]
    m = [F(999, 1000) * a + F(1, 2000) for a in m]
    q = [F(999, 1000) * a + F(1, 4000) for a in q]
    p = [F(999, 1000) * a + F(1, 4000) for a in p]
    lower = [F(a) for a, b in bounds]
    w = [F(b) - a for a, b in bounds]
    x = [lower[i] + w[i] * m[i] for i in range(4)]
    x += [lower[i] ** 2 + 2 * lower[i] * w[i] * m[i] + w[i] ** 2 * q[i] for i in range(4)]
    x += [
        lower[i] * lower[i + 1]
        + lower[i] * w[i + 1] * m[i + 1]
        + w[i] * lower[i + 1] * m[i]
        + w[i] * w[i + 1] * p[i]
        for i in range(3)
    ]
    return spec, list(map(float, x))


def graph_point(atom):
    return list(atom) + [a * a for a in atom] + [atom[i] * atom[i + 1] for i in range(3)]


def test_strict_witness_and_scalar_degeneracies():
    s, x = fixture()
    source = pc._source(s)
    m, q, p = pc._moments(source, x, (0, 1, 2, 3), (0, 0, 0, 0))
    assert float(
        1 + 9 * sum(q) - 18 * p[0] + 18 * p[1] - 18 * p[2] + 6 * (m[0] - m[1] - m[2] + m[3])
    ) == pytest.approx(-64183 / 500000)
    U, value = pc._price(m, q, p)
    assert 0 <= U <= pc.MAX_U and value < F(-1, 8)
    assert pc._price([0] * 4, [0] * 4, [0] * 3) == (0, 1)
    assert pc._price([0, 1, 0, 0], [0] * 4, [0] * 3) == (pc.MAX_U, 1 - 2 * pc.MAX_U)
    assert pc._price([0] * 4, [-1, 0, 0, 0], [0] * 3) == (pc.MAX_U, 1 - pc.MAX_U**2)


@pytest.mark.parametrize(
    "bounds", [((0, 1),) * 4, ((-3, 7), (2, 5), (-2, 2), (0, 9)), ((0, 2**-4),) * 4]
)
def test_export_graph_atoms_reflections_and_square_slack(bounds):
    s, x = fixture(bounds)
    source = pc._source(s)
    count = 0
    for flags in product((0, 1), repeat=4):
        # Build a query reflected in normalized coordinates so each orientation
        # has the same strict separating witness.
        unit, ux = fixture()
        m = ux[:4]
        q = ux[4:8]
        p = ux[8:]
        rm = [1 - a if f else a for a, f in zip(m, flags)]
        rq = [1 - 2 * a + b if f else b for a, b, f in zip(m, q, flags)]
        rp = []
        for i in range(3):
            c, d = flags[i : i + 2]
            t = 1 - 2 * c
            u = 1 - 2 * d
            rp.append(c * d + c * u * m[i + 1] + t * d * m[i] + t * u * p[i])
        lower = [a for a, b in bounds]
        w = [b - a for a, b in bounds]
        query = [lower[i] + w[i] * rm[i] for i in range(4)]
        query += [lower[i] ** 2 + 2 * lower[i] * w[i] * rm[i] + w[i] ** 2 * rq[i] for i in range(4)]
        query += [
            lower[i] * lower[i + 1]
            + lower[i] * w[i + 1] * rm[i + 1]
            + w[i] * lower[i + 1] * rm[i]
            + w[i] * w[i + 1] * rp[i]
            for i in range(3)
        ]
        row = pc._export(source, (0, 1, 2, 3), flags, F(3), query)
        assert row is not None
        cols, a, rhs = row
        count += 1
        assert sum(F(v) * F(query[c]) for c, v in zip(cols, a)) > F(rhs)
        # Independent exact evaluation over graph points; no float tolerance.
        for z in product((F(0), F(1, 3), F(1, 2), F(1)), repeat=4):
            atom = [F(lower[i]) + F(w[i]) * z[i] for i in range(4)]
            point = graph_point(atom)
            assert sum(F(v) * point[c] for c, v in zip(cols, a)) <= F(rhs)
            # The final <= row must recede downward on square slack.
            for c in range(4, 8):
                assert dict(zip(cols, a)).get(c, 0) <= 0
    assert count == 16


def test_directed_rounding_and_refusals(monkeypatch):
    q = F(1, 10)
    assert F(pc._down(q)) <= q
    s, x = fixture()
    sep = pc.make_separator(s)
    assert sep(x) and sep(x) == []  # one-shot lifetime
    for field, value in [("n_orig", 33), ("n_cols", 1025)]:
        bad = copy.deepcopy(s)
        bad[field] = value
        assert pc.make_separator(bad) is None
    for field, value in [
        ("global_hi", [math.inf] * 11),
        ("global_hi", [0] * 11),
        ("blf_a_coeffs", [2] * 3),
        ("blf_a_const", [1] * 3),
        ("term_p", [3] * 4),
        ("integrality", [1] * 11),
    ]:
        bad = copy.deepcopy(s)
        bad[field] = value
        assert pc.make_separator(bad) is None
    assert pc.make_separator({}) is None
    for query in [x[:-1], [math.nan] * 11, [math.inf] * 11]:
        assert pc.make_separator(s)(query) == []
    assert pc.make_separator(s, deadline=0)(x) == []
    narrow, nx = fixture(((0, 2**-12),) * 4)
    assert pc.make_separator(narrow)(nx) == []  # separation lost to coefficient scaling
    monkeypatch.setattr(pc, "MAX_BITS", 8)
    assert pc.make_separator(s)(x) == []


def native_spec():
    from pathlib import Path

    from discopt._relax.spatial_producer import build_spatial_kernel_spec
    from discopt.modeling import from_nl

    model = from_nl(str(Path(__file__).parent / "data/minlplib/nvs13.nl"))
    return model, build_spatial_kernel_spec(model)


def test_native_root_hook_inheritance_and_validation():
    from discopt import _rust

    _, spec = native_spec()
    assert spec is not None
    kw = {k: v for k, v in spec.items() if not k.startswith("meta_")}
    baseline = _rust.solve_spatial_tree_py(**kw, max_nodes=3)
    calls = []

    def separate(x):
        calls.append(x.copy())
        return [([0], [1.0], 10.0)]  # valid original box row

    result = _rust.solve_spatial_tree_py(**kw, max_nodes=3, path_cut_callback=separate)
    assert len(calls) == 1 and len(calls[0]) == spec["n_cols"]
    assert result["n_cuts_added"] == 1
    assert result["bound"] <= result["incumbent"] if result["incumbent"] is not None else True
    assert result["n_lp_solves"] >= baseline["n_lp_solves"]
    with pytest.raises(ValueError, match="invalid path row"):
        _rust.solve_spatial_tree_py(
            **kw, max_nodes=1, path_cut_callback=lambda x: [([spec["n_cols"]], [1.0], 0.0)]
        )
    with pytest.raises(RuntimeError, match="callback failed"):

        def fail(x):
            raise RuntimeError("callback failed")

        _rust.solve_spatial_tree_py(**kw, max_nodes=1, path_cut_callback=fail)


def test_default_route_switch_off_has_no_carrier_work(monkeypatch):
    from discopt import _rust

    calls = []
    real = _rust.solve_spatial_tree_py

    def spy(**kw):
        calls.append("path_cut_callback" in kw)
        return real(**kw)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", spy)
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    monkeypatch.delenv("DISCOPT_QUADRATIC_PATH_CUTS", raising=False)

    def forbidden(*args):
        raise AssertionError("OFF scanned carriers")

    with monkeypatch.context() as m:
        m.setattr(pc, "make_separator", forbidden)
        model, _ = native_spec()
        model.solve(max_nodes=1, time_limit=600, deterministic=True, threads=1)
    assert calls and not any(calls)
    monkeypatch.setenv("DISCOPT_QUADRATIC_PATH_CUTS", "1")
    model, _ = native_spec()
    model.solve(max_nodes=1, time_limit=600, deterministic=True, threads=1)
    assert calls[-1]


def test_actual_native_activation_after_ordinary_oa():
    from discopt import _rust

    model, _ = native_spec()
    from discopt._relax.spatial_producer import build_spatial_kernel_spec

    # A specified root sub-box, also reached by ordinary presolve on nvs13.
    # The separate release check proves default Model.solve activation.
    spec = build_spatial_kernel_spec(model, bounds=([0] * 5, [10, 12, 11, 13, 12]))
    kw = {k: v for k, v in spec.items() if not k.startswith("meta_")}
    off = _rust.solve_spatial_tree_py(**kw, max_nodes=1, cut_rounds_root=30, cut_rounds_node=3)
    calls = []
    sep = pc.make_separator(spec)

    def callback(x):
        rows = sep(x)
        calls.append(rows)
        return rows

    on = _rust.solve_spatial_tree_py(
        **kw, max_nodes=1, cut_rounds_root=30, cut_rounds_node=3, path_cut_callback=callback
    )
    assert len(calls) == 1 and len(calls[0]) > 0
    assert on["n_cuts_added"] == off["n_cuts_added"] + len(calls[0])
    assert off["root_bound"] - 1e-6 <= on["root_bound"] <= -585.2 + 1e-6


def test_fan_identity_and_rational_scale_export():
    # Independent polynomial identity on both branches, with zeros and ties.
    for a, b, g, d, e in product((F(0), F(1, 3), F(2)), repeat=5):
        h = (
            a * a
            + b * b
            + g * g
            + d * d
            + e * e
            - 2 * a * b
            - 2 * b * g
            - 2 * g * d
            - 2 * d * e
            + 2 * a * g
            + 2 * b * d
            + 2 * g * e
        )
        proof = (
            (b - g + d - e) ** 2 + a * a + 2 * a * g + 2 * (e - a) * b
            if e >= a
            else (a - b + g - d) ** 2 + e * e + 2 * e * g + 2 * (a - e) * d
        )
        assert h == proof and proof >= 0
    s, x = fixture()
    source = pc._source(s)
    row = pc._export(source, (0, 1, 2, 3), (0, 0, 0, 0), F(10, 3), x)
    assert row is not None
    cols, coefs, rhs = row
    for atom in product((F(0), F(3, 10), F(1)), repeat=4):
        point = graph_point(atom)
        assert sum(F(a) * point[c] for c, a in zip(cols, coefs)) <= F(rhs)
    for change in ["square_alias", "product_alias"]:
        bad = copy.deepcopy(s)
        if change == "square_alias":
            bad["term_out"][1] = bad["term_out"][0]
        else:
            bad["blf_w"][0] = bad["term_out"][0]
        assert pc.make_separator(bad) is None


@pytest.mark.parametrize("isolated_continuous", [False, True])
def test_dense_binary_source_refuses_with_linear_type_work(isolated_continuous):
    # Dense binary sources are known redundant. Refusal must happen before
    # enumerating their four-role combinations, independently of wall time.
    n = 32
    pairs = list(product(range(n), repeat=2))
    pairs = [(i, j) for i, j in pairs if i < j and (not isolated_continuous or j < n - 1)]
    spec, _ = fixture()
    nc = 2 * n + len(pairs)
    spec.update(
        n_orig=n,
        n_cols=nc,
        term_kind=[1] * n,
        term_i=list(range(n)),
        term_out=list(range(n, 2 * n)),
        term_p=[2] * n,
        blf_w=list(range(2 * n, nc)),
        blf_a_ptr=list(range(len(pairs) + 1)),
        blf_b_ptr=list(range(len(pairs) + 1)),
        blf_a_cols=[i for i, j in pairs],
        blf_b_cols=[j for i, j in pairs],
        blf_a_coeffs=[1] * len(pairs),
        blf_b_coeffs=[1] * len(pairs),
        blf_a_const=[0] * len(pairs),
        blf_b_const=[0] * len(pairs),
        global_lo=[0] * nc,
        global_hi=[1] * nc,
    )

    class Types:
        def __init__(self):
            self.reads = 0

        def __getitem__(self, index):
            self.reads += 1
            assert self.reads <= 2 * n, "binary refusal enumerated paths"
            return 0 if isolated_continuous and index == n - 1 else 1

    types = Types()
    spec["integrality"] = types
    assert pc.make_separator(spec) is None
    assert types.reads <= 2 * n
