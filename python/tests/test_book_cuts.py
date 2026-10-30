"""JC03 mathematical, source, export and actual native-root contracts."""

import math
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from discopt import _rust
from discopt._relax import book_cuts as book
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt.modeling import from_nl

pytestmark = pytest.mark.relaxation

# Independent observed native point after 30 ordinary convex-cut rounds, nvs13.
POINT = [
    2.115111022037641,
    6.398260087637454,
    2.890122877775767,
    2.015420467312739,
    7.617571392851892,
    21.15111022037712,
    40.7791210516483,
    1.5413516555324691,
    0.0,
    71.28577921739887,
    23.26622124241483,
    0.0,
    0.0,
    7.361227017121211,
    24.189977765870115,
    0.0,
    34.681474533310144,
    0.0,
    24.185045607753977,
    0.0,
]


def spec_and_maps(bounds=None):
    if bounds is None:
        bounds = [(0, 10), (0, 12), (0, 11), (0, 13), (0, 12)]
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    # Column order matches nvs13, including zero-coefficient source products.
    edges = [(0, 2), (0, 3), (0, 4), (1, 2), (1, 4), (2, 3), (2, 4), (0, 1), (1, 3), (3, 4)]
    s = dict(
        n_orig=5,
        n_cols=20,
        global_lo=np.array([b[0] for b in bounds] + [0] * 15, dtype=float),
        global_hi=np.array([b[1] for b in bounds] + [1000] * 15, dtype=float),
        integrality=np.ones(20, dtype=int),
        term_kind=[1] * 5,
        term_i=list(range(5)),
        term_out=list(range(5, 10)),
        term_p=[2] * 5,
        blf_w=list(range(10, 20)),
        blf_a_ptr=list(range(11)),
        blf_b_ptr=list(range(11)),
        blf_a_cols=[i for i, j in edges],
        blf_b_cols=[j for i, j in edges],
        blf_a_coeffs=[1.0] * 10,
        blf_b_coeffs=[1.0] * 10,
        blf_a_const=[0.0] * 10,
        blf_b_const=[0.0] * 10,
    )
    return s, edges


def graph(xs, edges):
    return list(xs) + [x * x for x in xs] + [xs[i] * xs[j] for i, j in edges]


def assert_rows_valid(rows, bounds, edges):
    assert rows
    rng = np.random.default_rng(42)
    atoms = [
        *(product(*[(Q(a), Q(b)) for a, b in bounds])),
        *(
            [
                Q(a) + (Q(b) - Q(a)) * Q(int(v), 1000)
                for (a, b), v in zip(bounds, rng.integers(0, 1001, 5))
            ]
            for _ in range(100)
        ),
    ]
    for xs in atoms:
        z = graph(xs, edges)
        for cols, coefs, rhs in rows:
            assert sum(Q(a) * z[k] for k, a in zip(cols, coefs)) <= Q(rhs)
            # <= square coefficients must be nonpositive, even after coalescing.
            assert all(a <= 0 for k, a in zip(cols, coefs) if 5 <= k < 10)


def test_native_point_is_cut_and_rows_hold_on_graph_and_square_rays():
    spec, edges = spec_and_maps()
    sep = book.make_separator(spec)
    rows = sep(POINT)
    assert len(rows) <= book.MAX_ROWS
    assert any(sum(Q(a) * Q(POINT[k]) for k, a in zip(c, v)) > Q(b) for c, v, b in rows)
    assert_rows_valid(rows, [(0, 10), (0, 12), (0, 11), (0, 13), (0, 12)], edges)
    assert sep(POINT) == []  # no lifetime leakage / repeated root work


def test_affine_expansion_with_negative_and_shifted_boxes():
    s, edges = spec_and_maps()
    normalized = [Q(POINT[k]) / Q(s["global_hi"][k]) for k in range(5)]
    squares = [Q(POINT[k + 5]) / Q(s["global_hi"][k]) ** 2 for k in range(5)]
    prods = [
        Q(POINT[k + 10]) / (Q(s["global_hi"][i]) * Q(s["global_hi"][j]))
        for k, (i, j) in enumerate(edges)
    ]
    boxes = [(-3, 7), (-9, -1), (2, 13), (-4, 9), (5, 17)]
    s, _ = spec_and_maps(boxes)
    xs = [Q(a) + (b - a) * m for (a, b), m in zip(boxes, normalized)]
    zz = list(xs)
    zz += [
        a * a + 2 * a * (b - a) * m + (b - a) ** 2 * u
        for (a, b), m, u in zip(boxes, normalized, squares)
    ]
    zz += [
        boxes[i][0] * boxes[j][0]
        + boxes[i][0] * (boxes[j][1] - boxes[j][0]) * normalized[j]
        + boxes[j][0] * (boxes[i][1] - boxes[i][0]) * normalized[i]
        + (boxes[i][1] - boxes[i][0]) * (boxes[j][1] - boxes[j][0]) * v
        for (i, j), v in zip(edges, prods)
    ]
    rows = book.make_separator(s)(list(map(float, zz)))
    assert_rows_valid(rows, boxes, edges)


@pytest.mark.parametrize("bands", book.BANDS)
def test_copositive_form_at_leaf_minima_including_hub_boundary(bands):
    (a, b, c), roles = book._form(bands)
    # Independent scalar minimization oracle; all thresholds and both flat bands.
    for r in [Q(0), Q(1), Q(3, 2)]:
        for s in [Q(k, 8) for k in range(81)]:
            value = a * r * r + 2 * b * r * s + c * s * s
            for d, e, f in roles:
                z = max(Q(0), -(e * r + f * s) / d)
                value += d * z * z + 2 * (e * r + f * s) * z
            assert value >= 0


def test_exact_repricing_interior_vertex_and_zero_denominator():
    # Four repeated roles give F(x)=-3-6x+5x², minimized at 3/5.
    roles = ((Q(1), Q(-1), Q(0)),) * 4
    literals = [(Q(1), Q(0), Q(1))]
    result = book._reprice((Q(1), Q(-14), Q(9)), roles, literals, (0,) * 4)
    assert result is not None
    alpha, beta, gamma = result
    assert beta == Q(3, 5)

    # Every result must attain the independent scalar minimum on a fine grid.
    def val(x):
        return 1 - 14 * x + 9 * x * x - 4 * (1 - x) ** 2

    assert val(beta) <= min(val(Q(k, 100)) for k in range(101))
    with pytest.raises(book._Refuse):
        book._reprice((Q(1), Q(0), Q(1)), roles, [(Q(1), Q(1), Q(0))], (0,) * 4)


@pytest.mark.parametrize(
    "change", ["nan", "infinite", "fixed", "missing", "duplicate", "too_many", "binary", "alias"]
)
def test_source_and_query_refusals(change):
    s, _ = spec_and_maps()
    if change == "nan":
        point = POINT.copy()
        point[0] = math.nan
        assert book.make_separator(s)(point) == []
        return
    if change == "infinite":
        s["global_hi"][0] = math.inf
    if change == "fixed":
        s["global_hi"][:5] = s["global_lo"][:5]
    if change == "missing":
        s["term_p"] = [3] * 5
    if change == "duplicate":
        s["term_out"][1] = s["term_out"][0]
    if change == "alias":
        s["blf_w"][0] = s["term_out"][0]
    if change == "too_many":
        s["n_orig"] = book.MAX_ORIGINAL + 1
    if change == "binary":
        s["global_hi"][:5] = 1
    assert book.make_separator(s) is None


def test_budget_and_malformed_input_refuse_without_consequence(monkeypatch):
    s, _ = spec_and_maps()
    assert book.make_separator(s, deadline=0)(POINT) == []
    monkeypatch.setattr(book, "MAX_EMBEDDINGS", 0)
    assert book.make_separator(s)(POINT) == []
    with pytest.raises(book._Refuse):
        book._check(Q(1, 1 << 5000))


def test_directed_export_independent_exact_error_check():
    # Valid (x-1/3)^2, with a query below the graph and unbounded square ray.
    row = {2: Q(1), 0: Q(-2, 3), -1: Q(1, 9)}
    point = [Q(1, 3), Q(0), Q(0)]
    result = book._export(row, point, {0: (Q(-2), Q(5)), 2: (Q(0), Q(25))}, {2})
    assert result is not None
    cols, coefs, rhs = result
    for x in [Q(-2), Q(1, 3), Q(5)]:
        for slack in [Q(0), Q(10**100)]:
            z = [x, 0, x * x + slack]
            assert sum(Q(a) * z[k] for k, a in zip(cols, coefs)) <= Q(rhs)


def native_spec():
    m = from_nl(str(Path(__file__).parent / "data/minlplib/nvs13.nl"))
    s = build_spatial_kernel_spec(m)
    assert s is not None
    return {k: v for k, v in s.items() if not k.startswith("meta_")}


def test_actual_native_root_adds_rows_after_baseline_convex_cuts():
    spec = native_spec()
    off = _rust.solve_spatial_tree_py(**spec, max_nodes=1, cut_rounds_root=30, cut_rounds_node=3)
    counts = []
    sep = book.make_separator(spec)

    def callback(x):
        assert len(x) == spec["n_cols"]  # slack vectors never cross the proof boundary
        rows = sep(x)
        counts.append(len(rows))
        return rows

    on = _rust.solve_spatial_tree_py(
        **spec, max_nodes=1, cut_rounds_root=30, cut_rounds_node=3, book_cut_callback=callback
    )
    assert len(counts) == 1 and counts[0] > 0
    assert on["n_cuts_added"] == off["n_cuts_added"] + counts[0]
    # The objective has a degenerate face: removing the old point need not
    # improve this one root objective. The accepted rows are the increment.
    assert on["root_bound"] >= off["root_bound"] - 1e-7
    assert on["root_bound"] <= -585.2 + 1e-6  # independently known feasible integer point


def test_native_rejects_bad_rows_and_callback_errors():
    spec = native_spec()
    with pytest.raises(ValueError, match="invalid book row"):
        _rust.solve_spatial_tree_py(
            **spec, max_nodes=1, book_cut_callback=lambda x: [([999], [1.0], 0.0)]
        )

    def fail(x):
        raise RuntimeError("proof callback failed")

    with pytest.raises(RuntimeError, match="proof callback failed"):
        _rust.solve_spatial_tree_py(**spec, max_nodes=1, book_cut_callback=fail)


def test_native_fixed_source_with_large_graph_reserve_refuses():
    from discopt import Model

    model = Model("book-export-reserve")
    xs = [model.continuous(f"x{i}", lb=3, ub=2.0**550) for i in range(5)]
    model.minimize(sum(x**2 for x in xs) + sum(xs[0] * x for x in xs[1:]))
    for x in xs:
        model.subject_to(x == 3)
        # The producer accepts four rows on each square carrier. The internal
        # equality fix bounds its auxiliary near 9, while the spec retains the
        # incoming original box. Its graph-rounding reserve can exceed binary64.
        for _ in range(4):
            model.subject_to(x**2 >= 0)
    spec = build_spatial_kernel_spec(model)
    assert spec is not None
    assert all(spec["global_hi"][:5] == 2.0**550)
    separator = book.make_separator(spec)
    assert separator is not None
    calls = []

    def callback(query):
        rows = separator(query)
        calls.append(rows)
        return rows

    result = _rust.solve_spatial_tree_py(
        **{k: v for k, v in spec.items() if not k.startswith("meta_")},
        max_nodes=1,
        cut_rounds_root=0,
        run_obbt=False,
        book_cut_callback=callback,
    )
    assert calls == [[]]
    assert result["status"] == "optimal"
    assert result["bound"] <= 81 + 1e-7  # all five originals equal 3
    assert result["incumbent"] == pytest.approx(81)


def test_root_resolve_preserves_original_work_accounting():
    spec = native_spec()
    off = _rust.solve_spatial_tree_py(**spec, max_nodes=1)
    # Valid redundant original upper bound, so the warm solve needs zero pivots.
    on = _rust.solve_spatial_tree_py(
        **spec, max_nodes=1, book_cut_callback=lambda x: [([0], [1.0], 10.0)]
    )
    assert off["n_node_pivots"] > 0
    assert on["n_lp_solves"] == off["n_lp_solves"] + 1
    assert on["n_node_pivots"] == off["n_node_pivots"]
