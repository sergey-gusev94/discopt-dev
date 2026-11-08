"""Observable finite-image contracts: source preservation, tolerance lifts and CSE."""

import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pytest
from discopt._relax.finite_log_images import _Plan, _scale, strengthen
from discopt.modeling import Model, exp, from_nl, log, sqrt
from discopt.modeling.core import BinaryOp, Constant, FunctionCall, UnaryOp, Variable
from discopt.validation.feasibility import ABS_TOL, INT_TOL, verify_point


def _value(e, point):
    if type(e) is Constant:
        return float(e.value)
    if type(e) is Variable:
        return point[e._index]
    if type(e) is UnaryOp:
        return -_value(e.operand, point)
    if type(e) is BinaryOp:
        a, b = _value(e.left, point), _value(e.right, point)
        return {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "/": lambda: a / b,
            "**": lambda: a**b,
        }[e.op]()
    if type(e) is FunctionCall:
        return {"sqrt": math.sqrt, "log": math.log, "exp": math.exp}[e.func_name](
            _value(e.args[0], point)
        )
    raise AssertionError(type(e))


def _plan(model):
    p = _Plan(model)
    p.index_rows()
    if model._objective is not None:
        p.visit(model._objective.expression)
    for c in model._constraints:
        p.visit(c.body)
    return p


def _lift_exists(model, point):
    """Keep the raw source point fixed and find a lift through the generated rows.

    The source's own native checker is separate from the small auxiliary MIP;
    near-integral source coordinates must not be rounded or made MIP columns.
    """
    highspy = pytest.importorskip("highspy")
    assert verify_point(model, point).ok
    p = _plan(model)
    assert p.blocks > 0
    highspy.Highs.resetGlobalScheduler(True)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", 5.0)
    for v in point:
        h.addVar(float(v), float(v))
    for j, (lo, hi, integer) in enumerate(p.specs, len(point)):
        h.addVar(lo, hi)
        if integer:
            h.changeColIntegrality(j, highspy.HighsVarType.kInteger)
    for row in p.rows:
        ids = np.array(list(row.terms), np.int32)
        coefs = np.array([float(v) for v in row.terms.values()])
        h.addRow(
            -highspy.kHighsInf if row.lower is None else float(row.lower),
            highspy.kHighsInf if row.upper is None else float(row.upper),
            len(ids),
            ids,
            coefs,
        )
    for j, e, scale, pad in p.graphs:
        v = _value(e, point) / float(scale)
        lo, hi, _ = p.specs[j - len(point)]
        assert lo <= v <= hi
        h.changeColBounds(j, v, v)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    dst = p.install()
    assert dst._objective is model._objective
    assert all(a is b for a, b in zip(dst._constraints, model._constraints))
    assert all(a is b for a, b in zip(dst._variables, model._variables))
    return p


def test_no_action_and_budget_refusal_leave_input_untouched(monkeypatch):
    import discopt._relax.finite_log_images as f

    m = Model()
    x = m.integer("x", lb=1, ub=4)
    m.minimize(sqrt(x))
    variables = list(m._variables)
    rows = list(m._constraints)
    obj = m._objective
    monkeypatch.setattr(f, "_WORK", 1)
    assert strengthen(m, emit=False) is m
    assert m._variables == variables and m._constraints == rows and m._objective is obj
    assert strengthen(m, emit=False, allowed=False) is m


@pytest.mark.parametrize("exactly", [False, True])
def test_scaled_packing_is_not_normalized_into_a_partition(exactly):
    m = Model()
    a = m.binary("a")
    b = m.binary("b")
    s = m.continuous("s", lb=1, ub=12)
    m.subject_to((2**-24) * (a + b) == 2**-24 if exactly else (2**-24) * (a + b) <= 2**-24)
    m.subject_to(s == 1 + 3 * a + 8 * b)
    m.minimize(sqrt(s))
    assert strengthen(m, emit=False) is m


@pytest.mark.parametrize("base,coefficient", [(0, 1), (1, 99999999)])
def test_square_root_domain_neighborhood_refuses_instead_of_cutting_point(base, coefficient):
    m = Model()
    b = m.binary("b")
    m.minimize(sqrt(base + coefficient * b))
    assert strengthen(m, emit=False) is m


def test_direct_cancelling_coefficients_lift_raw_near_integer_point():
    m = Model()
    a = m.binary("a")
    b = m.binary("b")
    m.minimize(sqrt(1e9 + 1e8 * a - 1e8 * b))
    _lift_exists(m, [1 - 1e-7, 1 + 1e-7])


def test_float_evaluation_cancellation_is_in_the_argument_radius():
    m = Model()
    b = m.binary("b")
    m.minimize(sqrt(((b + 1e16) + 1) - 1e16))
    # The large intermediate cancellation cannot become a narrow root table.
    assert strengthen(m, emit=False) is m


def test_zero_lower_bound_product_keeps_small_negative_bound_excursion():
    m = Model()
    a, b = m.binary("a"), m.binary("b")
    s = m.continuous("s", lb=1, ub=4)
    t = m.continuous("t", lb=0, ub=3)
    m.subject_to(a + b <= 1)
    m.subject_to(s == 1 + a + 3 * b)
    m.minimize(s * t)
    _lift_exists(m, [1e-7, 0.0, 1 + 1e-7, -5e-7])


def test_genuinely_signed_product_is_declined():
    m = Model()
    a, b = m.binary("a"), m.binary("b")
    s = m.continuous("s", lb=1, ub=4)
    t = m.continuous("t", lb=-1, ub=1)
    m.subject_to(a + b <= 1)
    m.subject_to(s == 1 + a + 3 * b)
    m.minimize(s * t)
    assert _plan(m).blocks == 0
    assert strengthen(m, emit=False) is m


def _product_model(case):
    """A product f(s) * t with a finite argument s; returns the model and a point."""
    m = Model()
    bs = [m.binary(f"b{k}") for k in range(3)]
    t = m.continuous("t", lb=0, ub=3)
    w = m.continuous("w", lb=0, ub=1)
    point = [0.0, 0.0, 0.0, 2.0, 0.0]
    if case == "carrier":  # one bit through a carrier equality: values 1, 4
        u = m.continuous("u", lb=1, ub=4)
        m.subject_to(u == 1 + 3 * bs[0])
        factor = u
        point.append(1.0)
    elif case == "group":  # two bits, exactly one: values 480, 360
        m.subject_to(bs[0] + bs[1] == 1)
        factor = 480 * bs[0] + 360 * bs[1]
        point[0] = 1.0
    elif case == "repeated":  # packing with a base: entries 1, 1.5, 1.5, 1.5
        m.subject_to(bs[0] + bs[1] + bs[2] <= 1)
        factor = 1 + 0.5 * bs[0] + 0.5 * bs[1] + 0.5 * bs[2]
    elif case == "three":  # packing with a base: values 1, 2, 4
        m.subject_to(bs[0] + bs[1] <= 1)
        factor = 1 + bs[0] + 3 * bs[1]
        point[1] = 1.0
    else:  # exactly one under a kernel: entries 3, 3, 4, or 3, 3, 3 for "singleton"
        m.subject_to(bs[0] + bs[1] + bs[2] == 1)
        kernel = {"sqrt": sqrt, "log": log, "exp": exp, "singleton": log}[case]
        factor = kernel(1 + 2 * bs[0] + 2 * bs[1] + (2 if case == "singleton" else 3) * bs[2])
        point[0] = 1.0
    # A non-quadratic term keeps the whole-model quadratic refusal out of the way.
    m.minimize(factor * t + exp(w))
    return m, point


@pytest.mark.parametrize("case", ["carrier", "group", "repeated", "singleton"])
def test_products_over_at_most_two_distinct_identity_values_stay_native(case):
    # An identity product over two values is the McCormick envelope on the
    # image hull; repeated entries of one value form a singleton image.
    m, _ = _product_model(case)
    assert _plan(m).blocks == 0
    assert strengthen(m, emit=False) is m


@pytest.mark.parametrize("case", ["three", "sqrt", "log", "exp"])
def test_three_identity_values_or_a_kernel_over_two_values_still_act(case):
    m, point = _product_model(case)
    assert _lift_exists(m, point).blocks == 1


def test_refused_two_value_orientation_builds_the_other_partition():
    # s has two distinct values (480, 360 on an exactly-one pair), t has four
    # (1, 2, 4, 8 on a packing row with a base). The s orientation has fewer
    # entries but is refused, so the partition is built on t: a base copy and
    # three bit copies, not the two copies an s-oriented block would add.
    m = Model()
    bs = [m.binary(f"b{k}") for k in range(5)]
    w = m.continuous("w", lb=0, ub=1)
    m.subject_to(bs[0] + bs[1] == 1)
    m.subject_to(bs[2] + bs[3] + bs[4] <= 1)
    two = 480 * bs[0] + 360 * bs[1]
    four = 1 + bs[2] + 3 * bs[3] + 7 * bs[4]
    m.minimize(two * four + exp(w))
    p = _lift_exists(m, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    assert p.blocks == 1
    assert sum(integer for _, _, integer in p.specs) == 4


@pytest.mark.parametrize("last, acts", [(1, False), (2, True)])
def test_quotient_over_one_distinct_denominator_value_is_left_native(last, acts):
    # Denominator entries 1, 1, 1 form a singleton image; 1, 1, 2 still act.
    # Values above 2 would be refused by the amplification screen instead.
    m = Model()
    bs = [m.binary(f"b{k}") for k in range(3)]
    x = m.continuous("x", lb=0, ub=3)
    m.subject_to(bs[0] + bs[1] + bs[2] == 1)
    m.minimize(x / (bs[0] + bs[1] + last * bs[2]))
    assert (_plan(m).blocks > 0) == acts
    assert (strengthen(m, emit=False) is not m) == acts
    if acts:
        _lift_exists(m, [1.0, 0.0, 0.0, 2.0])


def test_quotient_uses_a_nonzero_physical_error_and_default_scaling_passes():
    m = Model()
    b = m.binary("b")
    n = m.continuous("n", lb=1, ub=3)
    m.minimize(n / (0.001 + 0.999 * b))
    p = _lift_exists(m, [1e-7, 2.0])
    assert p.blocks == 1
    factor = _scale(Q(3000), True)
    assert Q(3000) / factor * Q(INT_TOL) <= Q(ABS_TOL)
    assert any(r.lower is not None and r.upper is not None and r.lower < r.upper for r in p.rows)


def test_negative_denominator_and_numerator_lift():
    m = Model()
    b = m.binary("b")
    n = m.continuous("n", lb=-3, ub=-1)
    m.minimize(n / (-2 + 5 * b))
    _lift_exists(m, [1 - 1e-7, -2.0])


def test_logarithm_and_exactly_one_base_handling():
    m = Model()
    a = m.binary("a")
    b = m.binary("b")
    s = m.continuous("s", lb=1, ub=4)
    m.subject_to(a + b == 1)
    m.subject_to(s == a + 4 * b)
    m.minimize(log(s))
    _lift_exists(m, [1 - 1e-7, 1e-7, 1 + 3e-7])


def test_nonlinear_defining_row_is_not_a_finite_image():
    m = Model()
    b = m.binary("b")
    t = m.continuous("t", lb=1, ub=2)
    s = m.continuous("s", lb=1, ub=4)
    m.subject_to(s == 1 + 3 * b + t * b)
    m.minimize(sqrt(s))
    assert strengthen(m, emit=False) is m


def test_root_product_graph_has_the_source_canonical_owner():
    from discopt._relax.model_utils import flat_variable_bounds
    from discopt._relax.uniform_relax import _Builder, _get_analysis_cache

    m = Model()
    a = m.binary("a")
    b = m.binary("b")
    u = m.continuous("u", lb=1, ub=4)
    v = m.continuous("v", lb=4, ub=9)
    m.subject_to(u == 1 + 3 * a)
    m.subject_to(v == 4 + 5 * b)
    atom = sqrt(u * v)
    m.minimize(atom)
    p = _lift_exists(m, [1e-7, 1 - 1e-7, 1 + 3e-7, 9 - 5e-7])
    n = p.install()
    analysis = _get_analysis_cache(n)
    dag = analysis.dag
    source_node = dag.cnode_of(atom)
    assert sum(node is source_node for node in dag.nodes) == 1
    # The actual default builder must memoize one relaxation representation for
    # the source atom and every graph link, not merely equal expression strings.
    lb, ub = flat_variable_bounds(n)
    builder = _Builder(n, lb, ub, analysis)
    for node in dag.constraints:
        builder.rep(node)
    before = builder.rep(source_node)
    assert before is builder.rep(dag.cnode_of(p.source_atoms[0]))
    assert len(before.coeffs) == 1


@pytest.mark.skipif(
    not Path("/home/sgusev/minlp-bench-data/minlplib/nl/tls4.nl").exists(),
    reason="local MINLPLib integration fixture",
)
def test_tls4_root_bound_shares_the_new_and_source_graphs():
    pytest.importorskip("highspy")
    from discopt._relax.uniform_relax import build_uniform_relaxation

    m = from_nl("/home/sgusev/minlp-bench-data/minlplib/nl/tls4.nl")
    n = strengthen(m, emit=False)
    assert n is not m and n._finite_image_stats["blocks"] == 16
    base = build_uniform_relaxation(m).model.solve(time_limit=10, backend="highs")
    cand = build_uniform_relaxation(n).model.solve(time_limit=10, backend="highs")
    assert base.status == "optimal" and cand.status == "optimal"
    assert cand.bound > base.bound + 1 and cand.bound < 8.3


def test_deep_nonadditive_expression_refuses_before_native_recursion_limit():
    m = Model()
    x = m.integer("x", lb=1, ub=4)
    e = x
    for _ in range(300):
        e = UnaryOp("neg", e)
    m.minimize(sqrt(e))
    assert strengthen(m, emit=False) is m


def test_native_polynomial_routes_receive_the_identical_model():
    m = Model()
    x = m.integer("x", lb=-4, ub=4)
    y = m.continuous("y", lb=0, ub=2)
    m.minimize((x - 1.5) ** 2 + x * y)
    assert strengthen(m, emit=False) is m


def test_large_table_rows_have_shallow_expression_trees():
    from discopt._relax.canonical_expr import canonicalize

    m = Model()
    x = m.integer("x", lb=1, ub=1500)
    m.minimize(sqrt(x))
    n = strengthen(m, emit=False)
    assert n is not m
    canonicalize(n)  # A left-associated 1501-term value link raised RecursionError.


def test_native_convex_occurrences_receive_the_identical_model():
    from discopt.modeling import exp

    m = Model()
    x = m.integer("x", lb=1, ub=10)
    y = m.continuous("y", lb=-10, ub=100000)
    m.subject_to(-0.015 * log(x) <= y)
    m.minimize(exp(x) - sqrt(x) + 1 / x)
    assert strengthen(m, emit=False) is m
    m.maximize(log(x))
    assert strengthen(m, emit=False) is m


def test_choice_quadratic_is_left_on_the_native_route():
    m = Model()
    a, b = m.binary("a"), m.binary("b")
    u = m.continuous("u", lb=1, ub=4)
    t = m.continuous("t", lb=0, ub=3)
    m.subject_to(a + b <= 1)
    m.subject_to(u == 1 + a + 3 * b)
    m.minimize(u * t)
    assert _plan(m).blocks > 0
    assert strengthen(m, emit=False) is m


def test_cancelling_bounded_factor_encloses_native_evaluation():
    m = Model()
    b = m.binary("b")
    u = m.continuous("u", lb=1, ub=4)
    t = m.continuous("t", lb=0, ub=1)
    m.subject_to(u == 1 + 3 * b)
    factor = ((t + 1e16) + 1) - 1e16
    m.minimize(sqrt(u) * factor)
    p = _lift_exists(m, [1e-7, 1 + 3e-7, 0])
    assert all(a.denominator == 1 and abs(a) >= 1 for r in p.rows for a in r.terms.values())


def test_unsupported_exponential_range_refuses_without_decimal_exception():
    from discopt.modeling import exp

    m = Model()
    b = m.binary("b")
    h = m.continuous("h", lb=0, ub=2)
    m.subject_to(h == exp(1e9 - 1e9 * b))
    m.minimize(h)
    assert verify_point(m, [1, 1]).ok
    assert strengthen(m, emit=False) is m


def test_default_bound_sentinel_is_not_a_finite_factor_certificate():
    m = Model()
    b = m.binary("b")
    u = m.continuous("u", lb=1, ub=4)
    free = m.continuous("free")
    m.subject_to(u == 1 + 3 * b)
    m.minimize(sqrt(u) * (1 + 1e-20 * free))
    p = _lift_exists(m, [0, 1, 0])
    # The independent sqrt table remains valid. No product-output graph or
    # affine link may treat the default-unbounded factor as a bounded box.
    assert all(free._index not in r.terms for r in p.rows)
    assert all(e is not m._objective.expression for _, e, _, _ in p.graphs)


def test_shared_doubling_dag_refuses_before_invalid_error_radius():
    from discopt._relax.finite_log_images import _Decline, _gamma

    m = Model()
    b = m.binary("b")
    e = b
    for _ in range(52):
        e = BinaryOp("+", e, e)
    arg = BinaryOp("+", Constant(1), BinaryOp("*", Constant(2.0**-52), e))
    m.maximize(BinaryOp("/", Constant(1), arg))
    m._canonicalize_like_terms()
    assert strengthen(m, emit=False) is m
    with pytest.raises(_Decline):
        _Plan(m).image(arg)
    with pytest.raises(_Decline):
        _Plan(m).graph(arg, Q(1), Q(2), Q(1))
    with pytest.raises(_Decline):
        _gamma(1 << 52)
    with pytest.raises(_Decline):
        _Plan(m).row({}, Q(1), Q(-1))


def test_long_sum_does_not_consume_expression_depth_or_quadratic_memory():
    m = Model()
    b = m.binary("b")
    u = m.continuous("u", lb=1, ub=4)
    m.subject_to(u == 1 + 3 * b)
    terms = [m.continuous(f"x{i}", lb=0, ub=1) for i in range(600)]
    e = Constant(0)
    for v in terms:
        e = BinaryOp("+", e, v)
    m.subject_to(e <= 300)
    m.minimize(-sqrt(u))
    # Equality below supplies a genuine nonconvex graph occurrence.
    h = m.continuous("h", lb=0, ub=3)
    m.subject_to(h == sqrt(u))
    p = _plan(m)
    assert p.blocks > 0
    assert p.work < 20000
    assert p.memory < 8 * 2**20
    lo, hi = p.interval(e)
    assert lo < 0 and hi > 600
    assert strengthen(m, emit=False) is not m


def test_every_transcendental_evaluation_is_charged():
    from discopt._relax.finite_log_images import _Decline, _WORK

    m = Model()
    p = _Plan(m)
    p.work = _WORK - 199
    with pytest.raises(_Decline):
        p.function("log", Q(1), Q(2))


def test_scaled_single_bit_products_inside_polynomials_stay_native():
    m = Model()
    b, c = m.binary("b"), m.binary("c")
    m.minimize(((64 * b) * c) ** 2)
    assert strengthen(m, emit=False) is m


def test_nonlinear_sum_refusal_does_not_traverse_an_unneeded_affine_tail():
    m = Model()
    x = m.continuous("x", lb=1, ub=2)
    tail = Constant(0)
    for _ in range(2000):
        tail = BinaryOp("+", tail, x)
    e = BinaryOp("+", log(x), tail)
    p = _Plan(m)
    assert p.affine(e) is None
    assert p.work < 10
    assert p.quadratic(e, {}) is None
    assert p.work < 20


def test_continuous_only_models_refuse_without_affine_discovery(monkeypatch):
    m = Model()
    x = m.continuous("x", lb=1, ub=2)
    m.maximize(log(x))

    def unexpected_discovery(*args):
        raise AssertionError("no nonconstant finite image can be certified")

    monkeypatch.setattr(_Plan, "affine", unexpected_discovery)
    assert strengthen(m, emit=False) is m


def test_selector_group_search_consumes_the_work_budget():
    from discopt._relax.finite_log_images import _Decline, _WORK

    m = Model()
    b = m.binary("b")
    p = _Plan(m)
    a = p.affine(b)
    p.groups = [(frozenset({b._index}), False)] * 10
    p.work = _WORK - 9
    with pytest.raises(_Decline):
        p.encoded(b, a)


@pytest.mark.parametrize("reverse", [False, True])
def test_cancelled_scalar_refuses_images_graphs_and_real_hook(monkeypatch, reverse):
    import discopt._relax.finite_log_images as f
    from discopt._tape_nlp_evaluator import make_evaluator

    m = Model()
    b = m.binary("b")
    x = m.continuous("x", lb=1, ub=1)
    c = BinaryOp("*", Constant(2.0**54),
                 BinaryOp("-", BinaryOp("+", x, Constant(2.0**-54)), x))
    product = BinaryOp("*", b, c) if reverse else BinaryOp("*", c, b)
    arg = BinaryOp("+", Constant(1), product)
    atom = BinaryOp("/", Constant(1), arg)
    m.subject_to(atom >= 0.9)
    m.maximize(atom)
    m._canonicalize_like_terms()
    point = np.array([1., 1.])
    assert verify_point(m, point).ok
    assert make_evaluator(m).evaluate_objective(point) == -1
    with pytest.raises(f._Decline):
        _Plan(m).image(arg)
    with pytest.raises(f._Decline):
        _Plan(m).graph(arg, Q(1), Q(2), Q(1))
    assert strengthen(m, emit=False) is m

    class Stop(BaseException):
        pass
    monkeypatch.setenv("DISCOPT_FINITE_LOG_IMAGES", "1")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "0")
    original = f.strengthen
    def hook(model, **kwargs):
        assert kwargs["allowed"]
        assert original(model, **kwargs) is model
        raise Stop
    monkeypatch.setattr(f, "strengthen", hook)
    with pytest.raises(Stop):
        m.solve(time_limit=10, threads=1)


def _root_graph(edges):
    m = Model()
    nodes = {}
    for a, b in edges:
        for name in (a, b):
            if name not in nodes:
                bit = m.binary("b" + str(name))
                u = m.continuous("u" + str(name), lb=1, ub=4)
                m.subject_to(u == 1 + 3 * bit)
                nodes[name] = u
    m.minimize(sum(sqrt(nodes[a] * nodes[b]) for a, b in edges))
    return m


@pytest.mark.parametrize("length", [3, 7])
def test_root_product_paths_and_cycles_remain_native(length):
    for edges in [[(i, i+1) for i in range(length)],
                  [(i, (i+1) % length) for i in range(length)]]:
        m = _root_graph(edges)
        assert strengthen(m, emit=False) is m
    m = _root_graph([(0, 1), (0, 2), (0, 3)])
    assert strengthen(m, emit=False) is not m


def test_last_local_kernel_budget_refuses_the_complete_plan(monkeypatch):
    import discopt._relax.finite_log_images as f
    m = Model()
    x = m.integer("x", lb=1, ub=3)
    y = m.integer("y", lb=1, ub=3)
    h = m.continuous("h", lb=0, ub=2)
    k = m.continuous("k", lb=0, ub=2)
    m.subject_to(log(x) == h)
    m.subject_to(log(y) == k)
    function = f._Plan.function
    def exhaust(p, *args):
        if p.blocks:
            p.work = f._WORK - 1
        return function(p, *args)
    monkeypatch.setattr(f._Plan, "function", exhaust)
    assert strengthen(m, emit=False) is m


@pytest.mark.parametrize("slope, acts", [(1, True), (6, False)])
def test_amplifying_quotient_link_is_left_native(slope, acts):
    # The quotient link carries the numerator output with coefficient 1 and
    # the selector products with the denominator values. Values {1, 7} give
    # the output an amplification of 7, above the limit of 2; {1, 2} pass.
    m = Model()
    b = m.binary("b")
    x = m.integer("x", lb=0, ub=3)
    h = m.continuous("h", lb=-10, ub=10)
    m.subject_to(h == x / (1 + slope * b))
    m.minimize(h)
    assert verify_point(m, [1, 3, 3 / (1 + slope)]).ok
    assert (strengthen(m, emit=False) is not m) == acts


@pytest.mark.parametrize("refusal", [False, True])
def test_work_budget_spans_amplification_rebuilds(refusal):
    # Repeated valid rows make one planning round cost over half the budget.
    # Alone, the {1, 2} quotient fits in one round and is installed. With a
    # refused {1, 7} quotient the rebuild must continue the same work count,
    # so the attempt exceeds the budget and returns the identical model.
    m = Model()
    b = m.binary("b")
    x = m.integer("x", lb=0, ub=3)
    k = m.continuous("k", lb=-10, ub=10)
    objective = k
    m.subject_to(k == x / (1 + b))
    if refusal:
        h = m.continuous("h", lb=-10, ub=10)
        m.subject_to(h == x / (1 + 6 * b))
        objective = objective + h
    m.minimize(objective)
    m._constraints.extend([x <= 3] * 45000)
    assert (strengthen(m, emit=False) is m) == refusal
