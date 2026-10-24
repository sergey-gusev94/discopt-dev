"""HiGHS node-LP engine of the native spatial kernel (``DISCOPT_NATIVE_LP=highs``).

The engine changes how node LPs are solved, never what certifies a bound, so a
solve must reach the same certified answer as the in-house simplex.
"""

import pytest
from discopt import Model
from discopt._relax.spatial_producer import solve_with_native_kernel


def _max_product():
    # max x*y s.t. x + y <= 3 on [0, 2]^2: optimum 2.25 at (1.5, 1.5).
    m = Model()
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.subject_to(x + y <= 3.0)
    m.maximize(x * y)
    return m, 2.25


def _three_products():
    # min 2xy - 2xz - 2x - y + z s.t. x + y + z <= 3 on [0, 2]^3: optimum -7.
    m = Model()
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    z = m.continuous("z", lb=0.0, ub=2.0)
    m.subject_to(x + y + z <= 3.0)
    m.minimize(2 * x * y - 2 * x * z - 2 * x - y + z)
    return m, -7.0


def _pooling_like():
    # A product with an integer: min -(x*y) + 3*k s.t. x + y <= 4, x*y <= 3 + k,
    # k in {0, 1, 2}. Optimum -3 at k = 0 (k = 1 gives -1, k = 2 gives 2).
    m = Model()
    x = m.continuous("x", lb=0.0, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    k = m.integer("k", lb=0, ub=2)
    m.subject_to(x + y <= 4.0)
    m.subject_to(x * y <= 3.0 + k)
    m.minimize(-(x * y) + 3.0 * k)
    return m, -3.0


@pytest.mark.parametrize("build", [_max_product, _three_products, _pooling_like])
def test_kernel_engines_certify_the_same_optimum(build):
    model, optimum = build()
    results = {}
    for engine in ("simplex", "highs"):
        res = solve_with_native_kernel(
            model, node_lp=engine, gap_tol=1e-6, max_nodes=20000, run_propagation=False
        )
        assert res is not None, "model left the native kernel's covered subset"
        assert res["status"] == "optimal", (engine, res)
        sign = res["meta_obj_sense_sign"]
        off = res["meta_obj_offset"]
        published = sign * (res["incumbent"] + off)
        assert published == pytest.approx(optimum, abs=1e-5), (engine, res)
        # Internal units minimize: the bound never passes the true optimum.
        assert res["bound"] <= sign * optimum - off + 1e-9, (engine, res)
        assert res["n_lp_iters"] > 0 and res["node_lp_s"] > 0.0
        results[engine] = res
    highs = results["highs"]
    assert highs["n_lp_fallbacks"] == 0, highs
    assert highs["n_lp_warm_rejected"] == 0, highs
    assert (highs["n_warm_attempts"] > 0) == (highs["node_count"] > 1)


def test_model_solve_agrees_across_engines(monkeypatch):
    model, optimum = _three_products()
    stats = {}
    for engine in ("simplex", "highs"):
        monkeypatch.setenv("DISCOPT_NATIVE_LP", engine)
        res = model.solve(time_limit=60.0)
        assert res.status == "optimal", (engine, res.status)
        assert res.objective == pytest.approx(optimum, abs=1e-5)
        assert res.bound <= optimum + 1e-6
        stats[engine] = res.solver_stats
    # Both solves went through the native tree and report its LP work.
    for engine, st in stats.items():
        assert st["tree/nodes"] >= 1, (engine, st)
        assert "tree/node_lp_s" in st and "tree/lp_fallbacks" in st
    assert stats["highs"]["tree/lp_fallbacks"] == 0


def test_unknown_engine_is_refused(monkeypatch):
    model, _ = _max_product()
    with pytest.raises(ValueError, match="node_lp"):
        solve_with_native_kernel(model, node_lp="clp")
    monkeypatch.setenv("DISCOPT_NATIVE_LP", "clp")
    with pytest.raises(ValueError, match="DISCOPT_NATIVE_LP"):
        model.solve(time_limit=10.0)
