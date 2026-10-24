"""The native kernel must not adopt a point whose integers are integral only within
``int_tol`` when the snapped point breaks a big-M row (#789, #1380 class).

``x <= M*z`` with ``M = 1e4``: the LP pays ``c*x/M`` for ``x``, the MINLP pays ``c``,
so every node LP returns ``x = eps``, ``z = eps/M = 1e-6``, which the kernel's
1e-5 ``int_tol`` calls integral. Snapped to ``z = 0`` the point violates the row by
``eps``. The kernel used to adopt it (objective ~-1.01, below the true -1.005),
claim ``optimal``, and then the #789 final check discarded the whole kernel result;
the Python engine reported ``feasible`` at -1.0.
"""

import discopt
import pytest


def _bigm_model(eps=1e-2, M=1e4, c=5e-3):
    m = discopt.Model("bigm_snap")
    x = m.continuous("x", lb=0, ub=M)
    w = m.continuous("w", lb=0, ub=M)
    z = m.binary("z")
    y = m.continuous("y", lb=0, ub=2)
    v = m.continuous("v", lb=0, ub=2)
    m.subject_to(x - M * z <= 0)
    m.subject_to(x - w <= eps)
    # The loose relaxation of max y*v keeps a cutoff from fixing z.
    m.subject_to(y + v == 2)
    m.minimize(-y * v - x + c * z + w)
    return m


@pytest.mark.smoke
def test_kernel_certifies_the_true_optimum_without_adopting_the_snapped_point():
    r = _bigm_model().solve(time_limit=20, threads=1)
    stats = r.solver_stats or {}
    # Only the kernel route reports these counters: the result was not discarded.
    assert stats.get("tree/incumbent_value_calls", 0) >= 1
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-1.005, abs=1e-6)
    assert r.bound == pytest.approx(-1.005, abs=1e-5)
    assert r.x["z"] == pytest.approx(1.0, abs=1e-9)
