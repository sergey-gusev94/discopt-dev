# Optional HiGHS engine for native spatial node LPs

`DISCOPT_NATIVE_LP=highs` selects HiGHS for LP proposals inside the existing
native spatial tree. The default is `simplex`; an empty value also selects the
default. Other values raise `ValueError`. Pure LP/MILP routes and the Python
spatial tree are unchanged. The direct binding accepts `native_lp="highs"`.

The optional Cargo feature `highs` builds HiGHS from the `highs-sys` bundled
source and is included in the default native build. A build without it rejects
the HiGHS request. Building this feature requires a C++ compiler, CMake and
libclang. Runtime use does not depend on `highspy`.

One single-threaded dual-simplex engine is reused within each tree. It receives
the original assembled equality system, including all explicit slack columns:

\[
\min c^Tz,\qquad Az=b,\qquad l\le z\le u.
\]

Presolve is disabled. A compatible parent basis can be imported; a refused basis
uses the logical start. Import is skipped when the remaining deadline is less
than twice the slowest import observed in that tree (with a 1 ms initial floor).
The live tree deadline and simplex iteration limit reach every solve; cumulative
HiGHS clocks are reset before each run. Setup and basis import cannot be
interrupted inside the C API.

HiGHS only proposes a point, dual multipliers and a basis. An optimal point must
pass the same audit of the original equations and bounds as the existing
simplex. The HiGHS objective is never a lower bound. For any row multipliers
\(y\), weak duality gives

\[
b^Ty+\sum_j\min_{l_j\le z_j\le u_j}(c-A^Ty)_jz_j
\;\le\;\min\{c^Tz:Az=b,\ l\le z\le u\}.
\]

The existing Neumaier–Shcherbina evaluator computes this safe bound using the
original arrays and its existing directed arithmetic. Its refusal contributes
no finite LP bound. Existing nonlinear envelopes, OBBT, incumbent verification,
branching, and publication rules retain their current owners.

An implicit basic equality-row column is `-e_r`. The corresponding explicit
slack is `+e_r`. Replacing one by the other preserves a nonsingular basis;
the explicit slack cannot already be basic. The original primal point still
satisfies the system with unchanged remaining nonbasic coordinates, so the
translated basis preserves it, including degenerate at-bound basic slacks.
Unsupported basis statuses are refused.

Every nonoptimal HiGHS outcome, an invalid point or basis, and unsupported input
uses the existing simplex on the same LP and deadline. In particular, a HiGHS
infeasibility claim never prunes a region. Row-free LPs use the existing engine.
HiGHS discards matrix coefficients at or below its configured `1e-12` threshold;
such nonzero coefficients are refused before solving. Nonfinite or excessively
large matrix data, costs or equality right-hand sides are also refused.

`solver_stats["tree/highs_lp_solves"]` counts actual HiGHS runs, including
separation and probing. `tree/highs_fallbacks` counts proposals refused before
or after a run. With the switch off, the optional native engine owns no solver
state and supplies no additional public solver-statistics keys. Numerical
trajectories, bases and node counts can change when it is enabled. Speed and
solved-count claims require the protocol benchmark.
