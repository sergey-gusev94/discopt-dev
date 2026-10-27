# Finite integer logarithm images

`DISCOPT_FINITE_LOG_IMAGES=1` enables an optional finite-image route. It is off
by default. It applies to small scalar integer models with affine constraints
and an affine objective plus constant multiples of logarithms of affine forms.
At least one logarithm's exact argument image must cross its strict domain.

Binary selectors choose a positive reachable value of each affine argument.
Exact integer equations link those selectors to the original variables. Table
costs round down from directed logarithm enclosures, including when the weight
is negative. Table centering and exact power-of-two objective scaling preserve
this lower-approximation property.

HiGHS proposes LP multipliers and primal points. The feature validates the
multipliers independently with exact rational arithmetic: after enforcing each
row's multiplier sign, it minimizes the Lagrangian residual over every finite
column box. That calculation supplies the original global lower bound. Native
MILP bounds, optimality claims, and infeasibility claims supply no certificate.
The MILP route may supply a better primal point when the LP point is fractional.

Every accepted point must satisfy the original affine rows exactly after integer
rounding. Its original logarithm objective is evaluated with directed intervals.
An exact comparison of that interval's upper endpoint with the validated bound
must close the requested gap before the feature reports optimality. The point
must also be reportable by the original float64 evaluator within the requested
accuracy; otherwise cancellation could corrupt the value on API publication.
Selector duals and KKT fields are not original-model diagnostics.

When the complete original box has at most 256 points and coordinates bounded
by `2^40`, an optional complete enumeration supplies a second certificate. Only
a completed enumeration contributes a global bound or infeasibility proof.
Interrupted enumeration contributes neither. Larger boxes use the validated LP
bound; an open LP gap remains open even if the native MIP engine says optimal.

Admission limits are 32 scalar integer variables, box width at most 16, 256
affine rows, 16 logarithms, 64 image values per log, and 256 selectors. Nonzero
native objective coefficients must have magnitude ratio at most one million.
The expression walk has node, depth, rational-size, and deadline limits and
memoizes shared DAG nodes. Unknown operators, variable divisors, non-affine
rows, parameters, and inexact native affine transport cause refusal. Hidden
logarithm domains remain restrictions under zero coefficients and zero powers.

Explicit solver/backend selections, callbacks, custom NLP options,
decompositions, warm starts, and nondefault thread counts retain the ordinary
route. Refusal leaves the original model unchanged. Recognition, LP work,
enumeration, and any primal MIP solve share the caller's complete time limit.
