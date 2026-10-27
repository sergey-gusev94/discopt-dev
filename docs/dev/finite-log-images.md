# Finite integer logarithm images

`DISCOPT_FINITE_LOG_IMAGES=1` enables an optional selector MILP route. It is off
by default. It applies to small scalar integer models with affine constraints
and an affine objective plus constant multiples of logarithms of affine forms.
At least one logarithm's exact argument image must cross its strict domain.

Each argument has at most 64 reachable values. Binary selectors choose one
positive value and an exact integer equation links that choice to the original
variables. Table objective coefficients round down from directed logarithm
enclosures. The resulting MILP objective is a lower approximation, so a bound
from the existing HiGHS MILP route remains a bound for the original objective.
It has the same floating point bound authority as that route.
Before the MILP solve, one exact power of two normalizes the objective costs;
the source constant and each table's common cost are omitted and restored when
transporting the bound. Shifted table coefficients also round down.
Costs whose nonzero magnitude ratio exceeds one million cause refusal. This
prevents a tiny objective from disappearing under native dual tolerances.

The returned point must satisfy every original affine row exactly after integer
rounding. Its original logarithm objective is evaluated with directed intervals,
and the requested gap is checked again using the interval's upper endpoint.
The selector objective alone cannot certify an original optimum. Selector duals
and KKT fields are not reported as original-model diagnostics.

Admission limits are 32 scalar integer variables, a width of at most 16 per
integer box, 256 affine rows, 16 logarithms, and 256 selectors. The expression
walk has node, depth, and rational-size limits. Unknown operators, variable
divisors, non-affine rows, parameters, nonintegral boxes, and coefficients that
cannot be represented exactly by the native affine model cause refusal. Hidden
logarithm domains remain restrictions under zero coefficients and zero powers.

Explicit solver selections, callbacks, decompositions, and warm starts use the
ordinary route. Refusal leaves the original model unchanged. Preprocessing and
the MILP solve share the caller's time limit and node allowance.
