# Exact root search for small integer quadratics

`DISCOPT_INTEGER_QUADRATIC` switches a root method. It is on by default;
`DISCOPT_INTEGER_QUADRATIC=0` turns it off. It attempts a complete exact search before ordinary presolve. A successful
result reports `algorithm_route="integer-quadratic"`,
`bound_source="exact_search"`, and `integer_quadratic/closed=1` in
`solver_stats`. An unsupported or unfinished attempt falls back to the ordinary
solver and contributes no bound.

The method accepts at most ten scalar integer or binary variables, each with
finite bounds between -1,000,000 and 1,000,000, and at most sixteen quadratic
constraint rows. It captures scalar constants, variables, sums, negation,
products, division by a nonzero constant, and powers zero through two. Both
operands must be supported before any algebraic cancellation: for example,
`0 * log(x)` is refused. Array variables, parameters, custom functions,
builder-resident rows, logical constraints and GDP constructs are refused.
Explicit algorithm options, tuning objects and callbacks retain their ordinary
route.

For maximization, negate the objective. Write the resulting quadratic as

\[
q(x)=x^TQx+b^Tx+c.
\]

Every input binary64 constant is interpreted as its exact rational value.
Exact LDL factorization must give `Q = L D L^T` with every diagonal entry of
`D` positive. Otherwise the method declines. Solve `Q u = -b/2` and set
`m = c + b^T u/2`. Completing the square gives

\[
q(x)=m+\sum_i D_i\left(x_i-u_i+
                  \sum_{j>i}L_{ji}(x_j-u_j)\right)^2.
\]

A feasible integer point supplies an incumbent `v`. The seed search considers
the clipped floor and ceiling of each coordinate of `u`, stopping at the first
point satisfying every original row exactly. Failure to find a seed is a
refusal, not an infeasibility claim.

The search assigns coordinates in reverse order. With the later coordinates
fixed, the displayed identity bounds the remaining values of the next
coordinate. If its conditional center is `a/b`, in lowest terms with `b>0`,
and its remaining squared radius is `r/s`, every candidate satisfies

\[
|b x_i-a|\leq
\left\lfloor\sqrt{\left\lfloor b^2r/s\right\rfloor}\right\rfloor.
\]

One integer square root therefore gives a conservative exact integer interval;
no floating square root is used. Candidates are visited nearest the conditional
center first. Partial sums at or above `v-m` are pruned. Each complete candidate
is checked against the original rows, and an improving feasible point tightens
`v`. Because all omitted squared terms are nonnegative, every point that could
improve the incumbent is visited or pruned by a valid bound. Exhaustion proves
that the retained feasible point is globally optimal. The constraints need not
be convex.

The search and source revalidation share a limit of 200,000 counted operations,
4,096 bits per rational numerator or denominator, and at most 0.5 seconds of
the remaining solve time. Exhausting any limit publishes no result. Before
publication the complete supported source is captured again and compared with
the original capture. The objective and dual bound are rounded outward in
opposite directions. Publication requires a finite pair within discopt's bound
sentinels and the caller's requested gap tolerances.

The targeted regression suite is
`python -m pytest python/tests/test_integer_quadratic.py`. It compares complete
searches against exhaustive finite-domain optimization and covers original-row
feasibility, source mutation, unsupported domains, resource refusal, outward
rounding, option validation and the disabled switch.
