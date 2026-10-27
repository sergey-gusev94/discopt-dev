# Exact concave rank-one cardinality presolve

The optional presolver minimizes

\[
F(x)=c+a^\mathsf T x-A(t^\mathsf T x)^2,\qquad A>0,
\]

over scalar Boolean variables with an allowed count interval
\(L\leq\sum_i x_i\leq U\). All source constraints must be full, unweighted
cardinality rows. Their intersection determines the integer interval. A
maximization is admitted only when negating the complete objective has this
form. Signed weights, repeated weights, identical affine scores, zero weights,
and count endpoints zero and n are allowed.

## Why an exact line sweep suffices

For every real r,

\[
-Ar^2=\min_{\lambda\in\mathbb R}
\left\{\frac{\lambda^2}{4A}-\lambda r\right\},
\]

with equality at \(\lambda=2Ar\). The finite minimum over feasible binary
vectors therefore commutes with this minimum. For a fixed count k and parameter
lambda, minimizing the linear part selects the k smallest scores
\(a_i-\lambda t_i\).

Let x* be any global minimizer and set lambda* = 2A(t'x*). Its selected set must
minimize those linear scores for its count. Otherwise a strictly smaller linear
score gives a vector y with
\(F(y)\leq c+\lambda_*^2/(4A)+(a-\lambda_*t)'y<F(x_*)\).
At a score tie, every tied selection y has the same linearized value; the same
inequality gives F(y) <= F(x*), hence equality by global optimality. Thus any
adjacent open interval's selected set at lambda* includes an optimal candidate.
This covers optima exactly at simultaneous crossings, without enumerating every
combination inside a tied block. Persistent identical lines have equal a and t,
so their fixed internal order changes neither objective nor total weight.

It follows that evaluating the original F at the selected prefixes of every
open ordering interval, for all allowed counts, finds a global optimum. One
must complete all crossing events. A partial sweep has no optimality authority.

## A cheap attained-chord certificate

Before constructing events, compute exact minimum and maximum feasible weights
l and u. For each allowed count, sorting t gives its minimum and maximum
weight; compare those prefix sums over all allowed counts. For every feasible
weight r in [l,u],

\[
-Ar^2\geq -A(l+u)r+Alu,
\qquad
-Ar^2-\bigl(-A(l+u)r+Alu\bigr)=A(r-l)(u-r)\geq0.
\]

The resulting affine lower bound is minimized exactly by sorted score prefixes
over the allowed counts. If one minimizing witness has weight l or u, it
attains the lower bound and is globally optimal. Within tied linear scores,
increasing and decreasing t give the smallest and largest attainable weight
for each count, so these two tie orders find any endpoint attainer. If no
endpoint attains the bound, the complete kinetic sweep remains necessary. This
precheck costs O(n log n), changes no admission premise, and never certifies a
partial sweep.

## Simultaneous events and work

Every pair with unequal weights has the exact rational crossing
\((a_i-a_j)/(t_i-t_j)\). Sort and group all crossings exactly. Initially, at
minus infinity, sort by increasing t, then a, then variable index. At an event,
the connected components of its crossing-pair graph form tied score blocks.
The implementation verifies their exact score equality and contiguous current
positions before changing any order. Each block is reordered by decreasing t,
then index, which is the order immediately to the event's right. Distinct
components at that event are all updated before recording candidates.

Reordering a contiguous block changes prefix costs and weights only inside
that block; the total at its end is unchanged. Prefixes outside it retain their
previous candidates. The implementation evaluates only prefixes in updated
blocks and all initial allowed prefixes. Each vertex of a crossing component
is incident to an event pair. Across the entire sweep, total component size is
at most twice the number of pair crossings. Event and block sorting therefore
take O(n^2 log n) arithmetic operations, and prefix updates take O(n^2).
Rational bit complexity is separate.

When a candidate improves, retain its count and event, rather than copying a
length-n witness at every improvement. Reconstruct the one final witness by an
exact one-sided score sort. The original parsed objective and every original
row are then evaluated exactly at that witness. Failure of an internal event
or witness invariant raises an error; it never authorizes a result.

## Source and publication contract

The full source polynomial is parsed using exact rationals for each finite
binary64 literal. Its diagonal quadratic terms are retained. A negative
diagonal chooses a pivot; the resulting rank-one factors are accepted only
after exact reconstruction of every quadratic coefficient, including absent
coefficients. Binary squares are not folded into the linear objective before
this check. This is a sufficient recognition rule; equivalent forms using a
different diagonal gauge can decline.

The expression audit visits every operand before cancellation, including zero
multipliers and powers. Only scalar registered variables, finite constants,
addition, subtraction, negation, products, division by a nonzero constant, and
powers zero through two are supported. Additive DAG weights are propagated in
topological order; factors are memoized. Thus shared subexpressions do not
trigger exponential path expansion. Products remain degree at most two.

All variables must have complete [0,1] integer domains, unique names and source
ownership. Builder payloads, complementarity, disjunction and extra domain
semantics decline. Every row must contain every variable with the same
nonzero coefficient; negative scaling reverses its inequality. No partial
constraint recognizer, model-name match, numerical quadratic fit or floating
event comparison can prove a result.

The final exact objective must be exactly representable as binary64 and inside
the public result's finite certificate range (`abs(value) < 1e29`) before
publishing equal primal and dual endpoints. The result has bound provenance
`exact_search`, zero nodes, and the route
`concave-cardinality: exact rank-one certificate`. Nonrepresentable objectives
decline. The model is not changed.

Recognition and sweep are capped at 70 variables, 8 rows, 5,000 polynomial
terms, 1,000,000 charged work units, 256 numerator-plus-denominator bits per
retained rational (including each intermediate source-evaluation sum), factor
depth 16, and one second within the whole-solve
deadline. Exhausting any cap declines to the existing solve path. Event and
block sorts operate on at most 2,415 events and 70 elements; the deadline is
polled throughout the surrounding loops. No strict hard real-time limit is
claimed for a Python operation or the fallback solve.

## Switch and route ownership

`DISCOPT_CONCAVE_CARDINALITY=1` enables the feature; its default is off. The off
path only reads the switch. Enabled recognition runs after existing solver
selector and callback validation, and only for default/B&B solver selection
with presolve enabled. Explicit alternative engines, NLP-B&B requests,
decomposition, callbacks, warm starts, engine option dictionaries and other
named route choices keep ordinary dispatch. No native code or numerical
dependency changes.

Archived R208 notes supplied the idea. All code, this derivation and local
validation were produced against the frozen campaign baseline. Historical
timings are not current-protocol evidence; local checks make no timing claim.
