# Exact quadratic optimization on a binary count slice

`DISCOPT_CARDINALITY_CORE=1` enables an optional original-model solver. Its
default is off. A refusal leaves the ordinary solver and the model unchanged.
The result supplies an exact finite search certificate, with an original
attaining point, rather than a relaxation of a more general model.

The admitted model has 2–120 independent coordinates with domain `{0,1}` and
one equality fixing their total to an integer `k`. Declared binary variables
and declared integers with exactly those bounds have the same admitted domain.
The objective is a quadratic polynomial. Alternatively, one scalar continuous
variable may carry a unit linear objective and a second quadratic row may
define its improving epigraph or hypograph side. Its unrestricted attainer
must satisfy its original bounds exactly. Additional rows, nonalgebraic
constraints, fast builder storage, unsupported expression domains, and custom
solver or callback routes cause refusal.

Write the minimized quadratic as

`F(x) = c + sum_i l_i*x_i + sum_{i<j} q_ij*x_i*x_j`, with `sum_i x_i=k`.

Missing pair coefficients are exact zeros. Choose potentials `p_i` and define
`r_ij=q_ij-p_i-p_j`. Every selected coordinate occurs in exactly `k-1` selected
pairs. Therefore, on this slice,

`F(x) = c + sum_i [l_i+(k-1)*p_i]*x_i + sum_{i<j} r_ij*x_i*x_j`.

No sign assumption or concavity is needed. This is an elementary algebraic
identity on the declared binary slice; it is not a claim about a continuous
relaxation or a new general decomposition theorem.

The implementation doubles the potentials: `P_i=2*p_i` and
`R_ij=2*q_ij-P_i-P_j`. For three distinct anchors `a,b,c`, it proposes
`P_a=q_ab+q_ac-q_bc` and `P_i=2*q_ai-P_a` for every other coordinate. This fits
the three anchor pair coefficients exactly. It also tries zero potentials.
Dense quadratics try anchor proposals first; sparse ones try zero first.
The anchor prefix has at most 13 coordinates. The same global work and wall
budget covers all proposals, including refusals.

This proposal family has a useful conditional coverage property. If some
weak-sum representation has a residual vertex cover of at most ten vertices,
then among any thirteen vertices at least three lie outside that cover.
Their pair coefficients have no residual, so their anchor proposal recovers
the original potentials on every vertex outside the cover. Only potentials
inside the cover may differ, and the same cover still covers all residual
edges. For at most thirteen vertices, any three-anchor proposal has a residual
cover consisting of the other vertices, of size at most ten. These statements
explain the fixed prefix; a budget exhaustion may still refuse before finding
the successful proposal. The recognizer makes no completeness claim under
finite resource limits.

The residual support is a graph. A greedy matching gives a valid lower bound
on its vertex-cover size. The solver searches sizes from that lower bound
through ten, branching on the two endpoints of an uncovered edge. Every
vertex cover contains at least one endpoint, so this search is complete for
each attempted size. The first successful size is a minimum cover for that
proposal. Trying the higher-degree endpoint first changes only search order.
Finding a minimum cover prevents a star from needlessly creating ten binary
enumeration coordinates.

For a cover `C`, enumerate its binary assignments `b`. Let `t=sum(b)`. Outside
the cover there are no residual edges. The remaining coordinates must select
exactly `k-t` entries, with doubled linear scores

`A_i = 2*l_i + (k-1)*P_i + sum_{j in C} R_ij*b_j`.

Selecting the `k-t` smallest scores is optimal for that assignment. The branch
constant includes `2*c`, the adjusted linear costs of selected cover vertices,
and every residual edge whose two endpoints are in the cover. Infeasible count
branches are skipped. Taking the best complete branch gives the global optimum
on the full count slice. Negative costs and ties are allowed. The selected
source assignment is evaluated again with the complete original quadratic;
its count and every original row are checked before publication. Boundary
slices `k=0` and `k=n` have one point and need no cover search.

Recognition uses the exact rational values of stored binary64 constants.
Boolean idempotence applies only to the declared binary coordinates; products
involving the continuous carrier and another nonconstant monomial are refused.
The closed grammar visits both operands of a zero product or zero power, so a
canceled logarithm or division domain cannot disappear from the proof.
Supported array operations retain indexing, broadcasting, complete sums and
vector/matrix products. Parameters and unfamiliar expression classes decline.

The normalized objective coefficients must be dyadic. Their common denominator
is at most `2^128`, and the sum of absolute scaled integer coefficients has at
most 256 bits. Python integer arithmetic is exact; intermediate rational
coefficients have a separate 512-bit combined numerator/denominator cap.
The parser bounds expression depth, nodes, array cells, polynomial terms and
cached storage. One counter limits parsing, residual construction, every cover
search, sorting and enumeration to three million charged operations. A two
second optional wall budget, also bounded by the remaining solve deadline,
covers imports, recognition, proof construction, source replay and publication.
Refusal work remains charged to the ordinary complete solve.

The original model is captured afresh after optimization. Variable identity,
names, types, layouts, bounds, objective sense and coefficients, row identity,
row senses and complete row polynomials must match the first capture. The
winning point must satisfy all original bounds and rows exactly, and its exact
original objective must agree with the kernel result. The ordinary original
feasibility verifier is an additional numerical check. Direct publication
requires exactly representable finite binary64 coordinates and objective, and
an objective inside the public bound range. Otherwise the method declines;
it does not round both certificate endpoints in the same direction.

The solver hook runs before model transformations and is disabled for
callbacks, decomposition, explicit alternate solver backends, and option
routes the shortcut cannot honor. No model bounds or constraints are changed.
The accepted result has zero tree nodes and provenance `exact_search`.

The regression suite compares 260 random signed full-source quadratic/count
cases with exhaustive enumeration, checks a nonprefix residual core and a
120-column star, exercises dyadic and vector/matrix sources and both objective
senses, and challenges hidden rows, source mutations, unsupported domains,
nonrepresentable output and an auxiliary bound excluding the unrestricted
minimizer. Local commands and activation/off-check records are kept in the
campaign evidence. They support correctness and activation, not timing claims.
