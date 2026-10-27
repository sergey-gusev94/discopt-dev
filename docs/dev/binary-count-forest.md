# Exact binary interaction-count forests

`DISCOPT_BINARY_COUNT_FOREST=1` enables an optional complete exact root method.
Its default is off. A successful result has
`algorithm_route="binary-count-forest"`, `bound_source="exact_search"`, and
`binary_count_forest/closed=1`. A refusal contributes no bound and leaves the
ordinary solver responsible for the model.

The source must have at most 128 scalar variables whose integer domains are
exactly `{0,1}` and at most 128 supported quadratic rows. Scalar constants,
variables, negation, sums, products, division by a nonzero constant and powers
zero through two are supported. Boolean products are reduced by `x*x=x`.
Every original operand is checked before cancellation, so `0*log(x)` declines.
Array variables, parameters, builder-resident rows, custom operators, GDP and
logical rows decline. Both objective senses are supported by negating a
maximization objective. Explicit backend, tuning and callback choices retain
their ordinary route.

Write the signed minimization objective as

\[
f(x)=c+\sum_i a_i x_i+\sum_{i<j}q_{ij}x_ix_j.
\]

Every scalar binary64 constant is interpreted as its exact rational value.
The parser visits the expression DAG before doing algebra, validates both
operands, and accumulates additive edge weights by processing parents before their additive children.
This handles shared additive subgraphs and expanded quadratic sums without
retaining a polynomial for every sum prefix. A common denominator converts
the captured objective into an exact integer recurrence. Operand fanouts are
charged before copying or scheduling edges, including repeated references.

Two vertices have the same interaction type when their edge weights to all
other vertices agree, excluding their mutual pair. This relation is
transitive: equality on external vertices follows immediately; for three
distinct vertices in one class, the pairwise tests also equate all three
mutual weights. Internal pair weights are therefore uniform within a type,
and cross weights are uniform between types. The implementation checks every
original internal and cross pair again, including zero edges.

Unary costs may differ within a type. Sort them in ascending order and write
`P_g(k)` for the sum of the first `k` costs in type `g`. Conditional on its
count `k_g`, choosing those cheapest members minimizes the unary terms; all
quadratic terms depend only on the counts. Hence minimizing the original
binary objective is equivalent to minimizing

\[
c+\sum_g\left(P_g(k_g)+w_{gg}\frac{k_g(k_g-1)}2\right)
  +\sum_{g<h}w_{gh}k_gk_h,\qquad 0\le k_g\le |g|.
\]

Each binary point has objective at least the count expression for its counts,
and selecting the cheapest members attains that expression. Internal and
cross weights can have either sign. In particular, positive internal weights
can require an interior count rather than an endpoint.

Ordinary interaction forests use singleton types directly. Otherwise the
method accepts at most eight interaction types whose nonzero cross edges
form a forest. Root each component. After minimizing child subtrees, let
`A_g(l)` be the cost of the subtree rooted at `g` conditional on count `l`.
The message to parent `p` is

\[
M_{g\to p}(k)=\min_{0\le l\le |g|}\{A_g(l)+w_{pg}kl\}.
\]

Children have no edges to one another, so induction proves this recurrence.
Minimize each root table and trace the stored minimizing child counts to
recover a global count optimum. Selecting each type's cheapest members then
recovers a binary attainer. The implementation evaluates the bounded message
tables directly. With at most 128 bits and eight dense types, this avoids the
extra machinery of monotone matrix search.

The method first solves the objective over the full binary box. Every
original row must accept the returned attainer exactly. If so, its objective
is both a lower bound for the constrained model and the value of a feasible
point, proving constrained optimality. A failing row causes refusal; the
method does not infer constrained infeasibility or search for an alternative
attainer. It recaptures the full source and reevaluates the witness before
publication. The primal and dual values are rounded outward in opposite
directions and must satisfy the caller's requested gap tolerances.

Source capture, recognition, DP, witness checks and source revalidation share
262144 counted operations, a 4096-bit rational-component cap and at most 0.5
seconds of remaining solve time. Incomplete attempts publish no result. There
is no optional arithmetic dependency and no partial-bound handoff.

The targeted suite is
`python -m pytest python/tests/test_binary_count_forest.py`. It compares exact
messages against exhaustive binary optimization, checks dense types with
unequal unary costs and positive internal weights, and exercises source,
domain, shared-DAG, resource, outward reporting and explicit-route contracts.
