# Exact uniform-clique assignment flow

`DISCOPT_ASSIGNMENT_FLOW=1` enables an optional exact presolver, off by default.
It reads the complete original model and returns a certified optimum only after
an exact lower-bound certificate and an attaining original-model point agree.
It does not change the model or publish a partial bound.

## Recognized source

Every scalar variable is binary or integer with its complete domain `[0,1]`.
The only constraints are disjoint exactly-one assignment equalities covering
every variable. Different items may have different allowed groups. The
minimization objective is a scalar quadratic polynomial. Its positive pair
terms partition the variables into complete cliques, with at most one choice
from each item in a clique. Each clique has a uniform coefficient `b_g > 0`.
An isolated variable is treated as a separate zero-curvature group. At least
one positive pair term is required. Linear costs `c_ig` may be arbitrary,
including negative values, and binary squares contribute to these costs.

The resulting objective is

```
C + sum_i c_i,a(i) + sum_g b_g k_g(k_g-1)/2,
```

where item `i` selects one allowed group `a(i)` and `k_g` counts its selected
items. Missing choices are allowed. There is no ordering or Monge assumption,
and no interaction between different groups. Count lower bounds, extra rows,
nonunit item loads, and negative pair curvature are outside this feature.

Every literal is its exact binary64 rational value. A fresh polynomial parser
accepts addition, subtraction, negation, multiplication, nonzero literal
constant division, and literal powers zero, one, or two. It audits every child
before cancellation, with active-node cycle detection. Thus a hidden domain
restriction under `0*(1/x)` or `(1/x)**0` declines. Additive DAG scales are
accumulated in topological order and completed factors are memoized. Opaque
builders, extra relations, and guarded model semantics decline.

## Integral flow construction

The directed network has a source, one vertex per item, one vertex per group,
and a sink. Source-to-item arcs have capacity one and cost zero. Every allowed
item-to-group arc has capacity one and cost `c_ig`. Group `g` has one unit arc
to the sink for each possible item, with costs `0,b_g,2b_g,...`.

A flow of value `N` is integral because the algorithm augments one unit along
an actual residual path. The source and item capacities give exactly one
selected choice per item. The cheapest `k_g` group slots have total cost
`b_g k_g(k_g-1)/2`; nondecreasing slots therefore represent the count cost
exactly. Zero-curvature slots may tie and need not have unique identities.

The implementation uses successive shortest augmentations with exact rational
reduced costs. Initially, item potentials are zero, each group potential is
the smaller of zero and its cheapest incoming unary cost, and the sink
potential is the smallest group potential. Every initial residual reduced
cost `c_uv + pi_u - pi_v` is nonnegative. Dijkstra computes exact shortest
reduced distances. Updating a reachable vertex potential by its distance,
and an unreachable one by the largest finite distance, preserves nonnegative
reduced costs on every residual arc. The unreachable-to-reachable case uses
that largest distance; a reachable-to-unreachable residual arc cannot exist.
Each shortest-path arc has reduced cost zero after the update, so reversing
it when augmenting preserves feasibility of the potentials.

The proof used for publication is independent of this construction history.

## Compact price certificate

For any group prices `p_g`, define

```
alpha_i = min_allowed_g (c_ig + p_g)
beta_g  = min_integer_0<=k<=U_g [b_g k(k-1)/2 - p_g k],
```

where `U_g` is the number of items allowed to use the group. Every assignment
has objective at least `C + sum alpha_i + sum beta_g`: adding group prices to
its unary costs and subtracting them from the count costs cancels exactly.

An original assignment attains this lower bound when each selected choice
minimizes `c_ig+p_g` for its item, and each actual count minimizes the group
term. The group term is discrete convex. Its adjacent differences are
`b_g k-p_g`, so its actual count `k` minimizes it precisely when

```
b_g(k-1) <= p_g   if k > 0,
p_g <= b_g k     if k < U_g.
```

At a count boundary, the unavailable adjacent condition is omitted. This
argument includes signed unary costs, zero curvature, missing choices,
singleton groups, and tied prices. It proves an attaining optimum without
claiming uniqueness.

The algorithm supplies `p_g = pi_sink - pi_group`. An independent checker
verifies every item inequality and both available adjacent count inequalities,
then recomputes its cost. The original point is reconstructed from selected
columns, every original assignment is checked, and the exact original
quadratic objective must equal this certified flow cost plus the source
constant. Publication also requires a finite, exactly binary64-representable
objective within the public bound range. The result uses
`bound_source="exact_search"` and zero branch-and-bound nodes.

## Limits and route behavior

Recognition is limited to 512 variables, 100 items, 64 connected groups,
10,000 polynomial terms, 50,000 pending source frames, 16 nested factors,
512-bit rational numerators/denominators, and two million counted work units.
All optional work checks a one-second deadline inside the remaining solve
budget. This is cooperative polling, not hard preemption. An incomplete
computation declines and spends no certificate authority.

The environment-off path reads only the switch. Callbacks and explicitly
selected backend, decomposition, or NLP routes keep the ordinary solver path.
No `SolverTuning` fields or positional argument meanings change.

The structural affected subset is exactly the recognized source family within
these bounds, independent of optimization outcomes or measured speed. The
original R201 evidence used constructed models; it does not establish gains
for this implementation or for MINLPLib. Local checks establish correctness,
activation, and default-off equivalence; only the protocol decision run can
support performance conclusions.
