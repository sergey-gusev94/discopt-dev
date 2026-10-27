# Exact constrained count presolve

`DISCOPT_CONSTRAINED_COUNTS=1` selects an optional finite presolver. It is off by
default and performs no imports or source inspection when off. This feature
starts at frozen baseline `8740242d1688072bd9b444cc106a5b2370ccad86` and targets
`main`. It is separate from the ordinary unconstrained uniform-cost grid topic.
The campaign follows minlp-bench/PROTOCOL.md and records a new decision run;
older research costs are motivation only.

The input class has N items, G choices per item and binary x[i,g]. Every item
has exactly one choice. The objective, after changing sign for maximization, is

    constant + sum c[i,g] x[i,g]
      + sum_g sum_{i<j} h[g,j-i] x[i,g] x[j,g].

The common item order must be recovered and verified, every h[g,d] must be
nondecreasing in d, and the item costs must be Monge in a verified group order:

    c[i,g] + c[i+1,g+1] <= c[i,g+1] + c[i+1,g].

Signed profiles are allowed; no convexity of their count costs is assumed.
Additional affine rows must depend only on group counts k[g], possibly plus
item-row potentials. Specifically, a[i,g] = p[i] + q[g] makes the original row
equal to `offset + sum p[i] + sum q[g] k[g]` on the assignment set. Equality,
lower and upper quotas are retained exactly. At least one nontrivial extra
quota or nonuniform item cost is required. Arbitrary item coupling, nonlinear
side constraints, missing choices, fixed variables, parameters and special
model semantics decline to the ordinary solver.

## Derivation

For k selected integer grid positions t[1]<...<t[k] in one group,
`t[b]-t[a] >= b-a`. Monotonicity, including signed profiles, therefore gives

    sum_{a<b} h[g,t[b]-t[a]] >= H[g,k],
    H[g,k] = sum_{d=1}^{k-1} (k-d) h[g,d].

A consecutive block attains equality. Adjacent Monge inequalities sum to every
larger 2-by-2 inequality. Swapping an inverted pair of group labels at two
items cannot increase the linear cost. Repeating those swaps shows that, for
fixed counts, sorting the labels minimizes the linear term. Sorted labels
form consecutive blocks and simultaneously attain every pair lower bound.
Thus there is a global original-model optimizer among the sorted block
assignments, including under any constraints on counts alone. This is exact
finite optimization, not a relaxation or a continuous decomposition theorem.

If s items precede group g's block of size k, its cost is

    H[g,k] + C[g,s+k] - C[g,s],
    C[g,t] = sum_{i<t} c[i,g].

A side row whose group weights are all equal except at one group is an exact
interval on that group's count, because sum k[g]=N. Its integer interval is
computed by exact testing of 0..N. When all quotas reduce this way, a dynamic
program indexed by group and used items minimizes the displayed block costs
in O(G*N^2) transitions and O(G*N) stored state/witness coordinates. This does
not require convex H. If genuinely coupled count rows remain, a complete
bounded enumeration checks the feasible count vectors. Suffix-weight bounds
only prune impossible rows, using a superset of the bounded suffix choices.
No partial enumeration supplies a proof.

For a valid Monge group order, endpoint differences c[N-1,g]-c[0,g] are
nonincreasing. Sorting by these differences therefore finds an order whenever
one exists; tied differences under a valid order have identical adjacent
increments, so arbitrary tie order is safe. The implementation then checks all
adjacent Monge inequalities exactly and declines if they fail. It never trusts
sorting alone.

## Source admission and publication

All stored binary64 constants are interpreted as their exact rational values.
An independent scalar DAG reader audits every operand, including operands
erased by zero multiplication, zero powers or cancellation. Division is allowed
only by a nonzero literal constant; powers only by literal 0, 1 or 2. Foreign
variables, unsupported functions and shaped expressions decline. DAG values
are memoized, and time/work/storage/bit limits are checked during recognition.
Binary squares are folded only after full binary-domain verification.

Nonzero pair-graph components identify complete groups. Assignment rows then
must contain exactly one variable per group and cover all columns disjointly.
One group must have a strictly increasing distance profile so an endpoint and
its distance order can be identified. Every pair of every group is checked
against the resulting common Toeplitz order. Zero pair coefficients that hide
a clique edge and ambiguous flat profiles currently decline. These are
deliberate admission limits, not missing objective terms silently ignored.

The current limits are 192 scalar binary variables, 3..32 items, 2..6 groups,
96 ordinary rows, degree at most two, 512-bit coefficients, bounded polynomial
storage/work and one second of the whole-solve allowance. In deterministic mode
the existing role-2 budget policy uses the whole remaining solve allowance
instead of that short slice; the same fixed work/storage limits still apply.
Literal sum fanout is checked before allocating a traversal/signature expansion.
Coupled search admits
at most 20,000 complete candidates, with every intermediate step also charged.
An exhausted allowance declines without changing the model. An empty count
set also currently declines instead of adding a new infeasibility publisher.

Before returning, the original point satisfies every exact original row, the
original objective equals the proved block minimum and the final objective is
exactly representable in binary64 and outside the shared public bound-sentinel
range (`abs(objective) < _gap.BOUND_INF`). Otherwise it declines. A completed result
uses `bound_source='exact_search'`, matching primal/dual values and zero nodes.
The original solver wrapper still performs its usual result validation. Source
recognition and publication are synchronous, with no model mutation/callbacks.
The reader retains audited DAG signatures, including literal values and variable
domains. Before publication it rechecks them, the variable/row owners, objective
owner/sense and additional model semantics. A changed feasible set cannot reuse
an old proof merely because the old point still satisfies the changed rows.

An explicit engine, feasibility callback, tree/cut callback, unsupported option
or disabled presolve prevents the optional early return. Existing selector
validation executes first. The option is neither a generic alternative engine
nor a bypass for invalid public arguments.

## Validation and decision scope

Committed tests enumerate all original assignments independently on small
positive/signed profile models, including coupled count rows, item potentials,
maximization, reverse declarations, shared DAGs and invalid domain expressions.
They exercise the public NL route with the exact intended candidate option.

The declared affected structure is complete binary assignment cliques with an
identifiable common monotone distance order, Monge unary costs and nontrivial
count-only constraints or nonuniform costs, within the stated limits. Earlier
R201–204 notes report constructed-case gains but no new official graphpart
family. Local checks establish activation and correctness, not timing claims.
The full protocol decision run must determine whether useful speed gains exist
and whether overhead/losses justify retaining the option. Interactions with
other new features are unmeasured until integration testing.
