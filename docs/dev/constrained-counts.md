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
quota or nonuniform item cost beyond removable item potentials is required.
A unary array `c[i,g]=p[i]+q[g]` does not create a new class: `sum p[i]` is
constant on assignments and `q[g]` is a group-uniform fee.
Arbitrary item coupling, nonlinear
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

### Overlapping interval quotas without an LP

After the Monge group order is verified, a two-level count row can have the
form `offset + base*N + delta*sum(k[a:b+1])`. Both level choices are tested,
including the complement; the selected indices must be consecutive. Exact
testing of integer interval counts `0..N` gives its lower and upper endpoints,
including negative scales and equality. A prefix representation is preferred
when both prefix and suffix forms exist, because its start total is zero.

Let `S[g]=sum(k[:g])` be the item prefix total before group g. A quota [a,b]
closes after group b and checks `L<=S[b+1]-S[a]<=U`. At boundary g, a future
quota needs its start total only when `0<a<g<=b`. The interval DP state records
`S[g]` and the values `S[a]` for these distinct currently open nonzero starts.
The start at g is the current total and zero starts are known without storage.
Selecting count k adds the same exact block cost as the ordinary DP, checks all
quotas closing at g, opens new starts and forgets starts with no future use.

Two partial count assignments with the same state have exactly the same
feasible continuations: all closed quotas were checked, every remaining quota
has either its recorded start, a known zero start or a start in the future,
and future block costs depend only on the current prefix total. Keeping the
cheapest exact partial cost (lexicographically first prefix on ties) therefore
preserves a global optimum by induction. At the last boundary all quotas have
closed, and total N is required. Trace prefixes reconstruct a full attaining
original assignment under the unchanged block theorem, including signed
profiles with nonconvex count costs. This is an exact alternative to R204's
segment-LP method; no LP, TU or numerical dual claim is used here.

The interval route admits at most two remembered nonzero start totals, at most
100,000 states in either of two successive frontiers, and five million proposed
transitions. A prefix trace has at most eight counts. General weighted rows or
more overlapping starts retain the old complete enumeration before interval
optimization starts. Exhausting an interval allowance declines; a partial DP
never falls through with proof authority. For fixed overlap w, states are
bounded by `(N+1)^(w+1)` and transitions by `O(G*(N+1)^(w+2))`, independently
of the number of complete count compositions. Actual fixed caps can refuse
before those asymptotic limits are reached.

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
The complete source DAG is audited iteratively first. Expanded maps are stored
only for nonadditive operations and their operands, plus each requested root.
Additive nodes propagate exact scales in reverse topological order, so a long
left-associated NL sum does not store every growing partial map and a shared
sum DAG does not expand exponentially. A priority queue processes each parent
before its children; repeated incoming scales combine before processing the
child. Every operand, even under an eventual zero scale, was already audited
and every nonadditive operation is expanded and checked. Source signatures
cover the implicit additive nodes too.
Binary squares are folded only after full binary-domain verification.

Nonzero pair-graph components identify complete groups. Assignment rows then
must contain exactly one variable per group and cover all columns disjointly.
One group must have a strictly increasing distance profile so an endpoint and
its distance order can be identified. Every pair of every group is checked
against the resulting common Toeplitz order. Zero pair coefficients that hide
a clique edge and ambiguous flat profiles currently decline. These are
deliberate admission limits, not missing objective terms silently ignored.

The current limits are 512 scalar binary variables, 3..48 items, 2..8 groups,
96 ordinary rows, degree at most two, 512-bit parsed coefficients and stored
count costs, 16,384 terms per polynomial, 400,000 cached polynomial records,
100,000 audited source nodes and pending frames, and six million charged
source/search work units. The optional wall allowance is one second of the
whole-solve allowance. In deterministic mode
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

The point is also evaluated on every original raw DAG node in child-before-parent
order, before any zero factor or additive cancellation can hide an intermediate.
Every raw value and partial n-ary sum must fit the same 512-bit rational cap;
this bounds their binary64 magnitudes as well. Raw objective/row root values
must equal the independently expanded polynomial values. Thus a huge doubled
sum that cancels at its parent cannot evade the witness arithmetic contract.
The replay uses the audited nodes and no external callbacks.

An explicit engine, supplied initial point/warm start, feasibility callback,
tree/cut callback, named nondefault route/backend options, unsupported option
or disabled presolve prevents the optional early return. Existing selector
validation executes first. The option is neither a generic alternative engine
nor a bypass for invalid public arguments.
An explicit `SolverTuning` request also retains ordinary solving; the supported
candidate switch is the environment variable. Ordinary `deterministic=True`
continues to set the existing role-2 deadline policy without selecting a
different algorithm.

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
