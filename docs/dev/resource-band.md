# Dense binary resource bands

`DISCOPT_RESOURCE_BAND=1` enables an optional original-model finite proof on the
default spatial solver path. Its default is off. With it off, the solver reads
only that switch and imports no feature module. This is an isolated feature from
baseline `8740242d1688072bd9b444cc106a5b2370ccad86`.

The method minimizes

    p·z + A (w·z)² + D,  z binary,  w·z ≤ C,  A > 0,

with exact rational fees and curvature and nonnegative integer weights. A linear
resource term B(w·z) is absorbed into the fees. The original objective is first
normalized to minimization. A complete exact polynomial identity, rather than
numerical rank detection, establishes the resource objective.

For positive equal-weight groups, write their increasing weights as v_k and
multiplicities as m_k. Require

    v_k = v_0 + sum_{i<k} m_i v_i.

Induction gives v_k/v_0 = product_{i<k}(m_i+1). Group counts are unique mixed-radix
digits, and all resources are the consecutive values v_0 q. At a fixed count,
sorting each group's fees and choosing its cheapest prefix minimizes the fee.
Equal fees use original variable index; this chooses the smallest original numeric
mask. Zero-weight bits independently select negative fees and leave other fees
unselected. It suffices to optimize the canonical resource curve, while retaining
one valid original witness for each resource. That curve need not be convex.

For an adjacent edge q→q+1, a carry increments group k to count c and resets all
lower groups. Its fee difference is

    Delta(k,c) = p[k,c] - sum(total_fee[i] for i<k).

Let Delta_min and Delta_max enclose every carry fee on the current interval. With
T=2 A v_0²>0 and O=A v_0², the objective edge is Tq+O+Delta(q). Therefore retain

    lo = clip(-floor((O+Delta_max)/T)),
    hi = clip(floor((-O-Delta_min)/T)+1).

Clipping is to the current interval. Every removed left edge has strictly negative
objective increment toward the interval, and every removed right edge has strictly
positive increment away from it. A removed vertex thus has a strictly better
neighbor toward the retained interval. Every minimizing resource remains; zero-edge
ties retain both endpoints. This proof needs no discrete-convexity assumption.

Exact extrema are computed without scanning the resources. For a group with
P=v_k/v_0 and radix R=m_k+1, its internal carry edges q satisfy q+1=P t, where

    ceil((lo+1)/P) ≤ t ≤ floor(hi/P),  t mod R != 0.

The nonzero residue is the new count. If the interval is in one quotient block,
its minimum and maximum nonzero residues are its endpoints after excluding zero.
If it crosses blocks, the maximum is R-1. The minimum is one if it contains a full
intermediate block or its final residue is positive; otherwise it is the first
nonzero initial residue. Sorted group fees make these residue extrema exact fee
extrema. One pass uses the whole feasible prefix. If more than three vertices
remain, one additional pass uses only the retained interval. Composition preserves
all global minimizers. If it still has more than three vertices, the feature
refuses. It never enumerates a capacity-sized array or performs an unbounded
sequence of contractions. Otherwise it decodes and evaluates at most three masks.

Source recognition and result authority are separate from the kernel. The source
must have 2..32 scalar original binary/integer variables with full declared [0,1]
domains and 1..64 ordinary original rows, without parameters, native bulk-builder
rows/objectives or additional semantic stores. The complete source DAG is parsed
with exact encoded binary64 constants. The grammar is scalar addition, subtraction,
the standard `neg` unary opcode, multiplication, nonzero literal division and literal powers 0,1,2.
All operands are parsed even under zero multipliers and zero powers. Binary
idempotence is valid only after the full binary-domain check. Unsupported functions,
foreign variables, cycles or excessive expansion refuse. Shared nodes are memoized,
and neither shape inference nor expression expansion recursively traverses a shared
DAG without a cap.

An affine original upper side supplies a candidate direction. Positive exact
scaling and a gcd produce primitive nonnegative integer weights. Since this
resource is integral, its exact rational upper bound may be rounded down. An
upper side of an equality is a containing relaxation; a lower-only row supplies
no upper capacity. At most four candidate directions are tried, sharing one work and time allowance.
A non-dense direction, a wide band or a nonattaining relaxation point can decline
without hiding a later checked direction. Curvature is
inferred from one pair coefficient and checked against every pair, including zero
weights; the remaining original linear coefficients become the fees. The constant
is retained. No residual monomial is ignored.

Completing this containing resource problem alone grants no original-model
certificate. The returned original binary point must satisfy every original row
exactly and its complete original polynomial must attain the proven resource
minimum. If it fails any row, the feature returns no result and the normal solver
continues. It neither claims original infeasibility nor publishes a partial floor.
All variable, row and objective ownership and every captured expression payload
are rechecked before publication. Result objective and bound retain the original
sense and must be exactly representable finite binary64 values below the shared
bound sentinel. The result uses `bound_source="exact_search"`. There is no
continuous carrier, transformed-model mapping, variable fixing or native-state
publication in this Discopt feature.

The hook runs after the normal engine/backend and callback contract checks. It
refuses explicit alternative engines, NLP-BB selection, custom callback/keyword
options, initial points and warm starts, explicit tuning and backend-specific
options. Nondefault named spatial-search controls also bypass this optional proof. The code
does not change the `SolverTuning` constructor. Its allowance is the smaller of
the whole-solve deadline and a 0.25-second role-2 allowance. Deterministic mode
keeps the role-1 deadline and uses the fixed work caps rather than that microbudget.

Declared implementation limits are at most 4096 unique source nodes, 8192 source
edges checked before extending the traversal stack, 1024 children
per sum, 1024 polynomial terms per node, 65,536 retained polynomial records,
200,000 total checkpoints, 512-bit exact rational numerators and denominators,
primitive capacity at most 1,000,000 and no positive weight above capacity. All
integer counts and masks have the independent 32-variable cap. Rational primitive
temporaries are bounded by the sizes of their checked operands before their
results are checked. Source storage and arithmetic caps can refuse an easy model;
refusal carries no result. Deadlines are cooperative, not preemptive wall-time
promises. Fixed variables, arbitrary residual-grid reuse, general nonuniform
midpoint bands, bounded-integer cost groups and parameter caches are outside the
implementation.

`python/tests/test_resource_band.py` compares accepted generated models against
independent original-mask enumeration, tests the new local-pass admission and
flat-window refusal, checks capacity orientation/scaling/rounding and original-row
attainment, and exercises source, DAG, budget, result and public API boundaries.
The campaign's external NL targets and repeated deterministic off checks are local
qualification, not speed measurements. Historical generated-array component gains
are motivation only. Whole-solver speed and official source coverage require the
separate repository protocol decision run.
