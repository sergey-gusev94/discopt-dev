# Exact bounded reflection rescue

`DISCOPT_REFLECTION_RESCUE` switches an original-model optimizer. It is on by
default; `DISCOPT_REFLECTION_RESCUE=0` turns it off. With the switch off, dispatch reads only that switch and
performs no feature import or source work. The branch starts from frozen
baseline `8740242d1688072bd9b444cc106a5b2370ccad86`; it is qualified separately
under `minlp-bench/PROTOCOL.md`. No source-name gate or reference objective is
used. The code was written afresh from the following finite argument.

## Scope and entry evidence

The class is 25–36 original independent scalar binary coordinates, or declared
integer coordinates with exact full box `[0,1]`, and an integer degree-at-most-four
objective polynomial. There are no side rows. Alternatively, one free scalar
continuous variable has unit objective coefficient and occurs affinely with
coefficient ±1 in its sole defining row. The row must improve to its binding
side in the objective direction. Every Boolean assignment then has an exact
binding carrier. A nonbinding bounded auxiliary, additional row, special model
semantics or an explicit incompatible solver/callback route declines.

This is a rescue for source natural reach greater than 16. The exact reflection
group must have dimension one to three, a full coordinate section must reduce
the actual reach to at most 24, and all search must fit the fixed resource caps.
The ordinary small-reach class deliberately declines to the ordinary solver.

The entry experiment read real `autocorr_bern35-26.nl` with the already reviewed
independent Boolean source reader: 35 binary columns plus its objective carrier,
8,347 terms, degree four and natural reach 26. The existing native low-reach
kernel refused its reach and the existing Discopt bit elimination refused its
frontier, without a full solve. These captures are under the campaign's
`reflection-probe/`. The new kernel instead selects pivots 16 and 17, reaches
24 and computes -55,288, agreeing with a separately captured original polynomial.
This is correctness and activation evidence, not a timing comparison. A failed
original-source identity, wrong attainer or unbounded resource requirement would
reject the implementation, rather than justify rounding a proof or selecting a
different instance-name policy.

## Exact group and section theorem

Write `p(x)=sum_S a_S product_(i in S) x_i`, with `x` Boolean and degree at most
four. Let `chi_T(x)=(-1)^(sum_(i in T) x_i)`. Substituting
`x_i=(1-chi_{i}(x))/2` gives the exact scaled Fourier coefficients

`16*p = sum_T W_T*chi_T`,
`W_T = sum_(S containing T) a_S*2^(4-|S|)*(-1)^|T|`.

A bit-complement vector `g` preserves the entire polynomial exactly if and
only if `T dot g=0 mod 2` for every nonzero `W_T`. Independence of the Boolean
characters proves both directions. Gaussian elimination supplies the full
binary nullspace; each returned basis vector is checked against every original
nonzero Fourier equation. An empirical equality on sampled assignments is not
used as a symmetry certificate.

For a basis of dimension `d`, choose `d` original coordinate positions whose
restricted basis-column matrix has rank `d`. Every group orbit has exactly one
point with these pivot coordinates zero: there is exactly one group element
whose pivot projection cancels the point's pivots. Thus restricting the source
polynomial to pivot zero and minimizing the complete section preserves the
global minimum. Removing monomials containing a zero pivot and compressing the
other coordinates exactly constructs that section. Its minimizer lifts by
inserting zero pivots. The lifted point is evaluated in the unchanged original
polynomial before acceptance.

All full-rank coordinate sets are proposed, at most `choose(36,3)=7,140`.
Choose the lexicographically smallest tuple `(actual reduced reach, number of
surviving nonconstant terms, pivot positions)`. Exact rank and the actual
reconstructed section establish admission. A small width estimate alone does
not establish symmetry or completion. More than three group dimensions decline
rather than silently choosing an uncertified subset of source points.

## Complete sliding-window dynamic program

Let the reduced polynomial use `m` coordinates and have reach `w`: every
monomial's largest and smallest positions span at most `w`. Charge a monomial
when its largest coordinate is introduced. Retain the last `r=w-1` bits
(padded to one bit for unary cases) and their minimum charged cost. Forgotten
bits occur in no unfinished term, so this is a complete state invariant.

Initialize a table on the first `r` bits using their whole source polynomial.
A subset zeta transform evaluates every assignment exactly. At a later index
`i`, every newly charged term contains `x_i`; it contributes zero when that
bit is zero. When it is one, the cost is a polynomial `H_i` of the previous
`r` bits. A separate zeta transform evaluates `H_i` on all states.

Index states with the oldest bit least significant. For a next-state lower
part `q`, its two old predecessors are `2*q` and `2*q+1`. The next state's
highest bit is the new bit `b`. Its minimum is

`min_(a=0,1) [D_old(2*q+a) + b*H_i(2*q+a)]`.

Store the smaller predecessor's forgotten bit, with ties choosing zero. This
transition covers every old assignment and new bit. Induction proves the
table invariant, and the final minimum is the exact section optimum. One
packed traceback bit per state and stage reconstructs all forgotten bits;
the final state supplies the retained suffix. Every stage must finish.
Cancellation, exhausted work or a failed memory admission returns no bound,
incumbent or infeasibility certificate.

## Arithmetic and resource contracts

Source constants are their exact binary64 rational values. The scalar DAG
reader audits all operands before cancellation, zero multiplication or a zero
power can erase them. Division requires a nonzero literal; powers are literal
integers zero through four. Continuous-carrier multiplication is rejected before
Boolean idempotence. Unsupported functions, foreign/shaped variables, parameters,
fast-builder storage and logical/complementarity semantics decline. DAG values
are memoized. Limits are 128 expression depth, 200,000 nodes/pending edges,
4,096 sum fanout, 20,000 polynomial terms, 500,000 cached term records,
512-bit parsed rational coefficients and three million charged source units.

The minimized source coefficients must be integers with sum of absolute values
strictly below `2^30`. A section deletes terms, so its absolute mass cannot grow.
Every zeta value and charged partial cost sums a subset of source terms; every
actual cost, transition and stage therefore lies strictly between `-2^30` and
`2^30`. Signed int32 array arithmetic is exact without wraparound. Fourier and
source calculations use Python integers/rationals. There is a separate cap of
150 million pivot term checks and two billion charged search units.

Before allocating large arrays, the implementation forecasts two cost arrays,
one stage array, one Boolean choice array and every packed traceback record:

`bytes = 3*4*2^r + 2^r + (m-r)*ceil(2^r/8) <= 160 MiB`.

This is a bound on the DP array payload, not total process RSS or source-model
memory. NumPy operations use explicit `out` arrays and bounded views; the
temporary choice array is packed and released each stage. At the official
target the forecast is 119,537,664 bytes. Zeta additions and transition
arithmetic/comparisons are charged by their processed entries; array zeroing,
packing and setup have separate fixed dimension and storage bounds. The
optional wall slice is eight seconds clamped to the
whole solve; deterministic mode uses the existing role-2 policy and the whole
remaining solve allowance. Polling before each array transform pass is
cooperative, not hard preemption of an in-flight NumPy operation.

## Original-model publication

The optional hook follows selector and callback validation. Default or explicit
`bb` selection, enabled presolve and compatible default engine options are
required. Explicit NLP-BB, alternate backends, decomposition or callbacks keep
their ordinary path. Named options are checked after normal argument handling,
not merely through remaining `**kwargs`: supplied starts, warm starts, tuning,
POUNCE scaling, sub-NLP options and nondefault tree/cut/presolve controls bypass
this early return. Unknown unary opcodes are refused even beneath a zero
multiplier or exponent. Supported scalar explicit sums are validated through
all children when static composite shape inference is unavailable.

After complete optimization, reconstruct every original bit and any carrier.
Evaluate every original row and the original objective with exact rational
arithmetic. The original objective must attain the proved normalized minimum.
Intermediate evaluation numerators and denominators have a 1,024-bit cap.
Capture the entire source again, checking variable identity/names/types/domains,
objective identity/sense/polynomial and row identity/sense/full polynomial. A
changed model cannot reuse an old proof because the old point remains feasible.
Every output coordinate and objective must be finite and exactly representable
in binary64, with objective magnitude below the public bound sentinel. A
successful result has matching primal/dual values, zero nodes and provenance
`exact_search`. The ordinary result wrapper retains its checks. The feature
changes no row, domain or source object.

## Validation and disposition

Committed tests compare tiny exact kernels with independent complete original
assignment enumeration, including signed quartic interactions, two independent
reflection generators, long stages and traceback. Source tests exercise direct
and carrier objectives, maximization, original row ownership, zero-hidden
domains, nonlinear carriers, changed sources, arithmetic/work/deadline limits,
wide fanout and public NL/environment entry. Local exact-option activation,
repeated deterministic baseline/off checks, current-source mathematical/code
reviews and required broader checks are recorded separately in the campaign
packet. No local elapsed time is used as a speed claim. Benchmark benefit,
failed-admission overhead, useful full-set completions and interactions with
other feature branches remain for the protocol decision. No PR or merge action
is implied by this implementation.
