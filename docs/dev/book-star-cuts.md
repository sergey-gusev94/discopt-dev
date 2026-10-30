# JC03 native root book cuts

`DISCOPT_BOOK_CUTS=1` enables one bounded separation pass at the actual native
spatial root, after its ordinary convex quadratic cuts. The default is OFF.
OFF reads the environment switch without importing the module, reading carrier
maps, allocating a callback or pricing rows. Python-tree solves, MILP routes,
and native seed/coverage/cutoff probes receive no book callback.

The release theory is Chapter 27 of minlp-bench report commit
87540072a075ece5241246e21cc3614d4f0de0bf. Its published component SHA256 is
b638ad75ca29bcf2aed3a90192b6965c89a9e812e2dc6f94812bdaba2f3e32fe.
The current integration receipt passed and released production work; the frozen
author packet's earlier ready_for_code=false is historical.

## Mathematical subset

Use the proved movable-band forms at thresholds (1,2,3,4), (1,2,4,6),
(1,3,4,6), with W=1. The first is the seed's all-scale family. Both hub
families, both center orientations, and both leaf literals are searched.
Repeated physical roles are allowed. At each of nine rational samples j/8,
choose independently each role's greatest clipped rational squared gain.
Each distinct proposed assignment is repriced over all nonnegative scales,
using the complete five-cell rational quadratic minimization for strictly
positive query literal squares. All stored finite binary64 data become exact
dyadic rationals before normalization, scoring, repricing or row construction.
There is no numerical proposal authority or radical arithmetic.

Copositivity follows from the movable-band weighted second-moment identity
and five-cell proof, including r=0. Every substituted argument is nonnegative
at graph points. All physical square coefficients are nonnegative, including
after complements, repetitions, affine expansion and column coalescing.
The adopted books have b<0, so complementary hubs have legal center curvature
at every nonnegative scale. Constant hubs also have nonnegative curvature.

The sampled proposer, caps and refusal of nonpositive literal query squares
lose global completeness. No no-cut, hull-membership or infeasibility
certificate is published. Unbounded form-parameter optimization, generic b>0
books, and full radical envelopes are outside this code.

## Source and row ownership

Only an accepted native SpatialKernelSpec is read, after any incumbent-cutoff
OBBT has selected its final box. Original columns need finite, nonfixed bounds.
A bare Monomial power-two descriptor supplies a square; a BLF descriptor with
one original per factor, unit coefficients and zero constants supplies a
product. Output ownership is disjoint. Missing or ambiguous carriers refuse.
Affine square descriptors, scaled/offset/compound products, implicit estimators,
binary-square surrogates and source-polynomial guesses are not admitted.

A center needs at least four square-bearing neighbors. Entirely binary stars
on [0,1] are screened because their edge McCormick marginals already give an
exact retained hull. The native baseline has convex-form OA; it does not impose
the full selected four-leaf quadratic hull plus shared PSD screen. The code
adds no product or square columns and enables no other feature.

The callback receives only structural columns, bounding its copied query memory
independently of the LP slack count. It captures its own exact maps and box. It is called only once at
the root, after ordinary root cuts. Root-box rows remain valid at descendants,
even if the box came from an incumbent cutoff; they never escape that native
solve to a global fallback. Rust owns row vectors and inherited cut pools via
Rc. Python callback storage is dropped when the native call returns. Only
binding rows are inherited under the existing cut-pool policy.

After exact affine expansion/coalescing, divide a row by its largest absolute
coefficient (including constant). Convert coefficients to binary64 and compute
exactly the minimum conversion error over finite underlying graph ranges.
Round the >= RHS downward after adding that reserve, then negate to native <=.
Verify nonnegative exported square coefficients and a strict exported
violation greater than 1e-5 times (1+absolute query activity). A graph proof
with these square signs extends to upward square rays; no finite observed
slack bound is used. Rows with nonzero coefficient below 1e-10 after scaling
refuse. Overflow, NaNs and excess bit lengths refuse.

The exact graph reserve can exceed binary64 even for a producer-approved
spec: the relaxation build may internally fix an original by equality and
bound its square auxiliary finitely, while the spec retains a much wider
incoming original box. RHS conversion overflow explicitly refuses the row.
Finite auxiliary bounds alone do not bound that retained graph reserve.

Rust checks returned row shape, sorted unique columns, finiteness and caps.
A warm re-solve uses the ordinary safe-bound and verified-Farkas paths. An
undecided re-solve drops the new rows and preserves the prior decided node.
Callback exceptions propagate; they never authorize a row or cutoff.
The observer's x field is diagnostic and has no proof/publication authority.
Its historical matrix view still omits separated rows; x is the actual final
node point, while that matrix must not be advertised as its full final LP.

## Costs and supported choices

Limits: 32 originals, 1024 columns/descriptors, eight centers, sixteen leaves
per center, 256 distinct fixed-embedding repricings, eight retained rows,
4096-bit rational numerator/denominator, one second of soft discovery time,
and the caller's outer deadline. Deadline checks occur between bounded
samples; an individual bounded arithmetic operation is not interruptible.
Rows are ranked by exported relative violation; earlier rows remain valid if
later work refuses. Finite menus and bounded sampled assignments avoid a
large algebraic stack. Movable bands cost only a constant number of proposals;
no native dominance over the seed is claimed. Exact sampled ranking removes
winner-rounding errors cheaply. Small-star exhaustive discovery and global
envelopes remain alternatives if a concrete missed-cut/cost case warrants
more code. Extra rounds are deferred: a first pass must earn its LP/proof cost.

The actual nvs13 native root after 30 ordinary cut rounds has complete graph
carriers and admits violated book rows. It has a degenerate objective face:
these rows remove its old LP point without improving that one root objective.
This is a strict relaxation increment and native activation, not a timing or
node-saving result. Whole-solver speed, further cuts and native prevalence
remain empirical questions.

## Local validation and publication

Focused tests cover the band proof boundary, rational interior pricing,
repetitions, affine boxes, exact directed export on graph atoms and unbounded
square rays, source/bit/time refusal, single-call lifetime, actual native
post-convex-cut activation, and binding failures. Existing native-kernel,
root-metrics and vector-layout tests are also relevant. Tests and local runs
make no timing claim.

Before experiment dispatch, bind exact source/build hashes, exact-option
activation, deterministic repeated baseline/candidate OFF comparisons,
prospective structural cohort and two independent whole-source reviews in
the release evidence packet. An all-full-set conservative cohort is needed
because default presolve can alter original carriers and static bounded scans
are not exhaustive. All solver PRs remain unmerged; OFF remains the default.

The inherited ordinary convex-cut loop has a diagnostic work-accounting issue:
its successful rounds can count the replacement's pivots twice and omit the
prior final solve's pivots (and similarly OBBT work when enabled). This feature
does not change that baseline path. The new book re-solve accounts its own old
and replacement work separately, with a distinct regression. Total inherited
pivot counters must not be used as an exact cost measurement; the issue does
not alter solves, certified bounds, branch decisions or node counts.
