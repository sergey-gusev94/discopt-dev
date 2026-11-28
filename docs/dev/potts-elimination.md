# Exact bounded categorical elimination

`DISCOPT_POTTS_ELIMINATION` controls an optional root solve before ordinary
search. It is on by default; `DISCOPT_POTTS_ELIMINATION=0` turns it off. It reads the original model and returns an exact
optimum only after a complete finite calculation and original-source checks.
Refusal leaves the ordinary route unchanged, with the attempted work charged
to the whole solve clock.

The route applies to the ordinary backend with presolve enabled. Explicit
backends, `nlp_bb=True`, an explicitly selected nondefault NLP backend, and
feasibility, node, cut or other keyword callbacks retain their ordinary route.

## Model contract

Every original column must be an integer or binary variable with the full
declared domain `{0,1}`. The original rows must be a disjoint covering set of
equal-size exactly-one equations. Multiplying an equation by any nonzero exact
rational coefficient does not change its meaning. No other row, builder-only
row, logical constraint, complementarity or unresolved GDP object is accepted.

The objective must reduce exactly to a quadratic polynomial on these Boolean
columns. The parser accepts constants, variables, scalar indexing, addition,
subtraction, multiplication, division by a nonzero constant, powers zero, one
and two, full sums, and explicit sums of scalar terms. Both operands are checked
before simplification: unsupported expressions retain their domain even under
a zero multiplier or zero exponent. The parser memoizes expression nodes.

Each source binary64 constant is interpreted as its exact rational value.
Boolean idempotence replaces repeated occurrences in a monomial, and products
of distinct members of one exactly-one group vanish. Neither operation changes
the objective on the entire feasible set.

Write group labels as `y_g in {0,...,q-1}`. A cross-group quadratic block has
matrix `M(a,b)`. It is admitted when

```
R(a,b) = M(a,b) - M(a,0) - M(0,b) + M(0,0)
       = w * ([a=b] - [a=0] - [b=0] + 1),
w = R(1,1) / 2.
```

Then the exact identity

```
M(a,b) = (M(a,0) - w*[a=0]) + (M(0,b) - w*[b=0])
         - M(0,0) + w + w*[a=b]
```

puts row and column terms into unary costs, a constant into the offset, and
leaves one signed Potts edge. The residual test is necessary and sufficient for
this identity. Every binary-label matrix passes; larger label sets require the
explicit residual equalities. Label order is the original flat column order;
no guessed relabeling is used. Both objective senses are supported by first
negating a maximization objective.

The resulting exact problem is

```
min C + sum_g U_g(y_g) + sum_(g,h) w_gh * [y_g=y_h].
```

All coefficients are scaled by one exact common denominator, so the elimination
loop uses integer costs.

## Elimination and attainment

At a step, collect all factors containing a chosen group `v`. For each assignment
`b` to their other groups, replace those factors by

```
T(b) = min_a sum_(f containing v) f(a,b).
```

Every uncollected factor is independent of `a`. Thus minimizing the new factor
system has exactly the same value as minimizing the old system. Repeating this
identity proves the final constant is the global optimum. Each table stores an
attaining label; reverse traversal reconstructs an original label assignment
attaining the constant. Ties are harmless because one full original optimum is
returned, rather than claiming a unique optimizer. A deterministic min-fill
order reduces the sizes of intermediate factors.

When every unary row is constant, common permutations of all labels preserve
every factor. A boundary assignment can therefore be replaced by its equality
pattern: scan the labels and rename them `0,1,...` at first occurrence. These
restricted-growth strings use at most `q` names. In minimizing out one group,
it suffices to try each used boundary name and one fresh name, if available.
Every unused label is interchangeable while the boundary stays fixed. The new
factor retains this symmetry, so the same argument applies inductively. During
reverse traversal, a stored boundary name maps back to its actual label, and a
fresh name uses any unused actual label. This gives exact attainment with
`sum_(k<=q) S(width,k)` boundary states instead of `q**width` states, where `S`
is a Stirling number of the second kind. Nonconstant unary costs use ordinary
labeled tables.

The reconstructed Boolean point is checked against every original rational
polynomial row and the original objective. The source is then captured again,
including column identities, names, shapes, types, bounds, objective and all
rows. A changed source, unfinished calculation, or unrepresentable objective
publishes no result.

The exact value is an optimum of the parsed source, which can differ from what
Discopt's evaluator computes when binary64 rounding enters the model's own
arithmetic. The result is therefore published only through `exact_optimum` in
`discopt/solvers/_publication.py`. The witness must pass the native check of
the original model with its objective, and its native objective must lie within
`min(abs_gap_tolerance, 1e-9)` of the exact value. No start point given to the
solve, and no point of the model's last solve, may price below the exact value
by more than that. The published pair must pass the solver's gap test. A
refusal leaves the ordinary solve unchanged. The start points are read only
when a completed proof reaches this check, and the check counts against the
200 ms allowance: the deadline is read before and after it, and a check that
ends after the deadline publishes nothing. A published result has an exactly
representable binary64 objective and witness, `bound_source="exact_search"`,
and zero search nodes. The ordinary solve-level feasibility checks still run.

## Bounds on optional work

The source limits are 384 Boolean columns, 128 groups, 2–8 labels per group,
4096 polynomial terms per expression, and depth 512. Rational numerator and
denominator lengths are at most 256 bits. Scaled integer costs are at most
512 bits. An intermediate table has at most 16384 entries, and the complete
elimination has at most 100000 candidate transitions. A shared charged-work
counter also covers parsing, ordering and verification, with a limit of 200000.
The optional deadline is 200 ms, including the lazy import, and never exceeds
the whole solve deadline. These limits all cause refusal rather than a partial
certificate.

With label symmetry, the elimination order is planned before any table is
built. It uses only the factor scopes, the same min-fill rule and tie-break
`(fill, degree, group)`, and the same work charges. Each step's pattern and
transition counts follow exactly from its width and the label count, so a
model beyond 16384 patterns or 100000 transitions is refused before any table
work. The tables are then built along the planned steps, with the boundary
patterns of a step held as NumPy arrays of small integers in blocks of at most
4096 patterns, a quarter of the 16384-pattern limit. For each collected factor and each label of the eliminated
group, the block's scope patterns are renamed in order of first occurrence,
encoded in base `q`, and looked up among the factor's sorted codes. Costs stay
exact Python integers in object arrays; the first minimal label is kept and
the 512-bit limit is checked as before. New boundary patterns are generated in
slices of at most 256, each charged, and the deadline read, as soon as it is
built. A block's table work is charged once the block is computed, in batches
of 256 patterns, so at most one block's work lies between two deadline reads.
The number 256 is taken from SCIP's implementation, which reads its clock once
per 256 charged operations. The charges equal those of a
transition-by-transition count, so the 200000 limit admits the same models.

These are bounded implementation limits, not a polynomial-time claim for
arbitrary Potts graphs. A wider graph, a different source syntax, additional
constraints or costly rational arithmetic can cause refusal even when the
mathematical problem has the same optimum or an easy special solution.

## Validation

Run the focused mathematical, source-boundary and route tests with

```
PYTHONPATH=python python -m pytest -q python/tests/test_potts_elimination.py
```

The tests compare exact results to independent exhaustive optimization for
signed graphs, unary costs, matrix gauges, both senses and 2–4 labels. They also
check label symmetry beyond the ordinary table limit, original point and bound
publication, side rows, builder rows, restricted domains, unsupported hidden
domains, source mutation and bounded refusal. Further tests check that the
pattern and transition limits refuse in the order plan, that the plan's counts
equal an independent enumeration and the reported statistics, that the 2x3x4
torus (the graph of `graphpart_3g-0234-0234`) solves with width 10 and 59486
transitions, and that costs beyond 64 bits and tied minima agree with
exhaustive search.

The structurally affected benchmark subset is declared before measurement:
models satisfying the complete source contract above, including source limits.
The declaration includes models on which the finite work or time limits may
refuse. Runtime, bound and completion claims require the separate protocol
decision run; unit tests and local activations provide no timing claim.
