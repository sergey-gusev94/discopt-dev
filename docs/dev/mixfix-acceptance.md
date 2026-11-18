# Mixfix acceptance and route ownership

`DISCOPT_MIX_FIX=1` is selected at import time. `Model.solve` and `solve_model` receive no added wrappers. A preparation step
returns before ordinary solving begins, including on refusal. It reuses an
existing local, preserving the original local count and stack allocation with
both switch settings. The native admission step also returns before the native driver begins;
it adds no live wrapper frame. Preparation returns the remaining time when it yields a cap plan and the supplied time limit after a refusal (see below); the ordinary solve clock retains its baseline anchor. Disabled steps are import-time null hooks. The feature enables no other solver switch.

Before coefficient capture, a read-only structural screen requires scalar binary
and continuous columns, a small mixed two-column affine inequality, and a
distinct-continuous-variable bilinear equality involving a candidate column.
Its scan has a deterministic 131,072-reference limit; individual affine-row
probes stop after 64 references. These are incomplete necessary-witness probes,
never certificate premises. A second bounded DAG walk admits only sums of
scaled atoms and direct distinct-variable products. Such programs contain none
of the division, powers, calls, repeated factors or non-atomic product factors
handled by factorable lifting. It does not call the general detector, whose
distribution can itself be expensive. Unsupported encodings simply refuse.
Full capture and rational certification still establish every original premise.

Preparation, audit formatting and native admission share 10% of the supplied
solve time. Cooperative checks stop work at the deadline, including inside
polynomial accumulation and after cloning; no partial plan or bound is published
on exhaustion. Native admission receives only the unused feature allowance;
ordinary solving between the two steps does not replenish or spend it.
Preparation time is subtracted from the ordinary solve/race budget only when the
attempt yields a usable result: a network contradiction, which ends the solve, or
a native cap plan with at least one installable cap. Every refusal, in route or
structural screening, capture, certification or the installability check, returns
the supplied time limit unchanged. The ordinary solve clock starts after
preparation, so the total wall time of a refused attempt is the preparation time
plus the ordinary solve time; a refusal can therefore extend the solve beyond its
time limit by up to the 10% allowance (plus one bounded operation). As with
other solver deadlines, one bounded operation or an output write can finish
between checks; this is not asynchronous interruption. Deterministic work,
operand, row and variable limits remain in force.

A completed network contradiction returns before any incumbent is proposed or
used. It is an original-model certificate, including the declared variable box,
all used row allowances and every product inflow outside the selected delivery
set. It does not infer infeasibility from a downstream solver's result.

Individual caps are deferred to `_try_native_spatial_kernel`. A one-use pending plan
retains the original constraints, expression roots, sides, variable identities,
types and objective expression. At the native call site, all must still match;
current declared bounds must be inside their originals. Builder-resident rows,
a different model, rewritten expressions, changed columns or a non-null `source`
refuse installation. This excludes recentered, factorable and multilinear lifts
without guessing a source map. The supported expression nodes are immutable;
rewrites build new roots. User callbacks and decomposition are refused.

Only after that check does the hook clone the native model and copy its upper
bound array. Caps must leave a positive continuous interval in both the model
and the actual native box. No caller-owned row, variable or bound array changes.
`Model.__deepcopy__` and `Expression.__deepcopy__` copy node fields through a
children-first memo without algebraic reconstruction, preserving evaluation
order and constants. If the native attempt declines, the ordinary Python
fallback receives the original model and bounds. Nested `Model.solve` and `solve_model` calls refuse recapture of a working box.
The existing model-ownership context and its unique entry box identify an
entry across copied worker contexts; stack inspection is not an ownership test.
The first native attempt consumes the plan; a later solve clears any unused
plan before preparing its own. Plans are never inherited by another model.
Model documents omit the pending plan and entry identity as runtime caches;
a reloaded model must certify afresh. Pickle discards the pending plan too. The last entry identity remains until the next preparation so copied worker contexts cannot recapture it.

## Every incumbent-accepting route in the admitted native attempt

The baseline native driver has four incumbent sources. The audit follows their
actual adoption sites, rather than relying on the final publication check.

| Source | Python acceptance before the value is used | Native adoption site |
| --- | --- | --- |
| Initial cutoff seed | `_native_kernel_seed` calls `_native_kernel_verify_point` on each candidate before returning its objective and point. Heuristic proposals are not trusted directly. | `bnb/spatial_tree.rs`: initialization from `config.initial_incumbent`. |
| Ordinary tight LP point | `_try_native_spatial_kernel` always supplies `_native_kernel_incumbent_value`. Its `price` calls `_native_kernel_verify_point(model, x_orig)` before returning a finite price, including its repair-failure exits. | The main `int_ok && terms_tight` branch calls `value_fn` before assigning `incumbent` and `incumbent_x`. |
| Fixed-integer LP probe | The same supplied pricing callback is called; a rejection or decline cannot be adopted by the probe. | The `int_fix_probe` branch calls `value_fn` before its incumbent assignment. |
| Optional NLP primal hook | `_native_kernel_primal_hook` obtains its point from `_native_kernel_repair_point`, which calls `_native_kernel_verify_point` before returning a point and value. | The `hook` adoption branch accepts only the returned finite improving value. |

These are all incumbent assignments in `bnb/spatial_tree.rs`. The Python call
sites are `_native_kernel_seed`, `_native_kernel_incumbent_value`,
`_native_kernel_primal_hook` and `_try_native_spatial_kernel`. The root one-node
undecided probe uses only its status. The separate exact-lift comparison probe
uses a local bound to decide whether to decline the native attempt. Neither
probe exports an incumbent or a global bound as a certificate. Exit repair, noise repair and polish each verify their returned
point too; those final checks are additional protection, not the basis of the
cap's acceptance contract.

`_native_kernel_verify_point` calls `validation.feasibility.verify_point`.
It checks bounds on the raw point, snaps integer columns, and checks bounds and
all scalar original rows at that same integral realization. A delivery's
continuous coordinate does not change. Because the admitted native model has
exactly the original row programs and variable coordinates, the native
pricing check covers the captured original programs directly.
The objective is affine and its original program is also retained.

## Containing numerical bands

The adapter refuses looser or nonfinite native tolerance constants. Its box
contains both the conservative additive union and the exact binary64 endpoint
thresholds computed by the native bound checker. This pays floating addition
rounding even for large declared endpoints. Before publication, the thresholds
for every variable of the private native clone must also lie in that box.
Binary rounding distance includes the native integrality tolerance. The row
band pays uncancelled evaluation and derivative majorants, comparison error and
the exact difference between the proposed rational decomposition and native
binary64 coefficients. All algebraic certificate comparisons are rational;
publication rounds caps upward. The native feasible-distance cap only tightens
row acceptance and therefore cannot invalidate the enclosure.

## Routes that receive no feature caps

Python spatial warm starts, batch imports, node NLPs, pump/diving/neighbourhood
heuristics, debugger injection and endgame polish all retain the ordinary model
and bounds. So do NLP-BB, OA, convex and LP/MILP/MIQP kernels, GP/AMP, direct
external backends and decomposition. The feature does not infer their acceptance
rules from the native kernel. Explicit NLP-BB, reverse-AD and polynomial presolve
refuse even the outer attempt. A final `Model.solve` check is never used as a
substitute for an incumbent guard before search pruning.

Tests pin unchanged-premise admission, refusal of rewritten/lifted/reordered
inputs, native-decline fallback ownership, the accepted near-tolerance point,
large signed endpoint thresholds, the selected-literal counterexamples and both
imported network contradictions.
