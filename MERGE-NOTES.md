# Option zonotopes integration

Keep main's partition-patterns and binary-aliases pre-route gates first, in their
existing order. Insert the option-zonotopes step after both, immediately before
the whole-solve clock starts. Reuse the existing `_ipx_entry_args` dictionary and
`result` slot; add no ordinary solve-frame locals or wrapper. After either earlier
gate refuses, keep main's existing `time_limit` rebinding. Option-zonotopes refusal
leaves that dictionary and every budget unchanged and needs no new rebinding.

The admitted option clone calls `solve_model` under the scoped `_ACTIVE` guard.
The option gate refuses re-entry before reading or cloning a model; main's two
earlier gates may still inspect the clone. This order gives the earlier exact
methods their current opportunity before costly option construction and avoids
wrapping their ordinary paths. On a returned point, validate against the source;
on a failed source check, charge preparation and all consumed primary/extension
budget before fallback.

Resolve the audit counter and duplicate `DISCOPT_FEATURE_MARKERS` list entry
mechanically, keeping each flag once. Preserve the import-time availability
snapshot and default-off switch. The solver.py insertion order is a semantic
merge: review it and run PROTOCOL section 6 checks, including frame and off/on
identity on all five prescribed NLP controls, route-budget and re-entry tests,
the switch-on suite, and activation for both earlier gates and this feature.
Do not merge main into the decision-run branch.
