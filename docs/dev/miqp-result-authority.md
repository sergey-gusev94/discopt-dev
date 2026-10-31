# MIQP recovery and tree result authority

The Model MIQP route remains suspended. These contracts qualify native modules
and recovery helpers; they do not activate a Model route or establish performance.

`_NodeRecovery` separates the independently computed node dual floor, a checked
point and its independently evaluated primal value, and verified infeasibility.
The supplied Q/c/constant, rows and box define its frame and scope. Both snap and
round write exact integer pins, recheck all supplied bounds and rows, and evaluate
the claimed point again. A recovered dual floor is never an incumbent objective.
Original source capture, original-domain checks and final drift/stale-certificate
guards remain required by any future route that consumes this module.

`NodeResult.primal_value` and Python `primal_values` carry optional checked point
values. The producer owns row verification and objective evaluation; TreeManager
also verifies its own box, finite coordinates and integrality. Omitted or nonfinite
primal values grant no primal authority, even if the dual bound is finite or the
integrality hint is true. A feasible-only nonclean point may supply a primal value
with lower bound `-inf`; the inherited dual floor is retained. Callers must never
place a feasible point objective in the lower-bound slot.

An integral convex node can retire on checked primal/dual closure under the
existing relative numerical gap policy: `0 <= primal - dual <= 1e-8 * max(1, abs(primal))`.
This explicitly supports numerical closure; it is not an exact rational proof.
No independent numerical-QP optimality authority is implemented or inferred from
raw solver status. The lower bound can also prune against the incumbent normally,
and independently verified infeasibility retains its existing route. If no branch
remains without closure, a finite node bound contributes to `unresolved_floor`;
no bound makes the tree bound unresolved. Search exhaustion alone is not a proof
of optimality or infeasibility.

The Rust MILP driver now evaluates its checked integral vertex with its working
cost vector, separately from its safe node dual bound. Failed and placeholder
results carry no primal value. Lazy veto-cap and failed-separator transitions
clear primal authority too; the tree also ignores primals attached to
failure/exclusion sentinels. The legacy Python general-tree caller omits the
new field conservatively; it cannot implicitly promote a bound into an incumbent.
Its existing checked incumbent funnel and all suspensions remain unchanged.

The regression tests use production `_rust.PyTreeManager.import_results` and
`process_evaluated`, including the valid weak dual floor -36 and feasible point
(1, 4) with objective -6. They cover missing/downgraded primal evidence, checked
prior incumbents, inherited floors, failed no-branch regions, verified emptiness,
closure, and recovery checks in structural and augmented frames. No solver status
is promoted to an unreviewed optimality certificate.
