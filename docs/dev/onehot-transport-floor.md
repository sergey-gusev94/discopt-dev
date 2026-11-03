# Integer one-of objective floor pilot

`DISCOPT_ONEHOT_TRANSPORT_FLOOR=1` enables a default-OFF pilot in the native
spatial producer. ROOT owns its measurement decision; no default promotion or
merge is authorized. Completed-solve speed remains unknown.

The source must have scalar integer/binary [0,1] variables covered by disjoint
one-of equalities, affine rows, and a complete pair-only minimization objective.
Every pair table must admit one globally consistent ordering with costs
`m_gh + w_gh * |a-b|`, `w_gh > 0`. Names and file paths never decide admission.
Ordering is proposed from distances between row profiles, then every table
entry is checked exactly; inconsistent orientations refuse.

For integer labels, the complete block floor is `L = sum m_gh`. A complete
per-label capacity family with positive, label-independent item weights implies
at least `ceil(total/max_capacity)` occupied labels and thus span at least that
number minus one. A spanning tree with minimum source edge weight `lambda`
crosses every nontrivial ordered threshold. Coarea gives the global integer
floor `L + lambda*span`. Extra affine rows remain in the source and native model.
This is a lower bound, with no primal or infeasibility authority.
Capacity rows are read exactly, while the solver accepts a row within its
tolerance. A capacity count is used only if every label set it excludes misses
a capacity row by more than `2*(1e-4 + 1e-6*(1 + cap + total) + 1e-5*total)`;
otherwise the attempt refuses. On the
previously authenticated crossdock fixture the fractional floor remains 12992;
the integer floor is 13092. Neither is asserted to be the original optimum.

The native carrier must have sign +1, offset zero, and only direct original
variable products. Its complete objective is independently expanded and compared
with the exact collected source polynomial. Nonrepresentable coefficient
aggregation refuses. The producer appends `-c^T y <= -floor` to its fixed rows,
rounding the floor downward and reading back the row. Every original integer
feasible point has an exact product embedding satisfying this inequality. The
native kernel consumes the row in every node LP; the normal numerical safe-dual
calculation and incumbent feasibility checks retain their authority. A timed-out
or undecided LP may still return a weaker bound. Metadata alone never seeds a
search floor.

With `DISCOPT_FEATURE_MARKERS=1`, each producer call prints the line
`[feature] name=onehot-transport-floor applicable=<0|1> acted=<0|1> seconds=<s>`:
applicable once the one-of source is captured, acted when the row is published.
A producer call that only probes whether the native kernel covers a model also
prints it, although that spec is then not used.

OFF reads only the new switch and imports no floor module. Enabled refusals
return the existing spec unchanged. No model mutation, persistent cache, transport
variables, alternate reader, RLT switch or solver-route change is introduced.
The source is recaptured on each actual producer call, not bound to a filename
or a Git commit in place of its stored coefficients.

Caps: 512 scalar variables, 256 affine rows, 2..16 labels per group, 10000
collected polynomial terms per expression, stack length 20000 and 200000 work
checks per recognition call. Publication is capped at 16384 native columns,
32768 rows after append, and 262144 fixed-row nonzeros including a conservative
allowance for the added objective row. Floating scalars wider than binary64
refuse before conversion. Collected rationals and exported bounds are capped
at 256 numerator/denominator bits; bounded table-difference arithmetic can have
larger temporary fractions. One absolute deadline is the earlier of the caller's
remaining deadline and a 0.5-second recognition limit. Refusal publishes nothing.
The existing producer builds, native work and imports are charged separately;
these cooperative limits are not a process-memory or preemption guarantee.

Focused tests cover permutation/renaming, capacity changes, source and native
objective mutations, domains, ownership, unsupported terms, missing coverage,
exact rounding and unchanged nonmatches. Qualification receipts and the report
fragment live in the assigned external IM02 pilot packet. Its prospective
103-name expected set comes from the prior fully discrete affine-row header
screen; admission sees the transformed current model, so the raw-header set is not a
proved cover of all possible activations. The full 1609-instance comparison
must retain unexpected activations and side effects. The
old second-crossdock work refusal and color-source cost evidence remain valid
history and confer no admission here.
