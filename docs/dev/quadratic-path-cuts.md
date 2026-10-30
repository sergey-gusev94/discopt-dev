# Optional native root quadratic path cuts (JC02)

`DISCOPT_QUADRATIC_PATH_CUTS=1` enables one independent root pass after ordinary
convex quadratic OA. The default is OFF. OFF reads only this environment switch:
it does not import the module, scan carriers, construct paths or invoke Python
separation. The native optional hook is empty. No other option is enabled.

For nonnegative a,b,g,d,e, the fan polynomial is

    h = a²+b²+g²+d²+e²-2ab-2bg-2gd-2de+2ag+2bd+2ge.

If e>=a, it equals `(b-g+d-e)²+a²+2ag+2(e-a)b`; otherwise use
`(a-b+g-d)²+e²+2eg+2(a-e)d`. Thus h>=0. Substitute
`(a,b,g,d,e)=(U ell1,U ell2,1,U ell3,U ell4)` for normalized box
literals, independently reflected. The resulting row is

    1 + U² sum ell_i² - 2U² ell1*ell2 + 2U² ell2*ell3
      - 2U² ell3*ell4 + 2U(ell1-ell2-ell3+ell4) >= 0.

The native spec supplies bare original power-two carriers and unit, zero-offset
BLF products of two distinct original columns. These are graph identities from
the uniform reformulation, with no transformed-column approximation. Other
carriers, affine products, inferred binary squares, fixed/unbounded originals,
unsupported routes and entirely binary unit-box paths are refused. A source
whose admitted originals are all binary unit-box variables refuses before path
discovery. In mixed graphs, middle edges without a possible nonbinary role
are skipped; if the first three roles are binary, only nonbinary right endpoints
are visited. This avoids generating the same known redundant family inside a
mixed or disconnected source. Source bounds
are the spec root box (possibly presolved), not bounds asserted global in the
original caller. Rows stay in this tree and its descendants; they never enter
a fallback solve or another root box. Products do not have free upward slack.

For each selected path and reflection the stored binary64 query is reconstructed
exactly as dyadic rationals. Its uniform family evaluates to `1+A U²+2D U`.
Endpoints of [0,8] and an interior vertex when A>0 give the exact scalar minimum;
A<=0 uses endpoints, including linear, zero and negative diagonal cases. U=3 is
also considered as a cheap small-coefficient candidate. No compact PSD, RLT,
triple-law or nonnegative query premise is used. Pricing is complete on this
interval for a selected orientation only. Discovery is bounded and incomplete.

Before export, expand normalized literals to physical original/square/product
columns and coalesce coefficients and constants exactly. Divide by a positive
maximum coefficient/constant scale. For exact a*x>=b and exported coefficients
ahat, lower the RHS to at most

    b + sum min((ahat-a)*L, (ahat-a)*H).

L,H are finite physical graph ranges, including true square/product ranges.
The RHS is rounded downward exactly. The final physical square coefficients
remain nonnegative in >= form. Therefore graph atom validity extends to the
entire upward square-epigraph hull without bounding square slack. Product slack
is not licensed. Export checks strict violation in exact arithmetic with a
1e-6 absolute plus activity-relative margin. Underflow, overflow, excess rational
size or insufficient separation yields no row. Solver tolerances never repair
row validity. The Python callback returns the equivalent <= row.

Caps: 32 originals, 1024 columns/descriptors, 128 paths, all 16 reflections per
visited path, at most 32 retained proposals for export, 8 distinct rows, 4096-bit
rational results and one soft second (also capped by the caller deadline).
Discovery stops after the first path bringing the proposal count to at least32;
that last path can add up to16 proposals, then only the best32 are exported.
The soft deadline is checked between paths and exports; a single bounded path
may finish after it. There is no asynchronous interruption of Fraction arithmetic.
All returned rows were independently certified before any refused later work.

The Rust tree cold-solves once with appended rows. A decided result retains the
best safe bound and the existing tightening record; cuts enter the root's scoped
Rc pool for descendants. An undecided solve discards the rows and bound while
retaining its work counters. Callback errors propagate after tree return. The
observer exposes actual final x only when explicitly requested; its reconstructed
matrix does not include dynamic OA/path cuts and is not a replay of that LP.

Generic31 independent-scale pricing, compact four-/one-system pricing, full
exact global PLQ pricing and local renormalization are deferred. The native LP
has no exact compact/triple promises. Arbitrary-query independent-scale pricing
would cost up to496 systems per embedding; scalar rows already have useful
native separation. The global algorithm additionally needs exact radical/contact
infrastructure and promises absent here. These choices bound discovery cost;
they make no absence, completeness or speed claim. Qualification and prospective
cohort receipts live in the external release packet, bound to the final commit.
