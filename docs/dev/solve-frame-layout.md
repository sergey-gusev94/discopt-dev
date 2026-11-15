# Ordinary solve frame layout

Deep ordinary solves must keep the active caller chain beneath the pre-route
entropy walk equal to the frozen benchmark baseline. Optional preparation belongs
in stage helpers that return before ordinary recursive work starts. The pinned
worker chain has 13 entries; `solve_model` has 995 locals, 58 cells, no free
variables and 22 operand-stack slots. `Model.solve` has 144 locals, 20 cells and
12 stack slots. No unused frame padding or instance-dependent deadline changes
are used to obtain these sizes.

Shallow solves retain the existing fractional, composite and chordal lifetimes.
Their 24-entry inline chain is an accepted difference from the baseline's
17-entry chain, with the two solve bodies restored to baseline sizes. With all
merged feature switches off at import, the inline chain equals the recorded
17-entry baseline chain: fractional and composite decorators return the original
function rather than installing a pass-through wrapper. Changing a switch after
import still disables feature work in an installed wrapper; removing that wrapper
requires a fresh import. When shared-service perspective, trim-loss cells, nuclear
root bounds, chordal Shor and frustrated cycles are all off at import, ownership
selects the unchanged baseline wrapper body (6 locals, 7 stack slots). If any is
on, the existing ownership body and default-on chain remain unchanged. No feature
logic is duplicated in the baseline body. The test pins these contracts, so more
wrapper or slot growth fails. Removing the remaining inline sensitivity requires
a later C-style insulation change, such as
fresh-thread expression walks, with its own measurements and review.

`python/tests/test_solve_frame_layout.py` observes real default-on and all-off
entry paths at `canonicalize_entropy` below `solve_model`. A small continuous sine
model refuses the optional early routes; a real deep sum selects the existing worker. The probe
raises a dedicated `BaseException` at that checkpoint, before recursive entropy
work or a native solve. It compares ordered names, file identities, local/cell/
free-variable counts, operand-stack sizes and depth. The driver frame is included
on the inline path and the standard thread tail is included on the worker path.
Only machine-specific file roots are normalized. This checkpoint does not pin
the deeper NLP callback frames; timing controls can expose separate drift there.
This replaces the earlier
pedigree fixture that pinned a previous main's static bytecode rather than the
live baseline caller chain.

## Regeneration

Regenerate `python/tests/solve_frame_layout.json` only at an approved benchmark
baseline move. Do not update it to make a feature merge pass. The JSON records the
baseline and interpreter that supplied the worker contract, and the separate
approved origin of the accepted inline wrapper layout.

Use the approved baseline's matching CPython interpreter and native build, with
all experiment `DISCOPT_*` overrides removed and numerical threads set to one.
Run the probe from this worktree against that installed baseline (do not put this
worktree's Python package on `PYTHONPATH`):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  ~/agent-tools/solver.sh 90 BASELINE_VENV/bin/python \
  python/tests/_frame_layout_probe.py worker SCRATCH/worker.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  ~/agent-tools/solver.sh 90 BASELINE_VENV/bin/python \
  python/tests/_frame_layout_probe.py inline SCRATCH/inline.json
```

Apply the test's file-root normalization to those records. Review every frame
and the approved inline exception before replacing expected data; record the new
baseline and interpreter in the fixture. A changed accepted inline contract also
requires explicit approval as part of that baseline move. Run all three
caller-chain regression cases against the new baseline and integration branch.
The current worker data comes from the recorded frozen-baseline probe, as does the all-off inline data.
The default-on inline wrapper exception comes from the coordinator-approved
parent layout with baseline-sized bodies.
