# Ordinary solve frame layout

Deep ordinary solves must keep the active caller chain beneath the pre-route
entropy walk equal to the matched baseline with the stack fix. Optional preparation belongs
in stage helpers that return before ordinary recursive work starts. The pinned
worker chain has 15 entries. The `solve_model` frame has 995 locals, 58 cells,
no free variables and 22 operand-stack slots. `Model.solve` has 144 locals, 20 cells and
12 stack slots. No unused frame padding or instance-dependent deadline changes
are used to obtain these sizes.

The default inline chain has 25 entries. It omits only the composite wrapper
from the approved 26-entry chain. Set `DISCOPT_COMPOSITE_ENVELOPES=1` before
the first `import discopt` to restore that chain. With all merged feature
switches off at import, the fractional and composite decorators both return
the original function and the inline chain matches the 19-entry baseline.

## Switch lifetime

The first `import discopt` captures availability for nuclear root bounds,
shared-service perspective, frustrated cycles, trim-loss cells, chordal Shor,
composite envelopes and fractional homogenization in `discopt._solve_features`.
Set their switches before importing the package. A feature that starts off stays
unavailable for the process; setting its environment variable to `1` later does
not run preparation, charge a feature budget, publish state or emit its marker.
Turning it on requires a fresh process. A feature that starts on may be disabled
and re-enabled between solves through its environment switch.

Both `Model.solve` and lazy `discopt.solver` imports use this same snapshot, even
if switches change between them. `OWNERSHIP_FEATURES` is the single list for
ownership body selection and the availability checks used by that body's hooks.
Trim-loss body selection and step imports read the same cached value. If every
ownership feature starts off, ownership selects the unchanged baseline body
(6 locals, 7 stack slots); otherwise the existing body remains installed.
Per-call consumers also require the current switch, so an installed body cannot
partially enable a feature that started off. Scope cleanup always unwinds an
entry that was opened, including after a caught nested error. Direct certificate
and recognition functions remain usable independently in mathematical tests.

The frame-layout test pins these contracts, so more wrapper or slot growth fails.
Removing the remaining inline sensitivity requires a later C-style insulation
change, such as fresh-thread expression walks, with its own measurements and review.

`python/tests/test_solve_feature_lifecycle.py` also checks both actual solve
entries in fresh processes: startup-off/late-on, startup-on/off/on, both lazy
import orders, and one startup-off feature beside installed features.

`python/tests/test_solve_frame_layout.py` observes the default and all-off
entry paths at `canonicalize_entropy` below `solve_model`. A small continuous sine
model refuses the optional early routes; a real deep sum selects the existing
worker. The probe
raises a dedicated `BaseException` at that checkpoint, before recursive entropy
work or a native solve. It compares ordered names, file identities, local/cell/
free-variable counts, operand-stack sizes and depth. The driver frame is included
on the inline path and the standard thread tail is included on the worker path.
Only machine-specific file roots are normalized. This checkpoint does not pin
the deeper NLP callback frames; timing controls can expose separate drift there.
This replaces the earlier pedigree fixture that pinned a previous main's static bytecode rather than the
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
The current worker data comes from the matched baseline with the stack fix, as does
the all-off inline data.
The polar-pair test in `python/tests/test_polar_pair.py` checks the approved
inline layout with composite envelopes enabled. When comparing with an
earlier build using `TRIMLOSS_BASE_PYTHON`, set
`DISCOPT_COMPOSITE_ENVELOPES` explicitly to give both processes the same layout.
