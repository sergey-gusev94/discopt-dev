//! HiGHS node-LP engine for the native spatial kernel (`DISCOPT_NATIVE_LP=highs`).
//!
//! The kernel's node LP is `min cᵀz` over `[A | I] z = b`, `l <= z <= u`, with one
//! slack `s_r ∈ [0, cap_r]` per `<=` row ([`AssembledLp`]). HiGHS receives the same
//! LP in row-activity form: the structural columns with their bounds, and one row
//! `b_r − cap_r <= a_r x <= b_r` per slack (`-inf` below when `cap_r` is open). A
//! row activity `r_r = a_r x` is `b_r − s_r`, so row status "at upper" is the slack
//! at 0, "at lower" is the slack at its cap, and a basic row is a basic slack.
//!
//! **HiGHS is a proposer, never a certifier.** Nothing HiGHS reports is trusted:
//!
//! * The node bound is the kernel's Neumaier–Shcherbina evaluation
//!   ([`ns_safe_bound_csc`](crate::lp::simplex::refine::ns_safe_bound_csc)) of
//!   HiGHS's row duals on the ORIGINAL assembled arrays, exactly as for the
//!   in-house duals. Dual sign: HiGHS defines column duals as `c − Aᵀy` with `y`
//!   its row duals (it checks `|Aᵀy − c + col_dual|` as the dual residual in
//!   `HighsSolution.cpp`). Our row `a_r x + s_r = b_r` is HiGHS's `a_r x − r_r = 0`
//!   with `r_r = b_r − s_r`, and the Lagrangian `cᵀx − yᵀ(Ax + s − b)` gives the
//!   slack the reduced cost `−y_r`, which is exactly what the evaluation computes
//!   for the unit slack column. So HiGHS's row dual vector is used as `y`
//!   unchanged; tests compare it with the in-house duals. The objective HiGHS
//!   reports is never used.
//! * The primal point of an `Optimal` solve passes the in-house simplex's final
//!   feasibility audit ([`solution_within_tolerance`]) on the original arrays
//!   before it is returned; a point that fails it is `Undecided`. HiGHS drops
//!   matrix entries at or below `small_matrix_value` and works to its own
//!   tolerances, so its point can violate the LP the kernel assembled, and the
//!   tree may take an LP point as an incumbent.
//! * `Infeasible` is reported only when HiGHS's dual ray passes the in-house
//!   Farkas verifier ([`farkas_ray_certifies_cols`], which tries both
//!   orientations) on the original arrays, the same check the in-house dual
//!   simplex applies to its own rays. An infeasibility verdict without a
//!   verified ray is [`HighsOutcome::Undecided`]; the caller re-solves with the
//!   in-house simplex, whose own verdicts are verified.
//! * A time or iteration limit is `IterLimit`, and `Unbounded` stays `Unbounded`:
//!   both decide nothing, so the tree branches the node with its inherited bound.
//!   Every other HiGHS outcome (errors, `Unknown`, `UnboundedOrInfeasible`, …) is
//!   `Undecided`.

use std::ffi::{c_void, CString};
use std::time::Instant;

use highs_sys as hs;

use crate::bnb::spatial_kernel::AssembledLp;
use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::simplex::primal::{farkas_ray_certifies_cols, solution_within_tolerance};
use crate::lp::simplex::{LpSolve, LpStatus, SimplexOptions};

/// The LP layer's infinite-bound sentinel (CLAUDE.md: `1e20`, not `f64::INFINITY`).
const INF: f64 = 1e20;

/// A parent basis is imported only when the time left before the deadline is at
/// least this multiple of the slowest import so far (see [`HighsNodeLp::solve`]).
const IMPORT_HEADROOM: f64 = 2.0;

/// What one HiGHS node solve licenses.
pub(crate) enum HighsOutcome {
    /// A result the tree may act on: `Optimal` (bound still to be certified by
    /// the caller), `IterLimit`, `Unbounded`, or `Infeasible` carrying a VERIFIED
    /// Farkas ray in `dual`.
    Decided(LpSolve),
    /// HiGHS did not decide the LP; the caller must solve it another way.
    Undecided,
}

/// A HiGHS instance reused for every node LP of one tree search.
pub(crate) struct HighsNodeLp {
    highs: *mut c_void,
    col_lo: Vec<f64>,
    col_hi: Vec<f64>,
    row_lo: Vec<f64>,
    start: Vec<hs::HighsInt>,
    index: Vec<hs::HighsInt>,
    value: Vec<f64>,
    col_status: Vec<hs::HighsInt>,
    row_status: Vec<hs::HighsInt>,
    /// Inherited bases not used: refused by HiGHS (`Highs_setBasis` error),
    /// skipped because the deadline was too close to import them, or offered
    /// to a solve that stopped at an expired deadline before the import.
    pub(crate) n_warm_rejected: usize,
    /// Wall seconds of the slowest basis import so far.
    max_import_s: f64,
    /// Test hook: sleep this long after `Highs_passLp`, so a test can make the
    /// setup outlast a deadline that was live when the solve began.
    #[cfg(test)]
    setup_delay: std::time::Duration,
}

impl Drop for HighsNodeLp {
    fn drop(&mut self) {
        // SAFETY: `highs` came from `Highs_create` and is destroyed exactly once.
        unsafe { hs::Highs_destroy(self.highs) };
    }
}

fn c_name(name: &str) -> CString {
    CString::new(name).expect("HiGHS option names contain no NUL")
}

impl HighsNodeLp {
    /// Create a silent, single-threaded HiGHS dual simplex with presolve off
    /// (presolve would discard the warm basis and gives nothing on these LPs).
    ///
    /// Tolerances stay at HiGHS's defaults (1e-7). Tightening the primal
    /// feasibility tolerance to the in-house `SimplexOptions::tol` (1e-9) made
    /// HiGHS declare feasible node LPs infeasible: on 200-node runs of tspn05,
    /// waternd1, genpooling_lee2 and waterund08, 521 of 793 LPs came back
    /// `Infeasible` with a ray that did not verify while the in-house simplex
    /// found them optimal. The verification refused every one of those claims;
    /// at 1e-7 none occurred. Neither tolerance enters a certificate: bounds
    /// come from the safe evaluation of the duals, and every HiGHS point passes
    /// the in-house feasibility audit before it is returned.
    ///
    /// `small_matrix_value` also stays at its default: HiGHS treats entries with
    /// |a| <= 1e-9 as zero, and the audit refuses any point that this makes
    /// infeasible for the assembled LP. Keeping entries down to 1e-12 (the
    /// smallest value HiGHS accepts) left far more node LPs undecided on ex1244
    /// in a 60 s run (about 3 200 fallbacks instead of 4), which lost its solve.
    pub(crate) fn new() -> Self {
        // SAFETY: plain constructor; null is checked below.
        let highs = unsafe { hs::Highs_create() };
        assert!(!highs.is_null(), "Highs_create returned a null instance");
        let mut s = Self {
            highs,
            col_lo: Vec::new(),
            col_hi: Vec::new(),
            row_lo: Vec::new(),
            start: Vec::new(),
            index: Vec::new(),
            value: Vec::new(),
            col_status: Vec::new(),
            row_status: Vec::new(),
            n_warm_rejected: 0,
            max_import_s: 0.0,
            #[cfg(test)]
            setup_delay: std::time::Duration::ZERO,
        };
        s.set_bool("output_flag", false);
        s.set_int("threads", 1);
        s.set_string("presolve", "off");
        s.set_string("solver", "simplex");
        // 1 = serial dual simplex.
        s.set_int("simplex_strategy", 1);
        s
    }

    // Option setters. The names are fixed in this file, so a rejected option is
    // a programming error and panics rather than silently running with defaults.
    fn set_bool(&mut self, name: &str, value: bool) {
        let n = c_name(name);
        // SAFETY: valid instance and NUL-terminated name.
        let st = unsafe { hs::Highs_setBoolOptionValue(self.highs, n.as_ptr(), value as _) };
        assert_ne!(st, hs::kHighsStatusError, "HiGHS rejected option {name}");
    }

    fn set_int(&mut self, name: &str, value: hs::HighsInt) {
        let n = c_name(name);
        // SAFETY: as above.
        let st = unsafe { hs::Highs_setIntOptionValue(self.highs, n.as_ptr(), value) };
        assert_ne!(st, hs::kHighsStatusError, "HiGHS rejected option {name}");
    }

    fn set_double(&mut self, name: &str, value: f64) {
        let n = c_name(name);
        // SAFETY: as above.
        let st = unsafe { hs::Highs_setDoubleOptionValue(self.highs, n.as_ptr(), value) };
        assert_ne!(st, hs::kHighsStatusError, "HiGHS rejected option {name}");
    }

    fn set_string(&mut self, name: &str, value: &str) {
        let n = c_name(name);
        let v = c_name(value);
        // SAFETY: as above.
        let st = unsafe { hs::Highs_setStringOptionValue(self.highs, n.as_ptr(), v.as_ptr()) };
        assert_ne!(st, hs::kHighsStatusError, "HiGHS rejected option {name}");
    }

    /// Solve the node LP `lp` with objective `c` (length `lp.n_total`, zero on the
    /// slacks), warm-started from `warm` when given. `warm` must already match the
    /// LP's shape (`n_total` statuses, `m` basic columns).
    pub(crate) fn solve(
        &mut self,
        lp: &AssembledLp,
        c: &[f64],
        warm: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> HighsOutcome {
        // Nothing below is interruptible before `Highs_run`, which then checks
        // `time_limit` itself; an expired deadline decides nothing without work.
        // An offered basis that is not imported counts as unused.
        let remaining_s = || {
            opts.deadline.map_or(f64::INFINITY, |d| {
                d.saturating_duration_since(Instant::now()).as_secs_f64()
            })
        };
        let expired = |me: &mut Self| {
            me.n_warm_rejected += usize::from(warm.is_some());
            HighsOutcome::Decided(limit_solve(LpStatus::IterLimit, lp.n_total, None, 0))
        };
        if remaining_s() <= 0.0 {
            return expired(self);
        }
        let m = lp.m;
        let n = lp.n_total - m;
        let (col_ptr, row_idx, vals) = lp.sp.raw();
        let nnz = col_ptr[n];
        let fits = |v: usize| v <= hs::HighsInt::MAX as usize;
        if !(fits(n) && fits(m) && fits(nnz)) {
            return HighsOutcome::Undecided;
        }

        let open = |v: f64, lower: bool| match (lower, v) {
            (true, v) if v <= -INF => f64::NEG_INFINITY,
            (false, v) if v >= INF => f64::INFINITY,
            _ => v,
        };
        self.col_lo.clear();
        self.col_lo.extend(lp.l[..n].iter().map(|&v| open(v, true)));
        self.col_hi.clear();
        self.col_hi
            .extend(lp.u[..n].iter().map(|&v| open(v, false)));
        // Row activity `a_r x = b_r − s_r ∈ [b_r − cap_r, b_r]`. HiGHS's copy of the
        // lower side may round; the certificate is evaluated on `lp`, not on this.
        self.row_lo.clear();
        self.row_lo
            .extend(lp.b.iter().zip(&lp.u[n..]).map(|(&b, &cap)| {
                if cap >= INF {
                    f64::NEG_INFINITY
                } else {
                    b - cap
                }
            }));
        // HiGHS rejects repeated (row, column) entries, which the assembled CSC
        // allows (they mean the sum, e.g. a McCormick row of `x_i * x_i`). Pass
        // each column with its entries merged.
        self.start.clear();
        self.index.clear();
        self.value.clear();
        self.start.push(0);
        for j in 0..n {
            let (lo, hi) = (col_ptr[j], col_ptr[j + 1]);
            let sorted = row_idx[lo..hi].windows(2).all(|w| w[0] < w[1]);
            if sorted {
                self.index
                    .extend(row_idx[lo..hi].iter().map(|&r| r as hs::HighsInt));
                self.value.extend_from_slice(&vals[lo..hi]);
            } else {
                let mut entries: Vec<(usize, f64)> =
                    (lo..hi).map(|p| (row_idx[p], vals[p])).collect();
                entries.sort_by_key(|e| e.0);
                let first = self.index.len();
                for (r, v) in entries {
                    if self.index.len() > first
                        && self.index[self.index.len() - 1] == r as hs::HighsInt
                    {
                        *self.value.last_mut().expect("nonempty") += v;
                    } else {
                        self.index.push(r as hs::HighsInt);
                        self.value.push(v);
                    }
                }
            }
            self.start.push(self.index.len() as hs::HighsInt);
        }
        let nnz = self.index.len();

        // SAFETY: every array has the length HiGHS reads (`n`, `m`, `n + 1`, `nnz`).
        let st = unsafe {
            hs::Highs_passLp(
                self.highs,
                n as hs::HighsInt,
                m as hs::HighsInt,
                nnz as hs::HighsInt,
                hs::kHighsMatrixFormatColwise,
                hs::kHighsObjSenseMinimize,
                0.0,
                c.as_ptr(),
                self.col_lo.as_ptr(),
                self.col_hi.as_ptr(),
                self.row_lo.as_ptr(),
                lp.b.as_ptr(),
                self.start.as_ptr(),
                self.index.as_ptr(),
                self.value.as_ptr(),
            )
        };
        if st == hs::kHighsStatusError {
            return HighsOutcome::Undecided;
        }
        #[cfg(test)]
        std::thread::sleep(self.setup_delay);

        // Building and passing the model takes time too, so the deadline is
        // read again before the import.
        let left_s = remaining_s();
        if left_s <= 0.0 {
            return expired(self);
        }
        // `Highs_setBasis` marks the basis "alien" and factorizes it at once,
        // ignoring `time_limit`: one LU of the basis, the same work a run does at
        // every reinversion, but it cannot be stopped. A cold start begins from
        // the trivial logical basis and is interrupted between iterations. So
        // the import is skipped when the time left is less than
        // `IMPORT_HEADROOM` times the slowest import of this tree so far. This
        // protection is soft: the first import of a tree has no estimate and is
        // always admitted, and an admitted import can still overrun the
        // deadline (11.24 s measured for a dense 1800 x 1800 basis with a 1 ms
        // limit). Nor is any single factorization bounded, in either engine.
        let warm = warm.filter(|_| {
            let affordable = left_s >= IMPORT_HEADROOM * self.max_import_s;
            if !affordable {
                self.n_warm_rejected += 1;
            }
            affordable
        });
        if let Some(basis) = warm {
            let t_import = Instant::now();
            self.load_basis(basis, n, m);
            // SAFETY: status arrays have lengths `n` and `m`.
            let st = unsafe {
                hs::Highs_setBasis(
                    self.highs,
                    self.col_status.as_ptr(),
                    self.row_status.as_ptr(),
                )
            };
            // A rejected basis leaves HiGHS on its logical start: a slower solve,
            // never a different answer. Counted so the tree can report it.
            if st == hs::kHighsStatusError {
                self.n_warm_rejected += 1;
            }
            self.max_import_s = self.max_import_s.max(t_import.elapsed().as_secs_f64());
        }

        let time_limit = remaining_s();
        self.set_double("time_limit", time_limit);
        self.set_int(
            "simplex_iteration_limit",
            opts.max_iter.min(hs::HighsInt::MAX as usize) as hs::HighsInt,
        );
        // SAFETY: valid instance. HiGHS's run clock is cumulative across runs, so
        // reset it for `time_limit` to mean this solve.
        let st = unsafe {
            hs::Highs_zeroAllClocks(self.highs);
            hs::Highs_run(self.highs)
        };
        if st == hs::kHighsStatusError {
            return HighsOutcome::Undecided;
        }
        // SAFETY: valid instance.
        let status = unsafe { hs::Highs_getModelStatus(self.highs) };
        let iters = self.int_info("simplex_iteration_count").max(0) as usize;
        let basis = self.read_basis(n, m);
        let limit_result = |status: LpStatus| {
            HighsOutcome::Decided(limit_solve(status, lp.n_total, basis.clone(), iters))
        };
        match status {
            hs::kHighsModelStatusOptimal => {
                let Some(basis) = basis else {
                    return HighsOutcome::Undecided;
                };
                let mut col_value = vec![0.0; n];
                let mut col_dual = vec![0.0; n];
                let mut row_value = vec![0.0; m];
                let mut row_dual = vec![0.0; m];
                // SAFETY: buffers have lengths `n`, `n`, `m`, `m`.
                let st = unsafe {
                    hs::Highs_getSolution(
                        self.highs,
                        col_value.as_mut_ptr(),
                        col_dual.as_mut_ptr(),
                        row_value.as_mut_ptr(),
                        row_dual.as_mut_ptr(),
                    )
                };
                if st == hs::kHighsStatusError {
                    return HighsOutcome::Undecided;
                }
                let mut x = col_value;
                x.extend(lp.b.iter().zip(&row_value).map(|(b, r)| b - r));
                // HiGHS's row activities come from its own copy of the matrix, so
                // the audit's `[A | I] x = b` test sees any entry HiGHS dropped.
                if !solution_within_tolerance(&lp.sp, m, lp.n_total, &lp.b, &lp.l, &lp.u, &x) {
                    return HighsOutcome::Undecided;
                }
                // SAFETY: valid instance.
                let obj = unsafe { hs::Highs_getObjectiveValue(self.highs) };
                HighsOutcome::Decided(LpSolve {
                    status: LpStatus::Optimal,
                    x,
                    obj,
                    basis,
                    iters,
                    dual: row_dual,
                    ray: Vec::new(),
                })
            }
            hs::kHighsModelStatusInfeasible => {
                let mut ray = vec![0.0; m];
                let mut has_ray: hs::HighsInt = 0;
                // SAFETY: `ray` has length `m`.
                let st =
                    unsafe { hs::Highs_getDualRay(self.highs, &mut has_ray, ray.as_mut_ptr()) };
                if st == hs::kHighsStatusError || has_ray == 0 {
                    return HighsOutcome::Undecided;
                }
                if !farkas_ray_certifies_cols(&ray, &lp.sp, lp.n_total, lp.m, &lp.b, &lp.l, &lp.u) {
                    return HighsOutcome::Undecided;
                }
                HighsOutcome::Decided(LpSolve {
                    status: LpStatus::Infeasible,
                    x: vec![0.0; lp.n_total],
                    obj: f64::NAN,
                    basis: basis.unwrap_or(Basis {
                        col_status: Vec::new(),
                        basic_vars: Vec::new(),
                    }),
                    iters,
                    dual: ray,
                    ray: Vec::new(),
                })
            }
            hs::kHighsModelStatusTimeLimit | hs::kHighsModelStatusIterationLimit => {
                limit_result(LpStatus::IterLimit)
            }
            hs::kHighsModelStatusUnbounded => limit_result(LpStatus::Unbounded),
            _ => HighsOutcome::Undecided,
        }
    }

    fn int_info(&self, name: &str) -> hs::HighsInt {
        let n = c_name(name);
        let mut v: hs::HighsInt = 0;
        // SAFETY: valid instance, NUL-terminated name, valid out-pointer.
        let st = unsafe { hs::Highs_getIntInfoValue(self.highs, n.as_ptr(), &mut v) };
        if st == hs::kHighsStatusError {
            0
        } else {
            v
        }
    }

    /// Translate an in-house standard-form basis into HiGHS column and row
    /// statuses. A nonbasic status on an open side moves to the finite side
    /// (or to "zero" for a free column), which HiGHS requires.
    fn load_basis(&mut self, basis: &Basis, n: usize, m: usize) {
        let side = |status: i8, lo: f64, hi: f64| -> hs::HighsInt {
            let lo_open = lo == f64::NEG_INFINITY;
            let hi_open = hi == f64::INFINITY;
            match status {
                BASIC => hs::kHighsBasisStatusBasic,
                AT_UPPER if !hi_open => hs::kHighsBasisStatusUpper,
                _ if !lo_open => hs::kHighsBasisStatusLower,
                _ if !hi_open => hs::kHighsBasisStatusUpper,
                _ => hs::kHighsBasisStatusZero,
            }
        };
        self.col_status.clear();
        for j in 0..n {
            let st = side(basis.col_status[j], self.col_lo[j], self.col_hi[j]);
            self.col_status.push(st);
        }
        self.row_status.clear();
        for r in 0..m {
            // Slack at its cap is the row at its lower side; slack at 0 is the row
            // at its upper side `b_r`, which is always finite.
            let st = match basis.col_status[n + r] {
                BASIC => hs::kHighsBasisStatusBasic,
                AT_UPPER if self.row_lo[r] != f64::NEG_INFINITY => hs::kHighsBasisStatusLower,
                _ => hs::kHighsBasisStatusUpper,
            };
            self.row_status.push(st);
        }
    }

    /// HiGHS's current basis as an in-house standard-form [`Basis`], or `None`
    /// when HiGHS has none or it does not have exactly `m` basic variables.
    fn read_basis(&mut self, n: usize, m: usize) -> Option<Basis> {
        self.col_status.resize(n, 0);
        self.row_status.resize(m, 0);
        // SAFETY: status buffers have lengths `n` and `m`.
        let st = unsafe {
            hs::Highs_getBasis(
                self.highs,
                self.col_status.as_mut_ptr(),
                self.row_status.as_mut_ptr(),
            )
        };
        if st == hs::kHighsStatusError {
            return None;
        }
        let mut col_status = Vec::with_capacity(n + m);
        let mut basic_vars = Vec::with_capacity(m);
        for (j, &st) in self.col_status.iter().enumerate() {
            col_status.push(match st {
                hs::kHighsBasisStatusBasic => {
                    basic_vars.push(j);
                    BASIC
                }
                hs::kHighsBasisStatusUpper => AT_UPPER,
                _ => AT_LOWER,
            });
        }
        for (r, &st) in self.row_status.iter().enumerate() {
            col_status.push(match st {
                hs::kHighsBasisStatusBasic => {
                    basic_vars.push(n + r);
                    BASIC
                }
                hs::kHighsBasisStatusLower => AT_UPPER,
                _ => AT_LOWER,
            });
        }
        (basic_vars.len() == m).then_some(Basis {
            col_status,
            basic_vars,
        })
    }
}

/// A solve that decides nothing (`IterLimit` or `Unbounded`): no point, no duals.
fn limit_solve(status: LpStatus, n_total: usize, basis: Option<Basis>, iters: usize) -> LpSolve {
    LpSolve {
        status,
        x: vec![0.0; n_total],
        obj: f64::NAN,
        basis: basis.unwrap_or(Basis {
            col_status: Vec::new(),
            basic_vars: Vec::new(),
        }),
        iters,
        dual: Vec::new(),
        ray: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bnb::spatial_kernel::{
        assemble_node_lp, solve_assembled_spatial_node, EnvTerm, FixedRow, NodeLpEngine,
        SpatialKernelSpec, SpatialNodeResult,
    };
    use crate::lp::simplex::dual::solve_lp_warm_csc;

    fn spec(n_cols: usize, c: Vec<f64>, lo: Vec<f64>, hi: Vec<f64>) -> SpatialKernelSpec {
        SpatialKernelSpec {
            n_cols,
            n_orig: n_cols,
            c,
            integrality: vec![false; n_cols],
            global_lo: lo,
            global_hi: hi,
            fixed_rows: vec![],
            terms: vec![],
            blf_terms: vec![],
            obbt_candidates: vec![],
        }
    }

    fn row(cols: Vec<usize>, coeffs: Vec<f64>, rhs: f64) -> FixedRow {
        FixedRow { cols, coeffs, rhs }
    }

    fn solve_with(
        spec: &SpatialKernelSpec,
        lp: &AssembledLp,
        engine: &mut NodeLpEngine,
        warm: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> SpatialNodeResult {
        solve_assembled_spatial_node(spec, lp, false, opts, warm, engine)
    }

    fn highs() -> NodeLpEngine {
        NodeLpEngine::Highs(Box::new(HighsNodeLp::new()))
    }

    /// Deterministic generator (64-bit LCG), so failures reproduce.
    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, a: f64, b: f64) -> f64 {
            a + (b - a) * self.unit()
        }
        fn index(&mut self, n: usize) -> usize {
            ((self.unit() * n as f64) as usize).min(n - 1)
        }
    }

    /// A random bilinear node-LP family: `n` original variables, a few lifted
    /// products `w = x_i x_j` and fixed rows that hold at a random interior point,
    /// so every box containing that point is feasible.
    fn random_spec(rng: &mut Lcg) -> (SpatialKernelSpec, Vec<f64>) {
        let n = 3 + rng.index(4);
        let n_terms = 2 + rng.index(4);
        let n_cols = n + n_terms;
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        let mut point = Vec::new();
        for _ in 0..n {
            let a = rng.range(-5.0, 2.0);
            let b = a + rng.range(0.5, 6.0);
            lo.push(a);
            hi.push(b);
            point.push(rng.range(a, b));
        }
        let mut terms = Vec::new();
        for t in 0..n_terms {
            let i = rng.index(n);
            let j = (i + 1 + rng.index(n - 1)) % n;
            terms.push(EnvTerm::Bilinear { i, j, w: n + t });
            lo.push(-1e20);
            hi.push(1e20);
            point.push(point[i] * point[j]);
        }
        let mut fixed_rows = Vec::new();
        for _ in 0..(1 + rng.index(4)) {
            let cols: Vec<usize> = (0..n_cols).filter(|_| rng.unit() < 0.5).collect();
            if cols.is_empty() {
                continue;
            }
            let coeffs: Vec<f64> = cols.iter().map(|_| rng.range(-3.0, 3.0)).collect();
            let act: f64 = cols.iter().zip(&coeffs).map(|(&k, a)| a * point[k]).sum();
            fixed_rows.push(row(cols, coeffs, act + rng.range(0.0, 2.0)));
        }
        let c = (0..n_cols).map(|_| rng.range(-2.0, 2.0)).collect();
        let mut s = spec(n_cols, c, lo, hi);
        s.n_orig = n;
        s.terms = terms;
        s.fixed_rows = fixed_rows;
        (s, point)
    }

    /// A random sub-box of `spec`'s root box that keeps `point` inside.
    fn random_box(rng: &mut Lcg, spec: &SpatialKernelSpec, point: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut lo = spec.global_lo.clone();
        let mut hi = spec.global_hi.clone();
        for j in 0..spec.n_orig {
            lo[j] = rng.range(lo[j], point[j]);
            hi[j] = rng.range(point[j], hi[j]);
        }
        (lo, hi)
    }

    #[test]
    fn highs_row_duals_are_the_in_house_multipliers() {
        // min -x - y  s.t.  x + 2y <= 4,  3x + y <= 6,  x, y in [0, 10].
        // Unique optimum (1.6, 1.2) with both rows tight; the unique row
        // multipliers solve y1 (1,2) + y2 (3,1) = (-1,-1): y = (-0.4, -0.2).
        let mut s = spec(2, vec![-1.0, -1.0], vec![0.0; 2], vec![10.0; 2]);
        s.fixed_rows = vec![
            row(vec![0, 1], vec![1.0, 2.0], 4.0),
            row(vec![0, 1], vec![3.0, 1.0], 6.0),
        ];
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let opts = SimplexOptions::default();
        let h = solve_with(&s, &lp, &mut highs(), None, &opts);
        let r = solve_with(&s, &lp, &mut NodeLpEngine::Simplex, None, &opts);
        assert_eq!(h.status, LpStatus::Optimal);
        assert!(!h.lp_fallback);
        assert_eq!(r.status, LpStatus::Optimal);
        for (k, want) in [-0.4, -0.2].into_iter().enumerate() {
            assert!((h.dual[k] - want).abs() < 1e-12, "highs dual {:?}", h.dual);
            assert!(
                (r.dual[k] - want).abs() < 1e-12,
                "simplex dual {:?}",
                r.dual
            );
        }
        // The certified bound reproduces the optimum -2.8 from below (within the
        // evaluation's 1e-12 relative margin).
        assert!(h.bound <= -2.8 && h.bound > -2.8 - 1e-10, "{}", h.bound);
        assert!((h.x[0] - 1.6).abs() < 1e-9 && (h.x[1] - 1.2).abs() < 1e-9);
        // Slack columns are b - row activity: both rows tight.
        assert!(h.x[2].abs() < 1e-9 && h.x[3].abs() < 1e-9, "{:?}", h.x);
    }

    #[test]
    fn highs_bound_matches_in_house_on_random_node_lps() {
        let mut rng = Lcg(0x5eed);
        let opts = SimplexOptions::default();
        let mut engine = highs();
        let mut compared = 0;
        for _ in 0..60 {
            let (s, point) = random_spec(&mut rng);
            for _ in 0..5 {
                let (lo, hi) = random_box(&mut rng, &s, &point);
                let lp = assemble_node_lp(&s, &lo, &hi);
                let h = solve_with(&s, &lp, &mut engine, None, &opts);
                let r = solve_with(&s, &lp, &mut NodeLpEngine::Simplex, None, &opts);
                assert!(!h.lp_fallback, "HiGHS left a feasible bounded LP undecided");
                assert_eq!(h.status, LpStatus::Optimal);
                assert_eq!(r.status, LpStatus::Optimal);
                // Both are rigorous lower bounds on the same LP optimum: neither
                // may exceed the objective of the other engine's primal point,
                // and on these well-scaled LPs they agree closely.
                let tol = 1e-7 * (1.0 + r.bound.abs());
                let obj_r: f64 = s.c.iter().zip(&r.x).map(|(c, x)| c * x).sum();
                let obj_h: f64 = s.c.iter().zip(&h.x).map(|(c, x)| c * x).sum();
                assert!(h.bound.is_finite() && r.bound.is_finite());
                assert!(
                    h.bound <= obj_r + 1e-9 * (1.0 + obj_r.abs()),
                    "{} > {obj_r}",
                    h.bound
                );
                assert!(
                    r.bound <= obj_h + 1e-9 * (1.0 + obj_h.abs()),
                    "{} > {obj_h}",
                    r.bound
                );
                assert!(
                    (h.bound - r.bound).abs() <= tol,
                    "{} vs {}",
                    h.bound,
                    r.bound
                );
                // The random interior point is feasible, so its lifted objective
                // (with exact products) bounds the relaxation optimum from above.
                let at_point: f64 = s.c.iter().zip(&point).map(|(c, x)| c * x).sum();
                assert!(h.bound <= at_point + 1e-9 * (1.0 + at_point.abs()));
                compared += 1;
            }
        }
        assert_eq!(compared, 300);
    }

    #[test]
    fn warm_start_from_parent_matches_cold_and_round_trips_the_basis() {
        let mut rng = Lcg(0xbeef);
        let opts = SimplexOptions::default();
        let mut engine = highs();
        let (mut warm_iters, mut cold_iters, mut children) = (0, 0, 0);
        for _ in 0..30 {
            let (s, point) = random_spec(&mut rng);
            let parent_lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
            let parent = solve_with(&s, &parent_lp, &mut engine, None, &opts);
            assert_eq!(parent.status, LpStatus::Optimal);
            // The translated HiGHS basis is optimal for the in-house simplex too:
            // its warm entry accepts it and needs no pivots.
            let c: Vec<f64> =
                s.c.iter()
                    .copied()
                    .chain(std::iter::repeat(0.0))
                    .take(parent_lp.n_total)
                    .collect();
            let replay = solve_lp_warm_csc(
                parent_lp.sp.clone(),
                parent_lp.m,
                parent_lp.n_total,
                &c,
                &parent_lp.l,
                &parent_lp.u,
                &parent_lp.b,
                Some(&parent.basis),
                &opts,
            );
            assert_eq!(replay.status, LpStatus::Optimal);
            assert_eq!(replay.iters, 0, "translated basis was not optimal in-house");
            // Children: split a column at the random point.
            let j = rng.index(s.n_orig);
            for (lo_j, hi_j) in [(s.global_lo[j], point[j]), (point[j], s.global_hi[j])] {
                let mut lo = s.global_lo.clone();
                let mut hi = s.global_hi.clone();
                lo[j] = lo_j;
                hi[j] = hi_j;
                let lp = assemble_node_lp(&s, &lo, &hi);
                if lp.m != parent_lp.m {
                    continue;
                }
                let warm = solve_with(&s, &lp, &mut engine, Some(&parent.basis), &opts);
                let cold = solve_with(&s, &lp, &mut highs(), None, &opts);
                let simplex = solve_with(&s, &lp, &mut NodeLpEngine::Simplex, None, &opts);
                assert!(warm.warm_attempted);
                assert_eq!(warm.status, LpStatus::Optimal);
                let tol = 1e-7 * (1.0 + simplex.bound.abs());
                assert!((warm.bound - simplex.bound).abs() <= tol);
                assert!((cold.bound - simplex.bound).abs() <= tol);
                warm_iters += warm.lp_iters;
                cold_iters += cold.lp_iters;
                children += 1;
            }
        }
        assert!(children > 20, "{children}");
        if let NodeLpEngine::Highs(h) = &engine {
            assert_eq!(h.n_warm_rejected, 0);
        }
        assert!(
            warm_iters < cold_iters,
            "warm {warm_iters} vs cold {cold_iters}"
        );
    }

    #[test]
    fn infeasible_node_is_proven_by_a_verified_ray() {
        // x + y <= 1 and x + y >= 3 on [0, 10]^2.
        let mut s = spec(2, vec![1.0, 0.0], vec![0.0; 2], vec![10.0; 2]);
        s.fixed_rows = vec![
            row(vec![0, 1], vec![1.0, 1.0], 1.0),
            row(vec![0, 1], vec![-1.0, -1.0], -3.0),
        ];
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let res = solve_with(&s, &lp, &mut highs(), None, &SimplexOptions::default());
        assert_eq!(res.status, LpStatus::Infeasible);
        assert!(!res.lp_fallback);
        assert_eq!(res.bound, f64::NEG_INFINITY);
        // The returned ray is one the in-house verifier accepts.
        assert!(farkas_ray_certifies_cols(
            &res.dual, &lp.sp, lp.n_total, lp.m, &lp.b, &lp.l, &lp.u
        ));
    }

    #[test]
    fn repeated_matrix_entries_are_summed_for_highs() {
        // `w = x * x` on x in [1, 3]: its McCormick rows carry two entries for x
        // in the same row, which the assembled CSC keeps and HiGHS would refuse.
        let mut s = spec(2, vec![0.0, 1.0], vec![1.0, -1e20], vec![3.0, 1e20]);
        s.n_orig = 1;
        s.terms = vec![EnvTerm::Bilinear { i: 0, j: 0, w: 1 }];
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let (col_ptr, row_idx, _) = lp.sp.raw();
        let col0 = &row_idx[col_ptr[0]..col_ptr[1]];
        assert!(
            col0.windows(2).any(|w| w[0] >= w[1]),
            "fixture lost its repeats"
        );
        let res = solve_with(&s, &lp, &mut highs(), None, &SimplexOptions::default());
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(!res.lp_fallback);
        // min w over the McCormick hull of x^2 on [1, 3] is 1 (at x = 1).
        assert!(res.bound <= 1.0 && res.bound > 1.0 - 1e-9, "{}", res.bound);
    }

    #[test]
    fn unbounded_node_decides_nothing() {
        // min -x  s.t.  x - y <= 0, x, y >= 0 and unbounded above.
        let mut s = spec(2, vec![-1.0, 0.0], vec![0.0; 2], vec![1e20; 2]);
        s.fixed_rows = vec![row(vec![0, 1], vec![1.0, -1.0], 0.0)];
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let res = solve_with(&s, &lp, &mut highs(), None, &SimplexOptions::default());
        assert_eq!(res.status, LpStatus::Unbounded, "{res:?}");
        assert_eq!(res.bound, f64::NEG_INFINITY);
    }

    #[test]
    fn iteration_and_time_limits_decide_nothing() {
        let mut rng = Lcg(0xabc);
        let (s, _) = random_spec(&mut rng);
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let full = solve_with(&s, &lp, &mut highs(), None, &SimplexOptions::default());
        assert_eq!(full.status, LpStatus::Optimal);
        assert!(
            full.lp_iters > 0,
            "the logical basis must not already be optimal"
        );
        let capped = SimplexOptions {
            max_iter: 0,
            ..SimplexOptions::default()
        };
        let expired = SimplexOptions {
            deadline: Some(std::time::Instant::now()),
            ..SimplexOptions::default()
        };
        for opts in [capped, expired] {
            let res = solve_with(&s, &lp, &mut highs(), None, &opts);
            assert_eq!(res.status, LpStatus::IterLimit, "{res:?}");
            assert!(!res.lp_fallback);
            assert_eq!(res.bound, f64::NEG_INFINITY);
        }
    }

    /// `min -1e-6 x  s.t.  coeff * x <= 0,  0 <= x <= 1 / coeff`: optimum 0 at
    /// x = 0, while dropping the row's only entry makes x = 1 / coeff "optimal"
    /// (objective -1e-6 / coeff) and violates the row by 1.
    fn tiny_coefficient_lp(coeff: f64) -> (SpatialKernelSpec, AssembledLp) {
        let mut s = spec(1, vec![-1e-6], vec![0.0], vec![1.0 / coeff]);
        s.fixed_rows = vec![row(vec![0], vec![coeff], 0.0)];
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        (s, lp)
    }

    #[test]
    fn a_point_violating_the_assembled_lp_is_not_accepted() {
        // 1e-10 is at or below HiGHS's `small_matrix_value` (1e-9), so HiGHS
        // solves the row-free LP and returns x = 1e10 as optimal. The audit
        // refuses that point.
        let opts = SimplexOptions::default();
        let (s, lp) = tiny_coefficient_lp(1e-10);
        let c = [s.c.clone(), vec![0.0]].concat();
        assert!(matches!(
            HighsNodeLp::new().solve(&lp, &c, None, &opts),
            HighsOutcome::Undecided
        ));
        // The node then falls back to the in-house simplex, which finds the
        // true optimum.
        let res = solve_with(&s, &lp, &mut highs(), None, &opts);
        assert!(res.lp_fallback, "{res:?}");
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(res.x[0].abs() < 1e-6, "{:?}", res.x);
        assert!(res.bound <= 0.0 && res.bound > -1e-9, "{}", res.bound);
    }

    #[test]
    fn an_lp_highs_cannot_take_falls_back_to_the_in_house_simplex() {
        // HiGHS refuses a matrix entry at or above `large_matrix_value` (1e15) in
        // `Highs_passLp`. min x + y  s.t.  1e16 x + y >= 1,  x, y in [0, 1]:
        // optimum 1e-16 at x = 1e-16, y = 0.
        let mut s = spec(2, vec![1.0, 1.0], vec![0.0; 2], vec![1.0; 2]);
        s.fixed_rows = vec![row(vec![0, 1], vec![-1e16, -1.0], -1.0)];
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let opts = SimplexOptions::default();
        let c = [s.c.clone(), vec![0.0]].concat();
        assert!(matches!(
            HighsNodeLp::new().solve(&lp, &c, None, &opts),
            HighsOutcome::Undecided
        ));
        let res = solve_with(&s, &lp, &mut highs(), None, &opts);
        let reference = solve_with(&s, &lp, &mut NodeLpEngine::Simplex, None, &opts);
        assert!(res.lp_fallback);
        assert_eq!(res.status, reference.status);
        assert_eq!(res.bound.to_bits(), reference.bound.to_bits());
        assert_eq!(res.x, reference.x);
    }

    #[test]
    fn the_basis_import_respects_the_deadline() {
        let mut rng = Lcg(0xd1e);
        let (s, _) = random_spec(&mut rng);
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let opts = SimplexOptions::default();
        let mut engine = highs();
        let parent = solve_with(&s, &lp, &mut engine, None, &opts);
        assert_eq!(parent.status, LpStatus::Optimal);
        // An expired deadline returns before the model or the basis is set up;
        // the offered basis counts as unused.
        let expired = SimplexOptions {
            deadline: Some(std::time::Instant::now()),
            ..SimplexOptions::default()
        };
        let res = solve_with(&s, &lp, &mut engine, Some(&parent.basis), &expired);
        assert_eq!(res.status, LpStatus::IterLimit);
        assert!(res.warm_attempted);
        assert_eq!(res.lp_iters, 0);
        // Pretend an earlier import took 1000 s: with a minute left the import
        // is skipped and HiGHS solves from its logical basis.
        let NodeLpEngine::Highs(h) = &mut engine else {
            unreachable!()
        };
        assert_eq!(h.n_warm_rejected, 1);
        h.max_import_s = 1000.0;
        let minute = SimplexOptions {
            deadline: Some(std::time::Instant::now() + std::time::Duration::from_secs(60)),
            ..SimplexOptions::default()
        };
        let res = solve_with(&s, &lp, &mut engine, Some(&parent.basis), &minute);
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(res.lp_iters > 0, "the logical start needs pivots");
        let NodeLpEngine::Highs(h) = &mut engine else {
            unreachable!()
        };
        assert_eq!(h.n_warm_rejected, 2);
        // Without a deadline the import always happens, and the optimal parent
        // basis needs no pivots.
        let res = solve_with(&s, &lp, &mut engine, Some(&parent.basis), &opts);
        assert_eq!(res.status, LpStatus::Optimal);
        assert_eq!(res.lp_iters, 0);
        let NodeLpEngine::Highs(h) = &engine else {
            unreachable!()
        };
        assert_eq!(h.n_warm_rejected, 2);
    }

    #[test]
    fn a_deadline_spent_in_setup_skips_the_basis_import() {
        let mut rng = Lcg(0xd1e);
        let (s, _) = random_spec(&mut rng);
        let lp = assemble_node_lp(&s, &s.global_lo, &s.global_hi);
        let mut engine = highs();
        let parent = solve_with(&s, &lp, &mut engine, None, &SimplexOptions::default());
        assert_eq!(parent.status, LpStatus::Optimal);
        // The deadline is live when the solve starts, but the setup outlasts it.
        // No import has been timed yet, so only the fresh check after
        // `Highs_passLp` can stop the first, otherwise always admitted, import.
        let NodeLpEngine::Highs(h) = &mut engine else {
            unreachable!()
        };
        h.setup_delay = std::time::Duration::from_millis(200);
        let opts = SimplexOptions {
            deadline: Some(std::time::Instant::now() + std::time::Duration::from_millis(50)),
            ..SimplexOptions::default()
        };
        let res = solve_with(&s, &lp, &mut engine, Some(&parent.basis), &opts);
        assert_eq!(res.status, LpStatus::IterLimit);
        assert!(!res.lp_fallback);
        assert_eq!(res.lp_iters, 0);
        let NodeLpEngine::Highs(h) = &engine else {
            unreachable!()
        };
        assert_eq!(h.n_warm_rejected, 1);
        assert_eq!(h.max_import_s, 0.0, "the import must not have run");
    }
}
