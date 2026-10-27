//! HiGHS proposes primal points, dual multipliers and bases for spatial LPs.
//! All arrays are the original `[A | I] z = b, l <= z <= u` formulation.
//! A proposal passes the ordinary primal audit; its bound is computed by the
//! caller's existing safe-dual evaluator. Every other outcome uses the existing
//! simplex. In particular, a HiGHS infeasibility status has no proof authority.

use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use highs_sys as hs;

use super::spatial_kernel::AssembledLp;
use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::simplex::primal::solution_within_tolerance;
use crate::lp::simplex::{LpSolve, LpStatus, SimplexOptions};

/// One owned solver per tree; it is never shared between threads.
pub(super) struct HighsNodeLp {
    handle: *mut c_void,
    max_basis_import_s: f64,
    pub solves: usize,
    pub refusals: usize,
}

impl Drop for HighsNodeLp {
    fn drop(&mut self) {
        // SAFETY: this handle was created below and has a single owner.
        unsafe { hs::Highs_destroy(self.handle) };
    }
}

impl HighsNodeLp {
    pub fn new() -> Option<Self> {
        // SAFETY: these calls create and configure an owned HiGHS instance.
        unsafe {
            let handle = hs::Highs_create();
            if handle.is_null() {
                return None;
            }
            let engine = Self {
                handle,
                max_basis_import_s: 0.0,
                solves: 0,
                refusals: 0,
            };
            let ok = hs::Highs_setBoolOptionValue(handle, c"output_flag".as_ptr(), 0) == 0
                && hs::Highs_setIntOptionValue(handle, c"threads".as_ptr(), 1) == 0
                && hs::Highs_setStringOptionValue(handle, c"solver".as_ptr(), c"simplex".as_ptr())
                    == 0
                && hs::Highs_setStringOptionValue(handle, c"presolve".as_ptr(), c"off".as_ptr())
                    == 0
                && hs::Highs_setDoubleOptionValue(handle, c"small_matrix_value".as_ptr(), 1e-12)
                    == 0
                && hs::Highs_setIntOptionValue(handle, c"simplex_strategy".as_ptr(), 1) == 0;
            ok.then_some(engine)
        }
    }

    /// `None` means the ordinary simplex must solve this same LP.
    pub fn solve(
        &mut self,
        lp: &AssembledLp,
        c: &[f64],
        warm: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> Option<LpSolve> {
        let answer = self.propose(lp, c, warm, opts);
        if answer.is_none() {
            self.refusals += 1;
        }
        answer
    }

    fn propose(
        &mut self,
        lp: &AssembledLp,
        c: &[f64],
        warm: Option<&Basis>,
        opts: &SimplexOptions,
    ) -> Option<LpSolve> {
        if lp.m == 0 || opts.deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        let (starts, rows, values) = lp.sp.raw();
        // HiGHS has its own finite-data and infinite-bound conventions. Refuse
        // unsupported data before it can silently reinterpret an equality/cost.
        if lp
            .b
            .iter()
            .chain(c)
            .any(|v| !v.is_finite() || v.abs() >= 1e20)
            || values
                .iter()
                .any(|v| !v.is_finite() || v.abs() >= 1e15 || (v.abs() <= 1e-12 && *v != 0.0))
            || lp.l.iter().chain(&lp.u).any(|v| v.is_nan())
        {
            return None;
        }
        let n = hs::HighsInt::try_from(lp.n_total).ok()?;
        let m = hs::HighsInt::try_from(lp.m).ok()?;
        let nnz = hs::HighsInt::try_from(values.len()).ok()?;
        let starts: Vec<_> = starts
            .iter()
            .map(|&v| hs::HighsInt::try_from(v))
            .collect::<Result<_, _>>()
            .ok()?;
        let rows: Vec<_> = rows
            .iter()
            .map(|&v| hs::HighsInt::try_from(v))
            .collect::<Result<_, _>>()
            .ok()?;
        let lo: Vec<_> =
            lp.l.iter()
                .map(|&v| if v <= -1e20 { f64::NEG_INFINITY } else { v })
                .collect();
        let hi: Vec<_> =
            lp.u.iter()
                .map(|&v| if v >= 1e20 { f64::INFINITY } else { v })
                .collect();

        // SAFETY: HiGHS copies these input arrays. Their lengths and CSC layout
        // come from the owning assembled-LP constructor, and integer conversions
        // above were checked. Every output buffer below has the documented size.
        unsafe {
            if hs::Highs_clearModel(self.handle) != 0
                || hs::Highs_passLp(
                    self.handle,
                    n,
                    m,
                    nnz,
                    1,
                    1,
                    0.0,
                    c.as_ptr(),
                    lo.as_ptr(),
                    hi.as_ptr(),
                    lp.b.as_ptr(),
                    lp.b.as_ptr(),
                    starts.as_ptr(),
                    rows.as_ptr(),
                    values.as_ptr(),
                ) != 0
            {
                return None;
            }
            // Import only when the live deadline has room for twice the slowest
            // import observed in this tree. A missing/refused start is harmless.
            if let Some(basis) = warm.filter(|_| {
                opts.deadline.is_none_or(|d| {
                    d.saturating_duration_since(Instant::now()).as_secs_f64()
                        > 2.0 * self.max_basis_import_s.max(0.001)
                })
            }) {
                let cols: Vec<_> = basis
                    .col_status
                    .iter()
                    .map(|&s| hs::HighsInt::from(s))
                    .collect();
                let row_status = vec![0; lp.m];
                let before = Instant::now();
                // All row variables are fixed by equality, so a complete native
                // basis uses only explicit original/slack columns.
                if hs::Highs_setBasis(self.handle, cols.as_ptr(), row_status.as_ptr()) != 0
                    && hs::Highs_setLogicalBasis(self.handle) != 0
                {
                    return None;
                }
                self.max_basis_import_s =
                    self.max_basis_import_s.max(before.elapsed().as_secs_f64());
            }
            let remaining = opts.deadline.map_or(f64::INFINITY, |d| {
                d.saturating_duration_since(Instant::now()).as_secs_f64()
            });
            if remaining == 0.0 {
                return None;
            }
            // Clocks accumulate across Highs_run calls unless explicitly reset.
            if hs::Highs_zeroAllClocks(self.handle) != 0
                || hs::Highs_setDoubleOptionValue(self.handle, c"time_limit".as_ptr(), remaining)
                    != 0
                || hs::Highs_setIntOptionValue(
                    self.handle,
                    c"simplex_iteration_limit".as_ptr(),
                    hs::HighsInt::try_from(opts.max_iter).unwrap_or(hs::HighsInt::MAX),
                ) != 0
            {
                return None;
            }
            self.solves += 1;
            if hs::Highs_run(self.handle) < 0 || hs::Highs_getModelStatus(self.handle) != 7 {
                return None;
            }
            let mut x = vec![0.0; lp.n_total];
            let mut dual = vec![0.0; lp.m];
            if hs::Highs_getSolution(
                self.handle,
                x.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                dual.as_mut_ptr(),
            ) != 0
                || x.iter().chain(&dual).any(|v| !v.is_finite())
                || !solution_within_tolerance(&lp.sp, lp.m, lp.n_total, &lp.b, &lp.l, &lp.u, &x)
            {
                return None;
            }
            let mut col_status = vec![0; lp.n_total];
            let mut row_status = vec![0; lp.m];
            if hs::Highs_getBasis(
                self.handle,
                col_status.as_mut_ptr(),
                row_status.as_mut_ptr(),
            ) != 0
            {
                return None;
            }
            let basis = explicit_basis(lp, &col_status, &row_status)?;
            let mut iters = 0;
            hs::Highs_getIntInfoValue(self.handle, c"simplex_iteration_count".as_ptr(), &mut iters);
            let obj = c.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>();
            if !obj.is_finite() {
                return None;
            }
            Some(LpSolve {
                status: LpStatus::Optimal,
                obj,
                x,
                dual,
                basis,
                iters: usize::try_from(iters).unwrap_or(0),
                ray: Vec::new(),
            })
        }
    }
}

/// Replace an implicit basic equality-row variable by the explicit unit slack
/// of that row. These columns differ only by sign, so nonsingularity is kept.
/// A slack already basic would duplicate that column and is refused. Equality
/// row variables are fixed; the replacement therefore preserves the primal
/// point after moving the corresponding explicit slack from nonbasic to basic.
fn explicit_basis(lp: &AssembledLp, cols: &[hs::HighsInt], rows: &[hs::HighsInt]) -> Option<Basis> {
    let mut status = Vec::with_capacity(lp.n_total);
    for &s in cols {
        status.push(match s {
            0 => AT_LOWER,
            1 => BASIC,
            2 => AT_UPPER,
            _ => return None,
        });
    }
    for (r, &s) in rows.iter().enumerate() {
        if s == 1 {
            let j = lp.n_total - lp.m + r;
            if status[j] == BASIC {
                return None;
            }
            status[j] = BASIC;
        }
    }
    let basic_vars: Vec<_> = status
        .iter()
        .enumerate()
        .filter_map(|(j, &s)| (s == BASIC).then_some(j))
        .collect();
    (basic_vars.len() == lp.m).then_some(Basis {
        col_status: status,
        basic_vars,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::simplex::refine::ns_safe_bound_csc;
    use crate::lp::simplex::sparse::SparseCols;

    fn lp(a: f64) -> AssembledLp {
        AssembledLp {
            sp: SparseCols::from_dense(&[a, 1.0], 1, 2),
            m: 1,
            n_total: 2,
            b: vec![1.0],
            l: vec![0.0, 0.0],
            u: vec![2.0, 1e20],
        }
    }

    #[test]
    fn returned_duals_certify_the_original_arrays() {
        let mut engine = HighsNodeLp::new().unwrap();
        let lp = lp(1.0);
        let c = [-1.0, 0.0];
        let sol = engine
            .solve(&lp, &c, None, &SimplexOptions::default())
            .unwrap();
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.x[0] - 1.0).abs() < 1e-9);
        let (p, r, v) = lp.sp.raw();
        let bound = ns_safe_bound_csc(
            &sol.dual, &c, p, r, v, lp.m, lp.n_total, &lp.b, &lp.l, &lp.u,
        )
        .unwrap();
        assert!(bound <= -1.0 && bound > -1.000001);
        // A subsequent solve uses an exported original-column basis.
        let again = engine
            .solve(&lp, &c, Some(&sol.basis), &SimplexOptions::default())
            .unwrap();
        assert!((again.x[0] - 1.0).abs() < 1e-9);
        assert_eq!(engine.solves, 2);
    }

    #[test]
    fn unsupported_data_never_reaches_highs() {
        let mut engine = HighsNodeLp::new().unwrap();
        for a in [1e-13, 1e15, f64::INFINITY, f64::NAN] {
            assert!(engine
                .solve(&lp(a), &[-1.0, 0.0], None, &SimplexOptions::default())
                .is_none());
        }
        assert_eq!(engine.solves, 0);
        assert_eq!(engine.refusals, 4);
    }

    #[test]
    fn iteration_limit_and_expired_deadline_do_not_claim_an_optimum() {
        let mut engine = HighsNodeLp::new().unwrap();
        let opts = SimplexOptions {
            max_iter: 0,
            ..SimplexOptions::default()
        };
        assert!(engine.solve(&lp(1.0), &[-1.0, 0.0], None, &opts).is_none());
        let before = engine.solves;
        let opts = SimplexOptions {
            deadline: Some(Instant::now()),
            ..SimplexOptions::default()
        };
        assert!(engine.solve(&lp(1.0), &[-1.0, 0.0], None, &opts).is_none());
        assert_eq!(engine.solves, before);
    }
}
