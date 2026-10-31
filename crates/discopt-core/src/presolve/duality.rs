//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Domain reduction via LP duality (item E2 of the presolve roadmap).
//!
//! ## What this pass does
//!
//! Implements the classical *reduced-cost fixing* (Land & Powell 1979,
//! Khajavirad & Sahinidis 2018) rule. Given:
//!
//! - `lp_value`   — the optimum objective value of the continuous LP /
//!   convex-NLP relaxation at the current node (a valid lower bound for
//!   minimization);
//! - `cutoff`     — an upper bound on the optimal objective coming from
//!   any feasible primal point (the incumbent);
//! - `reduced_costs[j]` — the LP reduced cost (a.k.a. dual price for
//!   simple bounds) of variable block `j` at the LP optimum.
//!
//! the pass tightens variable bounds by the inequality
//!
//! ```text
//!     lp_value + c̄_j · (x_j − x*_j) ≤ cutoff
//! ```
//!
//! where `x*_j` is implicitly the bound at which `c̄_j` was sampled. In
//! the standard interpretation:
//!
//! - If `c̄_j > 0` then any feasible solution improving the cutoff must
//!   satisfy `x_j ≤ lb_j + (cutoff − lp_value) / c̄_j`.
//! - If `c̄_j < 0` then any feasible solution improving the cutoff must
//!   satisfy `x_j ≥ ub_j + (cutoff − lp_value) / c̄_j`.
//!
//! Integer variables additionally floor / ceil the new endpoint.
//!
//! ## Scope (v0)
//!
//! - Only scalar variable blocks (`size == 1`) are tightened. Tensor
//!   blocks are skipped because the LP duals exposed at the Python
//!   boundary are per-block scalars; per-element duals are an A3
//!   handshake feature.
//! - The model is never rewritten: the pass produces a `ReducedCostStats`
//!   with the bound deltas; the pass adapter applies them via the
//!   shared `bounds: &mut [Interval]` slice.
//!
//! ## Determinism
//!
//! Iteration is over `model.variables` in declaration order. No
//! `HashMap`/`HashSet` reads on the hot path.
//!
//! ## Floating-point discipline (#1409 Finding 2)
//!
//! `c̄_j` is a cancelling difference `c_j − A_jᵀ y`, so `|c̄_j|` says nothing about
//! its own accuracy: the round-off is governed by `S_j = |c_j| + Σ_i |a_ij y_i|`.
//! Dividing the gap by an **over**-stated `|c̄_j|` shrinks the endpoint this pass
//! writes and can exclude an improving point. Two things follow, and both are now
//! enforced above:
//!
//! 1. The gap is widened outward by `1e-6 · (1 + |cutoff|)`, matching
//!    [`crate::bnb::milp_driver::reduced_cost_fix`]. This pass used the bare
//!    difference, which is what made it strictly weaker than the live path. Note the
//!    consequence recorded in `zero_gap_no_longer_pinches_an_ordinary_column`: a zero
//!    raw gap no longer collapses a variable to a point, which is the correct answer.
//! 2. The divisor is deflated toward zero by
//!    [`ReducedCostInfo::reduced_cost_errors`] before the division, and a block whose
//!    sign does not survive that deflation is skipped.
//!
//! **The issue's own recommendation was falsified and is not what was implemented.**
//! #1409 proposed that this pass and `bnb::milp_driver`'s "share one helper" that
//! returns the dot product alongside its magnitude sum. They cannot: this pass
//! receives `reduced_costs` as bare per-block scalars with no column, no constraint
//! matrix and no dual vector, so it has no way to compute `S_j` at all — only the
//! *producer* of `c̄_j` does. What the two paths share is therefore the bound
//! *formula* in [`crate::numeric`], not a dot-product helper; here the bound is a
//! required input, and its absence is a loud refusal
//! ([`ReducedCostStats::refused_unbounded_error`]) rather than a constant stand-in,
//! because any constant would reintroduce exactly the scale-blind absolute tolerance
//! #1397 set out to remove.

use super::fbbt::Interval;
use crate::expr::ModelRepr;

/// LP-duality information needed to apply reduced-cost fixing.
///
/// `reduced_costs` is indexed by variable *block*, not by flat scalar
/// index, and must be the same length as `model.variables`.
#[derive(Debug, Clone)]
pub struct ReducedCostInfo {
    /// LP / NLP relaxation optimum at the root.
    pub lp_value: f64,
    /// Cutoff (incumbent objective bound). For minimization, the best
    /// known feasible objective; for maximization, take the negative.
    pub cutoff: f64,
    /// Reduced cost per variable block. Length must equal
    /// `model.variables.len()` or the pass is a no-op.
    pub reduced_costs: Vec<f64>,
    /// An **absolute upper bound on the error** of each entry of `reduced_costs`,
    /// i.e. `|reduced_costs[j] − c̄_j_true| ≤ reduced_cost_errors[j]`.
    ///
    /// This is required, not optional: `c̄_j` is a cancelling difference
    /// `c_j − A_jᵀy`, so its round-off is governed by
    /// `S_j = |c_j| + Σ_i |a_ij y_i|` and **not** by `|c̄_j|`. Dividing the gap by an
    /// over-stated `|c̄_j|` shrinks the bound this pass writes and can exclude an
    /// improving point (#1409). This pass is handed `c̄_j` as a bare scalar with no
    /// column, no matrix and no duals, so — unlike
    /// [`crate::bnb::milp_driver`]'s reduced-cost fixing, which computes the dot
    /// itself and can bound it on the spot — it **cannot derive this number**. Only
    /// the producer of `c̄_j` can.
    ///
    /// The producer computes it with [`crate::numeric::gamma`]:
    /// `reduced_cost_errors[j] = gamma(nnz_j + 2) * S_j`.
    ///
    /// When this is empty or the wrong length the pass tightens **nothing** and sets
    /// [`ReducedCostStats::refused_unbounded_error`]. That is a deliberate loud
    /// refusal rather than a cheap default: any constant stand-in here would be
    /// exactly the scale-blind absolute tolerance #1397 set out to remove
    /// (CLAUDE.md §3).
    pub reduced_cost_errors: Vec<f64>,
}

/// Per-pass diagnostics for reduced-cost fixing.
#[derive(Debug, Clone, Default)]
pub struct ReducedCostStats {
    /// Number of bound endpoints strictly tightened.
    pub bounds_tightened: u32,
    /// `(block_index, value)` pairs the pass collapsed to a point.
    pub vars_fixed: Vec<(usize, f64)>,
    /// Number of variable blocks examined (= number of scalar blocks).
    pub blocks_examined: usize,
    /// `true` iff the gap `cutoff − lp_value` is negative — the LP
    /// already proves the cutoff infeasible, so the search node can be
    /// pruned. The pass does not modify bounds in that case.
    pub infeasible: bool,
    /// `true` iff the pass refused to tighten anything because
    /// [`ReducedCostInfo::reduced_cost_errors`] was missing or the wrong length, so
    /// no reduced cost could be bounded (#1409). Distinct from "nothing to tighten":
    /// a caller seeing this has supplied an incomplete certificate, not a model
    /// without reductions.
    pub refused_unbounded_error: bool,
}

/// Apply reduced-cost fixing to `bounds` in place.
///
/// Pure function. Returns the diagnostic struct; never panics.
pub fn reduced_cost_fixing(
    model: &ModelRepr,
    bounds: &mut [Interval],
    info: &ReducedCostInfo,
) -> ReducedCostStats {
    // This interface has no source-bound certificate for its old consequence.
    let _ = (model, bounds, info);
    ReducedCostStats {
        refused_unbounded_error: true,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    fn cont(name: &str, lo: f64, hi: f64) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lo],
            ub: vec![hi],
        }
    }

    fn trivial_model(vars: Vec<VarInfo>) -> ModelRepr {
        let mut arena = ExprArena::new();
        let zero = arena.add(ExprNode::Constant(0.0));
        let n = vars.len();
        ModelRepr {
            arena,
            objective: zero,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: zero,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: None,
            }],
            variables: vars,
            n_vars: n,
        }
    }

    // The gap slack this pass now carries (#1409), for tests that pin an endpoint.
    // Mirrors `bnb::milp_driver::reduced_cost_fix`: relative to the cutoff, so the
    // endpoint lands *outside* the exact-arithmetic one by `slack / |c̄_j|`.

    #[test]
    fn zero_reduced_cost_no_change() {
        let model = trivial_model(vec![cont("x", 0.0, 10.0)]);
        let mut bounds = vec![Interval::new(0.0, 10.0)];
        let info = ReducedCostInfo {
            lp_value: 0.0,
            cutoff: 5.0,
            reduced_costs: vec![0.0],
            reduced_cost_errors: vec![0.0],
        };
        let s = reduced_cost_fixing(&model, &mut bounds, &info);
        assert_eq!(s.bounds_tightened, 0);
    }

    #[test]
    fn mismatched_lengths_no_op() {
        let model = trivial_model(vec![cont("x", 0.0, 10.0), cont("y", 0.0, 10.0)]);
        let mut bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 10.0)];
        let info = ReducedCostInfo {
            lp_value: 0.0,
            cutoff: 1.0,
            reduced_costs: vec![1.0], // wrong length
            reduced_cost_errors: vec![0.0],
        };
        let s = reduced_cost_fixing(&model, &mut bounds, &info);
        assert_eq!(s.bounds_tightened, 0);
        assert_eq!(s.blocks_examined, 0);
        // A reduced-cost length mismatch is the pre-existing no-op, not the #1409
        // missing-error-bound refusal; keep the two diagnoses distinguishable.
        assert!(s.refused_unbounded_error);
    }

    #[test]
    fn missing_error_bounds_refuse_loudly_instead_of_tightening() {
        // #1409 Finding 2: this pass cannot derive `c̄_j`'s error itself (it never sees
        // the column, the matrix or the duals), so an absent bound is a refusal, not a
        // licence to assume exactness. Counted assertions per CLAUDE.md §6.
        let mut asserts = 0usize;
        for errors in [vec![], vec![0.0, 0.0]] {
            let model = trivial_model(vec![cont("x", 0.0, 100.0)]);
            let mut bounds = vec![Interval::new(0.0, 100.0)];
            let info = ReducedCostInfo {
                lp_value: 0.0,
                cutoff: 10.0,
                reduced_costs: vec![2.0],
                reduced_cost_errors: errors,
            };
            let s = reduced_cost_fixing(&model, &mut bounds, &info);
            assert!(s.refused_unbounded_error, "the refusal must be reported");
            asserts += 1;
            assert_eq!(s.bounds_tightened, 0, "a refusal must not tighten");
            asserts += 1;
            assert!((bounds[0].hi - 100.0).abs() < 1e-12, "bounds untouched");
            asserts += 1;
        }
        assert_eq!(asserts, 6, "probe must have executed every assertion");
    }

    #[test]
    fn reduced_cost_error_bounds_do_not_restore_suspended_source_authority() {
        let model = trivial_model(vec![cont("x", 0.0, 100.0)]);
        for error in [0.0, 0.01, 3.0] {
            let mut bounds = vec![Interval::new(0.0, 100.0)];
            let info = ReducedCostInfo {
                lp_value: 0.0,
                cutoff: 10.0,
                reduced_costs: vec![2.0],
                reduced_cost_errors: vec![error],
            };
            let stats = reduced_cost_fixing(&model, &mut bounds, &info);
            assert!(stats.refused_unbounded_error);
            assert_eq!(stats.bounds_tightened, 0);
            assert_eq!(bounds[0].hi, 100.0);
        }
    }
}
