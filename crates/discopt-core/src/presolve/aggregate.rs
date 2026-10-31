//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Variable aggregation / affine substitution (C1 of the presolve
//! roadmap).
//!
//! ## What this pass does
//!
//! Detects equalities of the form
//!
//! ```text
//!     c_x · x + c_y · y + c0 == rhs        (c_x ≠ 0, c_y ≠ 0)
//! ```
//!
//! where the eliminable target `x` is a continuous, scalar variable
//! that appears **only in this equality** — neither in the objective
//! nor in any other constraint. When such a pair is found:
//!
//! 1. The equality is dropped from the model.
//! 2. The variable block for `x` is removed, and every `Variable`
//!    node whose `index` exceeds `x`'s block is renumbered.
//! 3. The surviving variable `y`'s bounds are tightened to the
//!    intersection of its current bounds and the bounds implied by
//!    `x`'s original interval under the relation
//!    `y = (rhs − c0 − c_x · x) / c_y`.
//!
//! The aggregation is recorded in [`AggregationStats::aggregations`]
//! so a post-solve recovery step can recompute `x` from `y`.
//!
//! ## Distinction from `eliminate`
//!
//! [`super::eliminate::eliminate_variables`] handles **singleton**
//! equalities: one variable, one equality, fix to a constant. This
//! pass handles the next case up: **two** variables in an affine
//! equality where one is otherwise unused. Together they cover the
//! "variable is fully determined by a linear equation" branch of
//! standard MIP presolve, modulo the "otherwise unused" condition
//! that keeps v0 contained.
//!
//! ## Scope (intentional, conservative)
//!
//! - Continuous, scalar variables only on both sides.
//! - Body must be polynomial of total degree 1, with exactly 2 distinct
//!   variable leaves.
//! - The eliminable target must appear in exactly **one** expression
//!   (the determining equality itself). Any other appearance — in
//!   the objective or another constraint — disqualifies the
//!   candidate.
//! - The implied bound on the surviving variable must intersect its
//!   current `[lb, ub]` non-trivially. Empty intersection signals
//!   infeasibility, which is left for FBBT to detect.
//!
//! ## Determinism
//!
//! Equalities are scanned in `model.constraints` order; the eliminable
//! target is chosen by the lower variable-block index when both leaves
//! are eligible. No `HashMap` iteration on the hot path.

use crate::expr::ModelRepr;
use std::time::Instant;

/// Per-pass statistics from variable aggregation.
#[derive(Debug, Clone, Default)]
pub struct AggregationStats {
    /// Number of variable blocks removed.
    pub variables_aggregated: usize,
    /// Number of equalities dropped (one per aggregation).
    pub equalities_dropped: usize,
    /// Number of equality candidates examined.
    pub candidates_examined: usize,
    /// Recorded substitutions, in the order applied.
    pub aggregations: Vec<AggregationRecord>,
}

/// Substitution record: `eliminated = coeff * source + offset`.
///
/// Block indices are reported as they were **before** any renumbering
/// caused by this pass — i.e., they refer to the input model. The
/// orchestrator does not currently chain post-solve recovery, but the
/// record is shaped so a future post-solve pass can pop them in
/// reverse order and reconstruct the eliminated values.
#[derive(Debug, Clone)]
pub struct AggregationRecord {
    /// Block index of the eliminated variable, in the *input* model.
    pub eliminated_block: usize,
    /// Block index of the surviving variable, in the *input* model.
    pub source_block: usize,
    /// Linear coefficient: `eliminated = coeff * source + offset`.
    pub coeff: f64,
    /// Affine offset.
    pub offset: f64,
}

/// Run variable aggregation on `model`. Pure function.
pub fn aggregate_variables(model: &ModelRepr) -> (ModelRepr, AggregationStats) {
    aggregate_variables_until(model, None)
}

/// Like [`aggregate_variables`] but stops once `deadline` passes, returning the
/// aggregations performed so far.
///
/// The fixed-point loop applies at most ONE aggregation per outer iteration, and
/// each iteration calls `try_one_aggregation`, which rebuilds the candidate leaf map
/// and walks every constraint body. The orchestrator only checks its time budget
/// *between passes* (`orchestrator.rs`), so without an internal poll a single
/// invocation runs to completion no matter what `time_limit_ms` says: measured on
/// `watercontamination0202` (106,711 vars / 107,209 constraints, issue #863) this
/// pass ran **>90 s against a 7.5 s budget** and was still going.
///
/// Bailing mid-loop only performs *fewer* sound aggregations: the returned model
/// keeps the not-yet-aggregated variables and their defining equalities, so it stays
/// equivalent to the input. Mirrors
/// [`super::eliminate::eliminate_variables_until`].
pub fn aggregate_variables_until(
    model: &ModelRepr,
    _deadline: Option<Instant>,
) -> (ModelRepr, AggregationStats) {
    // Suspended until its full source/consequence contract is qualified.
    (model.clone(), AggregationStats::default())
}

// ─────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    fn scalar_var(arena: &mut ExprArena, name: &str, idx: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.to_string(),
            index: idx,
            size: 1,
            shape: vec![],
        })
    }

    fn vinfo(name: &str, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.to_string(),
            var_type: VarType::Continuous,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    // Build the equality `c_x · x + c_y · y == rhs` and return its
    // ConstraintRepr. The arena must already contain the leaves `x`
    // and `y`.
    fn affine_eq(
        arena: &mut ExprArena,
        cx: f64,
        x: ExprId,
        cy: f64,
        y: ExprId,
        rhs: f64,
    ) -> ConstraintRepr {
        let cx_node = arena.add(ExprNode::Constant(cx));
        let cy_node = arena.add(ExprNode::Constant(cy));
        let cxx = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: cx_node,
            right: x,
        });
        let cyy = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: cy_node,
            right: y,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: cxx,
            right: cyy,
        });
        ConstraintRepr {
            body,
            sense: ConstraintSense::Eq,
            rhs,
            name: None,
        }
    }

    #[test]
    fn honors_past_deadline() {
        // The same aggregable model as `aggregates_unused_variable`, with a deadline
        // already in the past. The fixed-point loop applies one aggregation per outer
        // iteration and rescans every constraint each time, so on a large model a
        // single invocation runs far past the orchestrator's *between-passes* time
        // check: >90 s against a 7.5 s budget on watercontamination0202 (#863).
        // Bailing performs *fewer* sound aggregations, so the model comes back
        // unchanged and still valid.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let eq = affine_eq(&mut arena, 1.0, x, -2.0, y, 1.0);
        let model = ModelRepr {
            arena,
            objective: y,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![eq],
            variables: vec![vinfo("x", -10.0, 10.0), vinfo("y", 0.0, 5.0)],
            n_vars: 2,
        };

        // Suspension preserves the input even without a deadline.
        let (_out, stats) = aggregate_variables_until(&model, None);
        assert_eq!(stats.variables_aggregated, 0);

        // Deadline already passed: bail before any work.
        let past = std::time::Instant::now();
        let (out, stats) = aggregate_variables_until(&model, Some(past));
        assert_eq!(
            stats.variables_aggregated, 0,
            "aggregation must bail before any work once the deadline has passed"
        );
        assert_eq!(stats.equalities_dropped, 0);
        assert_eq!(out.variables.len(), 2);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_target_appears_in_other_constraint() {
        // x - 2y = 1 AND x <= 7. x is referenced twice → not eliminable.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let eq = affine_eq(&mut arena, 1.0, x, -2.0, y, 1.0);
        let extra = ConstraintRepr {
            body: x,
            sense: ConstraintSense::Le,
            rhs: 7.0,
            name: None,
        };
        let model = ModelRepr {
            arena,
            objective: y,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![eq, extra],
            variables: vec![vinfo("x", -10.0, 10.0), vinfo("y", 0.0, 5.0)],
            n_vars: 2,
        };
        let (out, stats) = aggregate_variables(&model);
        // y appears in objective and in eq → not unique-appearance either.
        // Neither side qualifies → no aggregation.
        assert_eq!(stats.variables_aggregated, 0);
        assert_eq!(out.constraints.len(), 2);
        assert_eq!(out.variables.len(), 2);
    }

    #[test]
    fn skips_inequality_constraint() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let mut le = affine_eq(&mut arena, 1.0, x, -2.0, y, 1.0);
        le.sense = ConstraintSense::Le;
        let model = ModelRepr {
            arena,
            objective: y,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![le],
            variables: vec![vinfo("x", -10.0, 10.0), vinfo("y", 0.0, 5.0)],
            n_vars: 2,
        };
        let (_out, stats) = aggregate_variables(&model);
        assert_eq!(stats.variables_aggregated, 0);
    }
}
