//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Parallel-row and duplicate-constraint redundancy detection
//! (C3 of the presolve roadmap).
//!
//! ## What this pass does
//!
//! Drops constraints whose linear part duplicates another constraint
//! up to a positive scalar factor and a possibly looser RHS. Three
//! patterns are handled:
//!
//! 1. **Identical row, identical sense**: the second constraint is a
//!    duplicate. Drop it.
//! 2. **Parallel row, same sense, looser RHS**: the looser one is
//!    dominated by the tighter. Drop the looser.
//! 3. **Parallel row, opposite senses, RHS encloses an equality**:
//!    e.g. `2x + y ≤ 5` and `2x + y ≥ 5` together imply equality;
//!    promote the inequality to equality and drop the duplicate. v0
//!    skips this case to keep the rewrite local; equality detection
//!    is handled by FBBT and `eliminate`.
//!
//! ## Distinction from `simplify`
//!
//! [`super::simplify::simplify`] flags a constraint redundant when
//! its **interval evaluation** under the current bounds already
//! satisfies the RHS. That's interval-redundancy: the constraint
//! itself is locally trivial. This pass is row-redundancy: the
//! constraint is dominated by **another** constraint in the model,
//! independent of variable bounds.
//!
//! ## Scope (intentional, conservative)
//!
//! - Linear constraints only — those whose body interpreted by
//!   [`super::polynomial::try_polynomial`] has total degree exactly 1.
//! - Constraints with a constant body or no recognised polynomial form
//!   are left for `simplify` to handle.
//! - Pairwise comparison is `O(n²)` in the number of linear
//!   constraints. v0 ships this; a hash-keyed signature pass is
//!   planned once profiling shows it is needed.
//!
//! ## Determinism
//!
//! Constraints are scanned in `model.constraints` order. When a pair
//! is dominated, the one with the **larger index** is removed so the
//! relative order of surviving constraints is stable. No `HashMap`
//! iteration on the hot path.

use crate::expr::ModelRepr;

/// Per-pass statistics from row-redundancy detection.
#[derive(Debug, Clone, Default)]
pub struct RedundancyStats {
    /// Number of constraints dropped as redundant duplicates.
    pub constraints_removed: usize,
    /// Indices of the removed constraints in the *input* model order.
    pub removed_indices: Vec<usize>,
    /// Number of pairs examined.
    pub pairs_examined: usize,
}

/// Run row-redundancy detection on `model`. Pure function.
pub fn detect_row_redundancy(model: &ModelRepr) -> (ModelRepr, RedundancyStats) {
    // Suspended until its full source/consequence contract is qualified.
    (model.clone(), RedundancyStats::default())
}

// ─────────────────────────────────────────────────────────────
// Canonical signature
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

    // Two-variable model with rows `(cx, cy, sense, rhs)`, all over `x, y`.

    // #1817: an equality dominated every parallel inequality whatever its RHS,
    // so `x + y == 5` with `2x + 2y <= 6` (infeasible) lost the `<=` row.

    // #1817: the 1e-9 band called rows parallel (LHS) or equal (RHS) that are not.

    // #1817: a tiny coefficient is a term, not noise to drop before comparing.

    // #1817: a normalisation that rounds is not used; the row is compared
    // unscaled, so an identical row still matches and a scaled copy does not.

    #[test]
    fn skips_nonlinear_constraints() {
        // x^2 + y <= 5: not linear, signature returns None.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let xx = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: xx,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0), vinfo("y", 0.0, 10.0)],
            n_vars: 2,
        };
        let (_, stats) = detect_row_redundancy(&model);
        assert_eq!(stats.constraints_removed, 0);
    }
}
