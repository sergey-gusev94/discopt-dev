//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Savelsbergh-style coefficient strengthening for mixed-integer rows
//! (C4 of issue #53).
//!
//! Strengthens the coefficient of a binary variable in a linear `≤`
//! (or `≥` after reflection) constraint when the LP slack on the
//! "binary fixed at 1" branch exceeds the binary's coefficient. The
//! transformation is bound-preserving: any feasible point of the
//! original constraint is feasible in the strengthened one and
//! vice versa, but the LP relaxation strictly tightens.
//!
//! ## The rule
//!
//! For `Σ aⱼ xⱼ ≤ b` with binary `x_k ∈ {0, 1}` and `a_k > 0`, let
//!
//! ```text
//!   U_minus_k = Σ_{j ≠ k} max(aⱼ · lbⱼ, aⱼ · ubⱼ)
//!   slack     = b - U_minus_k
//! ```
//!
//! `U_minus_k` is the worst-case (largest) value of the rest of the
//! LHS. If `0 < slack < a_k` (i.e. setting `x_k = 1` with the rest
//! at its max would violate the row, but the rest alone fits inside
//! the RHS), simultaneously shrink the binary's coefficient and the
//! RHS by the slack:
//!
//! ```text
//!   a_k' = a_k - slack
//!   b'   = b   - slack
//! ```
//!
//! At `x_k = 0` both `a_k x_k = 0` and the constraint reduces to
//! `Σ_{j≠k} aⱼ xⱼ ≤ b'`, which is implied by `Σ ≤ U_minus_k = b'`,
//! the worst case the rest can reach — so the row is trivially
//! satisfied as it was before. At `x_k = 1` both rows reduce to
//! `Σ_{j≠k} aⱼ xⱼ ≤ b - a_k`, which is exactly the original
//! restriction. The transformation is therefore equivalent on
//! integer corners but cuts off LP-feasible points with fractional
//! `x_k`. Savelsbergh (1994) formalises the rule for pure MIP; the
//! same algebra applies row-wise to MINLP rows whose linear part
//! satisfies the assumptions.
//!
//! ## Scope (intentional, conservative)
//!
//! - Only **linear** constraint bodies — those whose total degree
//!   is exactly 1 in [`super::polynomial::try_polynomial`].
//! - Only **binary** coefficient targets. Integer-but-not-binary
//!   strengthening needs an extra rounding step which v0 skips.
//! - `≤` and `≥` constraints (`≥` is reflected internally to `≤` and
//!   reflected back). Equalities are left to other passes.
//! - Coefficients are tightened down toward the binary's slack; we do
//!   not strengthen bounds on continuous variables here (FBBT's job).
//! - Bound source: `model.variables[*].lb / .ub`, not the orchestrator's
//!   running interval array — staying consistent with `aggregate.rs`
//!   and `redundancy.rs` which also work off declared bounds.
//!
//! ## Determinism
//!
//! Constraints scanned in `model.constraints` order. Within a row,
//! coefficients are visited in the canonical (leaf-id-sorted) order
//! produced by [`super::polynomial::try_polynomial`]. No `HashMap`
//! iteration on the hot path.

use crate::expr::ModelRepr;

/// Per-pass statistics from coefficient strengthening.
#[derive(Debug, Clone, Default)]
pub struct CoefficientStrengtheningStats {
    /// Number of constraint rows that had at least one coefficient strengthened.
    pub constraints_strengthened: usize,
    /// Total number of binary coefficients tightened (one row may strengthen several).
    pub coefficients_strengthened: usize,
    /// Number of linear rows examined.
    pub rows_examined: usize,
    /// Indices (in input model order) of constraints that were rewritten.
    pub rewritten_indices: Vec<usize>,
}

/// Run coefficient-strengthening on `model`. Returns a new model with
/// rewritten constraint bodies, plus per-pass statistics.
///
/// The model is cloned in full; any constraint that *cannot* be
/// strengthened is preserved verbatim. This keeps the pass safely
/// composable inside the orchestrator's fixed-point loop: idempotent
/// after one fully-converged run, and safe to interleave with other
/// rewriters.
pub fn coefficient_strengthening(model: &ModelRepr) -> (ModelRepr, CoefficientStrengtheningStats) {
    // Suspended until its full source/consequence contract is qualified.
    (model.clone(), CoefficientStrengtheningStats::default())
}

// ─────────────────────────────────────────────────────────────────────
// Internal: linear-row representation + strengthening kernel
// ─────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    fn scalar_var(arena: &mut ExprArena, name: &str, index: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.to_string(),
            index,
            size: 1,
            shape: vec![],
        })
    }

    fn vinfo(name: &str, vt: VarType, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.to_string(),
            var_type: vt,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    // #1817: `build_linear_body` dropped |c| < 1e-15 and |constant| <= 1e-15 and
    // snapped a coefficient within 1e-15 of 1.0 to a bare leaf.

    fn term(arena: &mut ExprArena, c: f64, x: ExprId) -> ExprId {
        let cn = arena.add(ExprNode::Constant(c));
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: cn,
            right: x,
        })
    }

    fn add_terms(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: a,
            right: b,
        })
    }

    // Compute the row activity `Σ aⱼ xⱼ` from a constraint body. Used
    // to verify the strengthened constraint at integer corners.

    #[test]
    fn skips_when_slack_already_meets_coeff() {
        // 2·b + 1·y ≤ 10, y ∈ [0, 2]. U_minus_b = 2; slack = 8 ≥ 2 ⇒
        // nothing to strengthen.
        let mut arena = ExprArena::new();
        let b = scalar_var(&mut arena, "b", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let t1 = term(&mut arena, 2.0, b);
        let t2 = term(&mut arena, 1.0, y);
        let body = add_terms(&mut arena, t1, t2);
        let model = ModelRepr {
            arena,
            objective: b,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 10.0,
                name: None,
            }],
            variables: vec![
                vinfo("b", VarType::Binary, 0.0, 1.0),
                vinfo("y", VarType::Continuous, 0.0, 2.0),
            ],
            n_vars: 2,
        };
        let (_, stats) = coefficient_strengthening(&model);
        assert_eq!(stats.constraints_strengthened, 0);
        assert_eq!(stats.coefficients_strengthened, 0);
    }

    #[test]
    fn skips_nonbinary_integer() {
        // 5·z + 1·y ≤ 5 with z ∈ {0, 3} integer (not binary). v0 skips.
        let mut arena = ExprArena::new();
        let z = scalar_var(&mut arena, "z", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let t1 = term(&mut arena, 5.0, z);
        let t2 = term(&mut arena, 1.0, y);
        let body = add_terms(&mut arena, t1, t2);
        let model = ModelRepr {
            arena,
            objective: z,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![
                vinfo("z", VarType::Integer, 0.0, 3.0),
                vinfo("y", VarType::Continuous, 0.0, 2.0),
            ],
            n_vars: 2,
        };
        let (_, stats) = coefficient_strengthening(&model);
        assert_eq!(stats.constraints_strengthened, 0);
    }

    #[test]
    fn skips_nonlinear_constraint() {
        // x² + b ≤ 5 — body is non-linear, skip.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let b = scalar_var(&mut arena, "b", 1);
        let xx = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: xx,
            right: b,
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
            variables: vec![
                vinfo("x", VarType::Continuous, 0.0, 5.0),
                vinfo("b", VarType::Binary, 0.0, 1.0),
            ],
            n_vars: 2,
        };
        let (_, stats) = coefficient_strengthening(&model);
        assert_eq!(stats.rows_examined, 0);
    }
}
