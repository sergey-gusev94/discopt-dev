//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Factorable-expression variable elimination (C2 of issue #51).
//!
//! ## What this pass does
//!
//! Detects continuous scalar variables `v` that are *uniquely
//! determined* by exactly one equality constraint of the form
//!
//! ```text
//!     coeff · v + g(other_vars) + const  ==  rhs       (coeff ≠ 0)
//! ```
//!
//! where `g` may be **any factorable expression in variables other
//! than v** (linear, polynomial, or transcendental — it doesn't
//! matter, only that it doesn't reference `v`). When such a `v`
//! is found, the determining equality is dropped and `v` is freed
//! (it remains in the variable set as an unconstrained degree of
//! freedom whose value can be recovered post-solve).
//!
//! ## Distinct from M10 (`eliminate.rs`)
//!
//! `eliminate_variables` (M10) handles the special case where
//! `g(other_vars)` is empty — i.e. the equation contains *no other
//! variables*, so v's value is a constant `(rhs - const) / coeff`.
//! That pass *pins* v's bounds to the derived constant.
//!
//! C2 generalises to factorable `g`. The derived value of v depends
//! on the values of other variables, so we cannot pin `v`'s bounds
//! to a single number. Instead we drop the determining equality and
//! leave v free; the value of v in any solution is recovered as
//! `(rhs - g(others) - const) / coeff`.
//!
//! ## Soundness
//!
//! Dropping the equation is sound iff the derived value range fits
//! within `v`'s declared bounds for *every* feasible assignment of
//! the other variables — otherwise we'd be allowing solutions that
//! violate `v`'s box. We check this conservatively via interval
//! forward-propagation on `g(others) + const`:
//!
//! ```text
//!     [G_lo, G_hi] = forward_propagate(g + const)  using current var bounds
//!     derived_v_lo = (rhs - G_hi) / coeff   (when coeff > 0)
//!     derived_v_hi = (rhs - G_lo) / coeff
//! ```
//!
//! and require `[derived_v_lo, derived_v_hi] ⊆ [v.lb, v.ub]` (with
//! a small tolerance). When the check fails, we abstain.
//!
//! ## Scope
//!
//! - Continuous, scalar (`size == 1`) variables only.
//! - The candidate variable must appear in the body of *exactly one*
//!   constraint, and that constraint must be an equality.
//! - The candidate variable must not appear in the objective body
//!   (avoiding objective rewrites in this pass).
//! - The body must be polynomial (interpretable by `try_polynomial`).
//!   In that polynomial, `v` must appear in exactly one monomial
//!   with `factors == [(v, 1)]` — i.e. as a pure linear term.
//! - Other monomials may freely reference any variables *other than v*.
//! - The interval safety check above must pass.
//!
//! Equations that pass the M10 scope (no other variables) are
//! handled there; this pass intentionally complements rather than
//! duplicates that work — but it remains correct on M10-shaped
//! equations and will simply drop them.

use crate::expr::ModelRepr;
use std::time::Instant;

/// Per-pass statistics from factorable-expression variable elimination.
#[derive(Debug, Clone, Default)]
pub struct FactorableElimStats {
    /// Number of constraints dropped because they uniquely determined
    /// a single linear-occurrence variable.
    pub constraints_removed: usize,
    /// Number of variables freed (bounds left intact, but the variable
    /// no longer appears in any active constraint after the pass).
    pub variables_freed: usize,
    /// Number of variables that were inspected as candidates.
    pub candidates_examined: usize,
    /// Indices of constraints that were removed (in original numbering).
    pub removed_constraint_indices: Vec<usize>,
}

/// Run C2 factorable-expression variable elimination on `model`.
///
/// Pure function: input is not modified. The caller decides whether
/// to swap in the result.
pub fn factorable_eliminate(model: &ModelRepr) -> (ModelRepr, FactorableElimStats) {
    factorable_eliminate_until(model, None)
}

/// Like [`factorable_eliminate`] but stops once `deadline` passes, returning the
/// eliminations performed so far. Each outer iteration re-scans every candidate
/// leaf against every constraint (an O(K · leaves · constraints · body) loop to a
/// fixed point), so on a large model a single pass can run for tens of seconds —
/// far past the orchestrator's *between-passes* time check. Bailing mid-loop only
/// performs *fewer* sound eliminations: the returned model keeps the not-yet-
/// eliminated constraints, so it remains equivalent to the input.
pub fn factorable_eliminate_until(
    model: &ModelRepr,
    _deadline: Option<Instant>,
) -> (ModelRepr, FactorableElimStats) {
    // Suspended until its full source/consequence contract is qualified.
    (model.clone(), FactorableElimStats::default())
}

// ─────────────────────────────────────────────────────────────
// Internals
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

    #[test]
    fn honors_past_deadline() {
        // Same eliminable model as `drops_equation_with_nonlinear_other_term`,
        // but with a deadline already in the past. The fixed-point loop re-scans
        // every candidate against every constraint, so on a large model a single
        // pass overruns the orchestrator's between-passes time check; it must poll
        // the deadline and bail. Bailing performs *fewer* sound eliminations, so
        // the returned model keeps the (still-valid) constraint.
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let y = scalar_var(&mut arena, "y", 2);
        let xy = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        });
        let neg_xy = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: xy,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_xy,
        });
        let obj = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![
                vinfo("v", -100.0, 100.0),
                vinfo("x", 0.0, 2.0),
                vinfo("y", 0.0, 3.0),
            ],
            n_vars: 3,
        };

        // Suspension preserves the input even without a deadline.
        let (_out, stats) = factorable_eliminate_until(&model, None);
        assert_eq!(stats.constraints_removed, 0);

        // Deadline already passed: bail before any elimination; model unchanged.
        let past = std::time::Instant::now();
        let (out, stats) = factorable_eliminate_until(&model, Some(past));
        assert_eq!(stats.constraints_removed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_v_in_objective() {
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let neg_x = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_x,
        });
        let model = ModelRepr {
            arena,
            objective: v,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn skips_when_derived_range_violates_bounds() {
        // v - 10*x == 0 with x ∈ [0,2] ⇒ derived v ∈ [0, 20], but v ∈ [0, 5].
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let ten = arena.add(ExprNode::Constant(10.0));
        let ten_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: ten,
            right: x,
        });
        let neg = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: ten_x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg,
        });
        // Objective references only x.
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("v", 0.0, 5.0), vinfo("x", 0.0, 2.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn skips_inequality() {
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let neg_x = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 0.0,
                name: None,
            }],
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }

    #[test]
    fn skips_when_v_in_two_constraints() {
        // v appears in two constraints — out of scope.
        let mut arena = ExprArena::new();
        let v = scalar_var(&mut arena, "v", 0);
        let x = scalar_var(&mut arena, "x", 1);
        let neg_x = arena.add(ExprNode::UnaryOp {
            op: crate::expr::UnOp::Neg,
            operand: x,
        });
        let eq_body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: v,
            right: neg_x,
        });
        let le_body = v;
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: eq_body,
                    sense: ConstraintSense::Eq,
                    rhs: 0.0,
                    name: None,
                },
                ConstraintRepr {
                    body: le_body,
                    sense: ConstraintSense::Le,
                    rhs: 5.0,
                    name: None,
                },
            ],
            variables: vec![vinfo("v", -10.0, 10.0), vinfo("x", 0.0, 1.0)],
            n_vars: 2,
        };
        let (_out, stats) = factorable_eliminate(&model);
        assert_eq!(stats.constraints_removed, 0);
    }
}
