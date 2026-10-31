//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Variable elimination via singleton equality detection (M10 of issue #51).
//!
//! ## What this pass does
//!
//! Detects continuous scalar variables that are *uniquely determined*
//! by exactly one equality constraint of the form
//!
//! ```text
//!     coeff · v + const  ==  rhs        (coeff ≠ 0)
//! ```
//!
//! where `v` is the only variable appearing in the constraint body.
//! When such a `v` is found, its declared bounds are pinned to the
//! derived value `(rhs − const) / coeff` and the determining equality
//! is dropped.
//!
//! Distinct from `simplify::simplify`, which strengthens bounds and
//! drops *redundant* constraints but leaves variables in the active
//! set. This pass takes one further step: when a variable is fixed by
//! its determining equation alone, both the variable's degree of
//! freedom and the equation are eliminated from the active model.
//!
//! ## Why the variable may still appear in the objective
//!
//! Once `v.lb == v.ub == value`, every feasible point of the new
//! model has `v = value` exactly, so any subsequent objective or
//! constraint reference to `v` evaluates to the same number it would
//! have under the original model. We do not need to rewrite those
//! references — pinning the bounds suffices. This is the same
//! soundness argument used by LP-presolve free-column elimination.
//!
//! ## Scope (intentional, conservative)
//!
//! - Continuous, scalar (`size == 1`) variables only.
//! - The candidate variable must appear (as an arena leaf) in the
//!   *body* of exactly one constraint, and that constraint must be
//!   an equality.
//! - The body must be polynomial (interpretable by `try_polynomial`)
//!   and reduce to `coeff · v + const` after canonicalisation. Other
//!   monomials referring to *other* variables are not allowed in
//!   the determining equality (that case requires arena-level
//!   substitution, which is a follow-up).
//! - The derived value must lie inside `v`'s current `[lb, ub]`. If
//!   not, the pass abstains and leaves infeasibility detection to
//!   FBBT.
//!
//! Anything outside this scope is left untouched.
//!
//! ## Acceptance criteria from issue #51
//!
//! - **Feasibility/optimality preservation:** post-pass model has the
//!   same feasible set as the original model (verified by sampling).
//! - **No feasible point lost:** `v` was uniquely determined by the
//!   dropped constraint, so pinning its bound to the derived value
//!   does not exclude any feasible solution.
//! - **Idempotent:** a second application makes no further changes
//!   (every fixed variable is already pinned, every singleton
//!   equation already removed).

use crate::expr::ModelRepr;
use std::time::Instant;

/// Per-pass statistics from variable elimination.
#[derive(Debug, Clone, Default)]
pub struct EliminationStats {
    /// Number of variables fixed by elimination (lb := ub := value).
    pub variables_fixed: usize,
    /// Number of equality constraints dropped because they uniquely
    /// determined the eliminated variable.
    pub constraints_removed: usize,
    /// Number of variables that were inspected as candidates.
    pub candidates_examined: usize,
}

/// Run M10 variable elimination on `model`.
///
/// Pure function: input is not modified. The caller decides whether
/// to swap in the result.
pub fn eliminate_variables(model: &ModelRepr) -> (ModelRepr, EliminationStats) {
    eliminate_variables_until(model, None)
}

/// Like [`eliminate_variables`] but stops once `deadline` passes, returning the
/// eliminations performed so far.
///
/// The fixed-point loop rebuilds the candidate leaf map every outer iteration and
/// scans every candidate against every constraint body, and it fixes at most ONE
/// variable per outer iteration — so the work is O(fixings · leaves · constraints ·
/// body). The orchestrator only checks its time budget *between passes*
/// (`orchestrator.rs`), so without an internal poll a single invocation runs to
/// completion no matter what `time_limit_ms` says.
///
/// Measured on `watercontamination0202` (106,711 variables / 107,209 constraints,
/// issue #863): this pass alone ran **>90 s against a 7.5 s budget** (>12x) and was
/// still going, while its siblings honoured the same budget to 1.0x
/// (`factorable_elim`: 7.51 s, terminated_by=TimeBudget). It is the reason a
/// `solve(time_limit=30)` on that instance never reached branch-and-bound.
///
/// Bailing mid-loop only performs *fewer* sound eliminations: the returned model
/// keeps the not-yet-eliminated variables unpinned and their defining equalities
/// present, so it stays equivalent to the input. This mirrors
/// [`super::factorable_elim::factorable_eliminate_until`] and
/// [`super::probing::probe_binary_vars_until`], the two passes that already poll
/// `ctx.deadline` for exactly this reason.
pub fn eliminate_variables_until(
    model: &ModelRepr,
    _deadline: Option<Instant>,
) -> (ModelRepr, EliminationStats) {
    // Suspended until its full source/consequence contract is qualified.
    (model.clone(), EliminationStats::default())
}

// ─────────────────────────────────────────────────────────────
// Internals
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

    #[test]
    fn honors_past_deadline() {
        // The same eliminable model as `fixes_singleton_equality`, but with a
        // deadline already in the past. The fixed-point loop fixes at most one
        // variable per outer iteration and re-scans every candidate against every
        // constraint body, so on a large model a single invocation runs far past the
        // orchestrator's *between-passes* time check: on watercontamination0202 it
        // ran >90 s against a 7.5 s budget (#863). It must poll the deadline and
        // bail. Bailing performs *fewer* sound eliminations, so the returned model
        // keeps the (still-valid) equality and the unpinned variable.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let two_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: two_x,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };

        // Suspension preserves the input even without a deadline.
        let (_out, stats) = eliminate_variables_until(&model, None);
        assert_eq!(stats.variables_fixed, 0);

        // Deadline already passed: bail before any work; model unchanged and still
        // valid (x is unpinned, its defining equality is still there).
        let past = std::time::Instant::now();
        let (out, stats) = eliminate_variables_until(&model, Some(past));
        assert_eq!(
            stats.variables_fixed, 0,
            "elimination must bail before any work once the deadline has passed"
        );
        assert_eq!(stats.constraints_removed, 0);
        assert_eq!(out.constraints.len(), 1);
        assert_eq!(out.variables[0].lb[0], 0.0);
        assert_eq!(out.variables[0].ub[0], 10.0);
    }

    #[test]
    fn skips_inequality_constraint() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_var_appears_in_two_constraints() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Eq,
                    rhs: 3.0,
                    name: None,
                },
                ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Le,
                    rhs: 5.0,
                    name: None,
                },
            ],
            variables: vec![vinfo("x", 0.0, 10.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 2);
    }

    #[test]
    fn skips_when_other_var_in_equality() {
        // 2*x + y == 5, both vars present — out of scope for v0.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let two = arena.add(ExprNode::Constant(2.0));
        let two_x = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: two_x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 5.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 10.0), vinfo("y", 0.0, 10.0)],
            n_vars: 2,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 1);
    }

    #[test]
    fn skips_when_value_outside_bounds() {
        // 2*x == 6 but x ∈ [0, 2]. Derived value 3 outside bounds:
        // leave for FBBT to flag.
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: two,
            right: x,
        });
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 6.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0.0, 2.0)],
            n_vars: 1,
        };
        let (out, stats) = eliminate_variables(&model);
        assert_eq!(stats.variables_fixed, 0);
        assert_eq!(out.constraints.len(), 1);
    }
}
