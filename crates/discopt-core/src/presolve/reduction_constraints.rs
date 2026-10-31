//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Reduction-constraint detection in sparse polynomials (D3 of #53).
//!
//! Detects polynomial constraints whose structure forces variables to
//! specific values. The canonical pattern is a sum-of-squares (or
//! sum-of-even-powers) bounded above by a non-positive value:
//!
//! ```text
//! Σᵢ cᵢ · ∏ⱼ xⱼ^(2 kⱼ)   ≤   r    with cᵢ > 0 and r ≤ 0
//! ```
//!
//! Each monomial in the sum is non-negative on the entire real line
//! (every factor has an even exponent and the coefficient is positive),
//! so the only way the inequality holds is if every monomial equals
//! zero. That in turn forces every variable that appears in any
//! monomial to equal zero. The constraint then becomes redundant.
//!
//! The same logic handles `body = r` with `r ≤ 0` (forces zero), and
//! flags infeasibility when `body ≤ r` with `r < 0` strictly (a sum of
//! non-negatives cannot be strictly negative).
//!
//! ## References
//!
//! Smith & Pantelides (1999), *A symbolic reformulation/spatial branch-
//! and-bound algorithm for the global optimisation of nonconvex MINLPs*,
//! Comput. Chem. Eng. 23(4-5).
//! Chachuat, MC++ documentation — implicit equality detection.
//!
//! ## Dependencies
//!
//! Shares the polynomial-detection machinery with D2
//! (`reformulate_polynomial`); operates on the same ``try_polynomial``
//! decomposition, so the cost is a single arena walk per constraint
//! plus a constant amount of arithmetic.

use super::fbbt::Interval;
use crate::expr::ModelRepr;

/// Per-pass accounting + side-effects of a reduction-constraint sweep.
#[derive(Debug, Clone, Default)]
pub struct ReductionStats {
    /// Number of constraints scanned.
    pub constraints_examined: usize,
    /// Endpoint updates that strictly tightened a variable bound.
    pub bounds_tightened: usize,
    /// Variable block indices fixed to {0}.
    pub vars_fixed_to_zero: Vec<usize>,
    /// Constraint indices that became redundant after fixing.
    pub constraints_made_redundant: Vec<usize>,
    /// True iff the structural analysis proved infeasibility.
    pub infeasible: bool,
}

/// Detect reduction constraints and tighten ``bounds`` accordingly.
///
/// Mutates ``bounds`` in place (intersecting with `[0, 0]` for any
/// variable forced to zero). Does NOT remove the redundant constraints
/// from the model — that is the orchestrator/redundancy pass's job;
/// here we only record their indices so the redundancy pass can drop
/// them on the next sweep.
pub fn detect_reduction_constraints(
    _model: &ModelRepr,
    _bounds: &mut [Interval],
) -> ReductionStats {
    // Suspended until its full source/consequence contract is qualified.
    ReductionStats::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    fn make_var(arena: &mut ExprArena, name: &str, idx: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.into(),
            index: idx,
            size: 1,
            shape: vec![],
        })
    }

    fn varinfo(name: &str, lo: f64, hi: f64) -> VarInfo {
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

    fn x_squared(arena: &mut ExprArena, x: ExprId) -> ExprId {
        let two = arena.add(ExprNode::Constant(2.0));
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: x,
            right: two,
        })
    }

    #[test]
    fn skips_non_sos_polynomials() {
        // x^2 + y ≤ 0 — y has odd exponent, not a sum of non-negatives.
        let mut arena = ExprArena::new();
        let x = make_var(&mut arena, "x", 0);
        let y = make_var(&mut arena, "y", 1);
        let xsq = x_squared(&mut arena, x);
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: xsq,
            right: y,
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
            variables: vec![varinfo("x", -2.0, 2.0), varinfo("y", -2.0, 2.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(-2.0, 2.0), Interval::new(-2.0, 2.0)];
        let stats = detect_reduction_constraints(&model, &mut bounds);
        assert!(!stats.infeasible);
        assert!(stats.vars_fixed_to_zero.is_empty());
        assert!(stats.constraints_made_redundant.is_empty());
    }

    #[test]
    fn skips_when_target_is_strictly_positive() {
        // x^2 ≤ 4 — feasible, no forcing.
        let mut arena = ExprArena::new();
        let x = make_var(&mut arena, "x", 0);
        let body = x_squared(&mut arena, x);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 4.0,
                name: None,
            }],
            variables: vec![varinfo("x", -3.0, 3.0)],
            n_vars: 1,
        };
        let mut bounds = vec![Interval::new(-3.0, 3.0)];
        let stats = detect_reduction_constraints(&model, &mut bounds);
        assert!(stats.vars_fixed_to_zero.is_empty());
        assert!(stats.constraints_made_redundant.is_empty());
    }
}
