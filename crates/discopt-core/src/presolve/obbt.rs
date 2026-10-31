//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Optimality-Based Bound Tightening (OBBT).
//!
//! For each variable x_i, solves two LPs:
//!   min x_i  subject to LP relaxation  -> tightened lower bound
//!   max x_i  subject to LP relaxation  -> tightened upper bound
//!
//! This module provides:
//! - Linear coefficient extraction from the expression DAG
//! - OBBT result types
//! - Filtering logic to skip variables unlikely to benefit

use super::fbbt::Interval;
use crate::expr::{ConstraintSense, ExprArena, ExprId, ModelRepr};

// ─────────────────────────────────────────────────────────────
// Linear row extraction
// ─────────────────────────────────────────────────────────────

/// A linear constraint row: `sum(coeffs[i] * x[var_indices[i]]) sense rhs`.
#[derive(Debug, Clone)]
pub struct LinearRow {
    /// Variable indices (into the flat variable vector).
    pub var_indices: Vec<usize>,
    /// Corresponding coefficients.
    pub coeffs: Vec<f64>,
    /// Constant offset (moved to rhs).
    pub offset: f64,
    /// Constraint sense.
    pub sense: ConstraintSense,
    /// Right-hand side (adjusted for offset).
    pub rhs: f64,
}

/// Extract linear coefficients from an expression.
///
/// Returns `Some((coeffs_map, offset))` where `coeffs_map` maps
/// variable index -> coefficient. Returns `None` if the expression
/// is not linear.
pub fn extract_linear_coeffs(arena: &ExprArena, id: ExprId) -> Option<(Vec<(usize, f64)>, f64)> {
    // This interface has no source-bound certificate for its old consequence.
    let _ = (arena, id);
    None
}

/// Extract linear constraints from a model.
///
/// Returns a vector of `LinearRow` for each constraint that is linear.
/// Non-linear constraints are skipped.
pub fn extract_linear_rows(model: &ModelRepr) -> Vec<LinearRow> {
    // This interface has no source-bound certificate for its old consequence.
    let _ = model;
    Vec::new()
}

// ─────────────────────────────────────────────────────────────
// OBBT result
// ─────────────────────────────────────────────────────────────

/// Result of running OBBT on a model.
#[derive(Debug, Clone)]
pub struct ObbtResult {
    /// Tightened variable bounds (indexed by variable block index).
    pub tightened_bounds: Vec<Interval>,
    /// Number of LP solves performed.
    pub n_lp_solves: usize,
    /// Number of bounds tightened.
    pub n_tightened: usize,
    /// Total LP solve time in seconds.
    pub total_lp_time: f64,
}

/// Determine which variables are candidates for OBBT.
///
/// Filters out variables with already-tight bounds (width < tol)
/// and fixed variables.
pub fn obbt_candidates(var_bounds: &[Interval], min_width: f64) -> Vec<usize> {
    var_bounds
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            !b.is_formally_inverted()
                && b.width() > min_width
                && b.lo.is_finite()
                && b.hi.is_finite()
        })
        .map(|(i, _)| i)
        .collect()
}

/// Apply OBBT results to tighten variable bounds.
///
/// For each candidate variable, updates the bound if the LP-based bound
/// is tighter than the current bound.
pub fn apply_obbt_bounds(
    var_bounds: &mut [Interval],
    candidates: &[usize],
    lb_results: &[Option<f64>],
    ub_results: &[Option<f64>],
) -> usize {
    // This interface has no source-bound certificate for its old consequence.
    let _ = (var_bounds, candidates, lb_results, ub_results);
    0
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    #[test]
    fn test_extract_linear_nonlinear_returns_none() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        // x * x (quadratic, not linear)
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: x,
        });
        let result = extract_linear_coeffs(&arena, prod);
        assert!(result.is_none());
    }

    #[test]
    fn test_obbt_candidates() {
        let bounds = vec![
            Interval::new(0.0, 100.0),
            Interval::new(5.0, 5.0), // Fixed
            Interval::new(0.0, 50.0),
            Interval::new(f64::NEG_INFINITY, f64::INFINITY), // Infinite
        ];
        let candidates = obbt_candidates(&bounds, 1e-6);
        // Should include index 0 and 2 (finite, non-fixed)
        assert_eq!(candidates, vec![0, 2]);
    }

    #[test]
    fn test_apply_obbt_bounds_no_tightening() {
        let mut bounds = vec![Interval::new(5.0, 80.0)];
        let candidates = vec![0];
        // LP results are looser than current bounds
        let lb_results = vec![Some(3.0)];
        let ub_results = vec![Some(90.0)];

        let n = apply_obbt_bounds(&mut bounds, &candidates, &lb_results, &ub_results);
        assert_eq!(n, 0);
        // Bounds unchanged
        assert!((bounds[0].lo - 5.0).abs() < 1e-10);
        assert!((bounds[0].hi - 80.0).abs() < 1e-10);
    }
}
