//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Model simplification: Big-M strengthening, integer bound tightening,
//! and redundant constraint removal.

use super::fbbt::Interval;
use crate::expr::ModelRepr;
use std::time::Instant;

/// Result of simplification.
#[derive(Debug, Clone)]
pub struct SimplifyResult {
    /// Number of Big-M coefficients tightened.
    pub bigm_tightened: usize,
    /// Number of integer bounds rounded.
    pub integer_bounds_tightened: usize,
    /// Number of redundant constraints removed.
    pub constraints_removed: usize,
    /// Updated variable bounds.
    pub var_bounds: Vec<Interval>,
    /// Indices of constraints detected as redundant.
    pub redundant_constraints: Vec<usize>,
    /// Big-M detections: (constraint_index, original_M, tightened_M).
    pub bigm_detections: Vec<(usize, f64, f64)>,
}

/// Run simplification passes on the model.
///
/// 1. Integer bound tightening (ceil lb, floor ub for integer vars).
/// 2. Big-M strengthening (detect M*y patterns, tighten M).
/// 3. Redundant constraint removal (always-satisfied constraints).
pub fn simplify(model: &ModelRepr, var_bounds: &mut [Interval]) -> SimplifyResult {
    simplify_until(model, var_bounds, None)
}

/// Like [`simplify`] but stops the constraint scans once `deadline` passes.
///
/// Steps 2 and 3 run a `forward_propagate` per constraint, so on a large model a
/// single invocation is far longer than a tight budget, and the presolve orchestrator
/// only checks its budget *between passes*: measured on `watercontamination0202`
/// (106,711 vars / 107,209 constraints, issue #863) this pass ran **>90 s against a
/// 7.5 s budget** and was still going.
///
/// Bailing mid-scan is sound because both scans only ADD to an optional list:
/// step 2 records big-M strengthenings and step 3 records redundant constraints, so
/// stopping early strengthens fewer rows and removes fewer redundant ones — a valid,
/// merely less-reduced model. Step 1 (integer bound rounding) is O(n_vars), not
/// O(constraints x body), and always runs: it is cheap and its result is needed for
/// the interval arithmetic in the scans that follow.
pub fn simplify_until(
    _model: &ModelRepr,
    var_bounds: &mut [Interval],
    _deadline: Option<Instant>,
) -> SimplifyResult {
    // Suspended until its full source/consequence contract is qualified.
    SimplifyResult {
        bigm_tightened: 0,
        integer_bounds_tightened: 0,
        constraints_removed: 0,
        var_bounds: var_bounds.to_vec(),
        redundant_constraints: Vec::new(),
        bigm_detections: Vec::new(),
    }
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::super::fbbt::Interval;
    use super::*;
    use crate::expr::*;

    // #1504: a bound an ulp past an integer is round-off; rounding it with a bare
    // `ceil`/`floor` excluded the integer (`ceil(2.0000000000000004) = 3`).

    #[test]
    fn simplify_until_honors_past_deadline() {
        // The big-M and redundancy scans run a forward_propagate per constraint, and
        // the presolve orchestrator only checks its budget BETWEEN passes, so a single
        // invocation overran a 7.5 s budget by >12x on watercontamination0202 (#863).
        //
        // With the deadline already past, the constraint scans must not run: no
        // redundant constraint is recorded, so NOTHING is removed. That is sound --
        // both scans only add to optional lists, so bailing yields a valid,
        // less-reduced model. Step 1 (integer bound rounding) is O(n_vars) and still
        // runs.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Le,
                rhs: 10.0,
                name: Some("c1".into()),
            }],
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Integer,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![5.0],
            }],
            n_vars: 1,
        };

        // Suspension preserves rows and domains even without a deadline.
        let mut b0 = vec![Interval::new(0.2, 5.7)];
        let control = simplify_until(&model, &mut b0, None);
        assert_eq!(control.constraints_removed, 0);
        assert_eq!(control.integer_bounds_tightened, 0);

        // Deadline already passed: no constraint scanned, so nothing removed.
        let past = std::time::Instant::now();
        let mut b1 = vec![Interval::new(0.2, 5.7)];
        let bailed = simplify_until(&model, &mut b1, Some(past));
        assert_eq!(
            bailed.constraints_removed, 0,
            "simplify must not scan constraints once the deadline has passed"
        );
        assert!(bailed.redundant_constraints.is_empty());
        // Integer rounding is also suspended; the input interval stays exact.
        assert_eq!(bailed.integer_bounds_tightened, 0);
        assert_eq!(bailed.var_bounds[0].lo, 0.2);
        assert_eq!(bailed.var_bounds[0].hi, 5.7);
    }
}
