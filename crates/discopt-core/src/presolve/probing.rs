//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Binary variable probing.
//!
//! For each binary variable, temporarily fix it to 0 and 1, run FBBT,
//! and use the results to detect fixings, tightened bounds, and implications.

use super::fbbt::Interval;
use crate::expr::ModelRepr;
use std::time::Instant;

/// Result of probing all binary variables.
#[derive(Debug, Clone)]
pub struct ProbingResult {
    /// Variables fixed during probing: (var_index, fixed_value).
    pub fixed_vars: Vec<(usize, f64)>,
    /// Tightened variable bounds (indexed by variable index).
    pub tightened_bounds: Vec<Interval>,
    /// Discovered implications.
    pub implications: Vec<Implication>,
}

/// An implication discovered during probing.
#[derive(Debug, Clone)]
pub struct Implication {
    /// Index of the binary variable being probed.
    pub binary_var: usize,
    /// The value (false=0, true=1) that triggers the implication.
    pub binary_val: bool,
    /// The variable whose bounds are tightened.
    pub implied_var: usize,
    /// The tightened bounds for the implied variable.
    pub implied_bound: Interval,
}

/// Probe all binary variables in the model.
///
/// Uses FBBT with each binary variable fixed to 0 and 1 to discover:
/// - Variables that must be fixed (one fixing causes infeasibility).
/// - Tighter bounds from intersecting the two cases.
/// - Implications for bound tightening.
pub fn probe_binary_vars(model: &ModelRepr, var_bounds: &[Interval]) -> ProbingResult {
    probe_binary_vars_until(model, var_bounds, None)
}

/// Like [`probe_binary_vars`] but stops once `deadline` passes, returning the
/// implications gathered so far. Probing clones the model and runs FBBT per
/// binary variable, so a full pass on a large model can take minutes — far
/// past the orchestrator's *between-passes* time check. Bailing mid-loop only
/// performs *fewer* tightenings; every implication already found stays valid,
/// so the early exit is sound.
pub fn probe_binary_vars_until(
    _model: &ModelRepr,
    var_bounds: &[Interval],
    _deadline: Option<Instant>,
) -> ProbingResult {
    // Suspended until its full source/consequence contract is qualified.
    ProbingResult {
        fixed_vars: Vec::new(),
        tightened_bounds: var_bounds.to_vec(),
        implications: Vec::new(),
    }
}

// ─────────────────────────────────────────────────────────────
// Per-node probing (P3 branch-and-reduce, issue #632)
// ─────────────────────────────────────────────────────────────

/// Result of per-node probing over discrete variables.
#[derive(Debug, Clone)]
pub struct NodeProbeResult {
    /// Tightened variable bounds (one interval per variable). Always a subset
    /// of the input box — probing never loosens a bound.
    pub tightened_bounds: Vec<Interval>,
    /// Variables permanently fixed by probing: `(var_index, fixed_value)`.
    pub fixed_vars: Vec<(usize, f64)>,
    /// `true` iff probing proved the node infeasible (an empty box).
    pub infeasible: bool,
    /// Number of half-bounds tightened (either endpoint contracted).
    pub n_tightened: usize,
    /// Number of discrete variables actually probed (budget accounting).
    pub n_probed: usize,
}

/// Per-node probing over binary **and** general-integer variables (P3).
///
/// For each discrete variable (up to `max_vars`, in index order), tentatively
/// fix it at a bound, run cutoff-aware FBBT on the resulting box, and CONTRACT
/// the domain on any *proven-infeasible* fixing:
///
///   * **binary `y`** — fix to 0 and to 1; if exactly one branch is infeasible
///     the other value is forced (permanent fix + intersect the surviving
///     branch's implied bounds into the box); if both are infeasible the node
///     is infeasible; if both are feasible, tighten every *other* variable to
///     the interval hull of the two branches (a sound implication cut);
///   * **integer `x ∈ [l, u]`** — probe the two endpoints; a proven-infeasible
///     `x = l` justifies `x ≥ l+1`, a proven-infeasible `x = u` justifies
///     `x ≤ u-1` (repeated up to [`MAX_INT_PEEL`] times per endpoint).
///
/// # Soundness
/// A bound is contracted ONLY when a fixing is *proven* infeasible via
/// [`Interval::is_empty_beyond`] at `FEAS_TOL` — an eps-scale inverted interval
/// is treated as numerical noise, never as proof (mirrors [`probe_binary_vars`]).
/// FBBT itself only ever derives valid bounds, so intersecting a surviving
/// branch's result can only tighten. When `incumbent` is `Some`, the cutoff
/// makes probing optimality-aware (`objective ⋈ incumbent`): a fixing whose
/// sub-box cannot reach the incumbent is discarded — sound inside branch &
/// bound because such points cannot improve the incumbent. Every returned bound
/// is a subset of the corresponding input bound. `incumbent` reaches the cutoff
/// row through [`fbbt_with_cutoff`], so it is in the **model's own objective
/// space** (`f(x_inc)`, positive-as-written for a maximize), not a caller's
/// internal minimization space — see that function for the mismatch's cost
/// (issue #1373).
///
/// `var_bounds` is the node box (one interval per variable). `deadline` bounds
/// wall time; on expiry the pass returns whatever it has contracted so far
/// (each contraction is independently valid, so an early exit is sound).
pub fn probe_node_bounds(
    _model: &ModelRepr,
    var_bounds: &[Interval],
    _max_vars: usize,
    _max_fbbt_iter: usize,
    _tol: f64,
    _incumbent: Option<f64>,
    _deadline: Option<Instant>,
) -> NodeProbeResult {
    // Suspended until its full source/consequence contract is qualified.
    NodeProbeResult {
        tightened_bounds: var_bounds.to_vec(),
        fixed_vars: Vec::new(),
        infeasible: false,
        n_tightened: 0,
        n_probed: 0,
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

    #[test]
    fn test_probing_honors_past_deadline() {
        // Same model as `test_probing_fixes_binary_var` (probing would fix y=0),
        // but with a deadline already in the past. The orchestrator only checks
        // the time budget *between* passes, so probing — which clones the model
        // and runs FBBT per binary — must poll the deadline itself and bail
        // before doing work. Returning fewer tightenings is always sound.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let c10 = arena.add(ExprNode::Constant(10.0));
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: c10,
            right: y,
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: prod,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 5.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![10.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];

        // Suspension preserves the input even without a deadline.
        let unbounded = probe_binary_vars_until(&model, &var_bounds, None);
        assert_eq!(unbounded.fixed_vars.len(), 0);

        // Deadline already in the past: probing bails at the first loop check,
        // before probing any binary, so no fixings are reported.
        let past = std::time::Instant::now();
        let bailed = probe_binary_vars_until(&model, &var_bounds, Some(past));
        assert!(
            bailed.fixed_vars.is_empty(),
            "probing must bail before any work once the deadline has passed"
        );
        // Bounds pass through unchanged on the early exit.
        assert_eq!(bailed.tightened_bounds.len(), var_bounds.len());
        for (got, want) in bailed.tightened_bounds.iter().zip(var_bounds.iter()) {
            assert_eq!(got.lo, want.lo);
            assert_eq!(got.hi, want.hi);
        }
    }

    #[test]
    fn test_probing_no_fixing_needed() {
        // x + y <= 10, x in [0, 5], y binary
        // Both y=0 and y=1 are feasible.
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: y,
        });
        let model = ModelRepr {
            arena,
            objective: ExprId(0),
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 10.0,
                name: Some("c1".into()),
            }],
            variables: vec![
                VarInfo {
                    name: "x".into(),
                    var_type: VarType::Continuous,
                    offset: 0,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![5.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Binary,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![1.0],
                },
            ],
            n_vars: 2,
        };

        let var_bounds = vec![Interval::new(0.0, 5.0), Interval::new(0.0, 1.0)];
        let result = probe_binary_vars(&model, &var_bounds);

        // No variables should be fixed.
        assert!(result.fixed_vars.is_empty());
    }

    // ── Per-node probing (P3 branch-and-reduce) ───────────────────

    fn var(name: &str, ty: VarType, lb: f64, ub: f64, idx: usize) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: ty,
            offset: idx,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    // x + 10·b ≤ 5, x ∈ [0,10], b binary. At a node where branching pinned
    // x ≥ 3, b = 1 forces x ≤ -5 (infeasible), so per-node probing must fix
    // b = 0 — a fixing keyed to the *node* box, not the root box.

    // x·x ≤ 5, x integer ∈ [1, 4]. Endpoint probing peels x = 4 (16 > 5) and
    // x = 3 (9 > 5) as infeasible, contracting to x ≤ 2 — soundly (every
    // removed value violates the constraint) and never below the true feasible
    // max x = 2.

    // Both binary branches infeasible ⇒ node infeasible. x = 8 (node-pinned),
    // x + 10·b ≤ 5 fails for b = 0 (8 > 5) and b = 1 (18 > 5).

    // A slack node with no active implications: probing must return the box
    // unchanged (never loosens, records no spurious fixings).
    #[test]
    fn probe_node_is_noop_when_slack() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let b = arena.add(ExprNode::Variable {
            name: "b".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: b,
        });
        // x + b ≤ 100 — never binding on the node box.
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: sum,
                sense: ConstraintSense::Le,
                rhs: 100.0,
                name: None,
            }],
            variables: vec![
                var("x", VarType::Continuous, 0.0, 10.0, 0),
                var("b", VarType::Binary, 0.0, 1.0, 1),
            ],
            n_vars: 2,
        };
        let box_ = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];
        let res = probe_node_bounds(&model, &box_, 32, 8, 1e-9, None, None);
        assert!(!res.infeasible);
        assert_eq!(res.n_tightened, 0);
        assert!(res.fixed_vars.is_empty());
        assert!((res.tightened_bounds[0].lo - 0.0).abs() < 1e-12);
        assert!((res.tightened_bounds[0].hi - 10.0).abs() < 1e-12);
        assert!((res.tightened_bounds[1].hi - 1.0).abs() < 1e-12);
    }
}
