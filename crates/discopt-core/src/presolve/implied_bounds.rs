//! Bounded exact-affine implied bounds on private scalar-column domains.
//!
//! The operation owner admits scalar constants/columns, ordered addition,
//! negation, constant multiplication and constant nonzero division. It shares
//! extraction work and the outer deadline across all rows and sweeps. Exact
//! signed prefix/suffix rest extrema avoid rounded total-minus-own arithmetic.
//! A row commits atomically; nonlinear or refused inference changes no box.
//! Constant contradictions retain original row attribution and need no variable
//! fixing. This module establishes no general nonlinear FBBT authority.

use super::fbbt::Interval;
use crate::exact_affine::{Context, Refusal};
use crate::expr::ModelRepr;

/// Distinct outcomes of exact affine implied-bound propagation.
#[derive(Debug, Clone, Default)]
pub struct ImpliedBoundsStats {
    /// The admitted original declared domain is empty, independently of rows.
    pub original_domain_empty: bool,
    /// The supplied current private box is empty, independently of rows.
    pub input_domain_empty: bool,
    /// Rows with a completed exact affine projection.
    pub linear_rows_examined: usize,
    /// Scalar intervals changed by committed atomic row deltas.
    pub bounds_tightened: usize,
    /// Original rows proving a constant contradiction or empty intersection.
    pub rows_flagged_infeasible: usize,
    /// Original source row slots proving contradiction.
    pub contradiction_rows: Vec<usize>,
    /// Atomic row inference declines. They grant no consequence authority.
    pub refusals: Vec<(usize, Refusal)>,
    /// Admission failed before any row could be considered.
    pub source_refusal: Option<Refusal>,
}

/// Standalone native operation. Repeated enclosing consumers must instead use
/// `propagate_implied_bounds_with_context` and retain their shared owner.
pub fn propagate_implied_bounds(model: &ModelRepr, bounds: &mut [Interval]) -> ImpliedBoundsStats {
    match Context::new(model, None) {
        Ok(mut context) => propagate_implied_bounds_with_context(&mut context, bounds),
        Err(e) => ImpliedBoundsStats {
            source_refusal: Some(e),
            ..Default::default()
        },
    }
}

/// Project all source rows using the enclosing operation's remaining allowance.
pub fn propagate_implied_bounds_with_context(
    context: &mut Context,
    bounds: &mut [Interval],
) -> ImpliedBoundsStats {
    let mut stats = ImpliedBoundsStats::default();
    if let Err(reason) = context.charge_capture(context.source().variables.len(), 0, 0) {
        stats.source_refusal = Some(reason);
        return stats;
    }
    if bounds.len() != context.source().n_vars {
        stats.source_refusal = Some(context.refuse(Refusal::Source));
        return stats;
    }
    for (index, bound) in bounds.iter().enumerate() {
        if let Err(reason) = context.poll() {
            stats.source_refusal = Some(reason);
            return stats;
        }
        let variable = &context.source().variables[index];
        if bound.lo.is_nan()
            || bound.hi.is_nan()
            || bound.lo < variable.lb[0]
            || bound.hi > variable.ub[0]
        {
            stats.source_refusal = Some(context.refuse(Refusal::Source));
            return stats;
        }
        stats.original_domain_empty |= variable.lb[0] > variable.ub[0];
    }
    stats.input_domain_empty = bounds.iter().any(|bound| bound.lo > bound.hi);
    if stats.original_domain_empty || stats.input_domain_empty {
        return stats;
    }
    let rows = context.source().constraints.len();
    let payload = rows
        .checked_mul(std::mem::size_of::<(usize, Refusal)>())
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<usize>()));
    let reservation = match payload {
        Some(payload) => context.charge_capture(rows + 1, 0, payload),
        None => Err(context.refuse(Refusal::Budget)),
    };
    if let Err(reason) = reservation {
        stats.source_refusal = Some(reason);
        return stats;
    }
    stats.contradiction_rows = Vec::with_capacity(1);
    stats.refusals = Vec::with_capacity(rows);
    for row in 0..rows {
        match context.project(row, bounds) {
            Ok(outcome) => {
                stats.linear_rows_examined += 1;
                stats.bounds_tightened += outcome.changes;
                if outcome.contradiction {
                    stats.rows_flagged_infeasible += 1;
                    stats.contradiction_rows.push(row);
                    break;
                }
            }
            Err(Refusal::NotAffine) => {}
            Err(e) => {
                stats.refusals.push((row, e));
                if let Some(source_refusal) = context.refusal() {
                    stats.source_refusal = Some(source_refusal);
                    break;
                }
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{
        BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, ModelRepr,
        ObjectiveSense, VarInfo, VarType,
    };

    #[test]
    fn malformed_implied_bound_inputs_refuse_before_rows_or_empty_domain_claims() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![],
            variables: vec![vinfo("x", 0, 0.0, 1.0)],
            n_vars: 1,
        };
        for with_row in [false, true] {
            let mut source = model.clone();
            if with_row {
                source.constraints.push(ConstraintRepr {
                    body: x,
                    sense: ConstraintSense::Le,
                    rhs: 1.0,
                    name: None,
                });
            }
            for mut bounds in [
                vec![],
                vec![Interval::new(f64::NAN, 1.0)],
                vec![Interval::new(0.0, 2.0)],
            ] {
                let mut owner = Context::new(&source, None).unwrap();
                let result = propagate_implied_bounds_with_context(&mut owner, &mut bounds);
                assert_eq!(result.source_refusal, Some(Refusal::Source));
                assert!(
                    result.contradiction_rows.is_empty()
                        && !result.input_domain_empty
                        && !result.original_domain_empty
                );
                assert_eq!(owner.poll(), Err(Refusal::Source));
                assert_eq!(owner.point_value(x, &[0.0]), Err(Refusal::Source));
            }
        }
        let mut owner = Context::new(&model, None).unwrap();
        let mut bounds = vec![Interval::new(0.0, 1.0)];
        assert_eq!(
            propagate_implied_bounds_with_context(&mut owner, &mut bounds).source_refusal,
            None
        );
        assert_eq!(owner.point_value(x, &[0.0]).unwrap(), 0.0);
    }

    fn scalar_var(arena: &mut ExprArena, name: &str, idx: usize) -> ExprId {
        arena.add(ExprNode::Variable {
            name: name.into(),
            index: idx,
            size: 1,
            shape: vec![],
        })
    }

    fn vinfo(name: &str, offset: usize, lb: f64, ub: f64) -> VarInfo {
        VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    fn lin(arena: &mut ExprArena, c: f64, var: ExprId) -> ExprId {
        let cn = arena.add(ExprNode::Constant(c));
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: cn,
            right: var,
        })
    }

    fn add(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
        arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: a,
            right: b,
        })
    }

    // `2 x + y ≤ 10` with `x ∈ [0, 10], y ∈ [0, 10]` should not
    // tighten anything: the row is satisfied at every corner.
    #[test]
    fn loose_row_does_not_tighten() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let body = {
            let lhs = lin(&mut arena, 2.0, x);
            let rhs = lin(&mut arena, 1.0, y);
            add(&mut arena, lhs, rhs)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Le,
                rhs: 100.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let stats = propagate_implied_bounds(&model, &mut bounds);
        assert_eq!(stats.bounds_tightened, 0);
        assert_eq!(bounds[0].lo, 0.0);
        assert_eq!(bounds[0].hi, 10.0);
        assert_eq!(bounds[1].lo, 0.0);
        assert_eq!(bounds[1].hi, 10.0);
    }

    // `2 x + y ≤ 5` with `x ∈ [0, 10], y ∈ [0, 10]`: the row
    // implies `x ≤ 2.5` (when `y = 0`) and `y ≤ 5` (when `x = 0`).
    #[test]
    fn tight_le_row_pushes_down_uppers() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let body = {
            let lhs = lin(&mut arena, 2.0, x);
            let rhs = lin(&mut arena, 1.0, y);
            add(&mut arena, lhs, rhs)
        };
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
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let stats = propagate_implied_bounds(&model, &mut bounds);
        assert_eq!(stats.bounds_tightened, 2);
        assert!((bounds[0].hi - 2.5).abs() < 1e-9);
        assert!((bounds[1].hi - 5.0).abs() < 1e-9);
        assert_eq!(bounds[0].lo, 0.0);
        assert_eq!(bounds[1].lo, 0.0);
    }

    // `x + y ≥ 8` with both in `[0, 5]`: implies `x ≥ 3, y ≥ 3`.
    #[test]
    fn ge_row_pushes_up_lowers() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let body = {
            let lhs = lin(&mut arena, 1.0, x);
            let rhs = lin(&mut arena, 1.0, y);
            add(&mut arena, lhs, rhs)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: 8.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.0, 5.0), vinfo("y", 1, 0.0, 5.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 5.0); 2];
        let stats = propagate_implied_bounds(&model, &mut bounds);
        assert_eq!(stats.bounds_tightened, 2);
        assert!((bounds[0].lo - 3.0).abs() < 1e-9);
        assert!((bounds[1].lo - 3.0).abs() < 1e-9);
    }

    // `2 x − y = 4` with `x ∈ [1, 5], y ∈ [0, 10]`:
    //   `y = 2 x − 4`   → `y ∈ [−2, 6] ∩ [0, 10] = [0, 6]`
    //   `x = (y + 4) / 2` → `x ∈ [2, 7] ∩ [1, 5] = [2, 5]`
    // After one sweep, both endpoints tighten.
    #[test]
    fn eq_row_tightens_both_sides() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let body = {
            let lhs = lin(&mut arena, 2.0, x);
            let rhs = lin(&mut arena, -1.0, y);
            add(&mut arena, lhs, rhs)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs: 4.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 1.0, 5.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(1.0, 5.0), Interval::new(0.0, 10.0)];
        let _ = propagate_implied_bounds(&model, &mut bounds);
        // After the sweep, x ≥ 2 (forced by y ≤ 10 ⇒ 2x = y + 4 ≤ 14
        // is loose; tighter is y ≥ 0 ⇒ 2x ≥ 4 ⇒ x ≥ 2), and y ≤ 6
        // (forced by x ≤ 5).
        assert!((bounds[0].lo - 2.0).abs() < 1e-9, "x.lo = {}", bounds[0].lo);
        assert_eq!(bounds[0].hi, 5.0);
        assert_eq!(bounds[1].lo, 0.0);
        assert!((bounds[1].hi - 6.0).abs() < 1e-9, "y.hi = {}", bounds[1].hi);
    }

    // Negative coefficient on the variable being bounded:
    // `−x + y ≥ −3` with `x ∈ [0, 10], y ∈ [0, 1]` rearranges to
    // `x ≤ y + 3`, hence `x ≤ 4`. The negative-coefficient code
    // path must flip the inequality direction when dividing by `c`.
    #[test]
    fn negative_coeff_correct_sign() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let body = {
            let lhs = lin(&mut arena, -1.0, x);
            let rhs = lin(&mut arena, 1.0, y);
            add(&mut arena, lhs, rhs)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Ge,
                rhs: -3.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 1.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0), Interval::new(0.0, 1.0)];
        let stats = propagate_implied_bounds(&model, &mut bounds);
        assert!((bounds[0].hi - 4.0).abs() < 1e-9, "x.hi = {}", bounds[0].hi);
        assert_eq!(bounds[0].lo, 0.0);
        assert_eq!(bounds[1].lo, 0.0);
        assert_eq!(bounds[1].hi, 1.0);
        assert!(stats.bounds_tightened >= 1);
    }

    // Nonlinear rows are skipped silently.
    #[test]
    fn nonlinear_row_skipped() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let two = arena.add(ExprNode::Constant(2.0));
        // x^2 + 1 ≤ 5  → max_total_degree == 2, skipped.
        let body = arena.add(ExprNode::BinaryOp {
            op: BinOp::Pow,
            left: x,
            right: two,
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
            variables: vec![vinfo("x", 0, -5.0, 5.0)],
            n_vars: 1,
        };
        let mut bounds = vec![Interval::new(-5.0, 5.0)];
        let stats = propagate_implied_bounds(&model, &mut bounds);
        assert_eq!(stats.linear_rows_examined, 0);
        assert_eq!(stats.bounds_tightened, 0);
    }

    // Two rows feeding each other should each contribute. One sweep
    // is enough on this fixture; the orchestrator iterates if needed.
    #[test]
    fn cross_row_propagation_in_one_sweep() {
        // x + y ≤ 5;  x − y ≤ 1;  both vars in [0, 10].
        // Activity-only implications:
        //   row 1:  x ≤ 5,  y ≤ 5
        //   row 2:  x ≤ 11 (loose),  y ≥ −1 (loose)
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let r1 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, 1.0, y);
            add(&mut arena, a, b)
        };
        let r2 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, -1.0, y);
            add(&mut arena, a, b)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: r1,
                    sense: ConstraintSense::Le,
                    rhs: 5.0,
                    name: None,
                },
                ConstraintRepr {
                    body: r2,
                    sense: ConstraintSense::Le,
                    rhs: 1.0,
                    name: None,
                },
            ],
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let stats = propagate_implied_bounds(&model, &mut bounds);
        assert_eq!(stats.linear_rows_examined, 2);
        assert!(stats.bounds_tightened >= 2);
        assert!((bounds[0].hi - 5.0).abs() < 1e-9);
        assert!((bounds[1].hi - 5.0).abs() < 1e-9);
    }

    // Idempotence: a second call on already-tightened bounds reports
    // zero new tightenings and produces identical bounds.
    #[test]
    fn idempotent_on_second_call() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let body = {
            let lhs = lin(&mut arena, 2.0, x);
            let rhs = lin(&mut arena, 1.0, y);
            add(&mut arena, lhs, rhs)
        };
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
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let _ = propagate_implied_bounds(&model, &mut bounds);
        let snapshot: Vec<(f64, f64)> = bounds.iter().map(|b| (b.lo, b.hi)).collect();
        let stats2 = propagate_implied_bounds(&model, &mut bounds);
        assert_eq!(stats2.bounds_tightened, 0);
        let after: Vec<(f64, f64)> = bounds.iter().map(|b| (b.lo, b.hi)).collect();
        assert_eq!(after, snapshot);
    }
    #[test]
    fn row_result_storage_is_reserved_before_projection() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            n_vars: 1,
            variables: vec![vinfo("x", 0, 0.0, 10.0)],
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Le,
                rhs: 2.0,
                name: None,
            }],
        };
        let mut owner = Context::new(&model, None).unwrap();
        let remaining = 32 * 1024 * 1024 - owner.stats().payload;
        let row_result = std::mem::size_of::<(usize, Refusal)>() + std::mem::size_of::<usize>();
        owner
            .charge_capture(0, 0, remaining - row_result + 1)
            .unwrap();
        let mut bounds = vec![Interval::new(0.0, 10.0)];
        let result = propagate_implied_bounds_with_context(&mut owner, &mut bounds);
        assert_eq!(result.source_refusal, Some(Refusal::Budget));
        assert!(result.contradiction_rows.is_empty());
        assert!(result.refusals.is_empty());
        assert_eq!(result.bounds_tightened, 0);
        assert_eq!(bounds[0].hi, 10.0);
    }
}
