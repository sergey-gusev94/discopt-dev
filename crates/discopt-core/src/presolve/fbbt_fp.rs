//! Direct scalar exact-affine fixed-point propagation. General nonlinear
//! watch-list inversion and cutoff inference remain suspended. The shared owner
//! admits source and input shape before private domain copies, and exact change
//! counts replace per-sweep snapshots.

use super::fbbt::Interval;
use crate::expr::ModelRepr;

/// Exact-affine fixed-point outcomes; row and domain attribution stay separate.
#[derive(Debug, Clone, Default)]
pub struct FbbtFpStats {
    /// Number of completed affine-row projections across all sweeps.
    pub constraint_visits: usize,
    /// Number of `(var_index, change)` events recorded — one per
    /// strictly-tightening update.
    pub bound_updates: usize,
    /// The visit allowance could not admit another complete source-row sweep.
    pub hit_work_cap: bool,
    /// A domain or source-row contradiction in domain_scope. A restricted
    /// incoming-domain result does not prove original-model infeasibility.
    pub infeasible: bool,
    /// Strict incoming/original domain emptiness, never attributed to a row.
    pub domain_contradiction: bool,
    /// Original source row proving contradiction in the recorded input scope.
    pub source_row_contradiction: Option<usize>,
    /// Atomic local inference declines. They grant no additional facts.
    pub exact_refusals: Vec<(usize, crate::exact_affine::Refusal)>,
    /// Original/private incoming-domain lineage, before any tightening.
    pub domain_scope: Option<super::pass::DomainScope>,
}

/// Options for [`fbbt_fixed_point`].
#[derive(Debug, Clone, Copy)]
pub struct FbbtFpOptions {
    /// Compatibility option; exact changes use no numerical tolerance.
    pub tol: f64,
    /// Source-row visit allowance, conservatively reserved a full sweep at a
    /// time. Zero uses 1,000,000; the shared owner can refuse earlier.
    pub max_visits: usize,
}

impl Default for FbbtFpOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_visits: 0, // 0 => cumulative visit allowance of 1,000,000
        }
    }
}

/// Standalone exact-affine fixed point. Refused admission returns Err and
/// leaves the caller-owned input slice unchanged. Use the shared-owner entry
/// for enclosing operations; no fallback creates another allowance.
pub fn fbbt_fixed_point(
    model: &ModelRepr,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
) -> crate::exact_affine::Result<FbbtFpStats> {
    fbbt_fixed_point_until(model, bounds, opts, None)
}

/// Admit source under the existing absolute deadline before input preparation.
pub fn fbbt_fixed_point_until(
    model: &ModelRepr,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
    deadline: Option<std::time::Instant>,
) -> crate::exact_affine::Result<FbbtFpStats> {
    let mut context = crate::exact_affine::Context::new(model, deadline)?;
    fbbt_fixed_point_with_context(&mut context, bounds, opts)
}

/// Exact fixed point under an existing source/work/deadline owner. Incoming
/// shape, subset domain and any lineage copy are admitted before inference.
/// Earlier completed private row deltas can remain on Err; Err never fathoms.
pub fn fbbt_fixed_point_with_context(
    context: &mut crate::exact_affine::Context,
    bounds: &mut [Interval],
    opts: FbbtFpOptions,
) -> crate::exact_affine::Result<FbbtFpStats> {
    let cap = if opts.max_visits == 0 {
        1_000_000
    } else {
        opts.max_visits
    };
    let (propagation, scope, hit_work_cap) =
        super::fbbt::run_exact_sweeps(context, bounds, usize::MAX, Some(cap))?;
    let domain_contradiction = propagation.original_domain_empty || propagation.input_domain_empty;
    let source_row_contradiction = propagation.contradiction_rows.first().copied();
    let _ = opts.tol;
    Ok(FbbtFpStats {
        constraint_visits: propagation.linear_rows_examined,
        bound_updates: propagation.bounds_tightened,
        hit_work_cap,
        infeasible: domain_contradiction || source_row_contradiction.is_some(),
        domain_contradiction,
        source_row_contradiction,
        exact_refusals: propagation.refusals,
        domain_scope: Some(scope),
    })
}

// ─────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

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

    // Two linear constraints chained: tightening from row 0 should
    // requeue row 1, which then tightens further.
    // `x + y ≤ 5; x − y ≤ 1; x, y ∈ [0, 10]`.
    // Expect both rows visited at least twice (initial pass + requeue
    // after row 0 lowers x to 5 / y to 5).

    // Empty queue: a model where no row tightens anything means each
    // constraint is visited exactly once.
    #[test]
    fn idempotent_loose_model() {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        let y = scalar_var(&mut arena, "y", 1);
        let r1 = {
            let a = lin(&mut arena, 1.0, x);
            let b = lin(&mut arena, 1.0, y);
            add(&mut arena, a, b)
        };
        let model = ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: r1,
                sense: ConstraintSense::Le,
                rhs: 1000.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.0, 10.0), vinfo("y", 1, 0.0, 10.0)],
            n_vars: 2,
        };
        let mut bounds = vec![Interval::new(0.0, 10.0); 2];
        let stats = fbbt_fixed_point(&model, &mut bounds, FbbtFpOptions::default()).unwrap();
        assert_eq!(stats.constraint_visits, 1);
        assert_eq!(stats.bound_updates, 0);
        assert_eq!(bounds[0].lo, 0.0);
        assert_eq!(bounds[0].hi, 10.0);
    }

    // Indicator inference through the watch queue: guard `x ≤ 10·b` with x
    // branched to [3, 10] forces b ≥ 0.3, which snaps to b = 1.

    // Infeasibility detection: `x + 1 ≤ 0` with `x ∈ [0, 10]`.

    // cert:C-20 regression: the watch-list engine declared infeasibility with a
    // strict `lo > hi`, so an eps-residual equality (the ~1e-8 noise GDP hull
    // perspective forms leave at integer faces) was a false "infeasible". It must
    // agree with the main engine (fbbt.rs), which uses `is_empty_beyond(FEAS_TOL)`.

    // Build `x == (1.0 - eps)` with `x` fixed at `1.0`; the body forward-props to
    // a point `eps` off the rhs.
    fn scalar_source() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = scalar_var(&mut arena, "x", 0);
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Le,
                rhs: 2.0,
                name: None,
            }],
            variables: vec![vinfo("x", 0, 0.0, 10.0)],
            n_vars: 1,
        }
    }

    #[test]
    fn expired_and_oversized_first_admission_return_typed_errors_without_copying_input() {
        use crate::exact_affine::Refusal;
        let mut model = scalar_source();
        let mut bounds = [Interval::new(0.0, 10.0)];
        assert_eq!(
            fbbt_fixed_point_until(
                &model,
                &mut bounds,
                Default::default(),
                Some(std::time::Instant::now())
            )
            .err(),
            Some(Refusal::Budget)
        );
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        let template = model.variables[0].clone();
        model.variables = (0..16_385)
            .map(|offset| VarInfo {
                offset,
                ..template.clone()
            })
            .collect();
        model.n_vars = model.variables.len();
        assert_eq!(
            fbbt_fixed_point(&model, &mut bounds, Default::default()).err(),
            Some(Refusal::Budget)
        );
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
    }

    #[test]
    fn incoming_dimension_and_domain_are_checked_before_lineage_copy() {
        use crate::exact_affine::{Context, Refusal};
        let model = scalar_source();
        let mut context = Context::new(&model, None).unwrap();
        let before = context.stats().payload;
        let mut oversized = vec![Interval::new(0.0, 10.0); 16_385];
        assert_eq!(
            fbbt_fixed_point_with_context(&mut context, &mut oversized, Default::default()).err(),
            Some(Refusal::Source)
        );
        assert_eq!(context.stats().payload, before);
        assert_eq!(context.refusal(), Some(Refusal::Source));
        for bound in [
            Interval::new(-1.0, 10.0),
            Interval::new(0.0, 11.0),
            Interval::new(f64::NAN, 10.0),
        ] {
            let mut context = Context::new(&model, None).unwrap();
            let before = context.stats().payload;
            assert_eq!(
                fbbt_fixed_point_with_context(&mut context, &mut [bound], Default::default()).err(),
                Some(Refusal::Source)
            );
            assert_eq!(context.stats().payload, before);
            assert_eq!(context.refusal(), Some(Refusal::Source));
        }
    }

    #[test]
    fn restricted_lineage_copy_refusal_precedes_any_fixed_point_consequence() {
        use crate::exact_affine::{Context, Refusal};
        let model = scalar_source();
        let mut context = Context::new(&model, None).unwrap();
        let remaining = 32 * 1024 * 1024 - context.stats().payload;
        context
            .charge_capture(0, 0, remaining - std::mem::size_of::<Interval>() + 1)
            .unwrap();
        let before = context.stats().payload;
        let mut private = [Interval::new(1.0, 10.0)];
        assert_eq!(
            fbbt_fixed_point_with_context(&mut context, &mut private, Default::default()).err(),
            Some(Refusal::Budget)
        );
        assert_eq!((private[0].lo, private[0].hi), (1.0, 10.0));
        assert_eq!(context.stats().payload, before);
        assert_eq!(context.refusal(), Some(Refusal::Budget));
    }

    #[test]
    fn fixed_point_source_rows_and_private_empty_domains_have_distinct_scope() {
        let mut model = scalar_source();
        let zero = model.arena.add(ExprNode::Constant(0.0));
        model.constraints[0] = ConstraintRepr {
            body: zero,
            sense: ConstraintSense::Ge,
            rhs: 2.0f64.powi(-100),
            name: None,
        };
        let mut bounds = [Interval::new(0.0, 10.0)];
        let result = fbbt_fixed_point(&model, &mut bounds, Default::default()).unwrap();
        assert!(result.infeasible);
        assert_eq!(result.source_row_contradiction, Some(0));
        assert!(!result.domain_contradiction);
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
        let mut private = [Interval::new(3.0, 2.0)];
        let result = fbbt_fixed_point(&model, &mut private, Default::default()).unwrap();
        assert!(result.infeasible && result.domain_contradiction);
        assert_eq!(result.source_row_contradiction, None);
        match result.domain_scope {
            Some(super::super::pass::DomainScope::Restricted { incoming }) => {
                assert_eq!((incoming[0].lo, incoming[0].hi), (3.0, 2.0))
            }
            _ => panic!("private empty input lost its domain scope"),
        }
        let invalid = model.arena.add(ExprNode::Constant(f64::NAN));
        model.objective = invalid;
        assert_eq!(
            fbbt_fixed_point(&model, &mut bounds, Default::default()).err(),
            Some(crate::exact_affine::Refusal::Source)
        );
        assert_eq!((bounds[0].lo, bounds[0].hi), (0.0, 10.0));
    }

    #[test]
    fn local_rest_refusal_stays_typed_and_does_not_poison_affine_identity() {
        use crate::exact_affine::{Context, Refusal};
        let mut model = scalar_source();
        model.variables[0].lb[0] = f64::NEG_INFINITY;
        model.variables[0].ub[0] = f64::INFINITY;
        let mut context = Context::new(&model, None).unwrap();
        let mut bounds = [Interval::entire()];
        let result =
            fbbt_fixed_point_with_context(&mut context, &mut bounds, Default::default()).unwrap();
        assert!(!result.infeasible);
        assert_eq!(result.exact_refusals, vec![(0, Refusal::Source)]);
        assert_eq!(context.refusal(), None);
        assert_eq!(
            context.affine_view(model.objective).unwrap().1,
            vec![(0, 1.0)]
        );
    }
}
