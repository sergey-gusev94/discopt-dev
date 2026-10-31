//! Exact-affine bound adapters and explicitly suspended presolve passes.
//!
//! Exact adapters share the enclosing source, work and deadline owner. Other
//! adapters return a charged no-effect delta; they allocate neither source
//! copies nor bound snapshots and do not invoke unqualified transforms.

#[cfg(test)]
use super::delta::Implication as DeltaImpl;
use super::delta::{count_tightened, PresolveDelta};
use super::duality::ReducedCostInfo;
use super::pass::{PassCategory, PresolveContext, PresolvePass};

// Suspension still consumes the enclosing operation's work. Do not call old
// no-effect kernels here: their compatibility return values clone source data.
fn suspended_delta(ctx: &mut PresolveContext, name: &'static str) -> PresolveDelta {
    let mut delta = PresolveDelta::empty(name, ctx.iter);
    delta.suspended = true;
    let result = match &ctx.exact {
        Ok(shared) => shared
            .lock()
            .map_err(|_| crate::exact_affine::Refusal::Source)
            .and_then(|mut owner| {
                owner.set_deadline(ctx.deadline);
                owner.charge_capture(1, 0, 0)
            }),
        Err(error) => Err(*error),
    };
    match result {
        Ok(()) => delta.work_units = 1,
        Err(error) => delta.source_refusal = Some(error),
    }
    delta
}

// ─────────────────────────────────────────────────────────────────
// FBBT
// ─────────────────────────────────────────────────────────────────

/// Exact-affine bound adapter; nonlinear FBBT and incumbent cutoffs are suspended.
#[derive(Debug, Clone)]
pub struct FbbtPass {
    /// Compatibility option; exact row projection uses one source-row sweep.
    pub max_iter: usize,
    /// Compatibility option; exact projection applies no numerical tolerance.
    pub tol: f64,
    /// Compatibility option; incumbent cutoff propagation is suspended.
    pub incumbent_bound: Option<f64>,
}

impl Default for FbbtPass {
    fn default() -> Self {
        Self {
            max_iter: 20,
            tol: 1e-8,
            incumbent_bound: None,
        }
    }
}

impl PresolvePass for FbbtPass {
    fn name(&self) -> &'static str {
        "fbbt"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        exact_bound_delta(ctx, "fbbt")
    }
}

// ─────────────────────────────────────────────────────────────────
// Simplify
// ─────────────────────────────────────────────────────────────────

/// Suspended `SimplifyPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct SimplifyPass;

impl PresolvePass for SimplifyPass {
    fn name(&self) -> &'static str {
        "simplify"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "simplify")
    }
}

// ─────────────────────────────────────────────────────────────────
// Probing
// ─────────────────────────────────────────────────────────────────

/// Suspended `ProbingPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct ProbingPass;

impl PresolvePass for ProbingPass {
    fn name(&self) -> &'static str {
        "probing"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "probing")
    }
}

// ─────────────────────────────────────────────────────────────────
// Eliminate (M10 — variable elimination via singleton equality)
// ─────────────────────────────────────────────────────────────────

/// Suspended `EliminatePass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct EliminatePass;

impl PresolvePass for EliminatePass {
    fn name(&self) -> &'static str {
        "eliminate"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "eliminate")
    }
}

// ─────────────────────────────────────────────────────────────────
// Aggregate (C1 — variable aggregation / affine substitution)
// ─────────────────────────────────────────────────────────────────

/// Suspended `AggregatePass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct AggregatePass;

impl PresolvePass for AggregatePass {
    fn name(&self) -> &'static str {
        "aggregate"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "aggregate")
    }
}

// ─────────────────────────────────────────────────────────────────
// Redundancy (C3 — parallel-row / duplicate constraint detection)
// ─────────────────────────────────────────────────────────────────

/// Suspended `RedundancyPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct RedundancyPass;

impl PresolvePass for RedundancyPass {
    fn name(&self) -> &'static str {
        "redundancy"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "redundancy")
    }
}

// ─────────────────────────────────────────────────────────────────
// Equilibration scaling (E1 — Curtis–Reid row/col scale factors)
// ─────────────────────────────────────────────────────────────────

/// Suspended `ScalingPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct ScalingPass;

impl PresolvePass for ScalingPass {
    fn name(&self) -> &'static str {
        "scaling"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "scaling")
    }
}

// ─────────────────────────────────────────────────────────────────
// Watch-list FBBT (B4 — fixed-point bound propagation)
// ─────────────────────────────────────────────────────────────────

/// Exact-affine bound adapter sharing the same operation as FbbtPass.
/// Nonlinear work-queue propagation is suspended.
#[derive(Debug, Clone)]
pub struct FbbtFixedPointPass {
    /// Compatibility option; exact projection applies no numerical tolerance.
    pub tol: f64,
    /// Compatibility option; the shared owner enforces cumulative work.
    pub max_visits: usize,
}

impl Default for FbbtFixedPointPass {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_visits: 0,
        }
    }
}

impl PresolvePass for FbbtFixedPointPass {
    fn name(&self) -> &'static str {
        "fbbt_fixed_point"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        exact_bound_delta(ctx, "fbbt_fp")
    }
}

// ─────────────────────────────────────────────────────────────────
// Implied-bound propagation (B1 — linear-row activity tightening)
// ─────────────────────────────────────────────────────────────────

/// Project each exact-affine source row under the shared operation allowance.
/// Source-row contradictions and inference refusals retain original attribution.
#[derive(Debug, Default, Clone)]
pub struct ImpliedBoundsPass;

/// All exact-bound pass adapters share this operation owner. No fallback
/// creates a fresh budget, and a contradiction is never encoded as a fixing.
fn exact_bound_delta(ctx: &mut PresolveContext, name: &'static str) -> PresolveDelta {
    let mut delta = PresolveDelta::empty(name, ctx.iter);
    let shared = match &ctx.exact {
        Ok(owner) => std::sync::Arc::clone(owner),
        Err(e) => {
            delta.source_refusal = Some(*e);
            return delta;
        }
    };
    let mut owner = match shared.lock() {
        Ok(owner) => owner,
        Err(_) => {
            delta.source_refusal = Some(crate::exact_affine::Refusal::Source);
            return delta;
        }
    };
    owner.set_deadline(ctx.deadline);
    // Reserve both actual snapshots before the first row can change a box.
    if let Err(e) = owner.reserve_intervals(ctx.bounds.len(), 2) {
        delta.source_refusal = Some(e);
        return delta;
    }
    let before = ctx.bounds.clone();
    let stats =
        super::implied_bounds::propagate_implied_bounds_with_context(&mut owner, &mut ctx.bounds);
    delta.bounds_tightened = count_tightened(&before, &ctx.bounds);
    delta.var_bounds_after = Some(ctx.bounds.clone());
    delta.work_units = stats.linear_rows_examined as u64;
    delta.domain_contradiction = stats.original_domain_empty || stats.input_domain_empty;
    delta.source_row_contradictions = stats.contradiction_rows;
    delta.exact_refusals = stats.refusals;
    delta.source_refusal = stats.source_refusal;
    if let Err(reason) = owner.poll() {
        delta.source_refusal = Some(reason);
        delta.bounds_tightened = 0;
        delta.var_bounds_after = None;
        delta.domain_contradiction = false;
        delta.source_row_contradictions.clear();
        ctx.domain_scope = super::pass::DomainScope::Refused;
    }
    delta
}

impl PresolvePass for ImpliedBoundsPass {
    fn name(&self) -> &'static str {
        "implied_bounds"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        exact_bound_delta(ctx, "implied_bounds")
    }
}

// ─────────────────────────────────────────────────────────────────
// Implied-clique extraction (F2 — pairwise binary conflicts)
// ─────────────────────────────────────────────────────────────────

/// Suspended `CliquePass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct CliquePass;

impl PresolvePass for CliquePass {
    fn name(&self) -> &'static str {
        "cliques"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "cliques")
    }
}

// ─────────────────────────────────────────────────────────────────
// Reduced-cost fixing (E2 — domain reduction via LP duality)
// ─────────────────────────────────────────────────────────────────

/// Suspended `ReducedCostFixingPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Clone, Default)]
pub struct ReducedCostFixingPass {
    /// LP / NLP relaxation info. `None` ⇒ no-op.
    pub info: Option<ReducedCostInfo>,
}

impl PresolvePass for ReducedCostFixingPass {
    fn name(&self) -> &'static str {
        "reduced_cost_fixing"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "reduced_cost_fixing")
    }
}

// ─────────────────────────────────────────────────────────────────
// Polynomial reformulation (M4 + M5)
// ─────────────────────────────────────────────────────────────────

/// Suspended `PolynomialReformPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct PolynomialReformPass;

impl PresolvePass for PolynomialReformPass {
    fn name(&self) -> &'static str {
        "polynomial_reform"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "polynomial_reform")
    }
}

// ─────────────────────────────────────────────────────────────────
// Reduction-constraint detection (D3 of #53)
// ─────────────────────────────────────────────────────────────────

/// Suspended `ReductionConstraintsPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct ReductionConstraintsPass;

impl PresolvePass for ReductionConstraintsPass {
    fn name(&self) -> &'static str {
        "reduction_constraints"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "reduction_constraints")
    }
}

// ─────────────────────────────────────────────────────────────────
// Coefficient strengthening (C4 — Savelsbergh row strengthening)
// ─────────────────────────────────────────────────────────────────

/// Suspended `CoefficientStrengtheningPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct CoefficientStrengtheningPass;

impl PresolvePass for CoefficientStrengtheningPass {
    fn name(&self) -> &'static str {
        "coefficient_strengthening"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "coefficient_strengthening")
    }
}

// ─────────────────────────────────────────────────────────────────
// Factorable-expression variable elimination (C2 of issue #51)
// ─────────────────────────────────────────────────────────────────

/// Suspended `FactorableElimPass` adapter. Reports a charged no-effect result until
/// its source, consequence and reconstruction contract is qualified.
#[derive(Debug, Default, Clone)]
pub struct FactorableElimPass;

impl PresolvePass for FactorableElimPass {
    fn name(&self) -> &'static str {
        "factorable_elim"
    }
    fn category(&self) -> PassCategory {
        PassCategory::RewritesModel
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        suspended_delta(ctx, "factorable_elim")
    }
}

// ─────────────────────────────────────────────────────────────────
// Test-only helper: a pass that always reports progress.
// Used by the orchestrator unit tests to drive iteration-cap behaviour.
// ─────────────────────────────────────────────────────────────────

/// Test-only no-op pass that always reports progress, used to drive
/// orchestrator iteration-cap tests without depending on a real kernel.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct AlwaysProgressPass;

#[cfg(test)]
impl PresolvePass for AlwaysProgressPass {
    fn name(&self) -> &'static str {
        "always_progress"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("always_progress", ctx.iter);
        // Synthesise progress without actually changing anything that
        // would affect downstream passes.
        delta.bounds_tightened = 1;
        delta
    }
}

/// Test-only pass that reports the *same* diagnostic findings on every
/// sweep while never changing the model — the shape real probing settles
/// into once bounds stop moving (#1053).
///
/// This is the regression probe for the fixed-point break: a pass like
/// this must NOT keep the orchestrator sweeping. Before #1053,
/// `made_progress()` counted `structure.implications`, so this pass ran
/// to the iteration cap forever.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct DiagnosticOnlyPass;

#[cfg(test)]
impl PresolvePass for DiagnosticOnlyPass {
    fn name(&self) -> &'static str {
        "diagnostic_only"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("diagnostic_only", ctx.iter);
        // Re-derived, identical every sweep; bounds and constraints
        // untouched. Every actionable counter stays zero.
        delta.structure.implications = vec![DeltaImpl {
            binary_var: 0,
            binary_val: true,
            implied_var: 0,
            implied_lo: 0.0,
            implied_hi: 1.0,
        }];
        delta.structure.cliques = vec![(0, 1)];
        delta.structure.redundant_constraints = vec![0];
        delta
    }
}

/// Test-only `BoundsOnly` pass that LIES: it claims to have removed a
/// constraint it cannot have touched. Exists to prove the
/// orchestrator's #1053 contract check actually fires — a guard nobody
/// has seen trip is a guard nobody knows is wired up.
#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub struct LyingBoundsOnlyPass;

#[cfg(test)]
impl PresolvePass for LyingBoundsOnlyPass {
    fn name(&self) -> &'static str {
        "lying_bounds_only"
    }
    fn category(&self) -> PassCategory {
        PassCategory::BoundsOnly
    }
    fn run(&mut self, ctx: &mut PresolveContext) -> PresolveDelta {
        let mut delta = PresolveDelta::empty("lying_bounds_only", ctx.iter);
        delta.constraints_removed = vec![0];
        delta
    }
}

#[cfg(test)]
mod accounting_tests {
    use super::*;
    use crate::exact_affine::{Context, Refusal};
    use crate::expr::{
        ConstraintRepr, ConstraintSense, ExprArena, ExprNode, ModelRepr, ObjectiveSense, VarInfo,
        VarType,
    };
    use crate::presolve::fbbt::Interval;
    use std::sync::{Arc, Mutex};

    fn model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            n_vars: 1,
            variables: vec![VarInfo {
                name: "x".into(),
                var_type: VarType::Continuous,
                offset: 0,
                size: 1,
                shape: vec![],
                lb: vec![0.0],
                ub: vec![10.0],
            }],
            constraints: vec![ConstraintRepr {
                body: x,
                sense: ConstraintSense::Le,
                rhs: 2.0,
                name: None,
            }],
        }
    }

    #[test]
    fn suspended_passes_consume_work_without_copying_models_or_domains() {
        let mut source = model();
        source.variables[0].name = "large metadata".repeat(16_384);
        let mut ctx = PresolveContext::from_model(source);
        let owner = Arc::clone(ctx.exact.as_ref().unwrap());
        let before = owner.lock().unwrap().stats();
        let mut passes: Vec<Box<dyn PresolvePass>> = vec![
            Box::new(SimplifyPass),
            Box::new(ProbingPass),
            Box::new(EliminatePass),
            Box::new(AggregatePass),
            Box::new(RedundancyPass),
            Box::new(ScalingPass),
            Box::new(CliquePass),
            Box::new(ReducedCostFixingPass::default()),
            Box::new(PolynomialReformPass),
            Box::new(ReductionConstraintsPass),
            Box::new(CoefficientStrengtheningPass),
            Box::new(FactorableElimPass),
        ];
        for pass in &mut passes {
            let delta = pass.run(&mut ctx);
            assert!(delta.suspended);
            assert!(!delta.made_progress());
            assert!(delta.var_bounds_after.is_none());
            assert_eq!(delta.source_refusal, None);
        }
        let after = owner.lock().unwrap().stats();
        assert_eq!(after.payload, before.payload);
        assert_eq!(after.ops, before.ops + passes.len());
        assert_eq!((ctx.bounds[0].lo, ctx.bounds[0].hi), (0.0, 10.0));
        {
            let mut exact = owner.lock().unwrap();
            let remaining = 1_000_000 - exact.stats().ops - 2;
            exact.charge_capture(remaining, 0, 0).unwrap();
        }
        assert_eq!(SimplifyPass.run(&mut ctx).source_refusal, None);
        assert_eq!(EliminatePass.run(&mut ctx).source_refusal, None);
        let refused = ProbingPass.run(&mut ctx);
        assert!(refused.suspended);
        assert_eq!(refused.source_refusal, Some(Refusal::Budget));
        assert_eq!(owner.lock().unwrap().refusal(), Some(Refusal::Budget));
        assert_eq!((ctx.bounds[0].lo, ctx.bounds[0].hi), (0.0, 10.0));
    }

    #[test]
    fn exact_pass_reserves_both_snapshots_before_any_bound_consequence() {
        let mut ctx = PresolveContext::from_model(model());
        let owner = Arc::clone(ctx.exact.as_ref().unwrap());
        let before = owner.lock().unwrap().stats().payload;
        let delta = ImpliedBoundsPass.run(&mut ctx);
        assert_eq!(delta.source_refusal, None);
        assert_eq!(ctx.bounds[0].hi, 2.0);
        assert_eq!(delta.var_bounds_after.as_ref().unwrap()[0].hi, 2.0);
        assert!(
            owner.lock().unwrap().stats().payload >= before + 2 * std::mem::size_of::<Interval>()
        );

        let mut refused = PresolveContext::from_model(model());
        let shared = Arc::clone(refused.exact.as_ref().unwrap());
        {
            let mut owner = shared.lock().unwrap();
            let remaining = 32 * 1024 * 1024 - owner.stats().payload;
            owner
                .charge_capture(0, 0, remaining - 2 * std::mem::size_of::<Interval>() + 1)
                .unwrap();
        }
        let delta = FbbtPass::default().run(&mut refused);
        assert_eq!(delta.source_refusal, Some(Refusal::Budget));
        assert!(delta.var_bounds_after.is_none());
        assert!(delta.source_row_contradictions.is_empty());
        assert_eq!(delta.bounds_tightened, 0);
        assert_eq!((refused.bounds[0].lo, refused.bounds[0].hi), (0.0, 10.0));
    }

    #[test]
    fn restricted_incoming_box_copy_is_charged_and_refusal_is_atomic() {
        let source = model();
        let mut private = source.clone();
        private.variables[0].ub[0] = 5.0;
        let owner = Arc::new(Mutex::new(Context::new(&source, None).unwrap()));
        let before = owner.lock().unwrap().stats().payload;
        let mut context = PresolveContext::with_exact(private.clone(), Arc::clone(&owner));
        assert!(context.exact.is_ok());
        assert_eq!(
            owner.lock().unwrap().stats().payload - before,
            2 * std::mem::size_of::<Interval>()
        );
        context.bounds[0].hi = 2.0;
        match context.domain_scope {
            super::super::pass::DomainScope::Restricted { incoming } => {
                assert_eq!(incoming[0].hi, 5.0)
            }
            _ => panic!("private domain lineage missing"),
        }
        let owner = Arc::new(Mutex::new(Context::new(&source, None).unwrap()));
        {
            let mut exact = owner.lock().unwrap();
            let remaining = 32 * 1024 * 1024 - exact.stats().payload;
            exact
                .charge_capture(0, 0, remaining - 2 * std::mem::size_of::<Interval>() + 1)
                .unwrap();
        }
        let refused = PresolveContext::with_exact(private, Arc::clone(&owner));
        assert!(matches!(refused.exact, Err(Refusal::Budget)));
        assert!(matches!(
            refused.domain_scope,
            super::super::pass::DomainScope::Refused
        ));
        assert!(refused.bounds.is_empty());
        assert_eq!(owner.lock().unwrap().refusal(), Some(Refusal::Budget));
    }
}
