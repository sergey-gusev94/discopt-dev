//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Row/column equilibration scaling (E1 of the presolve roadmap).
//!
//! ## What this pass does
//!
//! Computes Curtis–Reid-style geometric-mean scale factors for the
//! linear part of the model and stores them on the pass delta. The pass
//! itself does not rewrite the model — it only emits the numbers.
//!
//! **What actually consumes this, as of the diagnostics change.** The two
//! *dynamic ranges* have a consumer: they ride the delta out to Python and
//! are read directly by `PyModelRepr::scaling_diagnostics`, which backs the
//! once-per-solve "badly scaled model" warning in `solver.py`. The *scale
//! factors* still have none — no LP, NLP or IPM path reads `row_scales` /
//! `col_scales` off the delta, and the `scaling` pass is off by default in
//! `_relax/presolve_pipeline.py`. This paragraph used to assert the
//! opposite ("downstream solvers can apply them consistently", below, as if
//! it were shipped behaviour); it was aspirational when written and was
//! never true. Applying the factors changes the LP the solver sees, so it
//! is a bound-changing change under CLAUDE.md §5 and needs a differential
//! panel before any path may consume them. Do not read the "Why this is a
//! presolve pass" section below as a description of what happens today.
//!
//! For each linear constraint `Σ a_ij x_j  ⊙  b_i`, define
//!
//! ```text
//!     row_scale[i]  = 1 / sqrt(max_j |a_ij| · min_{j: a_ij ≠ 0} |a_ij|)
//!     col_scale[j]  = 1 / sqrt(max_i |a_ij| · min_{i: a_ij ≠ 0} |a_ij|)
//! ```
//!
//! Constraints with no linear part contribute `1.0` (identity scale).
//! Variables that appear in no linear constraint contribute `1.0`.
//!
//! ## Why this is a presolve pass
//!
//! Today, every solver (LP, NLP, IPM) computes its own scaling and
//! they sometimes disagree, which costs cache and cross-checks. By
//! pinning the scaling decision in presolve and surfacing it in the
//! delta, every downstream solver can apply the same factors. The
//! actual application is deferred to the solver — the pass is purely
//! diagnostic.
//!
//! ## Reference
//!
//! Curtis & Reid (1972), *On the automatic scaling of matrices for
//! Gaussian elimination*. The geometric-mean balance is the simplest
//! choice that handles wide dynamic ranges; richer iterative schemes
//! (Sinkhorn, Knight–Ruiz) are a future replacement.
//!
//! ## Work budget (#1686)
//!
//! Each row is expanded with [`try_polynomial_budgeted`], not the unbounded
//! [`super::polynomial::try_polynomial`]. This runs before the solve's time
//! limit (from `solver.py`'s `_check_model_scaling`), and a row that is a
//! product of `k` width-`w` sums expands to `w^k` monomials only to be
//! discarded for having degree > 1: measured, a 9 x 7 product held a
//! `time_limit=5` solve for ~115 s before branch and bound started. The
//! budget is an operation count (never a clock, #912), in two currencies
//! (see [`PolyBudget`]):
//!
//! - *expansion* (cross-products of non-constant polynomials):
//!   [`ROW_EXPANSION_BUDGET`] per row and [`MODEL_EXPANSION_BUDGET`] for the
//!   whole pass, so many individually-affordable rows cannot add up to an
//!   unbounded total;
//! - *linear* (node visits, leaf monomials, constant-factor copies):
//!   proportional to the arena size, per row and per pass. An unshared
//!   linear row spends roughly its own node count, so this only bites on
//!   shared subtrees re-walked as a tree.
//!
//! A row that exhausts either is **abstained on** exactly like a
//! non-polynomial row: it contributes nothing and keeps identity scale. It
//! is counted in [`ScalingStats::rows_over_budget`] so the diagnostic says
//! it did not look, rather than reading as "this row is fine". Within budget
//! the result is bit-identical to the unbudgeted expansion.
//!
//! ## Determinism
//!
//! Constraints and variables are scanned in their natural order; min
//! / max are taken over `f64` with explicit handling of zeros. No
//! `HashMap` iteration on the hot path.

use crate::expr::ModelRepr;

/// Expansion units (monomials created by multiplying two non-constant
/// polynomials) one row may spend before it is abstained on. A row that can
/// contribute to equilibration has degree ≤ 1, which needs no genuine
/// expansion unless products cancel; this leaves ample room for that.
pub const ROW_EXPANSION_BUDGET: u64 = 200_000;

/// Expansion units the whole pass may spend across all rows (#1456's lesson:
/// a per-row limit alone bounds nothing over many rows).
pub const MODEL_EXPANSION_BUDGET: u64 = 2_000_000;

/// Linear allowance per row is `LINEAR_ARENA_FACTOR * arena.len() +
/// LINEAR_BASE`; for the pass it is four times that.
pub const LINEAR_ARENA_FACTOR: u64 = 4;
/// See [`LINEAR_ARENA_FACTOR`].
pub const LINEAR_BASE: u64 = 100_000;

/// Per-pass scaling diagnostics.
#[derive(Debug, Clone, Default)]
pub struct ScalingStats {
    /// Number of linear constraints whose coefficients were sampled.
    pub linear_rows_sampled: usize,
    /// Largest ratio (max / min) observed in any single row before
    /// scaling. A useful single-number diagnostic for badly scaled
    /// inputs.
    pub worst_row_dynamic_range: f64,
    /// Largest ratio (max / min) observed in any single column before
    /// scaling.
    pub worst_col_dynamic_range: f64,
    /// Index of the constraint attaining `worst_row_dynamic_range`,
    /// and of the variable attaining `worst_col_dynamic_range`.
    /// `None` when no linear row (resp. column) was sampled.
    ///
    /// The ranges alone say "something in this model is badly scaled"
    /// without saying *what*, which a user cannot act on. The maxima
    /// are taken in a loop that already knows the index, so recording
    /// it is free and turns the number into a pointer at the offending
    /// row or column.
    pub worst_row_index: Option<usize>,
    /// See [`Self::worst_row_index`].
    pub worst_col_index: Option<usize>,
    /// Rows whose polynomial expansion exceeded the work budget and were
    /// therefore not examined (#1686). Nonzero means the reported ranges
    /// cover only the rows that were.
    pub rows_over_budget: usize,
}

/// Scale-factor result of running [`compute_equilibration`].
#[derive(Debug, Clone, Default)]
pub struct ScalingFactors {
    /// One scale per constraint. Identity (`1.0`) for non-linear or
    /// empty rows.
    pub row_scales: Vec<f64>,
    /// One scale per variable block. Identity (`1.0`) for variables
    /// that appear in no linear constraint.
    pub col_scales: Vec<f64>,
}

/// Compute equilibration factors. Pure function; does not mutate the
/// model. Returns the factors and a `ScalingStats` summary.
pub fn compute_equilibration(model: &ModelRepr) -> (ScalingFactors, ScalingStats) {
    // Suspended until its full source/consequence contract is qualified.
    (
        ScalingFactors {
            row_scales: vec![1.0; model.constraints.len()],
            col_scales: vec![1.0; model.variables.len()],
        },
        ScalingStats::default(),
    )
}
