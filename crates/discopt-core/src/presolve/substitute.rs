//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Batch substitution-graph aggregator — P2(a′) item (i) (issue #844).
//!
//! ## Why this exists
//!
//! [`super::aggregate::aggregate_variables`] and
//! [`super::eliminate::eliminate_variables`] both require the eliminated
//! variable to appear in **exactly one expression** (its defining equality and
//! nowhere else), and both rescan every constraint per aggregation. The
//! P2(a) entry experiment (`docs/dev/sota-parity-analysis-2026-07-27.md`)
//! measured the consequences on `watercontamination0202` (106,711 vars,
//! 106,201 linear equalities): 342 aggregations in 30 s (≈11/s, projecting
//! ~2.6 h) for a 1.00× reduction, against SCIP's 189× in 0.19 s.
//!
//! This pass removes both limitations at once:
//!
//! 1. **Substitute-everywhere semantics.** An eliminated variable is rewritten
//!    out of *every* expression it appears in — inequalities, nonlinear rows
//!    and the objective included — not just its defining equality.
//! 2. **One rewrite pass.** All definitions are resolved *first* (into affine
//!    maps onto a surviving representative), then a single walk over the
//!    expression DAG applies every substitution and the variable renumbering
//!    together. Cost is O(nnz + nodes + eliminations·α) rather than
//!    O(eliminations × rows).
//!
//! ## The transform
//!
//! Every `Eq` row with a linear (total-degree-1) body is resolved into
//! *representative space* by the union-find below. A row that lands on
//!
//! ```text
//!   one representative:   A·x_r == R          ⇒  x_r fixed to R/A
//!   two representatives:  A·x_p + B·x_q == R  ⇒  x_p = (−B/A)·x_q + R/A
//! ```
//!
//! contributes an elimination. The union-find carries an **affine potential**:
//! each non-root block `i` stores `x_i = coeff_i · x_parent(i) + offset_i`, and
//! `find` composes the maps along the path (with path compression). Chains of
//! arbitrary depth therefore collapse to a *direct* definition on the class
//! representative, which is why postsolve needs no topological ordering (see
//! [`postsolve_point`]).
//!
//! A row whose variables all resolve to representatives that are already
//! related — the **cycle** case — carries no new elimination: it is rejected
//! and left in the model, where FBBT/redundancy can act on it. Rejecting
//! rather than "simplifying" keeps this pass an exact reformulation.
//!
//! ## Exactness
//!
//! The transform is an equivalence, not a relaxation. For every eliminated
//! block `e` with `x_e = c·x_s + o`:
//!
//! - the defining row is dropped, and it holds by construction at any point of
//!   the reduced model lifted through the definition;
//! - `x_e ∈ [l_e, u_e]` is an interval constraint on a *bijective* affine
//!   image of `x_s`, so it transfers **exactly** onto `x_s`'s bounds
//!   (`scale_interval` below). Nothing is dropped and nothing is relaxed.
//!
//! Consequently: #eliminated blocks == #dropped rows exactly (asserted), the
//! objective value is preserved, and a feasible point of the reduced model
//! lifts to a feasible point of the original.
//!
//! ## Numerical guards (why these thresholds)
//!
//! Substituting `x = m·y + q` multiplies every coefficient on `x` by `m` and
//! injects `q` into every row's constant. Unchecked, a near-zero pivot turns a
//! well-scaled model into an ill-conditioned one, so a candidate is rejected
//! (the row is *kept* — nothing is lost but the reduction) when:
//!
//! - the pivot is below [`MIN_PIVOT_ABS`] in absolute value: at that magnitude
//!   a coefficient is indistinguishable from a structural zero produced by
//!   cancellation while resolving the row into representative space;
//! - the pivot is below [`PIVOT_REL`] times the row's largest resolved
//!   coefficient, which caps the per-step multiplier `|m|` at `1/PIVOT_REL`;
//! - the *composed* multiplier or offset anywhere in the merged class would
//!   exceed [`MAX_ABS_COEFF`] / [`MAX_ABS_OFFSET`]. Chains compose
//!   multiplicatively, so a per-step cap alone does not bound a chain; the
//!   union-find carries a per-class running maximum and a union is rejected
//!   *before* it is applied when the merge would breach the cap.
//!
//! Both caps are on measurable quantities and every rejection is counted in
//! [`SubstitutionStats`], so a disappointing reduction can be attributed
//! rather than guessed at.
//!
//! ## Scope (v0)
//!
//! - Eliminated blocks must be **continuous**, **scalar** (`size == 1`) and
//!   have exactly one `Variable` leaf in the arena. Integer/binary blocks are
//!   never eliminated (substituting them out would move an integrality
//!   requirement onto an affine image of another variable); they may serve as
//!   *sources*, which is sound precisely because the eliminated variable is
//!   continuous.
//! - Only rows resolving to ≤ 2 representatives define a substitution.
//!   General ≥3-variable Gaussian elimination is item (ii) of the P2(a′)
//!   scope and is not done here.
//! - Rows with more than [`MAX_ROW_TERMS`] linear monomials are skipped as
//!   definition candidates (resolving them is quadratic in the term count and
//!   they are never doubletons); they are of course still *rewritten*.
//!
//! ## Determinism
//!
//! Rows are processed in `model.constraints` order; ties in pivot choice break
//! on the lower block index; eliminated blocks are emitted in ascending block
//! order; `HashMap`s are only point-queried, never iterated on a result path.

use crate::expr::ModelRepr;

/// Smallest absolute pivot coefficient accepted for a substitution.
pub const MIN_PIVOT_ABS: f64 = 1e-9;
/// Smallest pivot accepted *relative* to the row's largest resolved
/// coefficient. Caps the per-step substitution multiplier at `1 / PIVOT_REL`.
pub const PIVOT_REL: f64 = 1e-6;
/// Cap on the composed multiplier `|c|` of any eliminated block's definition.
pub const MAX_ABS_COEFF: f64 = 1e6;
/// Cap on the composed offset `|o|` of any eliminated block's definition.
pub const MAX_ABS_OFFSET: f64 = 1e9;
/// Maximum linear monomials in a row considered as a definition candidate.
pub const MAX_ROW_TERMS: usize = 64;

/// How an eliminated variable is recovered from the reduced solution.
#[derive(Debug, Clone, PartialEq)]
pub enum SubstDef {
    /// `x = value` — determined by a row that resolved to a single
    /// representative (possibly after chain resolution).
    Fixed(f64),
    /// `x = coeff · x[source_block] + offset`, where `source_block` is a
    /// **surviving** block index in the *input* model's numbering.
    Affine {
        /// Input-model block index of the surviving source variable.
        source_block: usize,
        /// Multiplier.
        coeff: f64,
        /// Additive offset.
        offset: f64,
    },
}

/// One recorded elimination, in input-model block numbering.
#[derive(Debug, Clone, PartialEq)]
pub struct SubstitutionRecord {
    /// Block index of the eliminated variable in the *input* model.
    pub eliminated_block: usize,
    /// How to recover it.
    pub def: SubstDef,
}

/// Statistics and the postsolve payload from one substitution run.
#[derive(Debug, Clone, Default)]
pub struct SubstitutionStats {
    /// Number of variable blocks removed.
    pub variables_eliminated: usize,
    /// Number of equalities dropped. Always equals `variables_eliminated`.
    pub equalities_dropped: usize,
    /// Linear equality rows examined as definition candidates.
    pub candidate_rows: usize,
    /// Rows rejected because they resolved to 0 or >2 representatives.
    pub cycles_rejected: usize,
    /// Rows rejected by the pivot-magnitude guards.
    pub pivots_rejected: usize,
    /// Rows rejected because the merge would breach the coefficient/offset caps.
    pub growth_rejected: usize,
    /// Rows rejected because no resolved representative was eliminable.
    pub ineligible_rejected: usize,
    /// Set when a transferred interval is empty or a fixed value falls outside
    /// its declared bounds. The model is returned **unchanged** in that case,
    /// leaving the infeasibility for FBBT to report.
    pub infeasible_detected: bool,
    /// Set when the pass declined to apply an otherwise-computed reduction
    /// (non-finite composed definition, broken invariant). Model unchanged.
    pub aborted: Option<String>,
    /// Recovery records, one per eliminated block, ascending by block index.
    pub records: Vec<SubstitutionRecord>,
    /// `old_block -> Some(new_block)` for survivors, `None` for eliminated.
    pub block_map: Vec<Option<usize>>,
}

// ─────────────────────────────────────────────────────────────
// Union-find over variable blocks with an affine potential
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
// Public entry points
// ─────────────────────────────────────────────────────────────

/// Run the batch substitution aggregator once. Pure function.
///
/// Returns the reduced model and the stats/postsolve payload. When
/// `infeasible_detected` or `aborted` is set the **input model is returned
/// unchanged** with an empty record list, so the caller can always treat the
/// result as a drop-in replacement.
pub fn substitute_variables(model: &ModelRepr) -> (ModelRepr, SubstitutionStats) {
    // Suspended until its full source/consequence contract is qualified.
    (
        model.clone(),
        SubstitutionStats {
            block_map: (0..model.variables.len()).map(Some).collect(),
            ..Default::default()
        },
    )
}

/// Iterate [`substitute_variables`] until no further reduction, at most
/// `max_sweeps` times.
///
/// Later sweeps find definitions the first cannot: a row with three variables
/// two of which land in the same class resolves to a doubleton only after the
/// first sweep's rewrite.
///
/// Returns `(models, chain)` where `chain[i]` is sweep `i`'s stats, `models[i]`
/// is the model that sweep consumed, and `models[chain.len()]` is the final
/// reduced model. [`postsolve_chain`] inverts the sweeps in reverse order.
pub fn substitute_to_fixpoint(
    model: &ModelRepr,
    max_sweeps: usize,
) -> (Vec<ModelRepr>, Vec<SubstitutionStats>) {
    let mut models: Vec<ModelRepr> = vec![model.clone()];
    let mut chain: Vec<SubstitutionStats> = Vec::new();
    for _ in 0..max_sweeps {
        let (next, st) = substitute_variables(models.last().expect("seeded above"));
        if st.variables_eliminated == 0 {
            break;
        }
        models.push(next);
        chain.push(st);
    }
    (models, chain)
}

/// Lift a reduced-model point back to the original variable space.
///
/// `x_red` is a flat scalar vector over `reduced.n_vars`; the result is a flat
/// vector over `original.n_vars`. Because every `Affine` source is a
/// *surviving* block, one pass suffices — no topological ordering is needed.
pub fn postsolve_point(
    original: &ModelRepr,
    reduced: &ModelRepr,
    stats: &SubstitutionStats,
    x_red: &[f64],
) -> Result<Vec<f64>, String> {
    if x_red.len() != reduced.n_vars {
        return Err(format!(
            "postsolve: point has {} entries, reduced model has {} scalar vars",
            x_red.len(),
            reduced.n_vars
        ));
    }
    if stats.block_map.len() != original.variables.len() {
        return Err("postsolve: block_map length does not match the original model".to_string());
    }
    let mut out = vec![f64::NAN; original.n_vars];
    for (b, slot) in stats.block_map.iter().enumerate() {
        let Some(nb) = slot else { continue };
        let ov = &original.variables[b];
        let nv = reduced
            .variables
            .get(*nb)
            .ok_or_else(|| format!("postsolve: reduced block {nb} is out of range"))?;
        if ov.size != nv.size {
            return Err(format!(
                "postsolve: block {b} changed size during substitution"
            ));
        }
        out[ov.offset..ov.offset + ov.size].copy_from_slice(&x_red[nv.offset..nv.offset + nv.size]);
    }
    for rec in &stats.records {
        let ov = &original.variables[rec.eliminated_block];
        let v = match rec.def {
            SubstDef::Fixed(v) => v,
            SubstDef::Affine {
                source_block,
                coeff,
                offset,
            } => {
                let s = out[original.variables[source_block].offset];
                if s.is_nan() {
                    return Err(format!(
                        "postsolve: source block {source_block} was not recovered before use"
                    ));
                }
                coeff * s + offset
            }
        };
        out[ov.offset] = v;
    }
    if let Some(i) = out.iter().position(|v| v.is_nan()) {
        return Err(format!("postsolve: scalar variable {i} was never assigned"));
    }
    Ok(out)
}

/// Invert a whole chain of sweeps produced by [`substitute_to_fixpoint`].
///
/// `models[i]` is the model that sweep `i` consumed; `models[chain.len()]` is
/// the final reduced model. Sweeps are inverted in reverse order.
pub fn postsolve_chain(
    models: &[ModelRepr],
    chain: &[SubstitutionStats],
    x_red: &[f64],
) -> Result<Vec<f64>, String> {
    if models.len() != chain.len() + 1 {
        return Err(format!(
            "postsolve_chain: {} models for {} sweeps (expected {})",
            models.len(),
            chain.len(),
            chain.len() + 1
        ));
    }
    let mut x = x_red.to_vec();
    for i in (0..chain.len()).rev() {
        x = postsolve_point(&models[i], &models[i + 1], &chain[i], &x)?;
    }
    Ok(x)
}

// ─────────────────────────────────────────────────────────────
// Row extraction
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
// Single-pass rewrite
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

    fn vinfo(name: &str, lb: f64, ub: f64, ty: VarType) -> VarInfo {
        VarInfo {
            name: name.to_string(),
            var_type: ty,
            offset: 0,
            size: 1,
            shape: vec![],
            lb: vec![lb],
            ub: vec![ub],
        }
    }

    // Build `sum_i coeffs[i] * leaves[i]` as an arena expression.
    fn lin(arena: &mut ExprArena, terms: &[(f64, ExprId)]) -> ExprId {
        let mut acc: Option<ExprId> = None;
        for (c, leaf) in terms {
            let k = arena.add(ExprNode::Constant(*c));
            let t = arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: k,
                right: *leaf,
            });
            acc = Some(match acc {
                None => t,
                Some(a) => arena.add(ExprNode::BinaryOp {
                    op: BinOp::Add,
                    left: a,
                    right: t,
                }),
            });
        }
        acc.expect("at least one term")
    }

    fn finalize(mut variables: Vec<VarInfo>) -> Vec<VarInfo> {
        let mut off = 0;
        for v in variables.iter_mut() {
            v.offset = off;
            off += v.size;
        }
        variables
    }

    // x0 = 2·x1 + 1, x1 = 3·x2 + 2, x2 = 4·x3 + 3 — a chain of THREE
    // substitutions — plus one inequality and an objective in which every
    // chained variable also appears. `aggregate`/`eliminate` reject all three
    // definitions because each defined variable appears in more than one
    // expression; this pass must eliminate all three and collapse the chain
    // onto a single representative.
    fn chain_model() -> ModelRepr {
        let mut arena = ExprArena::new();
        let x: Vec<ExprId> = (0..5)
            .map(|i| scalar_var(&mut arena, &format!("x{i}"), i))
            .collect();
        let e0 = lin(&mut arena, &[(1.0, x[0]), (-2.0, x[1])]);
        let e1 = lin(&mut arena, &[(1.0, x[1]), (-3.0, x[2])]);
        let e2 = lin(&mut arena, &[(1.0, x[2]), (-4.0, x[3])]);
        let ineq = lin(
            &mut arena,
            &[(1.0, x[0]), (1.0, x[1]), (1.0, x[2]), (1.0, x[3])],
        );
        let obj = lin(&mut arena, &[(1.0, x[0]), (1.0, x[4])]);
        let variables = finalize(
            (0..5)
                .map(|i| vinfo(&format!("x{i}"), -1e3, 1e3, VarType::Continuous))
                .collect(),
        );
        ModelRepr {
            arena,
            objective: obj,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![
                ConstraintRepr {
                    body: e0,
                    sense: ConstraintSense::Eq,
                    rhs: 1.0,
                    name: None,
                },
                ConstraintRepr {
                    body: e1,
                    sense: ConstraintSense::Eq,
                    rhs: 2.0,
                    name: None,
                },
                ConstraintRepr {
                    body: e2,
                    sense: ConstraintSense::Eq,
                    rhs: 3.0,
                    name: None,
                },
                ConstraintRepr {
                    body: ineq,
                    sense: ConstraintSense::Le,
                    rhs: 100.0,
                    name: None,
                },
            ],
            variables,
            n_vars: 5,
        }
    }

    #[test]
    fn legacy_aggregate_cannot_touch_the_chain_model() {
        // Fails-before evidence: the pre-existing pass eliminates nothing here,
        // because every defined variable also appears in the inequality.
        let m = chain_model();
        let (out, stats) = super::super::aggregate::aggregate_variables(&m);
        assert_eq!(stats.variables_aggregated, 0);
        assert_eq!(out.variables.len(), 5);
    }
}
