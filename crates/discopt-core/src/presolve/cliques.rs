//! Consequential entry points in this module are suspended by the bounded
//! exact-source correction. They preserve input rows, columns and domains.
//! Historical arithmetic below is not source-certificate authority.
//!
//! Implied-clique extraction across binary variables (F2 of the
//! presolve roadmap).
//!
//! ## What this pass does
//!
//! Detects pairs of binary variables `(b_i, b_j)` that cannot
//! simultaneously equal 1 because some linear constraint forbids it.
//! Each such pair is a 2-clique (edge) in the binary conflict graph;
//! the orchestrator records them on the pass delta for downstream
//! consumers (relaxation compiler, branching, primal heuristic).
//!
//! For a `≤` constraint `Σ a_k x_k + c0  ≤  rhs`, where every term
//! involves a binary variable, two binaries `b_i` and `b_j` conflict
//! if assigning both to 1 (and every other variable at its activity-
//! minimising value) already violates the bound:
//!
//! ```text
//!     a_i + a_j + min_activity_of_rest + c0  >  rhs
//! ```
//!
//! For `≥` the same question is asked of the negated row: `b_i` and `b_j`
//! conflict if setting both to 1 (every other binary at its activity-
//! *maximising* value) already falls below the bound. `=` applies both
//! tests. Every edge, whatever the row sense, means exactly one thing:
//! **`b_i = b_j = 1` is infeasible**, so `b_i + b_j <= 1` is valid.
//!
//! #1603: the `≥` arm used to test "both at **0**" instead (a covering
//! row `b0 + b1 + b2 >= 2` produced three edges), and its consumer --
//! the root clique-cut separator -- reads every edge as "not both 1",
//! so it would have emitted `b0 + b1 + b2 <= 1`, a cut that excludes
//! every feasible point of that row.
//!
//! ## Index space
//!
//! Edges are reported in **flat column** indices (`VarInfo::offset`),
//! the index space of the solver's `x` vector. Only scalar (size-1)
//! binary blocks are inspected, so the block's offset IS its column.
//! #1603: they used to be reported as variable-*block* indices, which
//! coincide with flat columns only when every variable declared before
//! the binary is a scalar. One array variable declared first shifted
//! every edge onto the wrong columns, and the clique cut
//! `sum x_C <= 1` landed on two continuous variables, cutting off the
//! true optimum and returning a wrong `optimal`.
//!
//! ## What this pass does *not* do (yet)
//!
//! - It does not enumerate maximal cliques. Only pairwise edges are
//!   produced. Maximal-clique extension over the edge graph is a
//!   future enhancement and is what gives the full reduction in LP
//!   relaxation strength reported by Achterberg et al. (2020).
//! - It does not rewrite or replace the source constraint. The clique
//!   data appears in the delta's `structure.cliques` field; the
//!   model is unchanged.
//! - It only inspects rows whose body is a polynomial of degree ≤ 1
//!   and whose only variable factors are scalar binary variables.
//!   Mixed continuous/binary rows are skipped to keep the activity
//!   computation simple.
//!
//! ## Determinism
//!
//! Constraints are scanned in `model.constraints` order; within each
//! constraint, binary leaves are sorted by variable-block index. Pair
//! detection runs over `(i, j)` with `i < j`, so the resulting clique
//! list is canonical. No `HashMap` iteration on the hot path.

use crate::expr::ModelRepr;

/// Per-pass diagnostics for clique extraction.
#[derive(Debug, Clone, Default)]
pub struct CliqueStats {
    /// Number of constraints inspected.
    pub linear_rows_scanned: usize,
    /// Number of distinct conflict edges discovered (after dedup).
    pub edges_found: usize,
}

/// Result of [`extract_cliques`]: a list of conflict edges between
/// scalar binary variables, in FLAT COLUMN indices. Each edge is
/// `(i, j)` with `i < j`, meaning `x_i + x_j <= 1` is valid.
#[derive(Debug, Clone, Default)]
pub struct CliqueSet {
    /// Edges, sorted lexicographically by `(i, j)`.
    pub edges: Vec<(usize, usize)>,
}

/// Run binary clique extraction. Pure function; never modifies the
/// model.
pub fn extract_cliques(_model: &ModelRepr) -> (CliqueSet, CliqueStats) {
    // Suspended until its full source/consequence contract is qualified.
    (CliqueSet::default(), CliqueStats::default())
}
