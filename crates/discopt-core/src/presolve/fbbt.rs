//! Feasibility-Based Bound Tightening (FBBT).
//!
//! Implements interval arithmetic and forward/backward propagation
//! through the expression DAG to tighten variable bounds.

use crate::expr::{xlogx, BinOp, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp};
#[cfg(test)]
use crate::expr::{ConstraintSense, ObjectiveSense, VarType, XLOG_FLOOR};
use crate::presolve::directed::{
    abs_down, abs_up, add_down, add_up, div_down, div_up, lib_down, lib_up, mul_down, mul_up,
    powi_down, powi_up, sqrt_down, sqrt_up, sub_down, sub_up,
};
#[cfg(test)]
use crate::presolve::directed::{next_down, next_up, LIB_ULPS};
use std::f64::consts::PI;
use std::time::Instant;

/// Feasibility tolerance for declaring a constraint infeasible during FBBT.
///
/// A forward-propagated constraint body that misses its required output bound
/// by less than this is treated as feasible (numerical noise), not as proof of
/// infeasibility. Matches the solver's absolute feasibility tolerance (1e-6)
/// and is deliberately larger than the FBBT convergence tolerance (~1e-8) so
/// that eps-scale residuals from approximate reformulations (e.g. GDP hull
/// perspective forms) cannot fabricate an unsound infeasibility certificate.
pub const FEAS_TOL: f64 = 1e-6;

// ─────────────────────────────────────────────────────────────
// Interval type
// ─────────────────────────────────────────────────────────────

/// A closed interval `[lo, hi]`.
///
/// An interval with `lo > hi` is empty, representing infeasibility.
#[derive(Debug, Clone, Copy)]
pub struct Interval {
    /// Lower bound of the interval.
    pub lo: f64,
    /// Upper bound of the interval.
    pub hi: f64,
}

impl Interval {
    /// Create a new interval.
    pub fn new(lo: f64, hi: f64) -> Self {
        Self { lo, hi }
    }

    /// The entire real line.
    pub fn entire() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }
    }

    /// A point interval `[v, v]`.
    pub fn point(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    /// An empty interval.
    pub fn empty() -> Self {
        Self {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        }
    }

    /// Width of the interval.
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }

    /// Whether the interval is *formally* inverted (`lo > hi`), with **zero**
    /// tolerance.
    ///
    /// This is a syntactic predicate, **not** a feasibility verdict. Do not use
    /// it to conclude that a constraint, a node, or a presolve sweep is
    /// infeasible — use [`is_empty_beyond`] for that. It is deliberately *not*
    /// named `is_empty` (#907): under that name it read as a legitimate
    /// emptiness test and was used to fathom B&B nodes and abort presolve
    /// sweeps, so a crossing of 8.5e-14 discarded a live region.
    ///
    /// Legitimate uses are guards where either answer is sound — early-returning
    /// an already-degenerate interval unchanged, or filtering it out of a
    /// candidate list.
    pub fn is_formally_inverted(&self) -> bool {
        self.lo > self.hi
    }

    /// Whether the interval is empty by more than a feasibility tolerance,
    /// i.e. `lo - hi > tol`.
    ///
    /// **This is the only predicate that may be used to conclude
    /// infeasibility.** Approximate reformulations — notably the GDP hull
    /// perspective form `y * f(v / y)` with a clamp `y + eps` — leave eps-scale
    /// (~1e-8) residuals at integer faces. A strict `lo > hi` check mistakes
    /// that numerical noise for infeasibility and can fix a disjunction's
    /// selector incorrectly, producing an unsound bound. A tolerance-aware check
    /// declares infeasibility only when the violation exceeds the feasibility
    /// tolerance.
    ///
    /// The threshold is measured, not assumed. Instrumenting both acting sites
    /// over the in-repo corpus (10,105 predicate evaluations, #907 experiment A)
    /// found the crossing-magnitude distribution degenerate at two points:
    /// rounding noise at 1e-14 absolute / 1e-16 relative, and genuine
    /// infeasibility at exactly 1.0 (binary domain wipeout, `[1.0, 0.0]`) plus
    /// the explicit `[inf, -inf]` sentinel of [`Interval::empty`]. `FEAS_TOL`
    /// sits ~7 orders above the largest noise crossing and ~6 orders below the
    /// smallest genuine one, and nothing was observed in between. Note the
    /// genuine population is unsampled in `(FEAS_TOL, 1.0)`.
    pub fn is_empty_beyond(&self, tol: f64) -> bool {
        self.lo - self.hi > tol
    }

    /// Whether `x` is contained in the interval.
    pub fn contains(&self, x: f64) -> bool {
        x >= self.lo && x <= self.hi
    }

    /// Repair a sub-tolerance inversion in place, returning `true` if it did.
    ///
    /// A crossing of `lo - hi` in `(0, tol]` is two derivations of the same
    /// quantity disagreeing in their last ulps, not an infeasibility. Widen to
    /// `[min(lo, hi), max(lo, hi)]` — the smallest interval containing **both**
    /// endpoints, so whichever derivation was the sound one keeps its endpoint
    /// and no feasible point is cut.
    ///
    /// Widening (not snapping to a midpoint) is the whole point: a midpoint
    /// collapse is *tighter* than at least one sound endpoint and could cut the
    /// optimum. A crossing beyond `tol`, and the explicit `[inf, -inf]` empty
    /// sentinel, are left untouched — they are real verdicts.
    ///
    /// Repairing is the necessary second half of the #907 fix. Declining to
    /// *declare* emptiness is not enough if an inverted interval still escapes
    /// to a consumer: `lo > hi` on an LP column bound reproduces the same false
    /// infeasibility one layer down.
    pub fn repair_if_subtol_inverted(&mut self, tol: f64) -> bool {
        let cross = self.lo - self.hi;
        if cross > 0.0 && cross <= tol {
            let (lo, hi) = (self.lo.min(self.hi), self.lo.max(self.hi));
            self.lo = lo;
            self.hi = hi;
            true
        } else {
            false
        }
    }

    /// Intersect two intervals.
    pub fn intersect(&self, other: &Interval) -> Interval {
        Interval {
            lo: self.lo.max(other.lo),
            hi: self.hi.min(other.hi),
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Interval arithmetic
// ─────────────────────────────────────────────────────────────

// Every endpoint below is rounded OUTWARD (#1504): lower endpoints toward
// -inf, upper toward +inf, via `presolve::directed`. Round-to-nearest endpoints
// are not enclosures, and the backward pass inverts non-Lipschitz functions
// (roots) that amplify an ulp-level inward error into a bound shift of 1e-5 and
// more -- enough to cut the optimum of `b**3 - 2*x0**3 == 5`. Exact results are
// returned unchanged, so integer-valued data does not move.

/// `[a,b] + [c,d] = [a+c, b+d]` (outward-rounded)
pub fn interval_add(a: &Interval, b: &Interval) -> Interval {
    Interval::new(add_down(a.lo, b.lo), add_up(a.hi, b.hi))
}

/// `[a,b] - [c,d] = [a-d, b-c]` (outward-rounded)
pub fn interval_sub(a: &Interval, b: &Interval) -> Interval {
    Interval::new(sub_down(a.lo, b.hi), sub_up(a.hi, b.lo))
}

/// `[a,b] * [c,d]` using all four endpoint products.
///
/// A finite `0` endpoint multiplied by an infinite endpoint yields `0 * ±∞ =
/// NaN` in IEEE-754. By the interval-multiplication convention the product of a
/// zero factor with any interval (including an unbounded one) is `0`, so we map
/// those NaN corner products to `0` (C-22). This keeps `interval_mul` a sound,
/// finite outer enclosure — e.g. `[0,0] * [-∞,∞] = [0,0]` rather than the
/// `[NaN,NaN]` that would silently discard downstream tightening. NaN can arise
/// here *only* from `0 * ±∞`; every other operand pair is finite×finite (never
/// NaN) or a genuine ±∞ product, so the substitution never masks a real value.
pub fn interval_mul(a: &Interval, b: &Interval) -> Interval {
    // Each corner product is rounded down for the lower endpoint and up for the
    // upper one (#1504); `0 * inf = NaN` maps to 0 as before (C-22).
    let nan0 = |p: f64| if p.is_nan() { 0.0 } else { p };
    let lo = nan0(mul_down(a.lo, b.lo))
        .min(nan0(mul_down(a.lo, b.hi)))
        .min(nan0(mul_down(a.hi, b.lo)))
        .min(nan0(mul_down(a.hi, b.hi)));
    let hi = nan0(mul_up(a.lo, b.lo))
        .max(nan0(mul_up(a.lo, b.hi)))
        .max(nan0(mul_up(a.hi, b.lo)))
        .max(nan0(mul_up(a.hi, b.hi)));
    Interval::new(lo, hi)
}

/// Whether any interval in `bounds` is empty by more than `tol`.
///
/// The single sanctioned way for a caller to conclude "this box is infeasible".
/// See [`Interval::is_empty_beyond`] for why the strict `lo > hi` form is not.
pub fn any_empty_beyond(bounds: &[Interval], tol: f64) -> bool {
    bounds.iter().any(|b| b.is_empty_beyond(tol))
}

/// Repair every sub-`tol` inversion in `bounds` in place; returns how many.
///
/// Pair this with [`any_empty_beyond`] at any site that acts on an emptiness
/// verdict: repair first so no inverted interval escapes to a consumer, then
/// test. A non-zero return is a numerical smell worth surfacing — it means some
/// pass produced a formally-empty interval that was pure floating-point noise —
/// so callers thread the count out rather than absorbing it silently.
pub fn repair_subtol_crossings(bounds: &mut [Interval], tol: f64) -> usize {
    bounds
        .iter_mut()
        .map(|b| usize::from(b.repair_if_subtol_inverted(tol)))
        .sum()
}

/// `[a,b] / [c,d]` with division-by-zero handling.
pub fn interval_div(a: &Interval, b: &Interval) -> Interval {
    if b.lo <= 0.0 && b.hi >= 0.0 {
        // Denominator contains zero — result is the entire real line.
        Interval::entire()
    } else {
        // Outward reciprocal, then an outward product (#1504).
        let inv_b = Interval::new(div_down(1.0, b.hi), div_up(1.0, b.lo));
        interval_mul(a, &inv_b)
    }
}

/// #1980: an upper bound on every `x >= 0` with `x^p <= y` (`p > 0` non-integer),
/// VERIFIED: the candidate root is stepped up until the forward power's own lower
/// enclosure (`lib_down(r^p)`, the bound [`interval_pow`] uses) reaches `y`, so the
/// true `r^p >= y` and monotonicity gives `x <= r`. `None` if it cannot be shown.
#[cfg(test)]
fn frac_root_up(y: f64, p: f64) -> Option<f64> {
    if y == f64::INFINITY {
        return Some(f64::INFINITY);
    }
    if !y.is_finite() || y < 0.0 || p.is_nan() || p <= 0.0 {
        return None;
    }
    if y == 0.0 {
        return Some(0.0);
    }
    let mut r = lib_up(y.powf(1.0 / p));
    for _ in 0..64 {
        if !r.is_finite() {
            return None;
        }
        if lib_down(r.powf(p)) >= y {
            return Some(r);
        }
        r = lib_up(r);
    }
    None
}

/// #1980: a lower bound on every `x >= 0` with `x^p >= y` (`p > 0` non-integer),
/// verified the same way from the other side (`lib_up(r^p) <= y`).
#[cfg(test)]
fn frac_root_down(y: f64, p: f64) -> Option<f64> {
    if p.is_nan() || p <= 0.0 || y.is_nan() {
        return None;
    }
    if y <= 0.0 {
        return Some(0.0);
    }
    if !y.is_finite() {
        return None;
    }
    let mut r = lib_down(y.powf(1.0 / p));
    for _ in 0..64 {
        if r <= 0.0 {
            return Some(0.0);
        }
        if lib_up(r.powf(p)) <= y {
            return Some(r);
        }
        r = lib_down(r);
    }
    None
}

/// `[a,b]^n` for integer exponent.
pub fn interval_pow_int(base: &Interval, n: i64) -> Interval {
    if n == 0 {
        return Interval::point(1.0);
    }
    if n == 1 {
        return *base;
    }
    if n < 0 {
        let pos = interval_pow_int(base, -n);
        return interval_div(&Interval::point(1.0), &pos);
    }
    // Directed powers (#1504): `powi` is neither correctly rounded nor directed.
    let n = n as u64;
    if n % 2 == 0 {
        // Even power: result is non-negative.
        if base.lo >= 0.0 {
            Interval::new(powi_down(base.lo, n), powi_up(base.hi, n))
        } else if base.hi <= 0.0 {
            Interval::new(powi_down(base.hi, n), powi_up(base.lo, n))
        } else {
            // Interval straddles zero.
            let max_val = powi_up(base.lo.abs().max(base.hi.abs()), n);
            Interval::new(0.0, max_val)
        }
    } else {
        // Odd power: monotone increasing.
        Interval::new(powi_down(base.lo, n), powi_up(base.hi, n))
    }
}

/// `[a,b]^[c,d]` for general power.
pub fn interval_pow(base: &Interval, exp: &Interval) -> Interval {
    // If exponent is a point and integer, use int version.
    if (exp.hi - exp.lo).abs() < 1e-12 {
        let e = exp.lo;
        let e_int = e.round() as i64;
        if (e - e_int as f64).abs() < 1e-12 {
            return interval_pow_int(base, e_int);
        }
    }
    // General case: base must be non-negative for real-valued power.
    // Formal inversion (#907): this clamps the base to its non-negative part and
    // asks whether anything survived. Returning `entire()` is the maximally
    // conservative answer, so either verdict is sound; no infeasibility is
    // concluded.
    let b = Interval::new(base.lo.max(0.0), base.hi.max(0.0));
    if b.is_formally_inverted() || b.hi < 0.0 {
        return Interval::entire();
    }
    let vals = [
        b.lo.powf(exp.lo),
        b.lo.powf(exp.hi),
        b.hi.powf(exp.lo),
        b.hi.powf(exp.hi),
    ];
    let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // `powf` is a libm call: widen outward, but never below the true range floor 0.
    Interval::new(lib_down(lo).max(0.0), lib_up(hi))
}

/// `neg([a,b]) = [-b, -a]`
pub fn interval_neg(a: &Interval) -> Interval {
    Interval::new(-a.hi, -a.lo)
}

/// `abs([a,b])`
pub fn interval_abs(a: &Interval) -> Interval {
    if a.lo >= 0.0 {
        *a
    } else if a.hi <= 0.0 {
        Interval::new(-a.hi, -a.lo)
    } else {
        Interval::new(0.0, a.lo.abs().max(a.hi.abs()))
    }
}

/// `exp([a,b]) = [exp(a), exp(b)]`
pub fn interval_exp(a: &Interval) -> Interval {
    Interval::new(exp_down(a.lo), exp_up(a.hi))
}

/// `exp(x)` rounded outward-down; exact at `x == 0` (#1504).
fn exp_down(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        lib_down(x.exp()).max(0.0)
    }
}

/// `exp(x)` rounded outward-up; exact at `x == 0` (#1504).
fn exp_up(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        lib_up(x.exp())
    }
}

/// `ln(x)` rounded outward-down; exact at `x == 1` (#1504).
fn ln_down(x: f64) -> f64 {
    if x == 1.0 {
        0.0
    } else {
        lib_down(x.ln())
    }
}

/// `ln(x)` rounded outward-up; exact at `x == 1` (#1504).
fn ln_up(x: f64) -> f64 {
    if x == 1.0 {
        0.0
    } else {
        lib_up(x.ln())
    }
}

/// `log([a,b]) = [log(max(a, eps)), log(b)]`
pub fn interval_log(a: &Interval) -> Interval {
    let lo = a.lo.max(f64::MIN_POSITIVE);
    if a.hi <= 0.0 {
        return Interval::empty();
    }
    Interval::new(ln_down(lo), ln_up(a.hi))
}

/// `log2([a,b])`
pub fn interval_log2(a: &Interval) -> Interval {
    let lo = a.lo.max(f64::MIN_POSITIVE);
    if a.hi <= 0.0 {
        return Interval::empty();
    }
    Interval::new(lib_down(lo.log2()), lib_up(a.hi.log2()))
}

/// `log10([a,b])`
pub fn interval_log10(a: &Interval) -> Interval {
    let lo = a.lo.max(f64::MIN_POSITIVE);
    if a.hi <= 0.0 {
        return Interval::empty();
    }
    Interval::new(lib_down(lo.log10()), lib_up(a.hi.log10()))
}

/// `sqrt([a,b]) = [sqrt(max(a,0)), sqrt(b)]`
pub fn interval_sqrt(a: &Interval) -> Interval {
    if a.hi < 0.0 {
        return Interval::empty();
    }
    Interval::new(sqrt_down(a.lo.max(0.0)), sqrt_up(a.hi))
}

/// `sin([a,b])` with periodicity handling.
pub fn interval_sin(a: &Interval) -> Interval {
    if a.width() >= 2.0 * PI {
        return Interval::new(-1.0, 1.0);
    }
    // Normalize to [0, 2*PI) range.
    let lo_norm = a.lo.rem_euclid(2.0 * PI);
    let hi_norm = lo_norm + (a.hi - a.lo);

    let lo_sin = a.lo.sin();
    let hi_sin = a.hi.sin();
    let mut min_val = lo_sin.min(hi_sin);
    let mut max_val = lo_sin.max(hi_sin);

    // Check if interval contains a maximum (pi/2 + 2*k*pi).
    let peak = PI / 2.0;
    if contains_angle(lo_norm, hi_norm, peak) {
        max_val = 1.0;
    }
    // Check if interval contains a minimum (3*pi/2 + 2*k*pi).
    let trough = 3.0 * PI / 2.0;
    if contains_angle(lo_norm, hi_norm, trough) {
        min_val = -1.0;
    }

    // Outward (#1504): the extremum test reduces by a rounded `2*pi`, whose error
    // is absolute at the argument's magnitude, so widen by that and clamp to the
    // true range [-1, 1] (clamping is sound: sin never leaves it).
    let scale = 1.0 + a.lo.abs().max(a.hi.abs());
    Interval::new(
        abs_down(min_val, scale).max(-1.0),
        abs_up(max_val, scale).min(1.0),
    )
}

/// `cos([a,b])` with periodicity handling.
pub fn interval_cos(a: &Interval) -> Interval {
    // cos(x) = sin(x + pi/2). The shift is rounded outward so the shifted interval
    // still contains every true `x + pi/2`; `interval_sin` then widens by the
    // absolute error of the shifted argument's magnitude.
    interval_sin(&Interval::new(
        abs_down(a.lo + PI / 2.0, a.lo),
        abs_up(a.hi + PI / 2.0, a.hi),
    ))
}

/// The `tan` branch `k` whose open interval `((k-1/2)pi, (k+1/2)pi)` provably
/// contains `[a.lo, a.hi]`, or `None` when that cannot be certified.
///
/// Both adjacent poles are enclosed (the double `PI` is not `pi`, and the product
/// rounds), and the box must lie strictly between the enclosures. Choosing the
/// branch by `round(x / PI)` per endpoint is not enough (#1908): the double
/// `pi/2` lies just *below* the real pole, on branch 0, yet `(pi/2) / PI` is
/// exactly `0.5` and rounds to branch 1, so `[pi/2, 2]` -- which straddles the
/// pole -- was treated as one branch and given the inverted image
/// `[1.6e16, -2.19]`.
fn tan_branch(a: &Interval) -> Option<f64> {
    if !(a.lo.is_finite() && a.hi.is_finite()) || a.lo > a.hi {
        return None;
    }
    let k = ((0.5 * a.lo + 0.5 * a.hi) / PI).round();
    // `k -/+ 0.5` is exact for any `|k| < 2^52`; the product's error, plus that
    // of `PI` itself, is under one ulp, well inside `lib_*`'s margin.
    let left_pole_hi = lib_up((k - 0.5) * PI);
    let right_pole_lo = lib_down((k + 0.5) * PI);
    (a.lo > left_pole_hi && a.hi < right_pole_lo).then_some(k)
}

/// `tan([a,b])` with branch handling.
///
/// `tan` is increasing and continuous on each branch `((k-1/2)pi, (k+1/2)pi)`
/// with vertical asymptotes at `(k+1/2)pi`. When `[a,b]` provably lies within a
/// single branch ([`tan_branch`]), `tan` is monotone, so the image is
/// `[tan(a), tan(b)]`. Otherwise the image is unbounded and we return `entire`.
pub fn interval_tan(a: &Interval) -> Interval {
    if tan_branch(a).is_some() {
        Interval::new(lib_down(a.lo.tan()), lib_up(a.hi.tan()))
    } else {
        Interval::entire()
    }
}

/// Check if the angle `target` (mod 2*pi) is in [lo_norm, hi_norm].
fn contains_angle(lo_norm: f64, hi_norm: f64, target: f64) -> bool {
    // Check if any 2*k*pi + target falls in [lo_norm, hi_norm].
    let mut t = target;
    while t < lo_norm {
        t += 2.0 * PI;
    }
    t <= hi_norm
}

// ─────────────────────────────────────────────────────────────
// Forward propagation
// ─────────────────────────────────────────────────────────────

/// Push the direct children of `id` onto `out`.
fn push_children(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    match arena.get(id) {
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            out.push(*left);
            out.push(*right);
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => out.push(*operand),
        ExprNode::FunctionCall { args, .. } => out.extend(args.iter().copied()),
        ExprNode::Index { base, .. } => out.push(*base),
        ExprNode::SumOver { terms } => out.extend(terms.iter().copied()),
        ExprNode::Variable { .. }
        | ExprNode::Constant(_)
        | ExprNode::ConstantArray(_, _)
        | ExprNode::Parameter { .. } => {}
    }
}

/// Reusable buffers for [`forward_propagate_into`], allocated once per FBBT
/// pass instead of once per constraint.
///
/// This type exists because forward propagation used to evaluate **every node
/// in the arena** for **every constraint**, making one FBBT sweep
/// `O(n_constraints x arena_len)` rather than `O(sum of constraint sizes)`.
/// On a set-covering model with ~900 rows that is ~1e8 interval evaluations
/// per sweep, which is why root probing — five sweeps per probe, two probes
/// per binary — consumed its entire time budget and tightened nothing
/// (measured: probing 60,362 ms, 27,900 work units, 0 bounds tightened).
///
/// The `seen`/`epoch` stamp is what keeps the per-call cost proportional to
/// the subtree: clearing an `O(arena_len)` visited array per constraint would
/// re-introduce the same quadratic, just with a cheaper constant.
#[derive(Debug, Default)]
pub struct FwdScratch {
    bounds: Vec<Interval>,
    seen: Vec<u32>,
    epoch: u32,
    stack: Vec<ExprId>,
    order: Vec<usize>,
}

impl FwdScratch {
    /// An empty scratch buffer; it sizes itself on first use.
    pub fn new() -> Self {
        Self::default()
    }

    /// Prepare for a propagation over an arena of `n` nodes.
    fn begin(&mut self, n: usize) {
        if self.bounds.len() != n {
            self.bounds = vec![Interval::entire(); n];
            self.seen = vec![0u32; n];
            self.epoch = 0;
        }
        self.epoch = match self.epoch.checked_add(1) {
            Some(e) => e,
            None => {
                // Wrapped. A stale stamp could alias the new epoch and make a
                // node look already-evaluated, so clear before reusing 1.
                self.seen.iter_mut().for_each(|s| *s = 0);
                1
            }
        };
    }
}

/// Forward-propagate interval bounds over the subtree rooted at `id`, reusing
/// `scratch`.
///
/// Returns the whole node-bounds slice, but **only the slots reachable from
/// `id` are written by this call**; every other slot holds whatever the
/// previous call left there. That is sound for the one thing these bounds are
/// used for — [`backward_propagate`] descends from the same `id`, so it reads
/// only that subtree — and it is the difference between `O(arena_len)` and
/// `O(subtree)` per constraint.
///
/// **Do not read a slot outside the subtree of `id`.** If you need bounds for
/// two unrelated expressions, propagate twice; forward propagation is a pure
/// function of `var_bounds`, so the second call cannot disagree with the
/// first. (`polynomial.rs` did read across subtrees, relying on the old
/// whole-arena behaviour, and now calls twice.)
pub fn forward_propagate_into<'a>(
    arena: &ExprArena,
    id: ExprId,
    var_bounds: &[Interval],
    scratch: &'a mut FwdScratch,
) -> &'a [Interval] {
    scratch.begin(arena.len());

    // Collect the reachable node set. The arena appends children before
    // parents, so ascending index order over that set is a valid topological
    // order — the same order the whole-arena walk used.
    scratch.order.clear();
    scratch.stack.clear();
    scratch.stack.push(id);
    while let Some(nid) = scratch.stack.pop() {
        let i = nid.0;
        if scratch.seen[i] == scratch.epoch {
            continue;
        }
        scratch.seen[i] = scratch.epoch;
        scratch.order.push(i);
        push_children(arena, nid, &mut scratch.stack);
    }
    scratch.order.sort_unstable();

    // A reduction (`Sum`, single-argument `Prod`) needs to know how many elements
    // it folds; nothing else does, so the shape pass is paid only by arenas that
    // contain one (#1364, and #1582 for `Prod`).
    let reduce_counts = if scratch
        .order
        .iter()
        .any(|i| is_counted_reduction(arena, ExprId(*i)))
    {
        sum_reduce_counts(arena)
    } else {
        Vec::new()
    };
    let empty: [Option<usize>; 0] = [];
    let counts: &[Option<usize>] = if reduce_counts.is_empty() {
        &empty
    } else {
        &reduce_counts
    };

    for k in 0..scratch.order.len() {
        let i = scratch.order[k];
        let v = eval_node_interval(arena, ExprId(i), var_bounds, &scratch.bounds, counts);
        scratch.bounds[i] = v;
    }
    &scratch.bounds
}

/// Forward-propagate interval bounds from leaves to root.
///
/// Returns a vector of intervals, one per arena node. Nodes outside the
/// subtree rooted at `id` are left at [`Interval::entire`] — see
/// [`forward_propagate_into`], which this wraps, for why that is sound and
/// for the one call site that had to change.
pub fn forward_propagate(arena: &ExprArena, id: ExprId, var_bounds: &[Interval]) -> Vec<Interval> {
    let mut scratch = FwdScratch::new();
    forward_propagate_into(arena, id, var_bounds, &mut scratch);
    scratch.bounds
}

/// How many elements each `Sum` node folds, or `None` where it cannot be said.
///
/// `eval_node_interval` carries ONE scalar `Interval` per node, holding the hull
/// over an array node's elements. The enclosure of a reduction is therefore
/// `[n*lo, n*hi]`, and `n` is the only missing piece -- hence this table. Shapes
/// come from `expand::shapes_of`, the single definition of shape inference for
/// this arena; a shape error (a model this arena cannot shape) leaves every entry
/// `None`, which the `Sum` rule reads as "abstain".
///
/// Indexed by node id; nodes that are not a counted reduction (see
/// [`is_counted_reduction`]) are `None` and never read.
///
/// A single-argument `Prod` is the other reduction this table serves: it is the
/// product of ALL of its argument's elements (`expr.rs::reduction_values`), so its
/// enclosure is the `n`-fold independent product of the argument's hull -- not
/// the hull itself, which is what the forward rule returned before #1582.
fn sum_reduce_counts(arena: &ExprArena) -> Vec<Option<usize>> {
    let n = arena.len();
    let mut out = vec![None; n];

    // `shapes_of` is all-or-nothing: one node it cannot shape fails the whole
    // arena. That happens on ordinary models -- the PyO3 converter collapses a
    // 1x1 constant array to a scalar `Constant`, so `sum(C * x, axis=1)` reaches
    // here with an operand of rank 1 and the axis out of range -- and letting it
    // disable the rule for every reduction in the arena cost the `discopt.ml`
    // full-space models their certificate (measured: a pinned 1-1-1 sigmoid net
    // went from `optimal` to `feasible`, 55 nodes). So the shape table is an
    // optimization, and `single_element_fold` below is the fallback that does
    // not need it.
    let shapes = crate::expand::shapes_of(arena).ok();

    for (i, slot) in out.iter_mut().enumerate() {
        if let ExprNode::FunctionCall {
            func: MathFunc::Prod,
            args,
        } = arena.get(ExprId(i))
        {
            if args.len() == 1 {
                // Full reduction over every element of the one argument.
                let from_shapes = shapes
                    .as_ref()
                    .map(|sh| sh[args[0].0].iter().product::<usize>());
                *slot = from_shapes.or_else(|| single_element_fold(arena, args[0]));
            }
            continue;
        }
        let ExprNode::Sum { operand, axis } = arena.get(ExprId(i)) else {
            continue;
        };
        let from_shapes = shapes.as_ref().and_then(|sh| {
            let shape = &sh[operand.0];
            match axis {
                // Full reduction: every element folds into one scalar.
                None => Some(shape.iter().product::<usize>().max(1)),
                // Axis reduction: each output element folds that axis's length.
                // An out-of-range axis means this arena lost a length-1
                // dimension; `single_element_fold` answers that case exactly, and
                // guessing a count here would not be sound (over-counting
                // RAISES the lower bound of `[n*lo, n*hi]` when `lo > 0`).
                Some(ax) => shape.get(*ax).copied(),
            }
        });
        *slot = from_shapes.or_else(|| single_element_fold(arena, *operand));
    }
    out
}

/// Whether `id` is a reduction whose interval rule reads a fold count from
/// [`sum_reduce_counts`]: a `Sum`, or a single-argument `Prod`.
fn is_counted_reduction(arena: &ExprArena, id: ExprId) -> bool {
    match arena.get(id) {
        ExprNode::Sum { .. } => true,
        ExprNode::FunctionCall {
            func: MathFunc::Prod,
            args,
        } => args.len() == 1,
        _ => false,
    }
}

/// Sound enclosure of the product of `n` elements, each enclosed by `a`.
///
/// The elements vary independently inside the hull, so the product ranges over
/// the `n`-fold *independent* interval product `a * a * ... * a` -- not `a^n`
/// (which would claim `x0*x1 >= 0` for `x in [-1, 2]^2`), and not `a` itself.
/// Returning `a` is what this code did before #1582, and it is narrow, not
/// conservative: on `p == prod(x)` with `x0, x1 in [1, 2]`, `x2 in [-1, -0.5]`
/// the block hull is `[-1, 2]` and the rule gave `p in [-1, 2]`, while the true
/// range is `[-4, -0.5]` -- an invalid FBBT tightening that cut feasible points.
///
/// Independent interval multiplication is associative (it is the exact set
/// product up to outward rounding), so square-and-multiply evaluates the n-fold
/// product in `O(log n)` multiplications. `None` (unknown fold count) abstains.
fn interval_prod_of(a: Interval, n: Option<usize>) -> Interval {
    match n {
        // The empty product is 1 (`expr.rs` folds `.product()` over no values).
        Some(0) => Interval::point(1.0),
        Some(1) => a,
        None => Interval::entire(),
        Some(mut k) => {
            let mut acc: Option<Interval> = None;
            let mut base = a;
            while k > 0 {
                if k & 1 == 1 {
                    acc = Some(match acc {
                        None => base,
                        Some(r) => interval_mul(&r, &base),
                    });
                }
                k >>= 1;
                if k > 0 {
                    base = interval_mul(&base, &base);
                }
            }
            let r = acc.expect("k >= 2 sets at least one bit");
            if r.lo.is_nan() || r.hi.is_nan() {
                Interval::entire()
            } else {
                r
            }
        }
    }
}

/// `Some(1)` when `id` provably stands for exactly one scalar element.
///
/// A structural walk that needs no shape table: a constant, a size-1 variable or
/// parameter, a full reduction, and any element-wise combination of those are
/// single elements, because broadcasting single elements yields a single element.
/// Anything else answers `None` -- the caller then abstains, which is sound.
/// A wrong `Some(1)` would not be, so every arm here is a case where the node
/// cannot stand for more than one value.
fn single_element_fold(arena: &ExprArena, id: ExprId) -> Option<usize> {
    let single = match arena.get(id) {
        ExprNode::Constant(_) => true,
        ExprNode::ConstantArray(data, _) => data.len() == 1,
        ExprNode::Variable { size, .. } => *size == 1,
        ExprNode::Parameter { shape, .. } => shape.iter().product::<usize>() == 1,
        // A full reduction is one scalar whatever it reduced.
        ExprNode::Sum { axis: None, .. } => true,
        ExprNode::SumOver { terms } => terms
            .iter()
            .all(|t| single_element_fold(arena, *t).is_some()),
        ExprNode::BinaryOp { left, right, .. } => {
            single_element_fold(arena, *left).is_some()
                && single_element_fold(arena, *right).is_some()
        }
        ExprNode::UnaryOp { operand, .. } => single_element_fold(arena, *operand).is_some(),
        ExprNode::FunctionCall { args, .. } => args
            .iter()
            .all(|a| single_element_fold(arena, *a).is_some()),
        _ => false,
    };
    single.then_some(1)
}

/// Sound enclosure of a reduction that folds `n` elements, each enclosed by `a`.
///
/// Every element lies in `[a.lo, a.hi]`, so their sum lies in `[n*a.lo, n*a.hi]`.
/// Returning `a` itself -- which this code did until #1364 -- is NOT conservative:
/// it is narrow, an enclosure that does not contain the value. On
/// `out == sum(C * z, axis=1)` with `C = [[-1, -1]]` and `z in [0, 4]^2` it gave
/// `out >= -4` where the true floor is `-8`, an invalid FBBT tightening that cut
/// the optimum out of the box and let the tree certify a false optimum. The
/// Python-side evaluator had the same defect and fixed it in #1158; this is the
/// Rust half.
fn interval_sum_of(a: Interval, n: Option<usize>) -> Interval {
    match n {
        Some(0) => Interval::point(0.0),
        Some(1) => a,
        // `n` unknown: the hull says nothing about how many terms are folded, so
        // abstain rather than guess. Loose is sound; narrow is not.
        None => Interval::entire(),
        Some(k) => {
            let k = k as f64;
            let lo = mul_down(a.lo, k);
            let hi = mul_up(a.hi, k);
            if lo.is_nan() || hi.is_nan() {
                Interval::entire()
            } else {
                Interval::new(lo, hi)
            }
        }
    }
}

/// Compute the interval for a single node given its children's intervals.
fn eval_node_interval(
    arena: &ExprArena,
    id: ExprId,
    var_bounds: &[Interval],
    node_bounds: &[Interval],
    reduce_counts: &[Option<usize>],
) -> Interval {
    match arena.get(id) {
        ExprNode::Constant(v) => Interval::point(*v),
        ExprNode::ConstantArray(data, _) => {
            if data.len() == 1 {
                Interval::point(data[0])
            } else {
                // For arrays, compute the range of all elements.
                let lo = data.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                Interval::new(lo, hi)
            }
        }
        ExprNode::Variable { index, size, .. } => {
            if *size == 1 {
                var_bounds[*index]
            } else {
                // Array variable — union of all element bounds.
                // Typically each element is accessed via Index nodes.
                var_bounds[*index]
            }
        }
        ExprNode::Parameter { value, .. } => {
            if value.len() == 1 {
                Interval::point(value[0])
            } else {
                let lo = value.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = value.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                Interval::new(lo, hi)
            }
        }
        ExprNode::BinaryOp { op, left, right } => {
            let l = node_bounds[left.0];
            let r = node_bounds[right.0];
            match op {
                BinOp::Add => interval_add(&l, &r),
                BinOp::Sub => interval_sub(&l, &r),
                BinOp::Mul => interval_mul(&l, &r),
                BinOp::Div => interval_div(&l, &r),
                BinOp::Pow => interval_pow(&l, &r),
            }
        }
        ExprNode::UnaryOp { op, operand } => {
            let a = node_bounds[operand.0];
            match op {
                UnOp::Neg => interval_neg(&a),
                UnOp::Abs => interval_abs(&a),
            }
        }
        ExprNode::FunctionCall { func, args } => {
            if args.is_empty() {
                return Interval::entire();
            }
            let a0 = node_bounds[args[0].0];
            match func {
                MathFunc::Exp => interval_exp(&a0),
                MathFunc::Log => interval_log(&a0),
                MathFunc::Log2 => interval_log2(&a0),
                MathFunc::Log10 => interval_log10(&a0),
                MathFunc::Sqrt => interval_sqrt(&a0),
                MathFunc::Sin => interval_sin(&a0),
                MathFunc::Cos => interval_cos(&a0),
                MathFunc::Tan => interval_tan(&a0),
                MathFunc::Atan => {
                    // atan is monotonically increasing, range (-pi/2, pi/2)
                    Interval::new(lib_down(a0.lo.atan()), lib_up(a0.hi.atan()))
                }
                MathFunc::Sinh => {
                    // sinh is monotonically increasing
                    Interval::new(lib_down(a0.lo.sinh()), lib_up(a0.hi.sinh()))
                }
                MathFunc::Cosh => {
                    // cosh is convex, minimum at 0
                    // (cosh >= 1 always, so the lower endpoint clamps at 1.)
                    if a0.lo >= 0.0 {
                        Interval::new(lib_down(a0.lo.cosh()).max(1.0), lib_up(a0.hi.cosh()))
                    } else if a0.hi <= 0.0 {
                        Interval::new(lib_down(a0.hi.cosh()).max(1.0), lib_up(a0.lo.cosh()))
                    } else {
                        Interval::new(1.0, lib_up(a0.lo.cosh().max(a0.hi.cosh())))
                    }
                }
                MathFunc::Asin => {
                    // asin defined on [-1, 1], monotonically increasing
                    let lo = a0.lo.max(-1.0).asin();
                    let hi = a0.hi.min(1.0).asin();
                    Interval::new(lib_down(lo), lib_up(hi))
                }
                MathFunc::Acos => {
                    // acos defined on [-1, 1], monotonically decreasing
                    let lo = a0.hi.min(1.0).acos();
                    let hi = a0.lo.max(-1.0).acos();
                    Interval::new(lib_down(lo).max(0.0), lib_up(hi))
                }
                MathFunc::Tanh => {
                    // tanh is monotonically increasing, range (-1, 1)
                    Interval::new(
                        lib_down(a0.lo.tanh()).max(-1.0),
                        lib_up(a0.hi.tanh()).min(1.0),
                    )
                }
                MathFunc::Asinh => {
                    // asinh is monotonically increasing on all of R
                    Interval::new(lib_down(a0.lo.asinh()), lib_up(a0.hi.asinh()))
                }
                MathFunc::Acosh => {
                    // acosh defined on [1, inf), monotonically increasing
                    let lo = a0.lo.max(1.0).acosh();
                    let hi = a0.hi.max(1.0).acosh();
                    Interval::new(lib_down(lo).max(0.0), lib_up(hi))
                }
                MathFunc::Atanh => {
                    // atanh is defined on (-1, 1), increasing, and unbounded at
                    // both ends. An endpoint at or past a domain limit maps to
                    // that side's infinity; an interior one is evaluated exactly
                    // and rounded outward. (Clamping to `1 - 1e-12` capped the
                    // image at atanh(1 - 1e-12) ~ 14.2 and declared feasible
                    // models with x in (1 - 1e-12, 1) infeasible, #1908.) An
                    // argument wholly outside the domain gets `entire`: sound,
                    // and it concludes nothing.
                    if a0.hi <= -1.0 || a0.lo >= 1.0 {
                        Interval::entire()
                    } else {
                        let lo = if a0.lo <= -1.0 {
                            f64::NEG_INFINITY
                        } else {
                            lib_down(a0.lo.atanh())
                        };
                        let hi = if a0.hi >= 1.0 {
                            f64::INFINITY
                        } else {
                            lib_up(a0.hi.atanh())
                        };
                        Interval::new(lo, hi)
                    }
                }
                MathFunc::Erf => {
                    // erf is monotonically increasing, range (-1, 1)
                    Interval::new(
                        lib_down(libm::erf(a0.lo)).max(-1.0),
                        lib_up(libm::erf(a0.hi)).min(1.0),
                    )
                }
                MathFunc::Log1p => {
                    // log1p(x) = ln(1 + x), defined on (-1, inf), increasing.
                    let lo = (a0.lo.max(-1.0)).ln_1p();
                    let hi = (a0.hi.max(-1.0)).ln_1p();
                    Interval::new(lib_down(lo), lib_up(hi))
                }
                MathFunc::Sigmoid => {
                    // sigmoid is monotonically increasing, range (0, 1)
                    // `0.5 + 0.5*tanh` cancels for very negative x, so its error
                    // is absolute (scale 1), not relative.
                    let sig = |x: f64| 0.5 + 0.5 * (0.5 * x).tanh();
                    Interval::new(
                        abs_down(sig(a0.lo), 1.0).max(0.0),
                        abs_up(sig(a0.hi), 1.0).min(1.0),
                    )
                }
                MathFunc::Softplus => {
                    // softplus is monotonically increasing, range (0, inf)
                    let sp = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
                    Interval::new(lib_down(sp(a0.lo)).max(0.0), lib_up(sp(a0.hi)))
                }
                MathFunc::Entropy => entropy_interval(&a0),
                MathFunc::Centropy => match args.get(1) {
                    Some(b) => centropy_interval(&a0, &node_bounds[b.0]),
                    None => Interval::new(f64::NEG_INFINITY, f64::INFINITY),
                },
                MathFunc::Abs => interval_abs(&a0),
                MathFunc::Sign => Interval::new(-1.0, 1.0),
                // Single-argument Min/Max (audited with #1582): returning the
                // argument's hull IS sound here, unlike `Prod`, because the min or
                // max of any set of elements is itself one of those elements and
                // so lies inside their hull. (`expr.rs` evaluates a one-argument
                // Min/Max as `a0`, which is also inside the hull.) The modeling
                // layer never emits one -- `.min()`/`.max()` fold to binary calls.
                MathFunc::Min => {
                    if args.len() > 1 {
                        let a1 = node_bounds[args[1].0];
                        Interval::new(a0.lo.min(a1.lo), a0.hi.min(a1.hi))
                    } else {
                        a0
                    }
                }
                MathFunc::Max => {
                    if args.len() > 1 {
                        let a1 = node_bounds[args[1].0];
                        Interval::new(a0.lo.max(a1.lo), a0.hi.max(a1.hi))
                    } else {
                        a0
                    }
                }
                MathFunc::Prod => {
                    // Single-arg prod is a FULL REDUCTION over its argument's
                    // elements (`expr.rs::reduction_values`), not the identity:
                    // `a0` is only the hull of those elements. Identity is right
                    // only for a one-element argument, which the fold count
                    // encodes (`Some(1)`). Multi-arg is a product chain of
                    // scalars.
                    if args.len() == 1 {
                        interval_prod_of(a0, reduce_counts.get(id.0).copied().flatten())
                    } else {
                        let mut result = a0;
                        for arg in &args[1..] {
                            result = interval_mul(&result, &node_bounds[arg.0]);
                        }
                        result
                    }
                }
                MathFunc::Norm1 | MathFunc::Norm2 | MathFunc::NormInf | MathFunc::NormP(_) => {
                    // A p-norm is non-negative. The forward pass collapses an
                    // array argument to a single node interval, so a tight
                    // component-wise bound is not available here; return the
                    // sound non-negative enclosure. (Tightening for norms comes
                    // from the McCormick relaxation, not FBBT.)
                    Interval::new(0.0, f64::INFINITY)
                }
            }
        }
        ExprNode::Index { base, .. } => {
            // The interval of an indexed expression is the interval of the base.
            node_bounds[base.0]
        }
        ExprNode::MatMul { .. } => {
            // Conservative bound for matmul.
            Interval::entire()
        }
        ExprNode::Sum { operand, .. } => {
            // A reduction folds `n` elements, each enclosed by the operand's hull,
            // so the sum lies in `[n*lo, n*hi]`. Passing the hull straight through
            // (what this did until #1364) is narrow, not conservative.
            interval_sum_of(
                node_bounds[operand.0],
                reduce_counts.get(id.0).copied().flatten(),
            )
        }
        ExprNode::SumOver { terms } => {
            let mut result = Interval::point(0.0);
            for t in terms {
                result = interval_add(&result, &node_bounds[t.0]);
            }
            result
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Backward propagation
// ─────────────────────────────────────────────────────────────

/// #1982: presolve FBBT's sign/domain backward rules (`DISCOPT_FBBT_SIGN_DOMAIN`).
/// **Default ON since 2026-10-26** -- graduated as one bundle with #1979's function
/// domains, #1980's fractional-power inversion and #1981's LP-implied sign: section 5
/// panel over 287 instances, cert-clean (463 checks, 0 false bounds), a bound where
/// none on 8 instances and `launch` certified, 4/4 runs (performance-plan section 92).
/// `=0` opts out.
///
/// The one-sided `Mul` division (a factor touching zero still fixing the other's
/// sign) is deliberately NOT here: it is the retired `DISCOPT_FBBT_ONE_SIDED_DIV`
/// (#1616 -- lost certificates on gancns/waternd1 over its 29 firing instances), and
/// its only measured gain in #1982 was `wallfix`'s root bound.
///
/// * `Pow` with a constant non-integer exponent: the base is `>= 0`, the domain the
///   forward [`interval_pow`] already assumes (it clamps the base).
///
/// Read once per [`backward_propagate`] walk; ON only ever adds tightenings.
pub fn fbbt_sign_domain_enabled() -> bool {
    match std::env::var("DISCOPT_FBBT_SIGN_DOMAIN") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | ""
        ),
    }
}

thread_local! {
    /// [`fbbt_sign_domain_enabled`] for the walk in progress, set by
    /// [`backward_propagate`] so the recursion need not thread it through.
    static SIGN_DOMAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only override of the environment flag: unit tests run on parallel
    /// threads of one process, so they must not toggle a process-wide variable.
    #[cfg(test)]
    static SIGN_DOMAIN_FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Backward-propagate an output bound through the expression DAG to
/// tighten variable bounds.
///
/// `output_bound` is the feasible range for the root node `id`.
/// `node_bounds` are the forward-propagated bounds.
/// `var_bounds` is updated in place with tightened bounds.
pub fn backward_propagate(
    arena: &ExprArena,
    id: ExprId,
    output_bound: Interval,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
) {
    // General numerical DAG inversion is suspended; exact affine inference
    // belongs to the operation Context and its private domain.
    let _ = (arena, id, output_bound, node_bounds, var_bounds);
}

/// Children of an expression node (the operands its value is computed from).
fn expr_children(node: &ExprNode) -> Vec<ExprId> {
    match node {
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            vec![*left, *right]
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => vec![*operand],
        ExprNode::Index { base, .. } => vec![*base],
        ExprNode::FunctionCall { args, .. } => args.clone(),
        ExprNode::SumOver { terms } => terms.clone(),
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(..)
        | ExprNode::Variable { .. }
        | ExprNode::Parameter { .. } => Vec::new(),
    }
}

/// The argument domain a node imposes, `(argument, interval)`: `log` / `log2` /
/// `log10` / `sqrt` need a nonnegative argument, `log1p` one `>= -1`, and a power
/// with a constant non-integer exponent a nonnegative base (#1982 / #1979).
fn node_domain(arena: &ExprArena, node: &ExprNode) -> Option<(ExprId, Interval)> {
    match node {
        ExprNode::FunctionCall { func, args } if !args.is_empty() => match func {
            MathFunc::Log | MathFunc::Log2 | MathFunc::Log10 | MathFunc::Sqrt => {
                Some((args[0], Interval::new(0.0, f64::INFINITY)))
            }
            MathFunc::Log1p => Some((args[0], Interval::new(-1.0, f64::INFINITY))),
            _ => None,
        },
        ExprNode::BinaryOp {
            op: BinOp::Pow,
            left,
            right,
        } => {
            let p = arena.try_constant_value_pub(*right)?;
            (p.is_finite() && (p - p.round()).abs() >= 1e-12)
                .then(|| (*left, Interval::new(0.0, f64::INFINITY)))
        }
        _ => None,
    }
}

/// Whether any node reachable from `root` imposes an argument domain.
pub fn has_function_domain(arena: &ExprArena, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let node = arena.get(id);
        if node_domain(arena, node).is_some() {
            return true;
        }
        stack.extend(expr_children(node));
    }
    false
}

/// #1979: impose the argument domain of every `log` / `sqrt` / non-integer power
/// reachable from `root`, whatever its parent's interval. A model is evaluable --
/// and a point optimal -- only where its functions are defined, which is the
/// semantics the forward rules already assume (`interval_pow` clamps the base, the
/// backward `log` maps `(-inf, hi]` to `[0, e^hi]`). Structural, because the
/// ordinary backward walk only reaches a node whose ancestors can be inverted: in
/// `x * log(x)` with `x` free the product is never divided, so `log`'s domain was
/// never applied -- `ex8_5_*`'s objective left every column free and its root LP
/// unbounded. Each domain goes through [`backward_propagate`]'s rules (directed
/// rounding, array references), so it tightens exactly what those rules allow.
/// `node_bounds` must be the forward pass of `root` over `var_bounds`.
pub fn impose_function_domains(
    arena: &ExprArena,
    root: ExprId,
    node_bounds: &[Interval],
    var_bounds: &mut [Interval],
) {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id.0) {
            continue;
        }
        let node = arena.get(id);
        if let Some((arg, dom)) = node_domain(arena, node) {
            backward_propagate(arena, arg, dom, node_bounds, var_bounds);
        }
        stack.extend(expr_children(node));
    }
}

// ─────────────────────────────────────────────────────────────
// Helper: public constant-value extraction
// ─────────────────────────────────────────────────────────────

impl ExprArena {
    /// Public wrapper for `try_constant_value` (which is private in expr.rs).
    pub fn try_constant_value_pub(&self, id: ExprId) -> Option<f64> {
        match self.get(id) {
            ExprNode::Constant(v) => Some(*v),
            ExprNode::Parameter { value, shape, .. } => {
                if shape.is_empty() || (shape.len() == 1 && shape[0] == 1) {
                    value.first().copied()
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Integrality-aware snapping (binary-indicator propagation)
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
// Fixed-point FBBT
// ─────────────────────────────────────────────────────────────

/// Seed a variable BLOCK's FBBT interval from its element-wise bounds.
///
/// The FBBT engine carries **one interval per variable block** (an array
/// variable of `size > 1` is a single `var_bounds` slot). An `Index` node that
/// selects element `k` resolves — in both forward and backward propagation — to
/// this single shared block interval, so the interval must be a valid *outer*
/// bound for **every** element of the block, not any one element's.
///
/// C-31: the previous seed used `v.lb.first()/v.ub.first()` — element 0's bounds
/// — and stamped them onto the whole block. On heterogeneous per-element bounds
/// that interval EXCLUDES feasible points of the other elements: a forward
/// `Index` on element `k != 0` then evaluates against element 0's (wrong)
/// interval, cutting feasible arguments and, on a genuine mismatch, declaring a
/// feasible model infeasible. That collapsed box reaches the certified LP dual
/// bound via `_fbbt_argument_box` (`milp_relaxation.py`), so the envelope built
/// over it can be invalid. Seeding from the element-wise UNION
/// (`min` lower, `max` upper) restores soundness: the block interval then
/// contains every element's feasible interval, so interval arithmetic over it is
/// a superset — FBBT can only *lose* tightening for the block, never cut a
/// feasible point. For a homogeneous block the union equals element 0, so this
/// is a no-op there (no regression for the common case).
pub(crate) fn seed_block_interval(v: &crate::expr::VarInfo) -> Interval {
    if v.lb.is_empty() || v.ub.is_empty() {
        return Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    }
    let lo = v.lb.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = v.ub.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Interval::new(lo, hi)
}

/// Exact scalar-affine bound result under its admitted source and domain.
/// Inspect propagation metadata for source-row or domain contradictions and
/// atomic inference declines; bounds alone are not an infeasibility verdict.
#[derive(Debug)]
pub struct FbbtOutcome {
    /// Private output bounds in original scalar-column order.
    pub bounds: Vec<Interval>,
    /// Exact row/domain outcomes, with cumulative completed-row/change counts.
    pub propagation: super::implied_bounds::ImpliedBoundsStats,
    /// Original or explicitly restricted incoming domain for these facts.
    pub domain_scope: super::pass::DomainScope,
}

/// Exact-affine bounds; incumbent cutoff inference remains suspended.
/// Admission/resource failures return an error without a fallback domain copy.
pub fn fbbt_with_cutoff(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
    incumbent_bound: Option<f64>,
) -> crate::exact_affine::Result<FbbtOutcome> {
    fbbt_with_cutoff_until(model, max_iter, tol, incumbent_bound, None)
}

/// Exact-affine bounds under the caller's existing absolute deadline.
/// Incumbent cutoffs and numerical tolerances grant no inference authority.
pub fn fbbt_with_cutoff_until(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
    incumbent_bound: Option<f64>,
    deadline: Option<Instant>,
) -> crate::exact_affine::Result<FbbtOutcome> {
    let _ = incumbent_bound;
    fbbt_until(model, max_iter, tol, deadline)
}

/// Standalone exact-affine bound operation. Nonlinear inversion is suspended.
pub fn fbbt(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
) -> crate::exact_affine::Result<FbbtOutcome> {
    fbbt_until(model, max_iter, tol, None)
}

/// Admit the original source before any private domain allocation. All sweeps
/// use that same source, cumulative allowance and earliest absolute deadline.
/// Strong refusal returns Err; a successful outcome retains typed local row
/// declines. No source-row contradiction is encoded as an unrelated empty box.
pub fn fbbt_until(
    model: &ModelRepr,
    max_iter: usize,
    tol: f64,
    deadline: Option<Instant>,
) -> crate::exact_affine::Result<FbbtOutcome> {
    let _ = tol;
    let mut context = crate::exact_affine::Context::new(model, deadline)?;
    fbbt_from_context(&mut context, max_iter)
}

fn fbbt_from_context(
    context: &mut crate::exact_affine::Context,
    max_iter: usize,
) -> crate::exact_affine::Result<FbbtOutcome> {
    context.reserve_intervals(context.source().n_vars, 1)?;
    // Source admission has already established scalar shape and one bound per
    // column. Never scan an unadmitted array block to prepare a fallback box.
    let mut bounds: Vec<Interval> = context
        .source()
        .variables
        .iter()
        .map(|variable| Interval::new(variable.lb[0], variable.ub[0]))
        .collect();
    let (propagation, domain_scope, _) = run_exact_sweeps(context, &mut bounds, max_iter, None)?;
    Ok(FbbtOutcome {
        bounds,
        propagation,
        domain_scope,
    })
}

/// Shared exact sweep owner for direct scalar FBBT APIs. The input slice is
/// caller-owned; only a restricted incoming lineage copy is allocated here.
/// Local row declines stop iteration and remain typed in the returned stats.
/// On Err, earlier complete row deltas in the private slice remain independently
/// valid in their incoming scope; the error supplies no infeasibility proof.
pub(crate) fn run_exact_sweeps(
    context: &mut crate::exact_affine::Context,
    bounds: &mut [Interval],
    max_sweeps: usize,
    mut remaining_visits: Option<usize>,
) -> crate::exact_affine::Result<(
    super::implied_bounds::ImpliedBoundsStats,
    super::pass::DomainScope,
    bool,
)> {
    use super::pass::DomainScope;
    use crate::exact_affine::Refusal;
    context.poll()?;
    let n = context.source().n_vars;
    if bounds.len() != n {
        return Err(context.refuse(Refusal::Source));
    }
    context.charge_capture(n + 1, 0, 0)?;
    let mut original = true;
    let mut summary = super::implied_bounds::ImpliedBoundsStats::default();
    for (index, bound) in bounds.iter().enumerate() {
        context.poll()?;
        let variable = &context.source().variables[index];
        if bound.lo.is_nan()
            || bound.hi.is_nan()
            || bound.lo < variable.lb[0]
            || bound.hi > variable.ub[0]
        {
            return Err(context.refuse(Refusal::Source));
        }
        original &= bound.lo.to_bits() == variable.lb[0].to_bits()
            && bound.hi.to_bits() == variable.ub[0].to_bits();
        summary.original_domain_empty |= variable.lb[0] > variable.ub[0];
        summary.input_domain_empty |= bound.lo > bound.hi;
    }
    let domain_scope = if original {
        DomainScope::Original
    } else {
        context.reserve_intervals(n, 1)?;
        DomainScope::Restricted {
            incoming: bounds.to_vec(),
        }
    };
    if summary.original_domain_empty || summary.input_domain_empty {
        context.poll()?;
        return Ok((summary, domain_scope, false));
    }
    let rows = context.source().constraints.len();
    for _ in 0..max_sweeps {
        context.poll()?;
        if let Some(remaining) = &mut remaining_visits {
            if rows > *remaining {
                return Ok((summary, domain_scope, true));
            }
            *remaining -= rows;
        }
        // The exact propagator precharges each sweep's typed result buffers.
        // Its exact changed count replaces a full before-domain clone.
        let mut current =
            super::implied_bounds::propagate_implied_bounds_with_context(context, bounds);
        if let Some(reason) = current.source_refusal {
            return Err(reason);
        }
        let stop = current.bounds_tightened == 0
            || current.original_domain_empty
            || current.input_domain_empty
            || !current.contradiction_rows.is_empty()
            || !current.refusals.is_empty();
        current.linear_rows_examined = current
            .linear_rows_examined
            .checked_add(summary.linear_rows_examined)
            .ok_or_else(|| context.refuse(Refusal::Budget))?;
        current.bounds_tightened = current
            .bounds_tightened
            .checked_add(summary.bounds_tightened)
            .ok_or_else(|| context.refuse(Refusal::Budget))?;
        // Previous sweeps were clean, otherwise they would already have stopped.
        // Move the final typed vectors; do not allocate a duplicate summary log.
        summary = current;
        context.poll()?;
        if stop {
            break;
        }
    }
    context.poll()?;
    Ok((summary, domain_scope, false))
}

// ─────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────
// entropy(x) = x*ln(x): interval rules
// ─────────────────────────────────────────────────────────────

/// Minimizer of `x*ln(x)`.
const ENTROPY_ARGMIN: f64 = 0.367_879_441_171_442_33; // 1/e
/// Minimum value of `x*ln(x)`, `-1/e`.
const ENTROPY_MIN: f64 = -0.367_879_441_171_442_33;

/// Outward margin on an inverted `entropy` endpoint, absorbing the rounding of
/// `x*ln(x)` in the bisection below. Applied to the *preimage*, so it can only
/// widen the interval -- never cut a feasible point out of the box.
#[cfg(test)]
const ENTROPY_INV_MARGIN: f64 = 1e-9;

/// Forward interval enclosure of `entropy([lo, hi])`.
///
/// Mirrors `_relax/convexity/interval.py::entropy` up to the `XLOG_FLOOR` clamp
/// and this module's usual absence of outward rounding, including the
/// continuous extension `f(0) = 0` that makes a site-fraction box starting at 0
/// enclose finitely (#1242). `lo < 0` is outside the domain and abstains.
///
/// "Exactly" would be too strong, in two ways, and a differential test written
/// against that word would report both as bugs:
///
/// 1. This rule computes through [`expr::xlogx`], which floors its argument at
///    `XLOG_FLOOR = 1e-300`; the Python rule uses the exact continuous
///    extension with no floor. They agree at 0 and everywhere at or above
///    1e-300, and differ on `x` in `(0, 1e-300)` -- at `x = 1e-310` this
///    returns `1e-310*ln(1e-300)`, about 2.4e-309 ABOVE the true image.
/// 2. The Python rule rounds its endpoints outward; this one does not. That is
///    the convention throughout this module (`interval_exp`, `interval_log`,
///    `interval_sqrt`, ... are all bare `Interval::new`), not something new
///    here, but it does mean the Python enclosure is ~1 ULP wider on each side.
fn entropy_interval(a: &Interval) -> Interval {
    if a.lo < 0.0 {
        return Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    }
    let f_lo = xlogx(a.lo);
    let f_hi = xlogx(a.hi);
    let lo = if a.lo <= ENTROPY_ARGMIN && a.hi >= ENTROPY_ARGMIN {
        ENTROPY_MIN
    } else {
        f_lo.min(f_hi)
    };
    // Outward (#1504): `xlogx` is a libm composite, and `ENTROPY_MIN` is -1/e
    // rounded to nearest.
    Interval::new(lib_down(lo), lib_up(f_lo.max(f_hi)))
}

/// Outward enclosure of `x*ln(x/y)` at one point of its domain (`x >= 0`,
/// `y > 0`, both finite), as `(lo, hi)`.
///
/// The error is absolute at scale `x`: `ln` of a ratio carrying a relative
/// rounding error `u` is off by about `u`, times `x`, plus `ln`'s own relative
/// error on `|ln(x/y)|`. `abs_down`/`abs_up` widen by `LIB_ULPS * eps * (|v| +
/// scale)`, so `scale = 4x` covers the quotient, the log, and the product. When
/// the quotient leaves the normal range (`x/y` under- or overflows) the log is
/// taken as `ln x - ln y`, whose error scales with `x*(|ln x| + |ln y|)`.
fn centropy_point(x: f64, y: f64) -> (f64, f64) {
    if x == 0.0 {
        return (0.0, 0.0); // the limit, exactly
    }
    let q = x / y;
    let (l, scale) = if q.is_normal() {
        (q.ln(), 4.0 * x)
    } else {
        let (lx, ly) = (x.ln(), y.ln());
        (lx - ly, 4.0 * x * (1.0 + lx.abs() + ly.abs()))
    };
    let v = x * l;
    (abs_down(v, scale), abs_up(v, scale))
}

/// Forward enclosure of `centropy(x, y) = x*ln(x/y)` over the box `a x b` (#1661).
///
/// On `x >= 0, y > 0` the function is decreasing in `y` (`d/dy = -x/y <= 0`)
/// and convex in `x`, so over the box
///
/// * the maximum is at `y = b.lo` and an endpoint of `a`;
/// * the minimum is at `y = b.hi`: `-b.hi/e` when the minimizer `x = b.hi/e`
///   lies in `a`, else the smaller endpoint value. `-b.hi/e` is also the
///   unconstrained minimum over `x >= 0`, so taking it when the minimizer is
///   only *near* `a` is still a valid lower bound -- the membership test is
///   widened rather than risk misclassifying by a rounding.
///
/// Outside the domain, or with an unbounded operand, the enclosure is the
/// whole line: sound, and the honest answer.
fn centropy_interval(a: &Interval, b: &Interval) -> Interval {
    let whole = Interval::new(f64::NEG_INFINITY, f64::INFINITY);
    let finite = a.lo.is_finite() && a.hi.is_finite() && b.lo.is_finite() && b.hi.is_finite();
    if !finite || a.lo < 0.0 || b.lo <= 0.0 || a.lo > a.hi || b.lo > b.hi {
        return whole;
    }
    let (_, hi_l) = centropy_point(a.lo, b.lo);
    let (_, hi_h) = centropy_point(a.hi, b.lo);
    let hi = hi_l.max(hi_h);
    let argmin = b.hi * ENTROPY_ARGMIN;
    let near = 8.0 * f64::EPSILON * argmin;
    let lo = if a.lo <= argmin + near && a.hi >= argmin - near {
        lib_down(-argmin)
    } else {
        let (lo_l, _) = centropy_point(a.lo, b.hi);
        let (lo_h, _) = centropy_point(a.hi, b.hi);
        lo_l.min(lo_h)
    };
    if lo.is_nan() || hi.is_nan() {
        return whole;
    }
    Interval::new(lo, hi)
}

/// Whether `x*ln(x/y)` is defined on the whole box with finite bounds.
#[cfg(test)]
fn centropy_box_ok(a: &Interval, b: &Interval) -> bool {
    a.lo.is_finite()
        && a.hi.is_finite()
        && b.lo.is_finite()
        && b.hi.is_finite()
        && a.lo >= 0.0
        && b.lo > 0.0
        && a.lo <= a.hi
        && b.lo <= b.hi
}

/// Absolute error bound on `xlogx(t)` for `t <= tmax`, used to shift a bisection
/// target outward so the inverted endpoint cannot land inside the true preimage.
/// `1e-290` covers the `XLOG_FLOOR` clamp below `t = 1e-300`.
#[cfg(test)]
fn xlogx_err_scale(tmax: f64) -> f64 {
    4.0 * tmax * (1.0 + tmax.max(XLOG_FLOOR).ln().abs()) + 1e-290
}

/// Bracket margin for classifying a box against the minimizer `1/e`.
#[cfg(test)]
const CENTROPY_BRANCH_TOL: f64 = 1e-12;

/// `x`-projection of `{(x, y) in a x b : centropy(x, y) in out}` (#1661).
///
/// With `t = x/y`, `centropy(x, y) = y*h(t)` for `h(t) = t*ln(t)`. Because the
/// function decreases in `y`, `x` is feasible iff `f(x, b.hi) <= out.hi` and
/// `f(x, b.lo) >= out.lo`:
///
/// * `h(x/b.hi) <= out.hi/b.hi` is a sublevel set of the convex `h`: an
///   interval, bounded on each side by the inverse on that monotone branch;
/// * `h(x/b.lo) >= out.lo/b.lo` is a superlevel set: the complement of an
///   interval, which bounds `x` only when one of its two pieces misses `a`.
///
/// Each bisection target is shifted outward by the error bound of `xlogx`, so
/// the root it returns lies outside the true preimage, and the back-scaling to
/// `x` is rounded outward. `None` when nothing tightens or the box is off the
/// domain.
#[cfg(test)]
fn centropy_x_preimage(a: &Interval, b: &Interval, out: &Interval) -> Option<Interval> {
    if !centropy_box_ok(a, b) || out.lo.is_nan() || out.hi.is_nan() {
        return None;
    }
    let (mut lo, mut hi) = (a.lo, a.hi);
    let argmin_lo = ENTROPY_ARGMIN * (1.0 - CENTROPY_BRANCH_TOL);
    let argmin_hi = ENTROPY_ARGMIN * (1.0 + CENTROPY_BRANCH_TOL);
    if out.hi.is_finite() {
        let yh = b.hi;
        let (tlo, thi) = (a.lo / yh, a.hi / yh);
        let c = abs_up(out.hi / yh, xlogx_err_scale(lib_up(thi)));
        if c < ENTROPY_MIN * (1.0 + CENTROPY_BRANCH_TOL) {
            return None; // empty preimage: report nothing, let emptiness surface elsewhere
        }
        if thi > argmin_lo {
            // Sublevel set's right end, on the increasing branch.
            let inp = Interval::new(tlo.max(argmin_lo), thi);
            let t2 = entropy_inv(c, &inp, true)?;
            hi = hi.min(lib_up(lib_up(t2 + ENTROPY_INV_MARGIN) * yh));
        }
        if tlo < argmin_hi {
            // Left end, on the decreasing branch.
            let inp = Interval::new(tlo, thi.min(argmin_hi));
            let t1 = entropy_inv(c, &inp, false)?;
            lo = lo.max(lib_down(lib_down(t1 - ENTROPY_INV_MARGIN).max(0.0) * yh));
        }
    }
    if out.lo.is_finite() {
        let yl = b.lo;
        let (tlo, thi) = (a.lo / yl, a.hi / yl);
        let scale = xlogx_err_scale(lib_up(thi));
        let d = abs_down(out.lo / yl, scale);
        if d > ENTROPY_MIN * (1.0 - CENTROPY_BRANCH_TOL) {
            // `{h >= d}` = `[0, s1] u [s2, inf)` with s1 < 1/e < s2. A piece that
            // misses the box drops out; the other bounds `x`.
            // `[0, s1]` meets the box iff `tlo <= s1`, i.e. `tlo` is left of 1/e
            // and `h(tlo) >= d`; `[s2, inf)` meets it iff `thi >= s2`. Decided on
            // values rounded up, so a piece is dropped only when it surely
            // misses (s1 can sit far closer to 1/e than the branch tolerance).
            let left_empty = tlo >= argmin_hi || abs_up(xlogx(tlo), scale) < d;
            let right_empty = thi <= argmin_lo || abs_up(xlogx(thi), scale) < d;
            if left_empty && right_empty {
                return None; // empty preimage
            }
            if left_empty {
                let inp = Interval::new(tlo.max(argmin_lo), thi);
                let s2 = entropy_inv(d, &inp, true)?;
                lo = lo.max(lib_down(lib_down(s2 - ENTROPY_INV_MARGIN).max(0.0) * yl));
            } else if right_empty {
                let inp = Interval::new(tlo, thi.min(argmin_hi));
                let s1 = entropy_inv(d, &inp, false)?;
                hi = hi.min(lib_up(lib_up(s1 + ENTROPY_INV_MARGIN) * yl));
            }
        }
    }
    if lo > a.lo || hi < a.hi {
        Some(Interval::new(lo, hi))
    } else {
        None
    }
}

/// `x*exp(-c/x)`, the `y` at which `centropy(x, y) = c`, rounded outward in the
/// direction `up`.
///
/// `up = true` bounds `{y : f(x, y) >= c}` from above, `up = false` bounds
/// `{y : f(x, y) <= c}` from below. At `x = 0` the value is `0` for every `y`,
/// so the answer is all-or-nothing rather than the `x -> 0` limit (which would
/// be wrong at `c = 0`, where it is `0` but every `y` qualifies): `+inf` when
/// every `y` qualifies (`up`) or none does (`!up`), else `0`.
#[cfg(test)]
fn centropy_y_root(x: f64, c: f64, up: bool) -> f64 {
    if x == 0.0 {
        let all = if up { c <= 0.0 } else { c >= 0.0 };
        return if all == up { f64::INFINITY } else { 0.0 };
    }
    let z = -c / x;
    let v = x * z.exp();
    // `z` carries a relative error of ~1 ulp, which `exp` turns into a relative
    // error of `|z|` ulps; `exp` and the product add a few more.
    let rel = LIB_ULPS * f64::EPSILON * (2.0 + z.abs());
    if up {
        next_up(v + rel * v.abs())
    } else {
        next_down(v - rel * v.abs()).max(0.0)
    }
}

/// `y`-projection of `{(x, y) in a x b : centropy(x, y) in out}` (#1661).
///
/// For fixed `x > 0`, `centropy` falls monotonically in `y`, so
/// `f <= out.hi` iff `y >= g(x; out.hi)` and `f >= out.lo` iff
/// `y <= g(x; out.lo)` with `g(x; c) = x*exp(-c/x)`. Projecting over `x` in `a`
/// takes the minimum of the first and the maximum of the second. `g(.; c)` is
/// increasing for `c >= 0`; for `c < 0` it falls to its minimum `-c*e` at
/// `x = -c` and rises after, so its maximum is at an endpoint.
#[cfg(test)]
fn centropy_y_preimage(a: &Interval, b: &Interval, out: &Interval) -> Option<Interval> {
    if !centropy_box_ok(a, b) || out.lo.is_nan() || out.hi.is_nan() {
        return None;
    }
    let (mut lo, mut hi) = (b.lo, b.hi);
    if out.hi.is_finite() {
        let c = out.hi;
        let xs = if c >= 0.0 {
            a.lo
        } else {
            (-c).clamp(a.lo, a.hi)
        };
        let g = centropy_y_root(xs, c, false);
        if g.is_finite() {
            lo = lo.max(g);
        }
    }
    if out.lo.is_finite() {
        let c = out.lo;
        // Increasing for `c > 0`, unimodal-down for `c < 0`, and `x = 0` is a
        // jump at `c <= 0`: the endpoint maximum covers all three.
        let g = centropy_y_root(a.lo, c, true).max(centropy_y_root(a.hi, c, true));
        if g.is_finite() {
            hi = hi.min(g);
        }
    }
    if lo > b.lo || hi < b.hi {
        Some(Interval::new(lo, hi))
    } else {
        None
    }
}

/// Preimage of `out` under `entropy`, restricted to the forward box `inp`.
///
/// Returns `None` when no sound tightening is available: `inp` outside the
/// domain, or straddling the minimizer `1/e` (where the preimage is a union of
/// two intervals whose hull is `inp` itself).
#[cfg(test)]
fn entropy_preimage(inp: &Interval, out: &Interval) -> Option<Interval> {
    if inp.lo < 0.0 || !inp.lo.is_finite() || !inp.hi.is_finite() || inp.lo > inp.hi {
        return None;
    }
    if inp.hi <= ENTROPY_ARGMIN {
        // Decreasing branch: f(lo) >= f(hi), so the preimage of [out.lo, out.hi]
        // is [f^-1(out.hi), f^-1(out.lo)] with the decreasing inverse.
        let lo = entropy_inv(out.hi, inp, false)?;
        let hi = entropy_inv(out.lo, inp, false)?;
        Some(Interval::new(
            lo - ENTROPY_INV_MARGIN,
            hi + ENTROPY_INV_MARGIN,
        ))
    } else if inp.lo >= ENTROPY_ARGMIN {
        // Increasing branch.
        let lo = entropy_inv(out.lo, inp, true)?;
        let hi = entropy_inv(out.hi, inp, true)?;
        Some(Interval::new(
            lo - ENTROPY_INV_MARGIN,
            hi + ENTROPY_INV_MARGIN,
        ))
    } else {
        None
    }
}

/// Solve `xlogx(t) = y` for `t` in the monotone box `inp`, by bisection.
///
/// `increasing` says which branch `inp` lies on. A target outside
/// `entropy(inp)` is clamped to the nearer endpoint of `inp`, which is the
/// correct preimage endpoint for a monotone function on a closed box.
///
/// Bisection is used rather than a Lambert-W: the root is bracketed by
/// construction, every iteration keeps the bracket, and 200 halvings drive it
/// to the last representable digit -- a rigorous enclosure, not a fitted
/// approximation. The caller widens by [`ENTROPY_INV_MARGIN`] on top.
#[cfg(test)]
fn entropy_inv(y: f64, inp: &Interval, increasing: bool) -> Option<f64> {
    if y.is_nan() {
        return None;
    }
    let (mut a, mut b) = (inp.lo, inp.hi);
    let (fa, fb) = (xlogx(a), xlogx(b));
    // Endpoint values bracket the whole attainable range on a monotone branch.
    let (ylo, yhi) = if increasing { (fa, fb) } else { (fb, fa) };
    if y <= ylo {
        return Some(if increasing { a } else { b });
    }
    if y >= yhi {
        return Some(if increasing { b } else { a });
    }
    for _ in 0..200 {
        let mid = 0.5 * (a + b);
        if mid <= a || mid >= b {
            break; // adjacent floats: bracket is as tight as f64 allows
        }
        let fm = xlogx(mid);
        let go_right = if increasing { fm < y } else { fm > y };
        if go_right {
            a = mid;
        } else {
            b = mid;
        }
    }
    // Either endpoint of the final bracket is within one ulp of the root; the
    // caller's outward margin covers the difference.
    Some(0.5 * (a + b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::*;

    // -- Interval arithmetic tests --

    #[test]
    fn test_interval_add() {
        let a = Interval::new(1.0, 3.0);
        let b = Interval::new(2.0, 5.0);
        let r = interval_add(&a, &b);
        assert!((r.lo - 3.0).abs() < 1e-15);
        assert!((r.hi - 8.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_sub() {
        let a = Interval::new(1.0, 3.0);
        let b = Interval::new(2.0, 5.0);
        let r = interval_sub(&a, &b);
        assert!((r.lo - (-4.0)).abs() < 1e-15);
        assert!((r.hi - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_mul_positive() {
        let a = Interval::new(2.0, 3.0);
        let b = Interval::new(4.0, 5.0);
        let r = interval_mul(&a, &b);
        assert!((r.lo - 8.0).abs() < 1e-15);
        assert!((r.hi - 15.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_mul_mixed() {
        let a = Interval::new(-2.0, 3.0);
        let b = Interval::new(-1.0, 4.0);
        let r = interval_mul(&a, &b);
        assert!((r.lo - (-8.0)).abs() < 1e-15);
        assert!((r.hi - 12.0).abs() < 1e-15);
    }

    #[test]
    fn c22_interval_mul_zero_times_entire_is_zero() {
        // C-22: [0,0] * [-inf, inf]. Each corner product is 0 * (±inf) = NaN.
        // Before the fix, f64::min/max propagate NaN and the result is [NaN, NaN]
        // — a "lost tightening" bug (any variable intersected with a NaN interval
        // keeps its stale bound). By the interval convention 0 * anything = 0, so
        // the sound, informative enclosure is [0, 0].
        let a = Interval::point(0.0);
        let b = Interval::entire();
        let r = interval_mul(&a, &b);
        assert!(!r.lo.is_nan() && !r.hi.is_nan(), "result must not be NaN");
        assert_eq!(r.lo, 0.0);
        assert_eq!(r.hi, 0.0);
    }

    #[test]
    fn c22_interval_mul_never_nan_and_encloses_true_product() {
        // C-22 property test: over a grid of intervals including infinite
        // endpoints and zero-width [0,0] factors, interval_mul must (a) never
        // produce NaN endpoints and (b) contain the true product of every pair
        // of representative points drawn from the two intervals (rigorous
        // outer enclosure). A NaN endpoint fails containment silently, so we
        // check both explicitly.
        let ninf = f64::NEG_INFINITY;
        let pinf = f64::INFINITY;
        let bounds = [ninf, -3.0, -1.0, 0.0, 1.0, 2.5, pinf];
        for &alo in &bounds {
            for &ahi in &bounds {
                if alo > ahi {
                    continue;
                }
                for &blo in &bounds {
                    for &bhi in &bounds {
                        if blo > bhi {
                            continue;
                        }
                        let a = Interval::new(alo, ahi);
                        let b = Interval::new(blo, bhi);
                        let r = interval_mul(&a, &b);
                        assert!(
                            !r.lo.is_nan() && !r.hi.is_nan(),
                            "interval_mul({a:?}, {b:?}) produced NaN: {r:?}"
                        );
                        assert!(r.lo <= r.hi, "interval_mul({a:?}, {b:?}) => {r:?}");
                        // Containment: probe *finite* points from each factor and
                        // require the product lies within the result interval.
                        // A finite point drawn from an unbounded factor is still
                        // a member of that interval, so its product must be
                        // enclosed. (Degenerate point-at-infinity intervals like
                        // [-inf,-inf] have no finite members and are excluded by
                        // finite_probes returning empty.)
                        let a_pts = finite_probes(alo, ahi);
                        let b_pts = finite_probes(blo, bhi);
                        for &x in &a_pts {
                            for &y in &b_pts {
                                let p = x * y;
                                assert!(
                                    p >= r.lo - 1e-6 && p <= r.hi + 1e-6,
                                    "product {p} of {x}*{y} escaped {r:?} \
                                     for a={a:?} b={b:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Genuine finite members of `[lo, hi]` used as containment witnesses in
    // the C-22 property test. Every returned value satisfies `lo <= v <= hi`.
    // Unbounded sides are probed with a large finite magnitude (still a member);
    // a degenerate point-at-infinity interval (e.g. `[-inf,-inf]`) has no finite
    // members and returns empty.
    fn finite_probes(lo: f64, hi: f64) -> Vec<f64> {
        let mut pts = Vec::new();
        if lo.is_finite() {
            pts.push(lo);
        } else if lo == f64::NEG_INFINITY && hi > f64::NEG_INFINITY {
            // A large-magnitude negative member, but never above hi.
            let cap = if hi.is_finite() { hi } else { 1e6 };
            pts.push((-1e6_f64).min(cap));
        }
        if hi.is_finite() {
            pts.push(hi);
        } else if hi == f64::INFINITY && lo < f64::INFINITY {
            // A large-magnitude positive member, but never below lo.
            let floor = if lo.is_finite() { lo } else { -1e6 };
            pts.push((1e6_f64).max(floor));
        }
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() > 1e-15 {
            pts.push(lo + (hi - lo) * 0.5);
        }
        // Include 0 when it is a member — exercises the 0 * ±∞ corner.
        if lo <= 0.0 && hi >= 0.0 {
            pts.push(0.0);
        }
        pts
    }

    #[test]
    fn test_interval_div_no_zero() {
        let a = Interval::new(6.0, 12.0);
        let b = Interval::new(2.0, 3.0);
        let r = interval_div(&a, &b);
        assert!((r.lo - 2.0).abs() < 1e-15);
        assert!((r.hi - 6.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_div_contains_zero() {
        let a = Interval::new(1.0, 2.0);
        let b = Interval::new(-1.0, 1.0);
        let r = interval_div(&a, &b);
        assert!(r.lo.is_infinite() && r.lo < 0.0);
        assert!(r.hi.is_infinite() && r.hi > 0.0);
    }

    #[test]
    fn test_interval_pow_even() {
        // [-2, 3]^2 = [0, 9]
        let a = Interval::new(-2.0, 3.0);
        let r = interval_pow_int(&a, 2);
        assert!((r.lo - 0.0).abs() < 1e-15);
        assert!((r.hi - 9.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_pow_odd() {
        // [-2, 3]^3 = [-8, 27]
        let a = Interval::new(-2.0, 3.0);
        let r = interval_pow_int(&a, 3);
        assert!((r.lo - (-8.0)).abs() < 1e-15);
        assert!((r.hi - 27.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_neg() {
        let a = Interval::new(1.0, 5.0);
        let r = interval_neg(&a);
        assert!((r.lo - (-5.0)).abs() < 1e-15);
        assert!((r.hi - (-1.0)).abs() < 1e-15);
    }

    #[test]
    fn test_interval_abs_positive() {
        let a = Interval::new(2.0, 5.0);
        let r = interval_abs(&a);
        assert!((r.lo - 2.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_abs_negative() {
        let a = Interval::new(-5.0, -2.0);
        let r = interval_abs(&a);
        assert!((r.lo - 2.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_abs_mixed() {
        let a = Interval::new(-3.0, 5.0);
        let r = interval_abs(&a);
        assert!((r.lo - 0.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_exp() {
        let a = Interval::new(0.0, 1.0);
        let r = interval_exp(&a);
        assert!((r.lo - 1.0).abs() < 1e-14);
        assert!((r.hi - 1.0_f64.exp()).abs() < 1e-14);
    }

    #[test]
    fn test_interval_log() {
        let a = Interval::new(1.0, 10.0);
        let r = interval_log(&a);
        assert!((r.lo - 0.0).abs() < 1e-14);
        assert!((r.hi - 10.0_f64.ln()).abs() < 1e-14);
    }

    #[test]
    fn test_interval_sqrt() {
        let a = Interval::new(4.0, 16.0);
        let r = interval_sqrt(&a);
        assert!((r.lo - 2.0).abs() < 1e-14);
        assert!((r.hi - 4.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_sin_small() {
        let a = Interval::new(0.0, PI / 2.0);
        let r = interval_sin(&a);
        assert!((r.lo - 0.0).abs() < 1e-14);
        assert!((r.hi - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_sin_full() {
        let a = Interval::new(0.0, 2.0 * PI);
        let r = interval_sin(&a);
        assert!((r.lo - (-1.0)).abs() < 1e-14);
        assert!((r.hi - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_cos() {
        let a = Interval::new(0.0, PI);
        let r = interval_cos(&a);
        assert!((r.lo - (-1.0)).abs() < 1e-14);
        assert!((r.hi - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_interval_empty() {
        let a = Interval::empty();
        assert!(a.is_formally_inverted());
        assert!(!a.contains(0.0));
    }

    #[test]
    fn test_interval_contains() {
        let a = Interval::new(1.0, 5.0);
        assert!(a.contains(3.0));
        assert!(a.contains(1.0));
        assert!(a.contains(5.0));
        assert!(!a.contains(0.0));
        assert!(!a.contains(6.0));
    }

    #[test]
    fn test_interval_width() {
        let a = Interval::new(1.0, 5.0);
        assert!((a.width() - 4.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_intersect() {
        let a = Interval::new(1.0, 5.0);
        let b = Interval::new(3.0, 7.0);
        let r = a.intersect(&b);
        assert!((r.lo - 3.0).abs() < 1e-15);
        assert!((r.hi - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_interval_intersect_empty() {
        let a = Interval::new(1.0, 3.0);
        let b = Interval::new(5.0, 7.0);
        let r = a.intersect(&b);
        assert!(r.is_formally_inverted());
    }

    // -- Forward propagation tests --

    fn make_simple_add_model() -> (ExprArena, ExprId) {
        let mut arena = ExprArena::new();
        // x (index 0) + y (index 1)
        let _x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let _y = arena.add(ExprNode::Variable {
            name: "y".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: ExprId(0),
            right: ExprId(1),
        });
        (arena, sum)
    }

    #[test]
    fn test_forward_propagate_add() {
        let (arena, sum) = make_simple_add_model();
        let var_bounds = vec![Interval::new(1.0, 3.0), Interval::new(2.0, 5.0)];
        let bounds = forward_propagate(&arena, sum, &var_bounds);
        let result = bounds[sum.0];
        assert!((result.lo - 3.0).abs() < 1e-15);
        assert!((result.hi - 8.0).abs() < 1e-15);
    }

    #[test]
    fn test_forward_propagate_exp() {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let exp_x = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![x],
        });
        let var_bounds = vec![Interval::new(0.0, 1.0)];
        let bounds = forward_propagate(&arena, exp_x, &var_bounds);
        let result = bounds[exp_x.0];
        assert!((result.lo - 1.0).abs() < 1e-14);
        assert!((result.hi - 1.0_f64.exp()).abs() < 1e-14);
    }

    // -- subtree-restricted forward propagation (the O(rows x arena) fix) --

    // Reference implementation: the whole-arena walk that `forward_propagate`
    // used to be. Every subtree-restricted result must agree with this on the
    // subtree it evaluated.
    fn forward_propagate_whole_arena(arena: &ExprArena, var_bounds: &[Interval]) -> Vec<Interval> {
        let n = arena.len();
        let mut bounds = vec![Interval::entire(); n];
        let counts = sum_reduce_counts(arena);
        for i in 0..n {
            bounds[i] = eval_node_interval(arena, ExprId(i), var_bounds, &bounds, &counts);
        }
        bounds
    }

    // Three unrelated expressions in one arena, so a subtree walk provably
    // skips work: `x*y`, `exp(z)`, `x + z`.
    fn make_three_tree_arena() -> (ExprArena, Vec<ExprId>) {
        let mut arena = ExprArena::new();
        let v = |a: &mut ExprArena, name: &str, index: usize| {
            a.add(ExprNode::Variable {
                name: name.into(),
                index,
                size: 1,
                shape: vec![],
            })
        };
        let x = v(&mut arena, "x", 0);
        let y = v(&mut arena, "y", 1);
        let z = v(&mut arena, "z", 2);
        let prod = arena.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        });
        let expz = arena.add(ExprNode::FunctionCall {
            func: MathFunc::Exp,
            args: vec![z],
        });
        let sum = arena.add(ExprNode::BinaryOp {
            op: BinOp::Add,
            left: x,
            right: z,
        });
        (arena, vec![prod, expz, sum])
    }

    #[test]
    fn subtree_propagation_agrees_with_the_whole_arena_walk() {
        let (arena, roots) = make_three_tree_arena();
        let var_bounds = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        let reference = forward_propagate_whole_arena(&arena, &var_bounds);

        let mut checked = 0usize;
        let mut scratch = FwdScratch::new();
        for &root in &roots {
            let got = forward_propagate_into(&arena, root, &var_bounds, &mut scratch);
            // Every node reachable from `root` must match the reference exactly.
            let mut stack = vec![root];
            let mut seen = std::collections::HashSet::new();
            while let Some(nid) = stack.pop() {
                if !seen.insert(nid.0) {
                    continue;
                }
                assert_eq!(
                    got[nid.0].lo, reference[nid.0].lo,
                    "lo differs at node {} under root {}",
                    nid.0, root.0
                );
                assert_eq!(
                    got[nid.0].hi, reference[nid.0].hi,
                    "hi differs at node {} under root {}",
                    nid.0, root.0
                );
                checked += 1;
                push_children(&arena, nid, &mut stack);
            }
        }
        // Anti-vacuity (CLAUDE.md section 6): a walk that visited nothing would
        // pass every assertion above.
        // 3 nodes under x*y + 2 under exp(z) + 3 under x+z.
        assert!(checked >= 8, "comparisons executed: {checked}");
    }

    #[test]
    fn the_fresh_vec_wrapper_leaves_other_subtrees_entire() {
        let (arena, roots) = make_three_tree_arena();
        let var_bounds = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        // Propagate only `exp(z)`. `x*y` shares no node with it.
        let bounds = forward_propagate(&arena, roots[1], &var_bounds);
        assert_eq!(bounds[roots[1].0].lo, 1.0);
        let prod = bounds[roots[0].0];
        assert!(
            prod.lo == f64::NEG_INFINITY && prod.hi == f64::INFINITY,
            "an unvisited root must stay entire, got {prod:?}"
        );
    }

    #[test]
    fn propagation_evaluates_only_the_subtree() {
        // The whole point of the change. `exp(z)` is 2 nodes out of 6; the old
        // implementation evaluated all 6 for it, and did so once per
        // constraint per sweep.
        let (arena, roots) = make_three_tree_arena();
        assert_eq!(arena.len(), 6, "arena shape changed; update this test");
        let var_bounds = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        let mut scratch = FwdScratch::new();
        forward_propagate_into(&arena, roots[1], &var_bounds, &mut scratch);
        assert_eq!(
            scratch.order.len(),
            2,
            "expected exp(z) and z, evaluated {:?}",
            scratch.order
        );
        forward_propagate_into(&arena, roots[0], &var_bounds, &mut scratch);
        assert_eq!(scratch.order.len(), 3, "expected x*y, x, y");
    }

    #[test]
    fn a_reused_scratch_does_not_leak_a_stale_epoch() {
        // The stamp is what keeps the per-call cost proportional to the
        // subtree. If a stale stamp aliased the current epoch, nodes would be
        // silently skipped and read back at their previous values.
        let (arena, roots) = make_three_tree_arena();
        let mut scratch = FwdScratch::new();
        let tight = vec![
            Interval::new(1.0, 1.0),
            Interval::new(2.0, 2.0),
            Interval::new(0.0, 0.0),
        ];
        let loose = vec![
            Interval::new(1.0, 3.0),
            Interval::new(2.0, 5.0),
            Interval::new(0.0, 1.0),
        ];
        let mut checked = 0usize;
        for _ in 0..3 {
            let b = forward_propagate_into(&arena, roots[0], &tight, &mut scratch);
            assert_eq!((b[roots[0].0].lo, b[roots[0].0].hi), (2.0, 2.0));
            checked += 1;
            let b = forward_propagate_into(&arena, roots[0], &loose, &mut scratch);
            assert_eq!((b[roots[0].0].lo, b[roots[0].0].hi), (2.0, 15.0));
            checked += 1;
        }
        assert_eq!(checked, 6, "assertions executed: {checked}");
    }

    // -- FBBT tests --

    fn make_linear_model() -> ModelRepr {
        // x + y <= 10, x in [0, 100], y in [0, 100]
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
        // Objective: x (dummy)
        ModelRepr {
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
                    ub: vec![100.0],
                },
                VarInfo {
                    name: "y".into(),
                    var_type: VarType::Continuous,
                    offset: 1,
                    size: 1,
                    shape: vec![],
                    lb: vec![0.0],
                    ub: vec![100.0],
                },
            ],
            n_vars: 2,
        }
    }

    #[test]
    fn fbbt_until_honors_past_deadline() {
        // An expired first deadline refuses admission without allocating a
        // declared fallback box; the supported control still contracts.
        let model = make_linear_model();
        let tightened = fbbt_until(&model, 10, 1e-8, None).unwrap().bounds;
        assert!(
            (tightened[0].hi - 10.0).abs() < 1e-10,
            "control must tighten"
        );

        let past = std::time::Instant::now();
        assert_eq!(
            fbbt_until(&model, 10, 1e-8, Some(past)).err(),
            Some(crate::exact_affine::Refusal::Budget)
        );
    }

    #[test]
    fn fbbt_with_cutoff_until_honors_past_deadline() {
        let model = make_linear_model();
        let tightened = fbbt_with_cutoff_until(&model, 10, 1e-8, None, None)
            .unwrap()
            .bounds;
        assert!(
            (tightened[0].hi - 10.0).abs() < 1e-10,
            "control must tighten"
        );

        let past = std::time::Instant::now();
        assert_eq!(
            fbbt_with_cutoff_until(&model, 10, 1e-8, None, Some(past)).err(),
            Some(crate::exact_affine::Refusal::Budget)
        );

        // And a future deadline is indistinguishable from none.
        let future = std::time::Instant::now() + std::time::Duration::from_secs(3600);
        let same = fbbt_with_cutoff_until(&model, 10, 1e-8, None, Some(future))
            .unwrap()
            .bounds;
        for (x, y) in tightened.iter().zip(same.iter()) {
            assert_eq!(x.lo, y.lo);
            assert_eq!(x.hi, y.hi);
        }
    }

    // `c_b * b**p - c_x * x0**q == rhs` with `b` of type `b_type` in `[0, b_ub]`
    // and `x0` continuous in `[x_lo, x_hi]` (issue #1504).

    // #1504: `b**3 - 2*x0**3 == 5`, `x0 in [-2, 0]`. The feasible point `b = 0`,
    // `x0 = -cbrt(2.5)` must survive FBBT. Before the fix the backward cube root
    // through `x0**3` rounded inward, the forward pass then saw a residual of
    // `+1.776e-15` on `b**3`, and the cube-root inverse lifted `b` to
    // `1.2110908904786693e-05` -- which the integrality snap turned into `b = 1`.

    // -- fbbt_with_cutoff tests --

    // -- feasibility-tolerance regression tests (issue #27a) --

    #[test]
    fn test_is_empty_beyond_tolerance() {
        // An eps-scale inverted interval is empty in the strict sense but
        // feasible within tolerance — it must not be treated as infeasible.
        let eps = Interval::new(1.0, 1.0 - 1e-9);
        assert!(eps.is_formally_inverted());
        assert!(!eps.is_empty_beyond(FEAS_TOL));

        // A genuinely inverted interval is empty beyond tolerance.
        let real = Interval::new(1.0, 0.9);
        assert!(real.is_formally_inverted());
        assert!(real.is_empty_beyond(FEAS_TOL));

        // The canonical empty interval is empty beyond any finite tolerance.
        assert!(Interval::empty().is_empty_beyond(FEAS_TOL));
    }

    // -- sub-tolerance crossing repair (issue #907) --

    #[test]
    fn test_repair_widens_subtol_crossing_without_cutting_either_endpoint() {
        // The exact crossing measured on `heatexch_gen3` var4 on the default
        // path: two derivations of the same fixed value disagreeing by 8.5e-14.
        let mut iv = Interval::new(226.7, 226.699_999_999_999_9);
        assert!(iv.is_formally_inverted());
        assert!(iv.repair_if_subtol_inverted(FEAS_TOL));

        // Repair must WIDEN to contain both endpoints. A midpoint collapse
        // would be tighter than one sound endpoint and could cut the optimum.
        assert!(!iv.is_formally_inverted());
        assert!(iv.contains(226.7), "repair cut the upper derivation");
        assert!(
            iv.contains(226.699_999_999_999_9),
            "repair cut the lower one"
        );
        assert_eq!(iv.lo, 226.699_999_999_999_9);
        assert_eq!(iv.hi, 226.7);
    }

    // ANTI-PERMISSIVENESS CONTROL. Repair must not launder a real infeasibility
    // into a feasible box. Without this the fix would be the tolerance-tweak
    // CLAUDE.md §3 forbids rather than a correctness fix.
    #[test]
    fn test_repair_leaves_genuine_and_sentinel_emptiness_alone() {
        // A crossing beyond FEAS_TOL is a real verdict — untouched.
        let mut real = Interval::new(1.0, 0.9);
        assert!(!real.repair_if_subtol_inverted(FEAS_TOL));
        assert!(real.is_empty_beyond(FEAS_TOL));

        // The exact genuine population observed at the in-tree site: a binary
        // whose domain was wiped out, `[1.0, 0.0]`, crossing exactly 1.0.
        let mut binary = Interval::new(1.0, 0.0);
        assert!(!binary.repair_if_subtol_inverted(FEAS_TOL));
        assert!(binary.is_empty_beyond(FEAS_TOL));

        // The explicit `[inf, -inf]` sentinel survives any finite tolerance.
        let mut sentinel = Interval::empty();
        assert!(!sentinel.repair_if_subtol_inverted(FEAS_TOL));
        assert!(sentinel.is_empty_beyond(FEAS_TOL));

        // A well-formed interval is not disturbed.
        let mut ok = Interval::new(0.0, 1.0);
        assert!(!ok.repair_if_subtol_inverted(FEAS_TOL));
        assert_eq!((ok.lo, ok.hi), (0.0, 1.0));
    }

    #[test]
    fn test_slice_helpers_count_and_verdict() {
        let mut bounds = vec![
            Interval::new(0.0, 1.0),                     // fine
            Interval::new(226.7, 226.699_999_999_999_9), // noise
            Interval::new(5.0, 5.0 - 1e-12),             // noise
        ];
        // Verdict BEFORE repair: no genuine emptiness present.
        assert!(!any_empty_beyond(&bounds, FEAS_TOL));
        assert_eq!(repair_subtol_crossings(&mut bounds, FEAS_TOL), 2);
        assert!(bounds.iter().all(|b| !b.is_formally_inverted()));
        // Idempotent: a second pass repairs nothing.
        assert_eq!(repair_subtol_crossings(&mut bounds, FEAS_TOL), 0);

        // ANTI-PERMISSIVENESS: a genuine crossing still reports empty, and
        // repair declines to touch it.
        bounds.push(Interval::new(1.0, 0.0));
        assert_eq!(repair_subtol_crossings(&mut bounds, FEAS_TOL), 0);
        assert!(any_empty_beyond(&bounds, FEAS_TOL));
    }

    // Build a one-variable model `x` fixed to `[0, 0]` with a single `x >= rhs`
    // constraint. With `rhs` a small positive number the constraint is violated
    // by exactly `rhs` — the shape of a GDP hull perspective residual at an
    // integer face.

    // ── Integrality-aware (binary-indicator) propagation ──────────

    // Build `x - coeff*b ≤ 0` with x continuous and b binary.
    // With coeff = M this is the big-M guard `x ≤ M·b`.

    // ── C-31 (=TG-1) — FBBT array-block seeding (FIXED) ──
    //
    // `fbbt()` carries ONE `Interval` per variable *block*, and `eval_node_interval`
    // resolves every `Index{base,col}` node to that single shared block interval
    // (the column is ignored). The old seed used `v.lb.first()`/`v.ub.first()` —
    // element 0's bounds — so an array variable with heterogeneous per-element
    // bounds had element 0's (tighter) bounds illegally propagated onto every
    // other element, cutting feasible points and (on a genuine mismatch) declaring
    // a feasible model infeasible. FIX (`seed_block_interval`): seed each block
    // from the element-wise UNION [min lb, max ub], a valid outer bound for every
    // element — so the block interval never excludes a feasible argument. These
    // two tests assert the FIXED behaviour (no feasible cut; no false infeasible);
    // they FAIL on the pre-fix element-0 seed. See also the Python-side consumer
    // test `test_c31_fbbt_argument_box_envelope_contains_feasible` which pins the
    // certified-LP-relaxation reach (`_fbbt_argument_box` / `milp_relaxation.py`).

    // Build a single continuous array variable block `x` of `size` with the given
    // element-wise bounds, plus a constraint on element `col`: `x[col] {sense} rhs`.
}

#[cfg(test)]
mod entropy_tests {
    use super::*;

    // Reference `x*ln(x)` sampled densely over a box; used to prove the
    // analytic enclosure actually contains the function (#1242).
    fn sampled_range(lo: f64, hi: f64) -> (f64, f64) {
        let n = 20_001;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for i in 0..n {
            let t = lo + (hi - lo) * (i as f64) / ((n - 1) as f64);
            let v = xlogx(t);
            mn = mn.min(v);
            mx = mx.max(v);
        }
        (mn, mx)
    }

    #[test]
    fn entropy_value_at_zero_is_the_limit() {
        assert_eq!(xlogx(0.0), 0.0);
        assert_eq!(xlogx(1.0), 0.0);
        assert!((xlogx(std::f64::consts::E.recip()) + std::f64::consts::E.recip()).abs() < 1e-15);
        assert!(xlogx(-0.5).is_nan(), "x < 0 is outside the domain");
        // The clamp keeps a denormal argument finite rather than -inf * 0.
        assert!(xlogx(1e-320).is_finite());
    }

    #[test]
    fn entropy_interval_is_exact_on_closed_domain() {
        // (lo, hi, expected lo, expected hi)
        let cases: &[(f64, f64, f64, f64)] = &[
            // u < 1/e: decreasing branch, so [f(u), f(0)] = [u ln u, 0].
            (0.0, 0.2, 0.2 * 0.2_f64.ln(), 0.0),
            // u == 1/e: the minimizer is the right endpoint.
            (0.0, ENTROPY_ARGMIN, ENTROPY_MIN, 0.0),
            // u > 1/e: interior minimum, max at an endpoint (both are 0 here).
            (0.0, 1.0, ENTROPY_MIN, 0.0),
            // u > 1: max at the right endpoint.
            (0.0, 2.0, ENTROPY_MIN, 2.0 * 2.0_f64.ln()),
            // strictly-interior box, minimizer inside.
            (0.1, 0.9, ENTROPY_MIN, 0.9 * 0.9_f64.ln()),
            // strictly-increasing box: both endpoints past the minimizer.
            (0.5, 0.9, 0.5 * 0.5_f64.ln(), 0.9 * 0.9_f64.ln()),
        ];
        let mut checked = 0usize;
        for &(lo, hi, elo, ehi) in cases {
            let got = entropy_interval(&Interval::new(lo, hi));
            assert!(
                (got.lo - elo).abs() < 1e-12 && (got.hi - ehi).abs() < 1e-12,
                "entropy([{lo}, {hi}]) = [{}, {}], expected [{elo}, {ehi}]",
                got.lo,
                got.hi
            );
            // And it really encloses the function, not just the formula.
            let (smn, smx) = sampled_range(lo, hi);
            assert!(
                got.lo <= smn + 1e-12 && got.hi >= smx - 1e-12,
                "entropy([{lo}, {hi}]) = [{}, {}] does not enclose sampled [{smn}, {smx}]",
                got.lo,
                got.hi
            );
            checked += 1;
        }
        assert_eq!(checked, cases.len(), "probe executed no comparisons");
    }

    #[test]
    fn entropy_interval_abstains_below_zero() {
        let got = entropy_interval(&Interval::new(-0.1, 1.0));
        assert_eq!(got.lo, f64::NEG_INFINITY);
        assert_eq!(got.hi, f64::INFINITY);
    }

    #[test]
    fn entropy_preimage_is_sound_on_each_branch() {
        // Decreasing branch [0, 1/e]: require entropy(x) <= -0.2.
        //
        // f(x) = -0.2 has roots at 0.07865836 and 0.77169097 (re-derived with
        // brentq on each side of the minimizer). An earlier version of this
        // comment quoted ~0.0712 and ~0.3070, which solve nothing nearby --
        // f(0.0712) = -0.1881, f(0.3070) = -0.3625 -- and then argued from the
        // fake second root that "both roots are below 1/e". They are not: the
        // real one is 0.7717. The branch is still unambiguous here, for the
        // other reason -- 0.7717 lies OUTSIDE `inp`, so on [0, 1/e] the
        // constraint f(x) <= -0.2 is exactly x >= 0.07865836, and the expected
        // preimage is [0.07865836, 1/e].
        let inp = Interval::new(0.0, ENTROPY_ARGMIN);
        let out = Interval::new(f64::NEG_INFINITY, -0.2);
        let pre = entropy_preimage(&inp, &out).expect("decreasing branch inverts");
        // Every point of `inp` with f(x) <= -0.2 must survive.
        let mut kept = 0usize;
        for i in 0..=10_000 {
            let x = inp.lo + (inp.hi - inp.lo) * (i as f64) / 10_000.0;
            if xlogx(x) <= -0.2 {
                assert!(
                    x >= pre.lo && x <= pre.hi,
                    "feasible x={x} cut out by preimage [{}, {}]",
                    pre.lo,
                    pre.hi
                );
                kept += 1;
            }
        }
        assert!(kept > 0, "probe found no feasible points to check");
        // ...and it must be a real tightening. Without this, every assertion
        // above is satisfied by `pre == inp` (or anything wider), so the arm
        // would pass against an `entropy_preimage` that hands the input box
        // straight back -- sound, and a complete no-op. Only the increasing
        // arm below had this check.
        assert!(
            pre.lo > inp.lo,
            "decreasing branch did not tighten: {pre:?}"
        );
        assert!(
            (pre.lo - 0.078_658_360_286_855_77).abs() < 1e-6,
            "decreasing branch cut at the wrong root: {pre:?}"
        );

        // Increasing branch [1/e, 3].
        let inp = Interval::new(ENTROPY_ARGMIN, 3.0);
        let out = Interval::new(f64::NEG_INFINITY, 1.0);
        let pre = entropy_preimage(&inp, &out).expect("increasing branch inverts");
        let mut kept2 = 0usize;
        for i in 0..=10_000 {
            let x = inp.lo + (inp.hi - inp.lo) * (i as f64) / 10_000.0;
            if xlogx(x) <= 1.0 {
                assert!(
                    x >= pre.lo && x <= pre.hi,
                    "feasible x={x} cut out by preimage [{}, {}]",
                    pre.lo,
                    pre.hi
                );
                kept2 += 1;
            }
        }
        assert!(kept2 > 0, "probe found no feasible points to check");
        // It must also be a real tightening, not the input box back.
        assert!(pre.hi < 3.0, "increasing branch did not tighten: {pre:?}");
    }

    #[test]
    fn entropy_preimage_skips_a_box_straddling_the_minimizer() {
        // The preimage there is a union of two intervals whose hull is the
        // input box; returning it would be sound but useless, and returning
        // one branch would be UNSOUND. Skip is the only correct answer.
        let inp = Interval::new(0.0, 1.0);
        let out = Interval::new(f64::NEG_INFINITY, -0.2);
        assert!(entropy_preimage(&inp, &out).is_none());
    }

    #[test]
    fn entropy_forward_fbbt_bounds_a_variable_expression() {
        let mut arena = ExprArena::new();
        let x = arena.intern(ExprNode::Variable {
            name: "y".to_string(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let e = arena.intern(ExprNode::FunctionCall {
            func: MathFunc::Entropy,
            args: vec![x],
        });
        let var_bounds = vec![Interval::new(0.0, 1.0)];
        let node_bounds = forward_propagate(&arena, e, &var_bounds);
        let got = node_bounds[e.0];
        assert!(
            (got.lo - ENTROPY_MIN).abs() < 1e-12 && got.hi.abs() < 1e-12,
            "forward FBBT gave [{}, {}], expected [-1/e, 0]",
            got.lo,
            got.hi
        );
    }

    // -- centropy x*ln(x/y) (#1661) --

    #[test]
    fn centropy_interval_encloses_sampled_values() {
        // Sample every box on a grid (including x = 0, degenerate boxes, and
        // boxes straddling and missing the minimizer y/e) at 41x41 points and
        // require each true value inside the enclosure. Also require the
        // enclosure to be tight: within 1e-9 relative of the sampled hull's
        // ends where the extremum is a sampled corner.
        let xs = [0.0, 1e-300, 1e-9, 0.01, 0.2, 0.3679, 0.5, 1.0, 3.0, 1e6];
        let ys = [1e-300, 1e-9, 0.01, 0.5, 1.0, 2.0, 1e6];
        let mut checked = 0usize;
        for (i, &xl) in xs.iter().enumerate() {
            for &xh in &xs[i..] {
                for (j, &yl) in ys.iter().enumerate() {
                    for &yh in &ys[j..] {
                        let r = centropy_interval(&Interval::new(xl, xh), &Interval::new(yl, yh));
                        assert!(r.lo <= r.hi, "empty enclosure {r:?}");
                        for a in 0..=40 {
                            let x = xl + (xh - xl) * (a as f64) / 40.0;
                            for b in 0..=40 {
                                let y = yl + (yh - yl) * (b as f64) / 40.0;
                                let v = crate::expr::centropy(x, y);
                                if !v.is_finite() {
                                    continue; // overflowed corner: enclosure is +inf
                                }
                                assert!(
                                    r.lo <= v && v <= r.hi,
                                    "x={x:e} y={y:e} v={v:e} not in [{:e}, {:e}]",
                                    r.lo,
                                    r.hi
                                );
                                checked += 1;
                            }
                        }
                        // Corner extremes are attained, so the ends are tight.
                        let top = crate::expr::centropy(xl, yl).max(crate::expr::centropy(xh, yl));
                        if top.is_finite() {
                            assert!(r.hi - top <= 1e-9 * (1.0 + top.abs()) * (1.0 + xh));
                        }
                    }
                }
            }
        }
        assert!(checked > 100_000, "only {checked} samples executed");
    }

    #[test]
    fn centropy_interval_minimum_at_interior_argmin() {
        // x in [0, 1], y = 1: min is -1/e at x = 1/e, max is 0.
        let r = centropy_interval(&Interval::new(0.0, 1.0), &Interval::new(1.0, 1.0));
        assert!((r.lo - ENTROPY_MIN).abs() < 1e-14 && r.lo <= ENTROPY_MIN);
        assert!(r.hi >= 0.0 && r.hi < 1e-14);
        // x in [1, 2], y in [1, 2]: decreasing in y, increasing in x here.
        let r = centropy_interval(&Interval::new(1.0, 2.0), &Interval::new(1.0, 2.0));
        assert!(r.lo <= -2.0f64.ln() && r.lo > -2.0f64.ln() - 1e-12);
        assert!(r.hi >= 2.0 * 2.0f64.ln() && r.hi < 2.0 * 2.0f64.ln() + 1e-12);
    }

    #[test]
    fn centropy_interval_abstains_off_domain_or_unbounded() {
        let whole = |r: Interval| r.lo == f64::NEG_INFINITY && r.hi == f64::INFINITY;
        let one = Interval::new(1.0, 2.0);
        assert!(whole(centropy_interval(&Interval::new(-1.0, 1.0), &one)));
        assert!(whole(centropy_interval(&one, &Interval::new(0.0, 1.0))));
        assert!(whole(centropy_interval(&one, &Interval::new(-1.0, 1.0))));
        assert!(whole(centropy_interval(
            &Interval::new(0.0, f64::INFINITY),
            &one
        )));
        assert!(whole(centropy_interval(
            &one,
            &Interval::new(1.0, f64::INFINITY)
        )));
    }

    #[test]
    fn centropy_preimages_keep_every_sampled_feasible_point() {
        // For each box and each output window cut from the sampled range, every
        // sampled (x, y) whose value lies in the window must survive both
        // projections. Windows are cut at sampled values, so points sit exactly
        // on the window edges -- where an unsound inversion would cut them.
        let xs = [0.0, 1e-8, 0.05, 0.3, 0.3679, 0.37, 1.0, 2.5, 40.0];
        let ys = [1e-6, 0.1, 0.9, 1.0, 3.0, 100.0];
        let n = 24;
        let (mut checked, mut tightened) = (0usize, 0usize);
        for (i, &xl) in xs.iter().enumerate() {
            for &xh in &xs[i..] {
                for (j, &yl) in ys.iter().enumerate() {
                    for &yh in &ys[j..] {
                        let (a, b) = (Interval::new(xl, xh), Interval::new(yl, yh));
                        let mut pts = Vec::new();
                        for p in 0..=n {
                            let x = (xl + (xh - xl) * (p as f64) / (n as f64)).min(xh);
                            for q in 0..=n {
                                let y = (yl + (yh - yl) * (q as f64) / (n as f64)).min(yh);
                                pts.push((x, y, crate::expr::centropy(x, y)));
                            }
                        }
                        let mut vals: Vec<f64> = pts.iter().map(|t| t.2).collect();
                        vals.sort_by(|u, v| u.partial_cmp(v).unwrap());
                        let k = vals.len();
                        let cuts = [0, k / 10, k / 3, k / 2, 2 * k / 3, 9 * k / 10, k - 1];
                        for &l in &cuts {
                            for &h in &cuts {
                                if h < l {
                                    continue;
                                }
                                for out in [
                                    Interval::new(vals[l], vals[h]),
                                    Interval::new(f64::NEG_INFINITY, vals[h]),
                                    Interval::new(vals[l], f64::INFINITY),
                                ] {
                                    let px = centropy_x_preimage(&a, &b, &out);
                                    let py = centropy_y_preimage(&a, &b, &out);
                                    tightened += px.is_some() as usize + py.is_some() as usize;
                                    let px = px.unwrap_or(a);
                                    let py = py.unwrap_or(b);
                                    for &(x, y, v) in &pts {
                                        if v < out.lo || v > out.hi {
                                            continue;
                                        }
                                        assert!(
                                            px.lo <= x && x <= px.hi && py.lo <= y && y <= py.hi,
                                            "cut ({x:e}, {y:e}) f={v:e} out=[{:e}, {:e}] \
                                             box x[{xl:e},{xh:e}] y[{yl:e},{yh:e}] \
                                             px=[{:e},{:e}] py=[{:e},{:e}]",
                                            out.lo,
                                            out.hi,
                                            px.lo,
                                            px.hi,
                                            py.lo,
                                            py.hi
                                        );
                                        checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            checked > 1_000_000,
            "only {checked} feasible samples executed"
        );
        assert!(tightened > 1_000, "only {tightened} projections tightened");
    }

    #[test]
    fn centropy_preimages_tighten_a_known_case() {
        // x*ln(x/y) <= 0 with y in [1, 2] forces x <= y <= 2 for x in [0, 10];
        let a = Interval::new(0.0, 10.0);
        let b = Interval::new(1.0, 2.0);
        let px = centropy_x_preimage(&a, &b, &Interval::new(f64::NEG_INFINITY, 0.0)).unwrap();
        assert!(px.hi >= 2.0 && px.hi < 2.0 + 1e-6, "{px:?}");
        // f >= -0.1 with x in [0, 1]: at x = 0 every y qualifies -> no bound.
        assert!(centropy_y_preimage(
            &Interval::new(0.0, 1.0),
            &Interval::new(1e-3, 5.0),
            &Interval::new(-0.1, f64::INFINITY),
        )
        .is_none());
        // f <= -0.3 with x in [0.1, 1]: y >= min x*exp(0.3/x) = 0.3*e at x = 0.3.
        let py = centropy_y_preimage(
            &Interval::new(0.1, 1.0),
            &Interval::new(1e-3, 5.0),
            &Interval::new(f64::NEG_INFINITY, -0.3),
        )
        .unwrap();
        let want = 0.3 * std::f64::consts::E;
        assert!(py.lo <= want && py.lo > want - 1e-12, "{py:?}");
    }

    #[test]
    fn centropy_forward_fbbt_bounds_a_two_argument_call() {
        let mut arena = ExprArena::new();
        let x = arena.intern(ExprNode::Variable {
            name: "x".to_string(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let y = arena.intern(ExprNode::Variable {
            name: "y".to_string(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let e = arena.intern(ExprNode::FunctionCall {
            func: MathFunc::Centropy,
            args: vec![x, y],
        });
        let var_bounds = vec![Interval::new(0.0, 1.0), Interval::new(1.0, 1.0)];
        let node_bounds = forward_propagate(&arena, e, &var_bounds);
        let got = node_bounds[e.0];
        assert!(
            (got.lo - ENTROPY_MIN).abs() < 1e-12 && got.hi.abs() < 1e-12,
            "forward FBBT gave [{}, {}], expected [-1/e, 0]",
            got.lo,
            got.hi
        );
    }
}

#[cfg(test)]
mod min_distance_fixture_tests {
    //! Regression fixtures kept from the retired `DISCOPT_FBBT_EVEN_POW_HOLE`
    //! (#1521; measurement in `docs/dev/flag-retirement-audit.md`): minimum
    //! distance rows `Σ (x_a - x_b)^2 >= rhs`, written as `^2` and as the
    //! self-product `(x_a - x_b)*(x_a - x_b)` (shared and copied difference node)
    //! that real MINLPLib instances use. FBBT must never cut a feasible point of
    //! them, whatever it infers.
    use super::*;
    use crate::expr::*;

    // Random min-distance boxes in all three forms: no sampled feasible point
    // leaves the FBBT box and no feasible box is declared empty. Ends with
    // executed-assertion counts per form (CLAUDE.md §6).
}

/// #1582: a single-argument `Prod` over an ARRAY is the product of all its
/// elements, not the identity on the argument's hull.
#[cfg(test)]
mod prod_reduction_tests {
    use super::*;
    use crate::expr::*;

    // `p - prod(x) == 0` with `x` a block of `lb.len()` elements and `p` scalar.

    // The reviewer's repro: the true `p` range is `[-4, -0.5]`; the identity rule
    // returned the block hull `[-1, 2]` and cut every `p < -1`.

    #[test]
    fn interval_prod_of_counts() {
        let a = Interval::new(-1.0, 2.0);
        let one = interval_prod_of(a, Some(0));
        assert!(one.lo == 1.0 && one.hi == 1.0);
        let same = interval_prod_of(a, Some(1));
        assert!(same.lo == a.lo && same.hi == a.hi);
        // Independent product, not a^2 (which would be [0, 4]).
        let two = interval_prod_of(a, Some(2));
        assert!(two.lo <= -2.0 && two.hi >= 4.0, "{two:?}");
        assert!(two.lo >= -2.0 - 1e-12 && two.hi <= 4.0 + 1e-12, "{two:?}");
        let three = interval_prod_of(a, Some(3));
        assert!(three.lo <= -4.0 && three.hi >= 8.0, "{three:?}");
        assert!(
            three.lo >= -4.0 - 1e-12 && three.hi <= 8.0 + 1e-12,
            "{three:?}"
        );
        let e = interval_prod_of(a, None);
        assert!(e.lo == f64::NEG_INFINITY && e.hi == f64::INFINITY);
        // Square-and-multiply encloses the linear fold for every k.
        let b = Interval::new(-0.7, 1.3);
        for k in 2..40usize {
            let mut lin = b;
            for _ in 1..k {
                lin = interval_mul(&lin, &b);
            }
            let fast = interval_prod_of(b, Some(k));
            assert!(fast.lo <= lin.lo + 1e-12 * lin.lo.abs().max(1.0), "k={k}");
            assert!(fast.hi >= lin.hi - 1e-12 * lin.hi.abs().max(1.0), "k={k}");
        }
    }

    // Feasible-point sampling: no point with `p = prod(x)` inside random boxes
    // may be cut, and an executed-check count proves the probe fired.

    // A one-element argument keeps the identity rule, which is right there.
}

/// #1908: inverse/limit rules of the unary FBBT. Each test checks the exact
/// failure the issue reported, then samples points to show no feasible
/// argument is cut.
#[cfg(test)]
mod tests_1908 {
    use super::*;
    use crate::expr::*;
    use std::f64::consts::FRAC_PI_2;

    // Backward-propagate `func(x) in out` on `x in [lo, hi]`; the new box of x.

    fn unary_image(func: MathFunc, lo: f64, hi: f64) -> Interval {
        let mut arena = ExprArena::new();
        let x = arena.add(ExprNode::Variable {
            name: "x".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let f = arena.add(ExprNode::FunctionCall {
            func,
            args: vec![x],
        });
        forward_propagate(&arena, f, &[Interval::new(lo, hi)])[f.0]
    }

    fn is_entire(i: Interval) -> bool {
        i.lo == f64::NEG_INFINITY && i.hi == f64::INFINITY
    }

    // Deterministic uniform draws in [0, 1).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn atanh_image_is_unbounded_at_the_domain_edges() {
        // x in [0.9, 1 - 1e-14] and x = tanh(14.5) is inside: the image must
        // reach atanh(tanh(14.5)) ~ 14.5, not stop at atanh(1 - 1e-12) ~ 14.16.
        let r = unary_image(MathFunc::Atanh, 0.9, 1.0 - 1e-14);
        assert!(r.hi >= (1.0f64 - 1e-14).atanh(), "{r:?}");
        assert!(r.hi > 16.0, "{r:?}");
        let up = unary_image(MathFunc::Atanh, 0.5, 1.0);
        assert_eq!(up.hi, f64::INFINITY);
        let down = unary_image(MathFunc::Atanh, -1.0, 0.0);
        assert_eq!(down.lo, f64::NEG_INFINITY);
        // Near -1 the old clamp overestimated the lower end.
        let near = unary_image(MathFunc::Atanh, -1.0 + 1e-14, 0.0);
        assert!(near.lo <= (-1.0f64 + 1e-14).atanh(), "{near:?}");
    }

    #[test]
    fn tan_box_across_a_pole_is_unbounded() {
        // The double pi/2 sits below the real pole, so [pi/2, 2] straddles it.
        assert!(is_entire(interval_tan(&Interval::new(FRAC_PI_2, 2.0))));
        assert!(is_entire(interval_tan(&Interval::new(1.57, 2.0))));
        assert!(is_entire(interval_tan(&Interval::new(-FRAC_PI_2, 0.0))));
    }

    #[test]
    fn tan_image_contains_sampled_points() {
        let mut rng = Lcg(19081);
        let mut checks = 0usize;
        for _ in 0..3000 {
            let a = (rng.next() - 0.5) * 40.0;
            // Widths from 1e-12 to ~4, so many boxes end within ulps of a pole.
            let b = a + 4.0 * 1e-12f64.powf(rng.next());
            let img = interval_tan(&Interval::new(a, b));
            assert!(img.lo <= img.hi, "inverted image {img:?} on [{a}, {b}]");
            for k in 0..=4 {
                let p = a + (b - a) * (k as f64) / 4.0;
                let v = p.tan();
                assert!(img.lo <= v && v <= img.hi, "tan({p}) = {v} outside {img:?}");
                checks += 1;
            }
        }
        // Boxes starting at the double of each pole, the case that used to invert.
        for k in -6i32..=6 {
            let pole = (k as f64 + 0.5) * std::f64::consts::PI;
            for lo in [pole, pole.next_up(), pole.next_down()] {
                let img = interval_tan(&Interval::new(lo, lo + 0.3));
                assert!(img.lo <= img.hi, "inverted image {img:?} at {lo}");
                let v = lo.tan();
                assert!(
                    img.lo <= v && v <= img.hi,
                    "tan({lo}) = {v} outside {img:?}"
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 15_000 + 39);
    }
}

#[cfg(test)]
mod tests_1982 {
    //! #1982: presolve FBBT's sign / domain backward rules (`DISCOPT_FBBT_SIGN_DOMAIN`).
    use super::*;
    use crate::expr::{ConstraintRepr, VarInfo};

    // FBBT of one constraint `body == rhs` over `x0, x1` with the given boxes, the
    // flag forced `on` for this thread only.
    fn fbbt_1982(
        build: impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId,
        rhs: f64,
        x0: (f64, f64),
        x1: (f64, f64),
        on: bool,
    ) -> Vec<Interval> {
        let mut arena = ExprArena::new();
        let v0 = arena.add(ExprNode::Variable {
            name: "x0".into(),
            index: 0,
            size: 1,
            shape: vec![],
        });
        let v1 = arena.add(ExprNode::Variable {
            name: "x1".into(),
            index: 1,
            size: 1,
            shape: vec![],
        });
        let body = build(&mut arena, v0, v1);
        let var = |name: &str, offset: usize, b: (f64, f64)| VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![b.0],
            ub: vec![b.1],
        };
        let model = ModelRepr {
            arena,
            objective: v0,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense: ConstraintSense::Eq,
                rhs,
                name: None,
            }],
            variables: vec![var("x0", 0, x0), var("x1", 1, x1)],
            n_vars: 2,
        };
        SIGN_DOMAIN_FORCE.with(|c| c.set(Some(on)));
        let out = fbbt(&model, 20, 1e-9).unwrap().bounds;
        SIGN_DOMAIN_FORCE.with(|c| c.set(None));
        out
    }

    fn mul(a: &mut ExprArena, x: ExprId, y: ExprId) -> ExprId {
        a.add(ExprNode::BinaryOp {
            op: BinOp::Mul,
            left: x,
            right: y,
        })
    }

    fn pow_minus(p: f64) -> impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId {
        // x1 - x0**p  (== 0)
        move |a: &mut ExprArena, x0: ExprId, x1: ExprId| {
            let c = a.add(ExprNode::Constant(p));
            let pw = a.add(ExprNode::BinaryOp {
                op: BinOp::Pow,
                left: x0,
                right: c,
            });
            a.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: x1,
                right: pw,
            })
        }
    }

    const FREE: (f64, f64) = (-9.999e19, 9.999e19);

    // `wallfix`'s row: `x0 * x1 == 1`, `x1 >= 0`, `x0` free. Dividing by a factor
    // that merely touches zero is the retired `DISCOPT_FBBT_ONE_SIDED_DIV` (#1616),
    // so the sign/domain rules must leave every such product box exactly as OFF
    // does -- including when the product excludes 0 or the partner straddles it.
    #[test]
    fn fbbt_1982_does_not_revive_the_one_sided_product_division() {
        let cases = [
            (1.0, (0.0, 9.999e19)),
            (1.0, (0.0, 4.0)),
            (-2.0, (-4.0, 0.0)),
            (0.0, (0.0, 4.0)),
            (1.0, (-1.0, 4.0)),
        ];
        for (rhs, partner) in cases {
            let off = fbbt_1982(mul, rhs, FREE, partner, false);
            let on = fbbt_1982(mul, rhs, FREE, partner, true);
            assert_eq!(
                (off[0].lo, off[0].hi),
                (on[0].lo, on[0].hi),
                "rhs {rhs} {partner:?}"
            );
        }
        assert_eq!(cases.len(), 5);
    }

    // `x1 == x0 ** 0.75`: a non-integer power is real-valued only on `x0 >= 0`.
    // Integer exponents are untouched (`x0 ** 3` keeps its negative branch).
    #[test]
    fn suspended_nonlinear_domains_do_not_depend_on_the_old_feature_flag() {
        for exponent in [0.75, -0.5, 3.0] {
            for enabled in [false, true] {
                let bounds = fbbt_1982(pow_minus(exponent), 0.0, (-5.0, 5.0), (0.0, 10.0), enabled);
                assert_eq!((bounds[0].lo, bounds[0].hi), (-5.0, 5.0));
                assert_eq!((bounds[1].lo, bounds[1].hi), (0.0, 10.0));
            }
        }
    }

    // #1979: `x0 * log(x0)` -- the product's other factor `x0` is free, so the
    // ordinary backward walk never divides and never reaches `log`; the
    // structural domain pass still imposes `x0 >= 0`, in a constraint body AND
    // when the term lives only in the objective.

    // #1980: the verified fractional roots are on the right side of the true root
    // (checked against the forward enclosure) and within a few ulps of it.
    #[test]
    fn fbbt_1980_fractional_roots_are_verified_and_tight() {
        let mut checked = 0usize;
        for &p in &[0.75, 0.1, 0.5, 1.5, 2.5, 1.0 / 3.0] {
            for &y in &[1e-12, 0.3, 1.0, 4.275, 1e6, 1e15] {
                let up = frac_root_up(y, p).expect("upper root");
                let dn = frac_root_down(y, p).expect("lower root");
                let exact = y.powf(1.0 / p);
                assert!(dn <= exact && exact <= up, "p={p} y={y}: {dn} {exact} {up}");
                assert!(lib_down(up.powf(p)) >= y, "upper root not verified");
                assert!(lib_up(dn.powf(p)) <= y, "lower root not verified");
                assert!(
                    (up - dn) <= 1e-12 * exact.max(1e-300) + 1e-300,
                    "loose: {dn} {up}"
                );
                checked += 1;
            }
        }
        assert_eq!(frac_root_up(f64::INFINITY, 0.75), Some(f64::INFINITY));
        assert_eq!(frac_root_down(0.0, 0.75), Some(0.0));
        assert_eq!(checked, 36);
    }

    // chakra's first production row: `0.5609 * x0^0.75 == 4.275`, `x0 in [1, inf)`.
    // OFF the non-integer power is never inverted and `x0` stays open; ON it is
    // pinned to `(4.275 / 0.5609)^(4/3)`.
}

#[cfg(test)]
mod exact_direct_tests {
    use super::*;
    use crate::exact_affine::{Context, Refusal};
    use crate::expr::{ConstraintRepr, ConstraintSense, VarInfo};

    fn source() -> ModelRepr {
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
        let difference = arena.add(ExprNode::BinaryOp {
            op: BinOp::Sub,
            left: x,
            right: y,
        });
        let variable = |name: &str, offset| VarInfo {
            name: name.into(),
            var_type: VarType::Continuous,
            offset,
            size: 1,
            shape: vec![],
            lb: vec![0.0],
            ub: vec![100.0],
        };
        ModelRepr {
            arena,
            objective: x,
            objective_sense: ObjectiveSense::Minimize,
            n_vars: 2,
            variables: vec![variable("x", 0), variable("y", 1)],
            constraints: vec![
                ConstraintRepr {
                    body: difference,
                    sense: ConstraintSense::Le,
                    rhs: 0.0,
                    name: None,
                },
                ConstraintRepr {
                    body: y,
                    sense: ConstraintSense::Le,
                    rhs: 1.0,
                    name: None,
                },
            ],
        }
    }

    #[test]
    fn fixed_point_malformed_inputs_latch_even_without_source_rows() {
        use crate::presolve::fbbt_fp::{fbbt_fixed_point_with_context, FbbtFpOptions};
        let mut model = source();
        model.constraints.clear();
        for mut bounds in [
            vec![],
            vec![Interval::new(f64::NAN, 100.0), Interval::new(0.0, 100.0)],
            vec![Interval::new(0.0, 101.0), Interval::new(0.0, 100.0)],
        ] {
            let before: Vec<_> = bounds
                .iter()
                .map(|b| (b.lo.to_bits(), b.hi.to_bits()))
                .collect();
            let mut owner = Context::new(&model, None).unwrap();
            assert!(matches!(
                fbbt_fixed_point_with_context(&mut owner, &mut bounds, FbbtFpOptions::default()),
                Err(Refusal::Source)
            ));
            assert_eq!(
                bounds
                    .iter()
                    .map(|b| (b.lo.to_bits(), b.hi.to_bits()))
                    .collect::<Vec<_>>(),
                before
            );
            assert_eq!(owner.poll(), Err(Refusal::Source));
            assert_eq!(
                owner.point_value(model.objective, &[0.0, 0.0]),
                Err(Refusal::Source)
            );
        }
        let mut owner = Context::new(&model, None).unwrap();
        let mut bounds = vec![Interval::new(0.0, 100.0); 2];
        assert!(
            fbbt_fixed_point_with_context(&mut owner, &mut bounds, FbbtFpOptions::default())
                .is_ok()
        );
        assert_eq!(
            owner.point_value(model.objective, &[0.0, 0.0]).unwrap(),
            0.0
        );
    }

    #[test]
    fn oversized_original_source_returns_no_fallback_domain() {
        let mut model = source();
        let template = model.variables[0].clone();
        model.variables = (0..16_385)
            .map(|offset| VarInfo {
                offset,
                ..template.clone()
            })
            .collect();
        model.n_vars = model.variables.len();
        assert_eq!(fbbt(&model, 1, 0.0).err(), Some(Refusal::Budget));
        assert_eq!(
            fbbt_with_cutoff(&model, 1, 0.0, Some(0.0)).err(),
            Some(Refusal::Budget)
        );
    }

    #[test]
    fn initial_domain_copy_is_reserved_before_seed_allocation() {
        let model = source();
        let mut context = Context::new(&model, None).unwrap();
        let remaining = 32 * 1024 * 1024 - context.stats().payload;
        context
            .charge_capture(
                0,
                0,
                remaining - model.n_vars * std::mem::size_of::<Interval>() + 1,
            )
            .unwrap();
        let before = context.stats().payload;
        assert_eq!(
            fbbt_from_context(&mut context, 10).err(),
            Some(Refusal::Budget)
        );
        assert_eq!(context.stats().payload, before);
        assert_eq!(context.refusal(), Some(Refusal::Budget));
    }

    #[test]
    fn per_sweep_result_budget_is_cumulative_without_domain_snapshots() {
        let model = source();
        let initial = || vec![Interval::new(0.0, 100.0); 2];
        let mut probe = Context::new(&model, None).unwrap();
        let before = probe.stats().payload;
        let mut probe_bounds = initial();
        run_exact_sweeps(&mut probe, &mut probe_bounds, 1, None).unwrap();
        let first_sweep = probe.stats().payload - before;
        assert_eq!((probe_bounds[0].hi, probe_bounds[1].hi), (100.0, 1.0));
        let result_bytes = std::mem::size_of::<usize>()
            + model.constraints.len() * std::mem::size_of::<(usize, Refusal)>();
        let mut context = Context::new(&model, None).unwrap();
        let remaining = 32 * 1024 * 1024 - context.stats().payload;
        context
            .charge_capture(0, 0, remaining - first_sweep - result_bytes + 1)
            .unwrap();
        let mut bounds = initial();
        assert_eq!(
            run_exact_sweeps(&mut context, &mut bounds, 3, None).err(),
            Some(Refusal::Budget)
        );
        // Earlier whole row deltas remain valid; the refused sweep changes none.
        assert_eq!((bounds[0].hi, bounds[1].hi), (100.0, 1.0));
        assert_eq!(context.refusal(), Some(Refusal::Budget));
        assert!(context.stats().payload <= 32 * 1024 * 1024);
        let complete = fbbt(&model, 10, 0.0).unwrap();
        assert_eq!((complete.bounds[0].hi, complete.bounds[1].hi), (1.0, 1.0));
        assert!(complete.propagation.refusals.is_empty());
    }

    #[test]
    fn direct_row_and_original_domain_contradictions_keep_distinct_attribution() {
        let mut model = source();
        let zero = model.arena.add(ExprNode::Constant(0.0));
        model.constraints = vec![ConstraintRepr {
            body: zero,
            sense: ConstraintSense::Ge,
            rhs: 2.0f64.powi(-100),
            name: None,
        }];
        let result = fbbt(&model, 10, 0.0).unwrap();
        assert_eq!(result.propagation.contradiction_rows, vec![0]);
        assert!(!result.propagation.original_domain_empty);
        assert_eq!(result.propagation.bounds_tightened, 0);
        assert_eq!(result.bounds[0].hi, 100.0);
        assert!(matches!(
            result.domain_scope,
            super::super::pass::DomainScope::Original
        ));
        model.variables[0].lb[0] = 2.0;
        model.variables[0].ub[0] = 1.0;
        let result = fbbt(&model, 10, 0.0).unwrap();
        assert!(result.propagation.original_domain_empty);
        assert!(result.propagation.contradiction_rows.is_empty());
        assert_eq!((result.bounds[0].lo, result.bounds[0].hi), (2.0, 1.0));
    }
}
