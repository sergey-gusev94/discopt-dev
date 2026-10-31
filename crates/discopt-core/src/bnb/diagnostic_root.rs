//! Bounded local diagnostic only. Exact dyadic squares, no generic row admission.
//! Every emitted coefficient is an exactly represented integer divided by 2^32,
//! so the directed graph conversion reserve is exactly zero. Positive square
//! coefficients also satisfy the final physical upward-square recession check.
use super::spatial_kernel::{EnvTerm, FixedRow, SpatialKernelSpec, SpatialNodeResult};
use std::time::Instant;

#[derive(Debug, Default)]
/// Stages and separately paid work for one bounded transaction.
pub struct ProbeRecord {
    /// Candidates attempted.
    pub proposed: usize,
    /// Candidates passing exact publication and violation checks.
    pub accepted: usize,
    /// Rows retained under the cap of eight.
    pub stored: usize,
    /// Rows sent into the warm solve.
    pub applied: usize,
    /// Rows in the attempted reoptimization.
    pub reoptimized: usize,
    /// Additional reported LP solve work.
    pub paid_lp_solves: usize,
    /// Additional simplex iterations.
    pub paid_pivots: usize,
    /// Commit or refusal boundary.
    pub disposition: &'static str,
    /// Retained row certificates.
    pub certificates: Vec<Certificate>,
}
#[derive(Clone, Debug)]
/// Integer square expansion, all numbers divided by 2^16 before squaring.
pub struct Certificate {
    /// First original operand.
    pub i: usize,
    /// Optional second original operand.
    pub j: Option<usize>,
    /// Integer center numerator.
    pub ci: i64,
    /// Integer first direction numerator.
    pub vi: i64,
    /// Integer second direction numerator.
    pub vj: i64,
    /// Exactly represented physical row in <= form.
    pub row: FixedRow,
}
fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

/// Refuse missing/stale/colliding ownership or an incomplete current LP BEFORE
/// doing any square construction. This is deliberately narrower than admission.
pub fn owners(
    spec: &SpatialKernelSpec,
    node: &SpatialNodeResult,
    lo: &[f64],
    hi: &[f64],
    deadline: Option<Instant>,
) -> Option<(Vec<Option<usize>>, Vec<(usize, usize, usize)>)> {
    let lp = &node.diagnostic_lp;
    if spec.n_orig > spec.n_cols
        || spec.n_orig > 256
        || spec.n_cols > 1024
        || spec.terms.len() + spec.blf_terms.len() > 1024
        || lp.n_total != spec.n_cols + lp.m
        || node.x.len() != lp.n_total
        || node.dual.len() != lp.m
        || node.basis.col_status.len() != lp.n_total
        || node.basis.basic_vars.len() != lp.m
        || lo.len() != spec.n_cols
        || hi.len() != spec.n_cols
        || node.x.iter().any(|x| !x.is_finite())
    {
        return None;
    }
    let mut basic_seen = vec![false; lp.n_total];
    for &k in &node.basis.basic_vars {
        if expired(deadline)
            || k >= lp.n_total
            || basic_seen[k]
            || node.basis.col_status[k] != crate::lp::basis::BASIC
        {
            return None;
        }
        basic_seen[k] = true;
    }
    if node
        .basis
        .col_status
        .iter()
        .enumerate()
        .any(|(k, &s)| (s == crate::lp::basis::BASIC) != basic_seen[k])
    {
        return None;
    }
    let mut used = vec![false; spec.n_cols];
    let mut sq = vec![None; spec.n_orig];
    let mut edges = Vec::new();
    for k in 0..spec.n_orig {
        if expired(deadline)
            || !lo[k].is_finite()
            || !hi[k].is_finite()
            || lo[k] >= hi[k]
            || lo[k].abs() >= 1e19
            || hi[k].abs() >= 1e19
        {
            return None;
        }
    }
    // Inspect ALL output owners, including unsupported descriptors.
    for out in spec
        .terms
        .iter()
        .map(EnvTerm::aux_col)
        .chain(spec.blf_terms.iter().map(|t| t.w))
    {
        if expired(deadline) || out < spec.n_orig || out >= spec.n_cols || used[out] {
            return None;
        }
        used[out] = true;
    }
    for t in &spec.terms {
        if expired(deadline) {
            return None;
        }
        match *t {
            EnvTerm::Monomial { i, s, p: 2 } if i < spec.n_orig => {
                if sq[i].replace(s).is_some() {
                    return None;
                }
            }
            EnvTerm::Bilinear { i, j, w } if i < spec.n_orig && j < spec.n_orig && i != j => {
                edges.push((i, j, w))
            }
            _ => return None,
        }
    }
    for t in &spec.blf_terms {
        if expired(deadline)
            || t.a_cols.len() != 1
            || t.b_cols.len() != 1
            || t.a_coeffs.as_slice() != [1.0]
            || t.b_coeffs.as_slice() != [1.0]
            || t.a_const != 0.0
            || t.b_const != 0.0
        {
            return None;
        }
        let (i, j) = (t.a_cols[0], t.b_cols[0]);
        if i >= spec.n_orig || j >= spec.n_orig || i == j {
            return None;
        }
        edges.push((i, j, t.w));
    }
    if edges
        .iter()
        .any(|&(i, j, _)| sq[i].is_none() || sq[j].is_none())
    {
        return None;
    }
    Some((sq, edges))
}

/// The proposal has no authority until exact integer expansion and a directed
/// query check pass. |ci|<=2^26, |v|<=2^16 make every numerator <=2^53;
/// division by 2^32 is exact binary scaling (no subnormals or overflow here).
fn certificate(
    i: usize,
    j: Option<usize>,
    si: usize,
    sj: usize,
    p: usize,
    ci: i64,
    vi: i64,
    vj: i64,
    x: &[f64],
) -> Option<Certificate> {
    if ci.abs() > 1 << 26 || vi.abs() > 1 << 16 || vj.abs() > 1 << 16 || vi == 0 && vj == 0 {
        return None;
    }
    let mut cols = vec![i, si];
    let mut nums = vec![-2 * ci * vi, -vi * vi];
    if let Some(j) = j {
        cols.extend([j, sj, p]);
        nums.extend([-2 * ci * vj, -vj * vj, -2 * vi * vj]);
    }
    if nums.iter().any(|n| n.unsigned_abs() > 1 << 53) {
        return None;
    }
    let coeffs: Vec<f64> = nums.into_iter().map(|n| n as f64 / 4294967296.0).collect();
    let rhs = (ci * ci) as f64 / 4294967296.0;
    // Lower enclosure for sum A*x; upper enclosure for required margin.
    let mut lower = 0.0f64;
    for (&k, &a) in cols.iter().zip(&coeffs) {
        lower = (lower + (a * x[k]).next_down()).next_down();
    }
    let threshold = (rhs + (1e-9 * (1.0 + rhs.abs()).next_up()).next_up()).next_up();
    if !lower.is_finite() || lower <= threshold {
        return None;
    }
    Some(Certificate {
        i,
        j,
        ci,
        vi,
        vj,
        row: FixedRow { cols, coeffs, rhs },
    })
}
/// Construct at most eight exact dyadic rows after validating state and maps.
pub fn propose(
    spec: &SpatialKernelSpec,
    node: &SpatialNodeResult,
    lo: &[f64],
    hi: &[f64],
    deadline: Option<Instant>,
) -> ProbeRecord {
    let mut r = ProbeRecord::default();
    if node.status != crate::lp::simplex::LpStatus::Optimal {
        r.disposition = "decline_status";
        return r;
    }
    let Some((sq, edges)) = owners(spec, node, lo, hi, deadline) else {
        r.disposition = "decline_state_or_map";
        return r;
    };
    let x = &node.x;
    let mut add = |i: usize, j: Option<usize>, p: usize, vi: i64, vj: i64| {
        r.proposed += 1;
        let center = -(vi as f64 * x[i] + j.map_or(0.0, |j| vj as f64 * x[j]));
        if !center.is_finite() || center.abs() > (1 << 26) as f64 {
            return;
        }
        let ci = center.round() as i64;
        if let Some(c) = certificate(
            i,
            j,
            sq[i].unwrap(),
            j.map_or(0, |j| sq[j].unwrap()),
            p,
            ci,
            vi,
            vj,
            x,
        ) {
            r.accepted += 1;
            r.certificates.push(c);
        }
    };
    for (i, s) in sq.iter().enumerate() {
        if expired(deadline) {
            r.disposition = "deadline";
            return r;
        }
        if s.is_some() {
            add(i, None, 0, 65536, 0);
        }
    }
    // One physical dyadic16 proposal per supplied edge; no all-pairs scan.
    for (i, j, p) in edges {
        if expired(deadline) {
            r.disposition = "deadline";
            return r;
        }
        let a = x[sq[i].unwrap()] - x[i] * x[i];
        let d = x[sq[j].unwrap()] - x[j] * x[j];
        let b = x[p] - x[i] * x[j];
        let (u, v) = if a >= d && a > 0.0 {
            (-b, a)
        } else if d > 0.0 {
            (d, -b)
        } else {
            (1.0, -b.signum())
        };
        let m = u.abs().max(v.abs());
        if m.is_finite() && m > 0.0 {
            add(
                i,
                Some(j),
                p,
                (65536.0 * u / m).round() as i64,
                (65536.0 * v / m).round() as i64,
            );
        }
    }
    r.certificates.truncate(8);
    r.stored = r.certificates.len();
    r.disposition = "certified_exact_dyadic";
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state() -> (SpatialKernelSpec, SpatialNodeResult) {
        use super::super::spatial_kernel::AssembledLp;
        use crate::lp::{
            basis::Basis,
            simplex::{sparse::SparseCols, LpStatus},
        };
        let spec = SpatialKernelSpec {
            n_cols: 2,
            n_orig: 1,
            c: vec![0.0, 1.0],
            integrality: vec![false; 2],
            global_lo: vec![0.0, 0.0],
            global_hi: vec![2.0, 4.0],
            fixed_rows: vec![],
            terms: vec![EnvTerm::Monomial { i: 0, s: 1, p: 2 }],
            blf_terms: vec![],
            obbt_candidates: vec![],
        };
        let node = SpatialNodeResult {
            diagnostic_lp: AssembledLp {
                sp: SparseCols::from_csc(vec![0; 4], vec![], vec![]),
                m: 1,
                n_total: 3,
                b: vec![0.0],
                l: vec![0.0; 3],
                u: vec![4.0; 3],
            },
            diagnostic_start: None,
            status: LpStatus::Optimal,
            bound: 0.0,
            x: vec![1.0, 0.0, 0.0],
            dual: vec![0.0],
            tightened: vec![],
            n_lp_solves: 1,
            n_pivots: 0,
            lp_s: 0.0,
            obj: 0.0,
            basis: Basis {
                col_status: vec![0, 0, crate::lp::basis::BASIC],
                basic_vars: vec![2],
            },
            warm_started: false,
            warm_shape_mismatch: false,
        };
        (spec, node)
    }
    #[test]
    fn diagnostic_contracts() {
        let (mut spec, mut node) = state();
        let lo = spec.global_lo.clone();
        let hi = spec.global_hi.clone();
        assert!(owners(&spec, &node, &lo, &hi, None).is_some());
        assert_eq!(propose(&spec, &node, &lo, &hi, None).stored, 1);
        assert!(owners(&spec, &node, &lo, &hi, Some(Instant::now())).is_none());
        spec.n_orig = 3;
        assert!(owners(&spec, &node, &lo, &hi, None).is_none());
        spec.n_orig = 1;
        node.x.pop();
        assert!(owners(&spec, &node, &lo, &hi, None).is_none());
        node.x.push(0.0);
        node.dual.clear();
        assert!(owners(&spec, &node, &lo, &hi, None).is_none());
        node.dual.push(0.0);
        node.basis.basic_vars[0] = 99;
        assert!(owners(&spec, &node, &lo, &hi, None).is_none());
        node.basis.basic_vars[0] = 2;
        node.basis.col_status[0] = crate::lp::basis::BASIC;
        assert!(owners(&spec, &node, &lo, &hi, None).is_none());
        node.basis.col_status[0] = 0;
        spec.terms.push(EnvTerm::Sqrt {
            x: 0,
            w: 1,
            coeff: 1.0,
            cst: 0.0,
        });
        assert!(owners(&spec, &node, &lo, &hi, None).is_none());
        spec.terms.pop();
        assert!(owners(&spec, &node, &[0.0, 0.0], &[0.0, 4.0], None).is_none());
        // Decided commits retain the stronger old safe bound and tightenings;
        // undecided attempts retain both the old node and active cut list.
        for decided in [true, false] {
            use std::rc::Rc;
            let (_, mut old) = state();
            old.bound = 10.0;
            old.n_pivots = 3;
            old.tightened = vec![(0.0, 1.0)];
            let mut next = old.clone();
            next.bound = 9.0;
            next.n_pivots = 7;
            if !decided {
                next.status = crate::lp::simplex::LpStatus::Numerical;
            }
            let mut cuts = Rc::new(vec![]);
            let mut record = ProbeRecord::default();
            let mut solves = 5;
            let mut pivots = 5;
            super::super::spatial_tree::finish_diagnostic(
                &mut old,
                &mut cuts,
                vec![FixedRow {
                    cols: vec![0],
                    coeffs: vec![1.0],
                    rhs: 1.0,
                }],
                next,
                &mut record,
                &mut solves,
                &mut pivots,
            );
            solves += old.n_lp_solves;
            pivots += old.n_pivots;
            assert_eq!((solves, pivots), (7, 15));
            assert_eq!(old.bound, 10.0);
            assert_eq!(old.tightened, vec![(0.0, 1.0)]);
            assert_eq!(cuts.len(), usize::from(decided));
            assert_eq!(old.n_pivots, if decided { 7 } else { 3 });
        }
        let x = [1.0, 0.0, 0.0, 0.0, 1.0];
        let c = certificate(0, None, 1, 0, 0, -65536, 65536, 0, &x).unwrap();
        assert_eq!(c.row.coeffs, vec![2.0, -1.0]);
        assert_eq!(c.row.rhs, 1.0);
        assert!(certificate(0, None, 1, 0, 0, 1 << 27, 65536, 0, &x).is_none());
        assert!(certificate(0, None, 1, 0, 0, 0, 0, 0, &x).is_none());
        // Nonviolated and nonfinite queries must not publish.
        assert!(certificate(0, None, 1, 0, 0, -65536, 65536, 0, &[1.0, 1.0]).is_none());
        assert!(certificate(0, None, 1, 0, 0, -65536, 65536, 0, &[f64::NAN, 0.0]).is_none());
        // (x-y)^2 query: product graph only, upward squares have nonpositive <= coefficients.
        let c = certificate(0, Some(1), 2, 3, 4, 0, 65536, -65536, &x).unwrap();
        assert_eq!(c.row.coeffs, vec![0.0, -1.0, 0.0, -1.0, 2.0]);
    }
}
