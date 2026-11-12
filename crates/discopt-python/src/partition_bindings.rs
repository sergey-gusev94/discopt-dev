//! Private exact pattern pool and cover certificate. No native incumbent is exported.
use pyo3::{exceptions::PyValueError, prelude::*};
use std::time::Instant;

fn refusal(s: &str) -> PyErr {
    PyValueError::new_err(format!("partition patterns: {s}"))
}
fn add(a: i128, b: i128) -> PyResult<i128> {
    a.checked_add(b).ok_or_else(|| refusal("overflow"))
}
fn neg(a: i128) -> PyResult<i128> {
    a.checked_neg().ok_or_else(|| refusal("overflow"))
}
fn mul(a: i128, b: i128) -> PyResult<i128> {
    a.checked_mul(b).ok_or_else(|| refusal("overflow"))
}
#[derive(Clone)]
struct Column {
    cover: u64,
    pattern: u64,
    cost: i128,
}
/// Owned, bounded pool. Costs and margins are integers in caller-certified dyadic units.
#[pyclass]
pub struct PartitionPool {
    columns: Vec<Column>,
    n: usize,
    started: Instant,
    seconds: f64,
    scans: u64,
    updates: u64,
    memberships: u64,
    search_scans: u64,
    search_limit: u64,
    final_ok: bool,
    publication_ok: bool,
    target_bound: bool,
}
#[pymethods]
impl PartitionPool {
    #[new]
    fn new(n: usize, seconds: f64) -> PyResult<Self> {
        if n == 0 || n > 63 || !seconds.is_finite() || seconds <= 0.0 {
            return Err(refusal("ground set or deadline"));
        }
        Ok(Self {
            columns: Vec::new(),
            n,
            started: Instant::now(),
            seconds,
            scans: 0,
            updates: 0,
            memberships: 0,
            search_scans: 0,
            search_limit: 200_000_000,
            final_ok: true,
            publication_ok: true,
            target_bound: false,
        })
    }
    /// Enumerate a group. A row applies when all owner bits are selected. Its polynomial
    /// is c + a*z + sum(q*z*z) <= 0. Both sides of a source band are separate rows.
    /// Nonmonotone rows use the conditioned lower bound, never a cardinality shortcut.
    #[allow(clippy::too_many_arguments)]
    fn group(
        &mut self,
        supports: Vec<u64>,
        fixed: u64,
        extra: u64,
        objective: (i128, Vec<i128>, Vec<Vec<i128>>),
        rows: Vec<(u64, i128, Vec<i128>, Vec<Vec<i128>>, i128, i128)>,
        omit_zero: bool,
    ) -> PyResult<()> {
        let k = supports.len();
        if k > 63
            || objective.1.len() != k
            || objective.2.len() != k
            || objective.2.iter().any(|r| r.len() != k)
            || fixed >> k != 0
            || rows.iter().any(|r| {
                r.2.len() != k
                    || r.3.len() != k
                    || r.3.iter().any(|v| v.len() != k)
                    || r.4 < 0
                    || r.5 < 0
                    || r.0 >> k != 0
            })
        {
            return Err(refusal("group dimensions"));
        }
        if (0..k).any(|i| {
            objective.2[i][i] != 0 || (0..k).any(|j| objective.2[i][j] != objective.2[j][i])
        }) || rows
            .iter()
            .any(|r| (0..k).any(|i| r.3[i][i] != 0 || (0..k).any(|j| r.3[i][j] != r.3[j][i])))
        {
            return Err(refusal("quadratic matrix symmetry"));
        }
        if supports.iter().fold(extra, |x, y| x | y) >> self.n != 0 {
            return Err(refusal("cover range"));
        }
        fn evaluate(c: i128, a: &[i128], q: &[Vec<i128>], mask: u64) -> PyResult<i128> {
            let mut v = c;
            for i in 0..a.len() {
                if mask >> i & 1 != 0 {
                    v = add(v, a[i])?;
                    for j in 0..i {
                        if mask >> j & 1 != 0 {
                            v = add(v, q[i][j])?;
                        }
                    }
                }
            }
            Ok(v)
        }
        // Equal coefficient programs share their incremental evaluation. Source-row sides,
        // owners and margins remain separate. No common-capacity assumption is made.
        let mut templates: Vec<(Vec<i128>, Vec<Vec<i128>>, bool)> = Vec::new();
        let mut rr = Vec::new();
        for (owner, c, a, q, af, ap) in rows {
            let pos = templates.iter().position(|t| t.0 == a && t.1 == q);
            let index = if let Some(i) = pos {
                i
            } else {
                let mut monotone = true;
                for i in 0..k {
                    if fixed >> i & 1 != 0 {
                        continue;
                    }
                    let mut v = a[i];
                    for j in 0..k {
                        v = add(
                            v,
                            if fixed >> j & 1 != 0 {
                                q[i][j]
                            } else {
                                q[i][j].min(0)
                            },
                        )?;
                    }
                    monotone &= v >= 0;
                }
                templates.push((a, q, monotone));
                templates.len() - 1
            };
            rr.push((owner, c, index, af, ap));
        }
        let mut values = Vec::new();
        let mut increments = Vec::new();
        for (a, q, _) in &templates {
            values.push(evaluate(0, a, q, fixed)?);
            let mut inc = a.clone();
            for i in 0..k {
                for j in 0..k {
                    if fixed >> j & 1 != 0 {
                        inc[i] = add(inc[i], q[i][j])?;
                    }
                }
            }
            increments.push(inc);
        }
        #[allow(clippy::too_many_arguments)]
        fn visit(
            p: &mut PartitionPool,
            supports: &[u64],
            fixed: u64,
            extra: u64,
            obj: &(i128, Vec<i128>, Vec<Vec<i128>>),
            templates: &[(Vec<i128>, Vec<Vec<i128>>, bool)],
            rows: &[(u64, i128, usize, i128, i128)],
            omit: bool,
            mask: u64,
            start: usize,
            values: &[i128],
            inc: &[Vec<i128>],
        ) -> PyResult<()> {
            p.scans += 1;
            if p.scans > 10_000_000 {
                return Err(refusal("enumeration children"));
            }
            if p.scans % 256 == 0 {
                p.check()?;
            }
            let k = supports.len();
            let mut lowers = values.to_vec();
            for (t, (_, q, monotone)) in templates.iter().enumerate() {
                if !monotone {
                    for i in start..k {
                        if fixed >> i & 1 != 0 {
                            continue;
                        }
                        let mut v = inc[t][i];
                        for j in start..k {
                            if i != j && fixed >> j & 1 == 0 {
                                v = add(v, q[i][j].min(0))?;
                                p.updates += 1;
                            }
                        }
                        lowers[t] = add(lowers[t], v.min(0))?;
                    }
                }
            }
            let mut excluded = false;
            let mut cert_final = false;
            let mut cert_pub = false;
            let mut feasible = true;
            let mut point_final = false;
            let mut point_pub = false;
            for &(owner, c, t, af, ap) in rows {
                if mask & owner != owner {
                    continue;
                }
                let value = add(values[t], c)?;
                let lower = add(lowers[t], c)?;
                if value > 0 {
                    feasible = false;
                    point_final |= value > af;
                    point_pub |= value > ap;
                }
                if lower > 0 {
                    excluded = true;
                    cert_final |= lower > af;
                    cert_pub |= lower > ap;
                }
            }
            if excluded {
                p.final_ok &= cert_final;
                p.publication_ok &= cert_pub;
                return Ok(());
            }
            if !feasible {
                p.final_ok &= point_final;
                p.publication_ok &= point_pub;
            }
            if feasible && (!omit || mask != 0) {
                let mut cover = extra;
                for (i, s) in supports.iter().enumerate() {
                    if mask >> i & 1 != 0 {
                        if cover & s != 0 {
                            return Err(refusal("duplicate linking support"));
                        }
                        cover |= s;
                    }
                }
                if cover != 0 {
                    p.memberships += cover.count_ones() as u64;
                    if p.columns.len() >= 2_000_000 || p.memberships > 16_000_000 {
                        return Err(refusal("pool storage"));
                    }
                    p.columns.push(Column {
                        cover,
                        pattern: mask,
                        cost: evaluate(obj.0, &obj.1, &obj.2, mask)?,
                    });
                }
            }
            for i in start..k {
                if fixed >> i & 1 != 0 {
                    continue;
                }
                let mut nv = Vec::new();
                let mut ni = inc.to_vec();
                for (t, (_, q, _)) in templates.iter().enumerate() {
                    nv.push(add(values[t], inc[t][i])?);
                    for j in i + 1..k {
                        ni[t][j] = add(ni[t][j], q[i][j])?;
                        p.updates += 1;
                    }
                }
                if p.updates > 100_000_000 {
                    return Err(refusal("coefficient updates"));
                }
                visit(
                    p,
                    supports,
                    fixed,
                    extra,
                    obj,
                    templates,
                    rows,
                    omit,
                    mask | 1 << i,
                    i + 1,
                    &nv,
                    &ni,
                )?;
            }
            Ok(())
        }
        visit(
            self,
            &supports,
            fixed,
            extra,
            &objective,
            &templates,
            &rr,
            omit_zero,
            fixed,
            0,
            &values,
            &increments,
        )
    }

    /// Add centre-private cubic part costs after exact generation, before any proof.
    fn add_cubic_costs(&mut self, start: usize, terms: Vec<(u64, i128)>) -> PyResult<()> {
        if start > self.columns.len() {
            return Err(refusal("column range"));
        }
        for j in start..self.columns.len() {
            if j % 4096 == 0 {
                self.check()?;
            }
            for &(mask, value) in &terms {
                self.updates += 1;
                if self.updates > 100_000_000 {
                    return Err(refusal("coefficient updates"));
                }
                if self.columns[j].pattern & mask == mask {
                    self.columns[j].cost = add(self.columns[j].cost, value)?;
                }
            }
        }
        Ok(())
    }
    fn summary(&self) -> (usize, u64, u64, bool, bool, f64) {
        (
            self.columns.len(),
            self.scans,
            self.updates,
            self.final_ok,
            self.publication_ok,
            self.started.elapsed().as_secs_f64(),
        )
    }
    /// Matrix entries for a multiplier proposal only. Refuse before materializing an oversized LP.
    fn matrix(&self) -> PyResult<(Vec<usize>, Vec<usize>, Vec<f64>)> {
        if self.memberships * 320 + self.columns.len() as u64 * 512 > 160 * 1024 * 1024 {
            return Err(refusal("LP storage"));
        }
        let mut r = Vec::new();
        let mut c = Vec::new();
        let mut costs = Vec::new();
        for (j, col) in self.columns.iter().enumerate() {
            costs.push(col.cost as f64);
            let mut m = col.cover;
            while m != 0 {
                r.push(m.trailing_zeros() as usize);
                c.push(j);
                m &= m - 1;
            }
        }
        Ok((r, c, costs))
    }
    /// Bounded multiplier proposal. This floating calculation proves nothing;
    /// prove() subsequently recertifies the proposal over the complete pool.
    fn ascent(&self, seconds: f64) -> PyResult<Vec<i128>> {
        if !seconds.is_finite() || seconds <= 0.0 {
            return Ok(vec![0; self.n]);
        }
        let end = (self.started.elapsed().as_secs_f64() + seconds).min(self.seconds);
        let mut pi = vec![0.0_f64; self.n];
        let mut best_pi = pi.clone();
        let mut best_l = f64::NEG_INFINITY;
        let mut alpha = 2.0;
        let mut stale = 0;
        let all = (1u64 << self.n) - 1;
        let mut upper = f64::INFINITY;
        for it in 0..1000 {
            if self.started.elapsed().as_secs_f64() >= end {
                break;
            }
            let mut minima = vec![f64::INFINITY; self.n];
            let mut arg = vec![0; self.n];
            let mut shares = Vec::with_capacity(self.columns.len());
            for (j, c) in self.columns.iter().enumerate() {
                if j % 4096 == 0 && self.started.elapsed().as_secs_f64() >= end {
                    return Ok(best_pi.into_iter().map(|x| x.round() as i128).collect());
                }
                let mut r = c.cost as f64;
                let mut b = c.cover;
                while b != 0 {
                    r -= pi[b.trailing_zeros() as usize];
                    b &= b - 1;
                }
                let share = r / c.cover.count_ones() as f64;
                shares.push(share);
                b = c.cover;
                while b != 0 {
                    let e = b.trailing_zeros() as usize;
                    if share < minima[e] {
                        minima[e] = share;
                        arg[e] = j;
                    }
                    b &= b - 1;
                }
            }
            if minima.iter().any(|x| !x.is_finite()) {
                return Err(refusal("uncovered ground element"));
            }
            if it % 20 == 0 {
                let mut order: Vec<usize> = (0..self.columns.len()).collect();
                order.sort_by(|a, b| shares[*a].total_cmp(&shares[*b]));
                let mut covered = 0;
                let mut value = 0.0;
                for j in order {
                    let c = &self.columns[j];
                    if covered & c.cover == 0 {
                        covered |= c.cover;
                        value += c.cost as f64;
                    }
                    if covered == all {
                        upper = upper.min(value);
                        break;
                    }
                }
            }
            let lower = pi.iter().sum::<f64>() + minima.iter().sum::<f64>();
            if lower > best_l {
                best_l = lower;
                best_pi = pi.clone();
                stale = 0;
            } else {
                stale += 1;
            }
            let mut gradient = vec![1.0; self.n];
            for j in arg {
                let c = &self.columns[j];
                let share = 1.0 / c.cover.count_ones() as f64;
                let mut b = c.cover;
                while b != 0 {
                    gradient[b.trailing_zeros() as usize] -= share;
                    b &= b - 1;
                }
            }
            let norm = gradient.iter().map(|x| x * x).sum::<f64>();
            if norm < 1e-20 || upper.is_finite() && upper - lower <= 0.0 {
                break;
            }
            let step = if upper.is_finite() {
                alpha * (upper - lower) / norm
            } else {
                1.0 / (it + 1) as f64
            };
            for e in 0..self.n {
                pi[e] += step * gradient[e];
                if !pi[e].is_finite() || pi[e].abs() > 2f64.powi(90) {
                    return Ok(best_pi.into_iter().map(|x| x.round() as i128).collect());
                }
            }
            if stale >= 30 {
                alpha *= 0.5;
                stale = 0;
            }
        }
        Ok(best_pi.into_iter().map(|x| x.round() as i128).collect())
    }
    /// Recertify arbitrary multiplier proposals then completely search with nonnegative reduced costs.
    /// Returns (complete, bound, winner columns, scans). All values use 2^-16 cost units.
    #[pyo3(signature=(proposals, scan_limit=200_000_000))]
    fn prove(
        &mut self,
        proposals: Vec<Vec<i128>>,
        scan_limit: u64,
    ) -> PyResult<(bool, i128, Vec<usize>, u64)> {
        self.target_bound = false;
        self.search_limit = scan_limit.min(200_000_000);
        self.check()?;
        if !self.final_ok {
            return Err(refusal("ambiguous final row"));
        }
        let scale = 65536_i128;
        let mut best_l = i128::MIN;
        let mut best_w = vec![0; self.n];
        let mut proposals = proposals;
        proposals.push(vec![0; self.n]);
        for pi in proposals {
            if pi.len() != self.n {
                return Err(refusal("multiplier dimension"));
            }
            let mut m = vec![i128::MAX; self.n];
            for (j, c) in self.columns.iter().enumerate() {
                if j % 4096 == 0 {
                    self.check()?;
                }
                let mut r = c.cost;
                let mut b = c.cover;
                while b != 0 {
                    let e = b.trailing_zeros() as usize;
                    r = add(r, neg(pi[e])?)?;
                    b &= b - 1;
                }
                let share = mul(r, scale)?.div_euclid(c.cover.count_ones() as i128);
                b = c.cover;
                while b != 0 {
                    let e = b.trailing_zeros() as usize;
                    m[e] = m[e].min(share);
                    b &= b - 1;
                }
            }
            if m.contains(&i128::MAX) {
                return Err(refusal("uncovered ground element"));
            }
            let mut w = Vec::new();
            let mut l = 0;
            for e in 0..self.n {
                let v = add(mul(pi[e], scale)?, m[e])?;
                l = add(l, v)?;
                w.push(v);
            }
            if l > best_l {
                best_l = l;
                best_w = w;
            }
        }
        let mut rho = Vec::new();
        let mut by_first = vec![Vec::new(); self.n];
        for (j, c) in self.columns.iter().enumerate() {
            let mut d = mul(c.cost, scale)?;
            let mut b = c.cover;
            while b != 0 {
                let e = b.trailing_zeros() as usize;
                d = add(d, neg(best_w[e])?)?;
                b &= b - 1;
            }
            if d < 0 {
                return Err(refusal("negative reduced cost"));
            }
            rho.push(d);
            by_first[c.cover.trailing_zeros() as usize].push(j);
        }
        for v in &mut by_first {
            v.sort_by_key(|j| rho[*j]);
        }
        // A budgeted complete feasibility search supplies only a private cutoff.
        let all = (1u64 << self.n) - 1;
        let mut incumbent = i128::MAX;
        let mut winner = Vec::new();
        let mut path = Vec::new();
        fn dfs(
            p: &mut PartitionPool,
            lists: &[Vec<usize>],
            rho: &[i128],
            w: &[i128],
            all: u64,
            covered: u64,
            value: i128,
            rem: i128,
            best: &mut i128,
            path: &mut Vec<usize>,
            win: &mut Vec<usize>,
            first: bool,
        ) -> PyResult<bool> {
            if covered == all {
                if value < *best {
                    *best = value;
                    *win = path.clone();
                }
                return Ok(true);
            }
            let e = (!covered & all).trailing_zeros() as usize;
            let mut completed = true;
            for &j in &lists[e] {
                p.search_scans += 1;
                if p.search_scans > p.search_limit
                    || p.search_scans % 1024 == 0 && p.started.elapsed().as_secs_f64() >= p.seconds
                {
                    return Ok(false);
                }
                if add(add(value, rem)?, rho[j])? >= *best {
                    break;
                }
                let c = p.columns[j].clone();
                if covered & c.cover != 0 {
                    continue;
                }
                let mut nr = rem;
                let mut bits = c.cover;
                while bits != 0 {
                    let e = bits.trailing_zeros() as usize;
                    nr = add(nr, neg(w[e])?)?;
                    bits &= bits - 1;
                }
                path.push(j);
                completed &= dfs(
                    p,
                    lists,
                    rho,
                    w,
                    all,
                    covered | c.cover,
                    add(value, mul(c.cost, 65536)?)?,
                    nr,
                    best,
                    path,
                    win,
                    first,
                )?;
                path.pop();
                if !completed || first && *best != i128::MAX {
                    return Ok(completed);
                }
            }
            Ok(completed)
        }
        let found = dfs(
            self,
            &by_first,
            &rho,
            &best_w,
            all,
            0,
            0,
            best_l,
            &mut incumbent,
            &mut path,
            &mut winner,
            true,
        )?;
        if !found || winner.is_empty() {
            return Ok((false, best_l, Vec::new(), self.search_scans));
        }
        if incumbent == best_l {
            return Ok((true, incumbent, winner, self.search_scans));
        }
        let first_inc = incumbent;
        let mut proved = best_l;
        // The fixed target ladder uses an integer grid of 1/65536. This weaker grid is always valid.
        for t in 0..14 {
            let delta = add(first_inc, neg(best_l)?)?;
            let num = mul(delta, 5_i128.pow(t))?;
            let den = mul(16, 4_i128.pow(t))?;
            let target = incumbent.min(add(best_l, add(num, den - 1)?.div_euclid(den))?);
            if target <= proved {
                continue;
            }
            let mut trial = target;
            let mut trial_win = Vec::new();
            let complete = dfs(
                self,
                &by_first,
                &rho,
                &best_w,
                all,
                0,
                0,
                best_l,
                &mut trial,
                &mut path,
                &mut trial_win,
                false,
            )?;
            if !complete {
                return Ok((false, proved, Vec::new(), self.search_scans));
            }
            if !trial_win.is_empty() {
                return Ok((true, trial, trial_win, self.search_scans));
            }
            proved = target;
            self.target_bound = true;
            if target == incumbent {
                return Ok((true, incumbent, winner, self.search_scans));
            }
        }
        Ok((false, proved, Vec::new(), self.search_scans))
    }
    fn bound_from_target(&self) -> bool {
        self.target_bound
    }
    fn winners(&self, indices: Vec<usize>) -> PyResult<Vec<(u64, u64, i128)>> {
        indices
            .into_iter()
            .map(|j| {
                self.columns
                    .get(j)
                    .map(|c| (c.cover, c.pattern, c.cost))
                    .ok_or_else(|| refusal("column index"))
            })
            .collect()
    }
}
impl PartitionPool {
    fn check(&self) -> PyResult<()> {
        if self.started.elapsed().as_secs_f64() >= self.seconds {
            Err(refusal("deadline"))
        } else {
            Ok(())
        }
    }
}
