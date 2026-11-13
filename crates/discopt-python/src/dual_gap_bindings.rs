//! Bounded, untrusted work prediction for the exact Python gap certificate.
//!
//! Nothing returned here is a bound or a feasibility certificate. Floating
//! capture, QP proposals and a counted lattice walk only decide whether to pay
//! for exact setup. Publication always repeats capture and proof independently.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
type Poly = Vec<(Vec<usize>, f64)>;
struct Count {
    used: u64,
    values: u64,
}
impl Count {
    fn pay(&mut self, n: usize) -> Option<()> {
        if self.used + n as u64 > 12_000_000 {
            return None;
        }
        self.used += n as u64;
        Some(())
    }
}
fn evaluate(p: &Poly, x: &[f64]) -> f64 {
    p.iter()
        .map(|(key, c)| key.iter().fold(*c, |v, j| v * x[*j]))
        .sum()
}
fn solve(m: &[Vec<f64>], d: &[f64], mut v: Vec<f64>) -> Vec<f64> {
    let n = v.len();
    for i in (0..n).rev() {
        for j in i + 1..n {
            v[i] -= m[j][i] * v[j];
        }
    }
    for i in 0..n {
        v[i] /= d[i];
    }
    for i in 0..n {
        for j in 0..i {
            v[i] -= m[i][j] * v[j];
        }
    }
    v
}
struct Walk<'a> {
    polys: &'a [Poly],
    lhs: &'a [Option<f64>],
    rhs: &'a [Option<f64>],
    lo: &'a [f64],
    hi: &'a [f64],
    m: &'a [Vec<f64>],
    d: &'a [f64],
    h: &'a [f64],
    pl: &'a [f64],
    pu: &'a [f64],
    phi: f64,
    cutoff: f64,
    found: bool,
}
impl Walk<'_> {
    fn visit(&mut self, i: usize, cost: f64, x: &mut [f64], count: &mut Count) -> Option<()> {
        let n = x.len();
        if i == n {
            count.pay(
                32 * self.polys.iter().map(|p| p.len()).sum::<usize>() + 16 * self.lhs.len() + 8,
            )?;
            let f = evaluate(&self.polys[0], x);
            if !f.is_finite() || f > self.cutoff + 1e-4 {
                return Some(());
            }
            for k in 0..self.lhs.len() {
                let v = evaluate(&self.polys[k + 1], x);
                if !v.is_finite()
                    || self.lhs[k].is_some_and(|b| v < b - 1e-7)
                    || self.rhs[k].is_some_and(|b| v > b + 1e-7)
                {
                    return Some(());
                }
            }
            self.found = true;
            self.cutoff = self.cutoff.min(f);
            return Some(());
        }
        let mut center = self.h[i];
        for j in 0..i {
            center -= self.m[i][j] * (x[j] - self.h[j]);
        }
        let vertex = center - (self.pl[i] - self.pu[i]) / (2.0 * self.d[i]);
        if !vertex.is_finite() {
            return None;
        }
        let mut left = self.hi[i].min(vertex.floor());
        let mut right = self.lo[i].max(vertex.floor() + 1.0);
        while left >= self.lo[i] || right <= self.hi[i] {
            if count.values >= 16_384 {
                return None;
            }
            count.pay(4 * i + 80)?;
            count.values += 1;
            let take_left = right > self.hi[i]
                || left >= self.lo[i] && (left - vertex).abs() <= (right - vertex).abs();
            let v = if take_left { left } else { right };
            if take_left {
                left -= 1.0;
            } else {
                right += 1.0;
            }
            let next = cost
                + self.d[i] * (v - center).powi(2)
                + self.pl[i] * (v - self.lo[i])
                + self.pu[i] * (self.hi[i] - v);
            if !next.is_finite() {
                return None;
            }
            if next > self.cutoff - self.phi + 1e-4 {
                if take_left && v < vertex {
                    left = self.lo[i] - 1.0;
                }
                if !take_left && v > vertex {
                    right = self.hi[i] + 1.0;
                }
            } else {
                x[i] = v;
                self.visit(i + 1, next, x, count)?;
            }
        }
        Some(())
    }
}
fn predict(
    polys: &[Poly],
    lhs: &[Option<f64>],
    rhs: &[Option<f64>],
    lower: &[Option<f64>],
    upper: &[Option<f64>],
    count: &mut Count,
) -> Option<bool> {
    let n = lower.len();
    count.pay(4 * n * n * n + 20 * n * n + 100)?;
    let mut q = vec![vec![0.0; n]; n];
    let mut b = vec![0.0; n];
    let mut c = 0.0;
    for (key, v) in &polys[0] {
        match key.as_slice() {
            [] => c = *v,
            [i] => b[*i] = *v,
            [i, j] => {
                q[*i][*j] = if i == j { *v } else { *v / 2.0 };
                q[*j][*i] = q[*i][*j];
            }
            _ => return None,
        }
    }
    let mut lo: Vec<f64> = lower
        .iter()
        .map(|v| v.map(|x| x - 1e-4).unwrap_or(f64::NEG_INFINITY))
        .collect();
    let mut hi: Vec<f64> = upper
        .iter()
        .map(|v| v.map(|x| x + 1e-4).unwrap_or(f64::INFINITY))
        .collect();
    if lo.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut sides = Vec::new();
    let mut sides_rhs = Vec::new();
    for k in 0..lhs.len() {
        let p = &polys[k + 1];
        if p.iter().any(|(key, _)| key.len() > 1) {
            continue;
        }
        count.pay(10 * n + p.len() * 4)?;
        let mut a = vec![0.0; n];
        let mut constant = 0.0;
        for (key, v) in p {
            if key.is_empty() {
                constant = *v;
            } else {
                a[key[0]] = *v;
            }
        }
        if let Some(up) = rhs[k] {
            if a.iter().all(|v| *v > 0.0) {
                let available =
                    up - constant + 1e-4 - a.iter().zip(&lo).map(|(a, l)| a * l).sum::<f64>();
                for j in 0..n {
                    hi[j] = hi[j].min(lo[j] + available / a[j]);
                }
            }
        }
        if let Some(l) = lhs[k] {
            sides.push(a.clone());
            sides_rhs.push(l - constant);
        }
        if let Some(u) = rhs[k] {
            sides.push(a.iter().map(|v| -v).collect());
            sides_rhs.push(constant - u);
        }
    }
    for j in 0..n {
        lo[j] = (lo[j] - 1e-5).ceil();
        hi[j] = (hi[j] + 1e-5).floor();
        if !hi[j].is_finite() || lo[j] > hi[j] || lo[j].abs().max(hi[j].abs()) > 2f64.powi(50) {
            return None;
        }
    }
    let affine = sides.len();
    for j in 0..n {
        let mut a = vec![0.0; n];
        a[j] = 1.0;
        sides.push(a.clone());
        sides_rhs.push(lo[j]);
        a[j] = -1.0;
        sides.push(a);
        sides_rhs.push(-hi[j]);
    }
    let mut m = vec![vec![0.0; n]; n];
    let mut d = vec![0.0; n];
    for k in (0..n).rev() {
        d[k] = q[k][k];
        if !d[k].is_finite() || d[k] <= 0.0 {
            return None;
        }
        m[k][k] = 1.0;
        for j in 0..k {
            m[k][j] = q[k][j] / d[k];
        }
        for i in 0..k {
            for j in 0..=i {
                q[i][j] -= m[k][i] * q[k][j];
                q[j][i] = q[i][j];
            }
        }
    }
    count.pay(4 * sides.len() * n * n)?;
    let mut h = solve(&m, &d, b.iter().map(|v| -v / 2.0).collect());
    let directions: Vec<_> = sides
        .iter()
        .map(|a| solve(&m, &d, a.iter().map(|v| v / 2.0).collect()))
        .collect();
    let diagonal: Vec<f64> = sides
        .iter()
        .zip(&directions)
        .map(|(a, v)| a.iter().zip(v).map(|(x, y)| x * y).sum())
        .collect();
    if h.iter()
        .chain(directions.iter().flatten())
        .any(|v| !v.is_finite())
        || diagonal.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return None;
    }
    let mut weights = vec![0.0; sides.len()];
    for _ in 0..512 {
        let work = sides.len() * (6 * n + 12);
        if count.used + work as u64 > 3_800_000 {
            break;
        }
        count.pay(work)?;
        let mut largest: f64 = 0.0;
        for k in 0..sides.len() {
            let activity: f64 = sides[k].iter().zip(&h).map(|(a, x)| a * x).sum();
            let delta =
                (weights[k] + (sides_rhs[k] - activity) / diagonal[k]).max(0.0) - weights[k];
            if !delta.is_finite() {
                return None;
            }
            weights[k] += delta;
            largest = largest.max(delta.abs());
            for j in 0..n {
                h[j] += delta * directions[k][j];
            }
        }
        if largest <= 1e-13 {
            break;
        }
    }
    let mut p = b.clone();
    let mut constant = c;
    for k in 0..sides.len() {
        constant += weights[k] * sides_rhs[k];
        for j in 0..n {
            p[j] -= weights[k] * sides[k][j];
        }
    }
    // Recompute the proposed stationary point; coordinate updates can drift.
    h = solve(&m, &d, p.iter().map(|v| -v / 2.0).collect());
    let phi = constant + p.iter().zip(&h).map(|(p, h)| p * h / 2.0).sum::<f64>();
    if !phi.is_finite() {
        return None;
    }
    let mut pl = vec![0.0; n];
    let mut pu = vec![0.0; n];
    for j in 0..n {
        pl[j] = weights[affine + 2 * j];
        pu[j] = weights[affine + 2 * j + 1];
    }
    let g = d.iter().copied().fold(f64::INFINITY, f64::min) / 4.0;
    let mut x = vec![0.0; n];
    for k in 0..64 {
        let cutoff = phi + g * 2f64.powi(k);
        if !cutoff.is_finite() {
            return None;
        }
        let mut walk = Walk {
            polys,
            lhs,
            rhs,
            lo: &lo,
            hi: &hi,
            m: &m,
            d: &d,
            h: &h,
            pl: &pl,
            pu: &pu,
            phi,
            cutoff,
            found: false,
        };
        walk.visit(0, 0.0, &mut x, count)?;
        if walk.found {
            return Some(true);
        }
    }
    Some(false)
}
/// Predict whether the lattice search fits a fixed work allowance.
///
/// The result has no mathematical authority. Bad shapes are rejected, and all
/// floating failures or exhausted work return false. No model name or clock is used.
#[pyfunction]
pub(crate) fn dual_gap_preview(
    polys: Vec<Poly>,
    lhs: Vec<Option<f64>>,
    rhs: Vec<Option<f64>>,
    lower: Vec<Option<f64>>,
    upper: Vec<Option<f64>>,
) -> PyResult<(bool, u64, u64)> {
    let n = lower.len();
    if n == 0
        || n > 64
        || upper.len() != n
        || polys.len() != lhs.len() + 1
        || rhs.len() != lhs.len()
        || lhs.len() > 256
        || polys.iter().map(|p| p.len()).sum::<usize>() > 10_000
        || polys
            .iter()
            .flatten()
            .any(|(key, v)| !v.is_finite() || key.len() > 2 || key.iter().any(|j| *j >= n))
        || lhs
            .iter()
            .chain(&rhs)
            .chain(&lower)
            .chain(&upper)
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(PyValueError::new_err("invalid dual-gap preview input"));
    }
    let mut count = Count { used: 0, values: 0 };
    let admitted = predict(&polys, &lhs, &rhs, &lower, &upper, &mut count).unwrap_or(false);
    Ok((admitted, count.used, count.values))
}
