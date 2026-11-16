//! Certified star and free-leaf bounds for simple cycle covers through ellipsoids.
//!
//! Directions are numerical proposals. Unit-ball membership is checked on dyadic
//! integers, supports use outward intervals, and search scores use exact integers.
//! No incomplete minimum of visited leaves is returned as a global certificate.
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
fn arithmetic_contract() -> bool {
    #[link(name = "m")]
    extern "C" {
        fn fegetround() -> std::ffi::c_int;
    }
    let normal = std::hint::black_box(f64::MIN_POSITIVE);
    let tiny = std::hint::black_box(f64::from_bits(1));
    (unsafe { fegetround() == 0 })
        && (normal * std::hint::black_box(0.5)).to_bits() == 0x0008_0000_0000_0000
        && (tiny * std::hint::black_box(2.)).to_bits() == 2
}
#[cfg(not(target_os = "linux"))]
fn arithmetic_contract() -> bool {
    false
}

const INF: i64 = 1_i64 << 61;
const DS: i64 = 1_i64 << 28;
fn down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        x
    } else if x == 0.0 {
        -f64::from_bits(1)
    } else {
        f64::from_bits(if x > 0.0 {
            x.to_bits() - 1
        } else {
            x.to_bits() + 1
        })
    }
}
fn up(x: f64) -> f64 {
    -down(-x)
}
#[derive(Clone, Copy)]
struct I {
    lo: f64,
    hi: f64,
}
impl I {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn valid(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }
    fn add(self, b: Self) -> Self {
        Self {
            lo: down(self.lo + b.lo),
            hi: up(self.hi + b.hi),
        }
    }
    fn mul(self, b: Self) -> Self {
        let v = [
            self.lo * b.lo,
            self.lo * b.hi,
            self.hi * b.lo,
            self.hi * b.hi,
        ];
        if !self.valid() || !b.valid() || v.iter().any(|x| !x.is_finite()) {
            return Self::point(f64::NAN);
        }
        Self {
            lo: down(v.iter().copied().fold(f64::INFINITY, f64::min)),
            hi: up(v.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        }
    }
}
fn rootup(x: f64) -> Result<f64, String> {
    if !x.is_finite() || x < 0.0 {
        return Err("root domain".into());
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let mut y = up(x.max(f64::MIN_POSITIVE).sqrt());
    for _ in 0..16 {
        if I::point(y).mul(I::point(y)).lo >= x {
            return Ok(y);
        }
        y = up(y);
    }
    Err("unverified square root".into())
}
fn quant(v: &[f64]) -> Result<Vec<i64>, String> {
    let mut scale = 1.0;
    for _ in 0..8 {
        if v.iter().any(|x| !x.is_finite() || x.abs() > 2.0) {
            return Err("direction proposal".into());
        }
        let q: Vec<i64> = v.iter().map(|x| (x * scale * DS as f64) as i64).collect();
        if q.iter().map(|x| (*x as i128) * (*x as i128)).sum::<i128>()
            <= (DS as i128) * (DS as i128)
        {
            return Ok(q);
        }
        scale *= 0.999999;
    }
    Err("unit direction".into())
}
fn grid(x: f64, bits: i32) -> Result<i64, String> {
    if !x.is_finite() || x.abs() >= 2_f64.powi(60 - bits) {
        return Err("floor magnitude".into());
    }
    Ok((x * 2_f64.powi(bits)).floor() as i64)
}
struct Budget {
    end: Instant,
    nodes: u64,
    evals: u64,
    maxnodes: u64,
    maxevals: u64,
    wall_stop: bool,
}
impl Budget {
    fn eval(&mut self) -> Result<(), String> {
        self.evals += 1;
        if self.evals > self.maxevals {
            Err("support budget".into())
        } else if self.evals & 255 == 0 && Instant::now() >= self.end {
            self.wall_stop = true;
            Err("wall safety cap".into())
        } else {
            Ok(())
        }
    }
    fn node(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > self.maxnodes {
            Err("search budget".into())
        } else if self.nodes & 255 == 0 && Instant::now() >= self.end {
            self.wall_stop = true;
            Err("wall safety cap".into())
        } else {
            Ok(())
        }
    }
}
/// A lower certificate and its counted activity.
#[derive(Debug)]
pub struct Output {
    /// Certified objective lower bound, before the native producer's allowances.
    pub lower: f64,
    /// Number of searched partial skeletons.
    pub nodes: u64,
    /// Number of feasible complete skeletons evaluated.
    pub leaves: u64,
    /// Number of direction-proposal objective evaluations.
    pub evaluations: u64,
    /// Whether the complete search finished and had a feasible skeleton.
    pub complete: bool,
    /// Whether the wall-clock safety cap interrupted work.
    pub wall_stop: bool,
}
struct Search {
    n: usize,
    d: usize,
    c: Vec<I>,
    r2: Vec<I>,
    cmid: Vec<f64>,
    r: Vec<f64>,
    edges: Vec<[usize; 2]>,
    rows: Vec<Vec<i64>>,
    lhs: Vec<i64>,
    rhs: Vec<i64>,
    nonneg: Vec<bool>,
    adj: Vec<bool>,
    tau: Vec<i64>,
    delta: Vec<i64>,
    dirs: Vec<Vec<i64>>,
    rowval: Vec<i64>,
    selected: Vec<[usize; 2]>,
    path: Vec<usize>,
    best: i64,
    cheap: i64,
    leaves: u64,
    budget: Budget,
}
impl Search {
    fn ix(&self, j: usize, i: usize, k: usize) -> usize {
        (j * self.n + i) * self.n + k
    }
    fn t(&self, j: usize, i: usize, k: usize) -> i64 {
        self.tau[self.ix(j, i, k)]
    }
    fn project(&self, x: &mut [f64]) {
        for off in [0, self.d] {
            let norm = x[off..off + self.d]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            if norm > 1.0 {
                for v in &mut x[off..off + self.d] {
                    *v /= norm;
                }
            }
        }
    }
    fn value(
        &mut self,
        x: &[f64],
        i: usize,
        j: usize,
        k: usize,
        gradient: bool,
    ) -> Result<(f64, Vec<f64>), String> {
        self.budget.eval()?;
        let d = self.d;
        let (mut v, mut nu, mut nw, mut ns) = (0.0, 1e-12, 1e-12, 1e-12);
        for a in 0..d {
            let u = self.r[i * d + a] * x[a];
            let w = self.r[k * d + a] * x[d + a];
            let sum = self.r[j * d + a] * (x[a] + x[d + a]);
            nu += u * u;
            nw += w * w;
            ns += sum * sum;
            v -= (self.cmid[j * d + a] - self.cmid[i * d + a]) * x[a]
                + (self.cmid[j * d + a] - self.cmid[k * d + a]) * x[d + a];
        }
        nu = nu.sqrt();
        nw = nw.sqrt();
        ns = ns.sqrt();
        let mut g = vec![0.0; 2 * d];
        if gradient {
            for a in 0..d {
                let z = self.r[j * d + a] * self.r[j * d + a] * (x[a] + x[d + a]) / ns;
                g[a] = self.cmid[i * d + a] - self.cmid[j * d + a]
                    + z
                    + self.r[i * d + a] * self.r[i * d + a] * x[a] / nu;
                g[d + a] = self.cmid[k * d + a] - self.cmid[j * d + a]
                    + z
                    + self.r[k * d + a] * self.r[k * d + a] * x[d + a] / nw;
            }
        }
        Ok((v + nu + nw + ns, g))
    }
    fn propose(&mut self, i: usize, j: usize, k: usize) -> Result<(Vec<i64>, Vec<i64>), String> {
        let d = self.d;
        let mut x = vec![0.0; 2 * d];
        for a in 0..d {
            x[a] = self.cmid[j * d + a] - self.cmid[i * d + a];
            x[d + a] = self.cmid[j * d + a] - self.cmid[k * d + a];
        }
        self.project(&mut x);
        let mut y = x.clone();
        let mut bestx = x.clone();
        let (mut step, mut momentum): (f64, f64) = (1.0, 1.0);
        let mut best = self.value(&x, i, j, k, false)?.0;
        for _ in 0..320 {
            let (old, g) = self.value(&y, i, j, k, true)?;
            let mut next = vec![0.0; 2 * d];
            let mut accepted = false;
            let mut v = old;
            for _ in 0..40 {
                for a in 0..2 * d {
                    next[a] = y[a] - step * g[a];
                }
                self.project(&mut next);
                let (mut lin, mut square) = (0.0, 0.0);
                for a in 0..2 * d {
                    let z = next[a] - y[a];
                    lin += g[a] * z;
                    square += z * z;
                }
                v = self.value(&next, i, j, k, false)?.0;
                if v <= old + lin + square / (2.0 * step) + 1e-12 {
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
            if v < best {
                best = v;
                bestx = next.clone();
            }
            let newer = (1.0 + (1.0 + 4.0 * momentum * momentum).sqrt()) / 2.0;
            for a in 0..2 * d {
                y[a] = next[a] + (momentum - 1.0) / newer * (next[a] - x[a]);
            }
            x = next;
            momentum = newer;
            step *= 1.05;
        }
        Ok((quant(&bestx[..d])?, quant(&bestx[d..])?))
    }
    fn minimum(&self, i: usize, g: &[f64]) -> Result<f64, String> {
        let (mut dot, mut square) = (I::point(0.0), I::point(0.0));
        for (a, &v) in g.iter().enumerate() {
            dot = dot.add(self.c[i * self.d + a].mul(I::point(v)));
            square = square.add(self.r2[i * self.d + a].mul(I::point(v).mul(I::point(v))));
        }
        if !dot.valid() || !square.valid() {
            return Err("support overflow".into());
        }
        Ok(down(dot.lo - rootup(square.hi.max(0.0))?))
    }
    fn star(&self, i: usize, j: usize, k: usize, u: &[i64], w: &[i64]) -> Result<i64, String> {
        let a: Vec<f64> = u.iter().map(|x| -(*x as f64) / DS as f64).collect();
        let b: Vec<f64> = w.iter().map(|x| -(*x as f64) / DS as f64).collect();
        let sum: Vec<f64> = u
            .iter()
            .zip(w)
            .map(|(x, y)| (*x + *y) as f64 / DS as f64)
            .collect();
        Ok(grid(
            down(down(self.minimum(j, &sum)? + self.minimum(i, &a)?) + self.minimum(k, &b)?),
            20,
        )?
        .max(0))
    }
    fn floors(&mut self) -> Result<(), String> {
        for e in self.edges.clone() {
            let (i, j) = (e[0], e[1]);
            let (u, w) = self.propose(i, j, i)?;
            let v: Vec<f64> = u
                .iter()
                .zip(w)
                .map(|(x, y)| (*x + y) as f64 / (2 * DS) as f64)
                .collect();
            let q = quant(&v)?;
            let v: Vec<f64> = q.iter().map(|x| *x as f64 / DS as f64).collect();
            let neg: Vec<f64> = v.iter().map(|x| -x).collect();
            let val = grid(down(self.minimum(j, &v)? + self.minimum(i, &neg)?), 20)?.max(0);
            self.delta[i * self.n + j] = val;
            self.delta[j * self.n + i] = val;
        }
        for j in 0..self.n {
            for i in 0..self.n {
                if self.adj[j * self.n + i] {
                    for k in i + 1..self.n {
                        if self.adj[j * self.n + k] {
                            let (u, w) = self.propose(i, j, k)?;
                            let a = self.ix(j, i, k);
                            let b = self.ix(j, k, i);
                            let v = self
                                .star(i, j, k, &u, &w)?
                                .max(self.delta[j * self.n + i] + self.delta[j * self.n + k]);
                            self.tau[a] = v;
                            self.tau[b] = v;
                            self.dirs[a] = u;
                            self.dirs[b] = w;
                        }
                    }
                }
            }
        }
        if self.tau.iter().copied().max().unwrap_or(0) >= INF / self.n as i64 {
            return Err("floor sum".into());
        }
        for j in 0..self.n {
            let mut z = INF;
            for i in 0..self.n {
                for k in i + 1..self.n {
                    if self.adj[j * self.n + i] && self.adj[j * self.n + k] {
                        z = z.min(self.t(j, i, k));
                    }
                }
            }
            if z == INF {
                return Err("degree infeasible".into());
            }
            self.cheap += z;
        }
        Ok(())
    }
    fn add(&mut self, i: usize, j: usize) -> bool {
        let edge = [i.min(j), i.max(j)];
        let Some(e) = self.edges.iter().position(|x| *x == edge) else {
            return false;
        };
        for q in 0..self.rows.len() {
            if self.nonneg[q] && self.rowval[q] + self.rows[q][e] > self.rhs[q] {
                return false;
            }
        }
        for q in 0..self.rows.len() {
            self.rowval[q] += self.rows[q][e];
        }
        self.selected.push([i, j]);
        true
    }
    fn undo(&mut self) {
        let edge = self.selected.pop().unwrap();
        let edge = [edge[0].min(edge[1]), edge[0].max(edge[1])];
        let e = self.edges.iter().position(|x| *x == edge).unwrap();
        for q in 0..self.rows.len() {
            self.rowval[q] -= self.rows[q][e];
        }
    }
    fn partial(&self, mask: u64, mut accum: i64) -> i64 {
        let (s, last) = (self.path[0], *self.path.last().unwrap());
        let mut vertices: Vec<usize> = (0..self.n).filter(|i| mask & (1_u64 << i) != 0).collect();
        vertices.push(s);
        if last != s {
            vertices.push(last);
        }
        for &j in &vertices {
            let mut v = INF;
            if self.path.len() > 1 && (j == s || j == last) {
                let prev = if j == s {
                    self.path[1]
                } else {
                    self.path[self.path.len() - 2]
                };
                let opposite = if j == s { last } else { s };
                for &k in &vertices {
                    if k != j
                        && k != prev
                        && self.adj[j * self.n + k]
                        && (k != opposite || self.path.len() >= 3)
                    {
                        v = v.min(self.t(j, prev, k));
                    }
                }
            } else {
                for &i in &vertices {
                    if i != j && self.adj[j * self.n + i] {
                        for &k in &vertices {
                            if k > i && k != j && self.adj[j * self.n + k] {
                                v = v.min(self.t(j, i, k));
                            }
                        }
                    }
                }
            }
            if v == INF || accum >= INF - v {
                return INF;
            }
            accum += v;
        }
        accum
    }
    fn location_value(&mut self, x: &[f64], gradient: bool) -> Result<(f64, Vec<f64>), String> {
        self.budget.eval()?;
        let mut g = vec![0.; self.n * self.d];
        let mut points = vec![0.; self.n * self.d];
        for (e, pair) in self.selected.iter().enumerate() {
            for k in 0..self.d {
                g[pair[0] * self.d + k] += x[e * self.d + k];
                g[pair[1] * self.d + k] -= x[e * self.d + k];
            }
        }
        let mut value = 0.;
        for i in 0..self.n {
            let norm = (1e-12
                + (0..self.d)
                    .map(|k| (self.r[i * self.d + k] * g[i * self.d + k]).powi(2))
                    .sum::<f64>())
            .sqrt();
            value += norm;
            for k in 0..self.d {
                value -= self.cmid[i * self.d + k] * g[i * self.d + k];
                points[i * self.d + k] = self.cmid[i * self.d + k]
                    - self.r[i * self.d + k].powi(2) * g[i * self.d + k] / norm;
            }
        }
        let mut grad = vec![0.; if gradient { x.len() } else { 0 }];
        if gradient {
            for (e, pair) in self.selected.iter().enumerate() {
                for k in 0..self.d {
                    grad[e * self.d + k] =
                        points[pair[1] * self.d + k] - points[pair[0] * self.d + k];
                }
            }
        }
        Ok((value, grad))
    }
    fn location_project(&self, x: &mut [f64]) {
        for edge in x.chunks_mut(self.d) {
            let norm = edge.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1. {
                for v in edge {
                    *v /= norm;
                }
            }
        }
    }
    fn certify_location(&self, x: &[f64]) -> Result<i64, String> {
        let mut g = vec![vec![0_i64; self.d]; self.n];
        for (e, pair) in self.selected.iter().enumerate() {
            let q = quant(&x[e * self.d..(e + 1) * self.d])?;
            for k in 0..self.d {
                g[pair[0]][k] += q[k];
                g[pair[1]][k] -= q[k];
            }
        }
        let mut lower = 0.;
        for (i, gg) in g.iter().enumerate() {
            let v: Vec<f64> = gg.iter().map(|q| *q as f64 / DS as f64).collect();
            lower = down(lower + self.minimum(i, &v)?);
        }
        grid(lower, 21)
    }
    fn leafdual(&mut self, floor: i64) -> Result<i64, String> {
        let mut neighbors = vec![Vec::new(); self.n];
        for e in &self.selected {
            neighbors[e[0]].push(e[1]);
            neighbors[e[1]].push(e[0]);
        }
        let mut x = vec![0.; self.selected.len() * self.d];
        for (e, pair) in self.selected.iter().enumerate() {
            let (i, j) = (pair[0], pair[1]);
            let a = if neighbors[i][0] == j {
                neighbors[i][1]
            } else {
                neighbors[i][0]
            };
            let b = if neighbors[j][0] == i {
                neighbors[j][1]
            } else {
                neighbors[j][0]
            };
            let u = &self.dirs[self.ix(i, j, a)];
            let v = &self.dirs[self.ix(j, i, b)];
            for k in 0..self.d {
                x[e * self.d + k] = (u[k] - v[k]) as f64 / (2 * DS) as f64;
            }
        }
        let certified = floor.max(self.certify_location(&x)?);
        let mut y = x.clone();
        let mut bestx = x.clone();
        let mut bestvalue = self.location_value(&x, false)?.0;
        let mut step = 1.;
        let mut momentum: f64 = 1.;
        for _ in 0..128 {
            let (old, g) = self.location_value(&y, true)?;
            let mut next = vec![0.; x.len()];
            let mut accepted = false;
            let mut value = old;
            for _ in 0..40 {
                for k in 0..x.len() {
                    next[k] = y[k] - step * g[k];
                }
                self.location_project(&mut next);
                let linear = next
                    .iter()
                    .zip(&y)
                    .zip(&g)
                    .map(|((a, b), g)| (a - b) * g)
                    .sum::<f64>();
                let square = next
                    .iter()
                    .zip(&y)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
                value = self.location_value(&next, false)?.0;
                if value <= old + linear + square / (2. * step) + 1e-12 {
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
            if value < bestvalue {
                bestvalue = value;
                bestx = next.clone();
            }
            let newer = (1. + (1. + 4. * momentum * momentum).sqrt()) / 2.;
            for k in 0..x.len() {
                y[k] = next[k] + (momentum - 1.) / newer * (next[k] - x[k]);
            }
            x = next;
            momentum = newer;
            step *= 1.05;
        }
        Ok(certified.max(self.certify_location(&bestx)?))
    }
    fn dfs(&mut self, mask: u64, accum: i64) -> Result<(), String> {
        self.budget.node()?;
        if self.partial(mask, accum) >= self.best {
            return Ok(());
        }
        let (s, last) = (self.path[0], *self.path.last().unwrap());
        let remaining = mask.count_ones();
        if self.path.len() >= 3
            && self.path[1] < last
            && (remaining == 0 || remaining >= 3)
            && self.adj[last * self.n + s]
            && self.add(last, s)
        {
            let z = accum
                + self.t(s, self.path[1], last)
                + self.t(last, self.path[self.path.len() - 2], s);
            if mask == 0 {
                if (0..self.rows.len())
                    .all(|q| self.rowval[q] >= self.lhs[q] && self.rowval[q] <= self.rhs[q])
                {
                    self.leaves += 1;
                    let lower = self.leafdual(z)?;
                    self.best = self.best.min(lower);
                }
            } else {
                let old = self.path.clone();
                let first = mask.trailing_zeros() as usize;
                self.path = vec![first];
                self.dfs(mask ^ (1_u64 << first), z)?;
                self.path = old;
            }
            self.undo();
        }
        for k in 0..self.n {
            if mask & (1_u64 << k) != 0 && self.adj[last * self.n + k] && self.add(last, k) {
                let mut z = accum;
                if self.path.len() > 1 {
                    z += self.t(last, self.path[self.path.len() - 2], k);
                }
                self.path.push(k);
                self.dfs(mask ^ (1_u64 << k), z)?;
                self.path.pop();
                self.undo();
            }
        }
        Ok(())
    }
}
/// Compute a bound from outward center/radius-squared enclosures and integer rows.
/// All arrays are private inputs. Unsupported shapes, arithmetic and proposal
/// budget exhaustion return an error; interrupted searches return the cheap floor.
#[allow(clippy::too_many_arguments)]
pub fn bound(
    n: usize,
    d: usize,
    centers: Vec<[f64; 2]>,
    radius2: Vec<[f64; 2]>,
    edges: Vec<[usize; 2]>,
    rows: Vec<Vec<i64>>,
    lhs: Vec<Option<i64>>,
    rhs: Vec<Option<i64>>,
    seconds: f64,
    maxnodes: u64,
    maxevals: u64,
) -> Result<Output, String> {
    if !arithmetic_contract() {
        return Err("floating arithmetic contract".into());
    }
    if !(3..=32).contains(&n)
        || !(1..=16).contains(&d)
        || centers.len() != n * d
        || radius2.len() != n * d
        || rows.len() != lhs.len()
        || rows.len() != rhs.len()
        || !seconds.is_finite()
        || seconds <= 0.0
        || seconds > 3600.0
    {
        return Err("geometry/storage budget".into());
    }
    // This kernel checks rounding/underflow; the producer also checks native libm.
    let c: Vec<I> = centers
        .into_iter()
        .map(|a| I { lo: a[0], hi: a[1] })
        .collect();
    let r2: Vec<I> = radius2
        .into_iter()
        .map(|a| I { lo: a[0], hi: a[1] })
        .collect();
    if c.iter().any(|a| !a.valid()) || r2.iter().any(|a| !a.valid() || a.lo <= 0.0) {
        return Err("region enclosure".into());
    }
    let mut adj = vec![false; n * n];
    for e in &edges {
        if e[0] >= n || e[1] >= n || e[0] >= e[1] || adj[e[0] * n + e[1]] {
            return Err("simple graph".into());
        }
        adj[e[0] * n + e[1]] = true;
        adj[e[1] * n + e[0]] = true;
    }
    for row in &rows {
        if row.len() != edges.len()
            || row.iter().map(|x| (*x as i128).abs()).sum::<i128>() >= INF as i128
        {
            return Err("row magnitude".into());
        }
    }
    let lo: Vec<i64> = lhs.into_iter().map(|x| x.unwrap_or(-INF)).collect();
    let hi: Vec<i64> = rhs.into_iter().map(|x| x.unwrap_or(INF)).collect();
    if lo
        .iter()
        .zip(&hi)
        .any(|(a, b)| a > b || *a < -INF || *b > INF)
    {
        return Err("row side".into());
    }
    let nonneg = rows.iter().map(|row| row.iter().all(|w| *w >= 0)).collect();
    let rowval = vec![0; rows.len()];
    let cmid = c.iter().map(|a| a.lo * 0.5 + a.hi * 0.5).collect();
    let r = r2.iter().map(|a| a.hi.sqrt()).collect();
    let mut search = Search {
        n,
        d,
        c,
        r2,
        cmid,
        r,
        edges,
        rows,
        lhs: lo,
        rhs: hi,
        nonneg,
        adj,
        tau: vec![0; n * n * n],
        delta: vec![0; n * n],
        dirs: vec![Vec::new(); n * n * n],
        rowval,
        selected: Vec::new(),
        path: vec![0],
        best: INF,
        cheap: 0,
        leaves: 0,
        budget: Budget {
            end: Instant::now() + Duration::from_secs_f64(seconds),
            nodes: 0,
            evals: 0,
            maxnodes,
            maxevals,
            wall_stop: false,
        },
    };
    search.floors()?;
    let complete = search.dfs(((1_u64 << n) - 1) ^ 1, 0).is_ok() && search.best < INF;
    let lower = if complete { search.best } else { search.cheap };
    Ok(Output {
        lower: down(lower as f64 * 2_f64.powi(-21)),
        nodes: search.budget.nodes,
        leaves: search.leaves,
        evaluations: search.budget.evals,
        complete,
        wall_stop: search.budget.wall_stop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn line(n: usize, nodes: u64) -> Result<Output, String> {
        let edges = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| [i, j]))
            .collect();
        bound(
            n,
            1,
            (0..n).map(|i| [10.0 * i as f64; 2]).collect(),
            vec![[1.0; 2]; n],
            edges,
            vec![],
            vec![],
            vec![],
            5.0,
            nodes,
            1 << 22,
        )
    }
    #[test]
    fn budgets_distinguish_work_limits_from_wall_safety() {
        let mut b = Budget {
            end: Instant::now() + Duration::from_secs(60),
            nodes: 0,
            evals: 0,
            maxnodes: 0,
            maxevals: 0,
            wall_stop: false,
        };
        assert_eq!(b.node().unwrap_err(), "search budget");
        assert_eq!(b.eval().unwrap_err(), "support budget");
        assert!(!b.wall_stop);
        b.end = Instant::now() - Duration::from_secs(1);
        b.maxnodes = 1000;
        b.maxevals = 1000;
        b.nodes = 255;
        b.evals = 255;
        assert_eq!(b.node().unwrap_err(), "wall safety cap");
        assert!(b.wall_stop);
        b.wall_stop = false;
        assert_eq!(b.eval().unwrap_err(), "wall safety cap");
        assert!(b.wall_stop);
    }
    #[test]
    fn certified_line_and_interrupt() {
        let r = line(3, 1 << 24).unwrap();
        assert!(r.complete && r.leaves > 0 && r.lower <= 36.0 && r.lower > 35.9);
        let r = line(5, 0).unwrap();
        assert!(!r.complete && r.lower <= 76.0);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[allow(deprecated)]
    fn unsupported_arithmetic_refuses() {
        extern "C" {
            fn fegetround() -> std::ffi::c_int;
            fn fesetround(mode: std::ffi::c_int) -> std::ffi::c_int;
        }
        unsafe {
            let saved = fegetround();
            fesetround(0x800);
            let rejected = !arithmetic_contract();
            fesetround(saved);
            assert!(rejected);
            let csr = std::arch::x86_64::_mm_getcsr();
            std::arch::x86_64::_mm_setcsr(csr | 0x8040);
            let rejected = !arithmetic_contract();
            std::arch::x86_64::_mm_setcsr(csr);
            assert!(rejected);
        }
    }
    #[test]
    fn unit_and_root() {
        let q = quant(&[0.7071067811865476, 0.7071067811865476]).unwrap();
        assert!(
            q.iter().map(|x| (*x as i128) * (*x as i128)).sum::<i128>()
                <= (DS as i128) * (DS as i128)
        );
        assert!(rootup(-f64::from_bits(1)).is_err());
        assert_eq!(rootup(0.).unwrap(), 0.);
        for x in [f64::from_bits(1), 1e-300, 1.0, 2.0, 1e300] {
            let r = rootup(x).unwrap();
            assert!(I::point(r).mul(I::point(r)).lo >= x);
        }
    }
    #[test]
    fn disconnected_cover_is_not_replaced_by_a_hamiltonian_tour() {
        let edges = (0..6)
            .flat_map(|i| (i + 1..6).map(move |j| [i, j]))
            .collect();
        let centers = (0..6).map(|i| [if i < 3 { 0. } else { 100. }; 2]).collect();
        let proof = bound(
            6,
            1,
            centers,
            vec![[1.; 2]; 6],
            edges,
            vec![],
            vec![],
            vec![],
            5.,
            1 << 24,
            1 << 22,
        )
        .unwrap();
        assert!(proof.complete && proof.lower <= 0. && proof.lower > -1e-9);
    }
    #[test]
    fn exhaustive_sparse_signed_cycle_covers() {
        let positions: [f64; 6] = [0., 1., 3., 100., 104., 109.];
        let mut edges: Vec<[usize; 2]> = (0..6)
            .flat_map(|i| (i + 1..6).map(move |j| [i, j]))
            .collect();
        edges.pop();
        let weights: Vec<i64> = (0..edges.len())
            .map(|e| if e % 2 == 0 { -1 } else { 1 })
            .collect();
        let mut reference = f64::INFINITY;
        let mut feasible = 0;
        for mask in 0..(1_u64 << edges.len()) {
            let mut degree = [0; 6];
            let mut side = 0;
            let mut objective = 0.;
            for (e, pair) in edges.iter().enumerate() {
                if mask & (1_u64 << e) != 0 {
                    degree[pair[0]] += 1;
                    degree[pair[1]] += 1;
                    side += weights[e];
                    objective += (positions[pair[0]] - positions[pair[1]]).abs();
                }
            }
            if side == 0 && degree.iter().all(|d| *d == 2) {
                feasible += 1;
                reference = reference.min(objective);
            }
        }
        let proof = bound(
            6,
            1,
            positions.iter().map(|p| [*p; 2]).collect(),
            vec![[2_f64.powi(-80); 2]; 6],
            edges,
            vec![weights],
            vec![Some(0)],
            vec![Some(0)],
            5.,
            1 << 24,
            1 << 22,
        )
        .unwrap();
        assert!(
            feasible > 0
                && proof.complete
                && proof.lower <= reference
                && proof.lower > reference - 1e-4
        );
    }
    #[test]
    fn consistent_parallel_graph_refuses() {
        let n = 4;
        let mut edges: Vec<[usize; 2]> = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| [i, j]))
            .collect();
        edges.push([0, 1]);
        edges.push([2, 3]);
        let rows = (0..n)
            .map(|i| edges.iter().map(|e| i64::from(e.contains(&i))).collect())
            .collect();
        assert!(bound(
            n,
            1,
            vec![[0.0; 2]; n],
            vec![[1.0; 2]; n],
            edges,
            rows,
            vec![Some(2); n],
            vec![Some(2); n],
            5.0,
            100,
            1 << 22
        )
        .unwrap_err()
        .contains("simple graph"));
    }
}
