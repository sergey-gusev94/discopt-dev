//! Private station pricing kernels. Floating proposals have no proof authority.
use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::str::FromStr;
use std::time::{Duration, Instant};

/// Propose a mode subset using floating tangents; the caller checks all claims.
#[pyfunction]
pub fn service_propose(
    d: Vec<f64>,
    q: Vec<f64>,
    f: f64,
    c: f64,
    b: f64,
    floor: f64,
    seconds: f64,
    limit: u64,
) -> PyResult<(Vec<usize>, u64)> {
    let n = d.len();
    if n == 0
        || n > 1024
        || q.len() != n
        || !seconds.is_finite()
        || seconds < 0.
        || ![f, c, b, floor].iter().all(|x| x.is_finite())
        || f <= 0.
        || c <= 0.
        || !d.iter().all(|x| x.is_finite() && *x > 0.)
        || !q.iter().all(|x| x.is_finite())
    {
        return Err(PyValueError::new_err("station proposal inputs"));
    }
    let end = Instant::now() + Duration::from_secs_f64(seconds.min(5.));
    struct Search {
        d: Vec<f64>,
        q: Vec<f64>,
        order: Vec<usize>,
        g: Vec<f64>,
        a: Vec<f64>,
        suffix: Vec<Vec<f64>>,
        f: f64,
        c: f64,
        b: f64,
        floor: f64,
        best: f64,
        chosen: Vec<usize>,
        answer: Vec<usize>,
        nodes: u64,
        limit: u64,
        end: Instant,
    }
    impl Search {
        fn visit(&mut self, k: usize, load: f64, cost: f64) {
            self.nodes += 1;
            if self.nodes > self.limit || (Instant::now() >= self.end) {
                return;
            }
            if load >= self.c {
                return;
            }
            let lower = (0..self.g.len())
                .map(|h| self.b + cost + self.a[h] + self.g[h] * load + self.suffix[h][k])
                .fold(f64::NEG_INFINITY, f64::max);
            if lower > self.best + 1e-7 {
                return;
            }
            if k == self.order.len() {
                let v = self.b + cost + self.floor.max(self.f * load / (self.c - load));
                if v < self.best {
                    self.best = v;
                    self.answer = self.chosen.clone();
                }
                return;
            }
            let i = self.order[k];
            self.chosen.push(i);
            self.visit(k + 1, load + self.d[i], cost + self.q[i]);
            self.chosen.pop();
            self.visit(k + 1, load, cost);
        }
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|a, b| (q[*a] / d[*a]).total_cmp(&(q[*b] / d[*b])));
    let mut g = Vec::new();
    let mut a = Vec::new();
    let mut suffix = Vec::new();
    for h in 0..24 {
        if Instant::now() >= end {
            return Err(PyValueError::new_err("station setup deadline"));
        }
        let x = c * (1. - 0.5_f64.powf(h as f64 / 4.));
        let (v, slope) = if f * x / (c - x) < floor {
            (floor, 0.)
        } else {
            (f * x / (c - x), f * c / (c - x).powi(2))
        };
        g.push(slope);
        a.push(v - slope * x);
        let mut t = vec![0.; n + 1];
        for k in (0..n).rev() {
            let i = order[k];
            t[k] = t[k + 1] + (q[i] + slope * d[i]).min(0.);
        }
        suffix.push(t);
    }
    let mut s = Search {
        d,
        q,
        order,
        g,
        a,
        suffix,
        f,
        c,
        b,
        floor,
        best: b + floor,
        chosen: Vec::new(),
        answer: Vec::new(),
        nodes: 0,
        limit,
        end,
    };
    s.visit(0, 0., 0.);
    Ok((s.answer, s.nodes))
}

#[derive(Clone)]
struct Ratio {
    num: BigInt,
    den: BigInt,
}
impl Ratio {
    fn less(&self, b: &Self) -> bool {
        &self.num * &b.den < &b.num * &self.den
    }
}
struct Support {
    constant: BigInt,
    den: BigInt,
    terms: Vec<BigInt>,
    suffix: Vec<BigInt>,
}
fn integer(s: &str) -> PyResult<BigInt> {
    if s.len() > 1300 {
        return Err(PyValueError::new_err("station integer budget"));
    }
    BigInt::from_str(s).map_err(|_| PyValueError::new_err("station integer"))
}
/// Bound a mode by exact leaf costs and certified supports, including every open
/// frontier on interruption. All pruning comparisons use arbitrary integers.
#[pyfunction]
#[pyo3(signature = (weights, capacity, raw, seconds, limit, leaf=None))]
pub fn service_price(
    weights: Vec<String>,
    capacity: String,
    raw: Vec<(String, String, Vec<String>)>,
    seconds: f64,
    limit: u64,
    leaf: Option<(String, String, String, String, String, String, Vec<String>)>,
) -> PyResult<(String, String, u64, bool)> {
    let n = weights.len();
    if n == 0
        || n > 1024
        || raw.is_empty()
        || raw.len() > 64
        || n * raw.len() * 1024 > 256 * 1024 * 1024
        || !seconds.is_finite()
        || seconds < 0.
    {
        return Err(PyValueError::new_err("station proof budget"));
    }
    let end = Instant::now() + Duration::from_secs_f64(seconds.min(5.));
    let weights: Vec<_> = weights
        .iter()
        .map(|s| integer(s))
        .collect::<PyResult<_>>()?;
    let capacity = integer(&capacity)?;
    if capacity <= BigInt::zero() || weights.iter().any(|x| x <= &BigInt::zero()) {
        return Err(PyValueError::new_err("station load"));
    }
    let mut supports = Vec::new();
    for (constant, den, terms) in raw {
        if Instant::now() >= end && seconds > 0. {
            return Err(PyValueError::new_err("station proof setup deadline"));
        }
        if terms.len() != n {
            return Err(PyValueError::new_err("station support dimensions"));
        }
        let den = integer(&den)?;
        if den <= BigInt::zero() {
            return Err(PyValueError::new_err("station denominator"));
        }
        let terms: Vec<_> = terms.iter().map(|s| integer(s)).collect::<PyResult<_>>()?;
        let mut suffix = vec![BigInt::zero(); n + 1];
        for k in (0..n).rev() {
            suffix[k] = &suffix[k + 1]
                + if terms[k].is_negative() {
                    terms[k].clone()
                } else {
                    BigInt::zero()
                };
        }
        supports.push(Support {
            constant: integer(&constant)?,
            den,
            terms,
            suffix,
        });
    }
    struct Leaf {
        c: BigInt,
        r: BigInt,
        den: BigInt,
        base: BigInt,
        floor: BigInt,
        fc: BigInt,
        q: Vec<BigInt>,
    }
    let leaf = if let Some((c, r, den, base, floor, fc, q)) = leaf {
        let v = Leaf {
            c: integer(&c)?,
            r: integer(&r)?,
            den: integer(&den)?,
            base: integer(&base)?,
            floor: integer(&floor)?,
            fc: integer(&fc)?,
            q: q.iter().map(|s| integer(s)).collect::<PyResult<_>>()?,
        };
        if v.c <= BigInt::zero()
            || v.r < BigInt::zero()
            || &v.c + &v.r != capacity
            || v.den <= BigInt::zero()
            || v.fc <= BigInt::zero()
            || v.q.len() != n
        {
            return Err(PyValueError::new_err("station leaf"));
        }
        Some(v)
    } else {
        None
    };
    struct Search {
        leaf: Option<Leaf>,
        weights: Vec<BigInt>,
        capacity: BigInt,
        s: Vec<Support>,
        best: Option<Ratio>,
        nodes: u64,
        limit: u64,
        end: Instant,
        complete: bool,
    }
    impl Search {
        fn visit(
            &mut self,
            k: usize,
            load: &BigInt,
            chosen: &mut [BigInt],
            cost: &BigInt,
        ) -> Option<Ratio> {
            if load >= &self.capacity {
                return None;
            }
            let mut lower = None;
            for (h, t) in self.s.iter().enumerate() {
                let v = Ratio {
                    num: &t.constant + &chosen[h] + &t.suffix[k],
                    den: t.den.clone(),
                };
                if lower.as_ref().is_none_or(|b: &Ratio| b.less(&v)) {
                    lower = Some(v);
                }
            }
            let lower = lower.unwrap();
            self.nodes += 1;
            // Every visited node checks the budget, including pruned nodes.
            // Checking only every 128th unpruned node can miss the deadline
            // indefinitely on a regularly pruned binary tree.
            if self.nodes > self.limit || Instant::now() >= self.end {
                self.complete = false;
                return Some(lower);
            }
            if self.best.as_ref().is_some_and(|b| !lower.less(b)) {
                return Some(lower);
            }
            if k == self.weights.len() {
                let value = if let Some(t) = &self.leaf {
                    let x = (load - &t.r).max(BigInt::zero());
                    let gap = &t.c - &x;
                    let rational = &t.base * &gap + &t.fc * &x;
                    Ratio {
                        num: rational.max(&t.floor * &gap) + cost * &gap,
                        den: &t.den * &gap,
                    }
                } else {
                    lower
                };
                if self.best.as_ref().is_none_or(|b| value.less(b)) {
                    self.best = Some(value.clone());
                }
                return Some(value);
            }
            for (h, t) in self.s.iter().enumerate() {
                chosen[h] += &t.terms[k];
            }
            let nextcost = if let Some(t) = &self.leaf {
                cost + &t.q[k]
            } else {
                cost.clone()
            };
            let left = self.visit(k + 1, &(load + &self.weights[k]), chosen, &nextcost);
            for (h, t) in self.s.iter().enumerate() {
                chosen[h] -= &t.terms[k];
            }
            let right = self.visit(k + 1, load, chosen, cost);
            match (left, right) {
                (Some(a), Some(b)) => Some(if a.less(&b) { a } else { b }),
                (a, b) => a.or(b),
            }
        }
    }
    let count = supports.len();
    let mut s = Search {
        leaf,
        weights,
        capacity,
        s: supports,
        best: None,
        nodes: 0,
        limit,
        end,
        complete: true,
    };
    let bound = s
        .visit(
            0,
            &BigInt::zero(),
            &mut vec![BigInt::zero(); count],
            &BigInt::zero(),
        )
        .ok_or_else(|| PyValueError::new_err("empty station domain"))?;
    Ok((
        bound.num.to_string(),
        bound.den.to_string(),
        s.nodes,
        s.complete,
    ))
}
