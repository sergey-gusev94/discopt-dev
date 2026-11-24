//! Search kernels of the station-pattern proof (`discopt.solvers.station_patterns`).
//!
//! `service_propose` is a floating search with no proof authority: the caller
//! prices what it returns exactly. `service_price` and `service_cover` decide
//! the proof, so every comparison they make is exact integer or rational
//! arithmetic on data the caller derived exactly. All three stop at a node limit
//! or a deadline; the exact kernels then report the search as incomplete.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::str::FromStr;
use std::time::{Duration, Instant};

/// Floating supports per mode, at the loads `C(1 - 2^(-h/4))`.
const SUPPORTS: usize = 24;
/// Largest item count of a search.
const MAX_ITEMS: usize = 128;
/// Largest decimal integer accepted from the caller.
const MAX_DIGITS: usize = 1300;

fn bad(what: &str) -> PyErr {
    PyValueError::new_err(format!("station kernel: {what}"))
}

fn deadline(seconds: f64) -> PyResult<Instant> {
    if !seconds.is_finite() || seconds < 0. {
        return Err(bad("seconds"));
    }
    Ok(Instant::now() + Duration::from_secs_f64(seconds.min(10.)))
}

fn integer(s: &str) -> PyResult<BigInt> {
    if s.len() > MAX_DIGITS {
        return Err(bad("integer size"));
    }
    BigInt::from_str(s).map_err(|_| bad("integer"))
}

fn integers(v: &[String]) -> PyResult<Vec<BigInt>> {
    v.iter().map(|s| integer(s)).collect()
}

/// Propose the item subset of least floating reduced cost for one mode.
///
/// `d` are loads and `q` reduced item costs; the mode cost of load `D` is
/// `b + max(floor, fc*D/(capacity - D))` for `D < capacity` and `D <= cap`.
/// Returns the best subset found whose value is below `incumbent`, if any,
/// and the number of visited nodes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn service_propose(
    d: Vec<f64>,
    q: Vec<f64>,
    fc: f64,
    capacity: f64,
    cap: f64,
    b: f64,
    floor: f64,
    incumbent: f64,
    seconds: f64,
    limit: u64,
) -> PyResult<(Option<Vec<usize>>, u64)> {
    let n = d.len();
    if n == 0
        || n > MAX_ITEMS
        || q.len() != n
        || ![fc, capacity, b, floor, incumbent]
            .iter()
            .all(|x| x.is_finite())
        || cap.is_nan()
        || fc <= 0.
        || capacity <= 0.
        || !d.iter().all(|x| x.is_finite() && *x > 0.)
        || !q.iter().all(|x| x.is_finite())
    {
        return Err(bad("proposal inputs"));
    }
    let end = deadline(seconds)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| (q[*a] / d[*a]).total_cmp(&(q[*b] / d[*b])));
    let mut slope = Vec::with_capacity(SUPPORTS);
    let mut constant = Vec::with_capacity(SUPPORTS);
    let mut suffix = vec![0.; (n + 1) * SUPPORTS];
    for h in 0..SUPPORTS {
        let x = capacity * (1. - 0.5_f64.powf(h as f64 / 4.));
        let (mut v, mut g) = (
            fc * x / (capacity - x),
            fc * capacity / ((capacity - x) * (capacity - x)),
        );
        if v < floor {
            v = floor;
            g = 0.;
        }
        slope.push(g);
        constant.push(v - g * x);
        for k in (0..n).rev() {
            let i = order[k];
            suffix[k * SUPPORTS + h] = suffix[(k + 1) * SUPPORTS + h] + (q[i] + g * d[i]).min(0.);
        }
    }
    struct Search<'a> {
        d: &'a [f64],
        q: &'a [f64],
        order: &'a [usize],
        slope: &'a [f64],
        constant: &'a [f64],
        suffix: &'a [f64],
        fc: f64,
        capacity: f64,
        cap: f64,
        b: f64,
        floor: f64,
        best: f64,
        chosen: Vec<usize>,
        answer: Option<Vec<usize>>,
        nodes: u64,
        limit: u64,
        end: Instant,
    }
    impl Search<'_> {
        fn walk(&mut self, k: usize, load: f64, value: f64) {
            self.nodes += 1;
            if self.nodes > self.limit || (self.nodes & 127 == 0 && Instant::now() >= self.end) {
                self.limit = 0;
                return;
            }
            if load >= self.capacity || load > self.cap {
                return;
            }
            for h in 0..SUPPORTS {
                let bound = self.b
                    + value
                    + self.constant[h]
                    + self.slope[h] * load
                    + self.suffix[k * SUPPORTS + h];
                if bound > self.best + 1e-7 {
                    return;
                }
            }
            if k == self.order.len() {
                let v = self.b + value + self.floor.max(self.fc * load / (self.capacity - load));
                if v < self.best {
                    self.best = v;
                    self.answer = Some(self.chosen.clone());
                }
                return;
            }
            let i = self.order[k];
            self.chosen.push(i);
            self.walk(k + 1, load + self.d[i], value + self.q[i]);
            self.chosen.pop();
            self.walk(k + 1, load, value);
        }
    }
    let mut s = Search {
        d: &d,
        q: &q,
        order: &order,
        slope: &slope,
        constant: &constant,
        suffix: &suffix,
        fc,
        capacity,
        cap,
        b,
        floor,
        best: incumbent,
        chosen: Vec::with_capacity(n),
        answer: None,
        nodes: 0,
        limit,
        end,
    };
    s.walk(0, 0., 0.);
    Ok((s.answer, s.nodes))
}

#[derive(Clone)]
struct Ratio {
    num: BigInt,
    den: BigInt,
}

impl Ratio {
    fn less(&self, other: &Self) -> bool {
        &self.num * &other.den < &other.num * &self.den
    }
}

/// The least integer at least `num/den` times `scale`, for positive `den`.
fn ceil_scaled(limit: &Ratio, scale: &BigInt) -> BigInt {
    let p = &limit.num * scale;
    let (quotient, remainder) = (&p / &limit.den, &p % &limit.den);
    if remainder.is_positive() {
        quotient + 1
    } else {
        quotient
    }
}

struct Support {
    constant: BigInt,
    den: BigInt,
    terms: Vec<BigInt>,
    suffix: Vec<BigInt>,
    cut: BigInt,
}

/// Exact pricing or listing of one mode, over items in the caller's order.
///
/// `weights` are integer item loads, `capacity` the integer `K*alpha` and `cap`
/// the largest feasible integer load, all in one load unit. Each support is
/// `(constant, den, terms)`: an exact lower bound `(constant + sum of terms of
/// the chosen items)/den` on the reduced cost of every subset, valid on loads
/// below `capacity`. `leaf` is `(base, floor, fc, den, q)`: the exact reduced
/// cost of a subset of load `D` is `((base + sum q)(capacity - D) +
/// max(floor (capacity - D), fc D)) / (den (capacity - D))`.
///
/// With `listing` false, `limit` is the best value known and the search
/// returns the least value below it and one subset attaining it. With `listing`
/// true, `limit` is a fixed threshold and the search returns every subset
/// whose exact value is below it, at most `max_list` of them. Returns
/// `(num, den, subsets, nodes, complete)`; the subsets are item positions.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn service_price(
    weights: Vec<String>,
    capacity: String,
    cap: String,
    supports: Vec<(String, String, Vec<String>)>,
    leaf: (String, String, String, String, Vec<String>),
    limit: (String, String),
    listing: bool,
    max_list: usize,
    seconds: f64,
    node_limit: u64,
) -> PyResult<(String, String, Vec<Vec<usize>>, u64, bool)> {
    let n = weights.len();
    if n == 0 || n > MAX_ITEMS || supports.is_empty() || supports.len() > 64 {
        return Err(bad("price dimensions"));
    }
    let end = deadline(seconds)?;
    let weights = integers(&weights)?;
    let capacity = integer(&capacity)?;
    let cap = integer(&cap)?;
    if capacity <= BigInt::zero() || weights.iter().any(|w| !w.is_positive()) {
        return Err(bad("price loads"));
    }
    let mut limit = Ratio {
        num: integer(&limit.0)?,
        den: integer(&limit.1)?,
    };
    if !limit.den.is_positive() {
        return Err(bad("price limit"));
    }
    let mut table = Vec::with_capacity(supports.len());
    for (constant, den, terms) in &supports {
        let den = integer(den)?;
        let terms = integers(terms)?;
        if !den.is_positive() || terms.len() != n {
            return Err(bad("price support"));
        }
        let mut suffix = vec![BigInt::zero(); n + 1];
        for k in (0..n).rev() {
            suffix[k] = if terms[k].is_negative() {
                &suffix[k + 1] + &terms[k]
            } else {
                suffix[k + 1].clone()
            };
        }
        let cut = ceil_scaled(&limit, &den);
        table.push(Support {
            constant: integer(constant)?,
            den,
            terms,
            suffix,
            cut,
        });
    }
    let (base, floor, fc, den, q) = leaf;
    let (base, floor, fc, den, q) = (
        integer(&base)?,
        integer(&floor)?,
        integer(&fc)?,
        integer(&den)?,
        integers(&q)?,
    );
    if !den.is_positive() || !fc.is_positive() || q.len() != n {
        return Err(bad("price leaf"));
    }
    struct Search<'a> {
        weights: &'a [BigInt],
        capacity: &'a BigInt,
        cap: &'a BigInt,
        table: Vec<Support>,
        selected: Vec<BigInt>,
        base: &'a BigInt,
        floor: &'a BigInt,
        fc: &'a BigInt,
        den: &'a BigInt,
        q: &'a [BigInt],
        listing: bool,
        max_list: usize,
        limit: Ratio,
        chosen: Vec<usize>,
        found: Vec<Vec<usize>>,
        nodes: u64,
        node_limit: u64,
        end: Instant,
        complete: bool,
    }
    impl Search<'_> {
        fn walk(&mut self, k: usize, load: &BigInt, cost: &BigInt) {
            if !self.complete {
                return;
            }
            self.nodes += 1;
            // Every node checks the count, every 128th the clock.
            if self.nodes > self.node_limit || (self.nodes & 127 == 0 && Instant::now() >= self.end)
            {
                self.complete = false;
                return;
            }
            if load >= self.capacity || load > self.cap {
                return;
            }
            for (t, chosen) in self.table.iter().zip(&self.selected) {
                if &t.constant + chosen + &t.suffix[k] >= t.cut {
                    return;
                }
            }
            if k == self.weights.len() {
                let gap = self.capacity - load;
                let service = (self.floor * &gap).max(self.fc * load);
                let value = Ratio {
                    num: cost * &gap + service,
                    den: self.den * &gap,
                };
                if !value.less(&self.limit) {
                    return;
                }
                if self.listing {
                    if self.found.len() >= self.max_list {
                        self.complete = false;
                        return;
                    }
                    self.found.push(self.chosen.clone());
                } else {
                    self.found = vec![self.chosen.clone()];
                    for t in self.table.iter_mut() {
                        t.cut = ceil_scaled(&value, &t.den);
                    }
                    self.limit = value;
                }
                return;
            }
            self.chosen.push(k);
            for (t, chosen) in self.table.iter().zip(self.selected.iter_mut()) {
                *chosen += &t.terms[k];
            }
            self.walk(k + 1, &(load + &self.weights[k]), &(cost + &self.q[k]));
            for (t, chosen) in self.table.iter().zip(self.selected.iter_mut()) {
                *chosen -= &t.terms[k];
            }
            self.chosen.pop();
            self.walk(k + 1, load, cost);
        }
    }
    let count = table.len();
    let mut s = Search {
        weights: &weights,
        capacity: &capacity,
        cap: &cap,
        table,
        selected: vec![BigInt::zero(); count],
        base: &base,
        floor: &floor,
        fc: &fc,
        den: &den,
        q: &q,
        listing,
        max_list,
        limit: limit.clone(),
        chosen: Vec::with_capacity(n),
        found: Vec::new(),
        nodes: 0,
        node_limit,
        end,
        complete: true,
    };
    let start = s.base.clone();
    s.walk(0, &BigInt::zero(), &start);
    limit = s.limit;
    Ok((
        limit.num.to_string(),
        limit.den.to_string(),
        s.found,
        s.nodes,
        s.complete,
    ))
}

/// Exact least-excess cover of all items by one pattern per station.
///
/// Pattern `p` is `(station, items, num, den)`, with its exact excess
/// `num/den >= 0` over its station's least reduced cost. A choice is a set of
/// patterns, at most one per station, that covers every item exactly once,
/// completed by the cheapest item-free pattern of every unused station.
/// Returns the least total excess below `gap` and the indices of a choice
/// attaining it, or `None` if no choice is below `gap`, with the node count and
/// whether the search finished.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn service_cover(
    items: usize,
    stations: usize,
    patterns: Vec<(usize, Vec<usize>, String, String)>,
    gap: (String, String),
    seconds: f64,
    node_limit: u64,
) -> PyResult<(Option<(String, String, Vec<usize>)>, u64, bool)> {
    if items == 0 || items > MAX_ITEMS || stations == 0 || patterns.is_empty() {
        return Err(bad("cover dimensions"));
    }
    let end = deadline(seconds)?;
    let ratio = |num: &str, den: &str| -> PyResult<BigRational> {
        let den = integer(den)?;
        if !den.is_positive() {
            return Err(bad("cover denominator"));
        }
        Ok(BigRational::new(integer(num)?, den))
    };
    let gap = ratio(&gap.0, &gap.1)?;
    let mut station = Vec::with_capacity(patterns.len());
    let mut mask = Vec::with_capacity(patterns.len());
    let mut size = Vec::with_capacity(patterns.len());
    let mut extra = Vec::with_capacity(patterns.len());
    let mut containing = vec![Vec::new(); items];
    let mut empty: Vec<Option<usize>> = vec![None; stations];
    for (index, (j, members, num, den)) in patterns.iter().enumerate() {
        let e = ratio(num, den)?;
        if *j >= stations || e.is_negative() {
            return Err(bad("cover pattern"));
        }
        let mut m = 0u128;
        for &i in members {
            if i >= items || m >> i & 1 == 1 {
                return Err(bad("cover items"));
            }
            m |= 1 << i;
            containing[i].push(index);
        }
        if members.is_empty() && empty[*j].is_none_or(|k: usize| e < extra[k]) {
            empty[*j] = Some(index);
        }
        station.push(*j);
        mask.push(m);
        size.push(members.len());
        extra.push(e);
    }
    for list in containing.iter_mut() {
        list.sort_by(|a, b| extra[*a].cmp(&extra[*b]));
    }
    struct Search<'a> {
        items: usize,
        station: &'a [usize],
        mask: &'a [u128],
        size: &'a [usize],
        extra: &'a [BigRational],
        containing: &'a [Vec<usize>],
        empty: &'a [Option<usize>],
        used: Vec<bool>,
        covered: u128,
        selected: Vec<usize>,
        best: BigRational,
        answer: Option<Vec<usize>>,
        nodes: u64,
        node_limit: u64,
        end: Instant,
        complete: bool,
    }
    impl Search<'_> {
        fn walk(&mut self, excess: &BigRational, count: usize) {
            if !self.complete {
                return;
            }
            self.nodes += 1;
            if self.nodes > self.node_limit || (self.nodes & 127 == 0 && Instant::now() >= self.end)
            {
                self.complete = false;
                return;
            }
            if excess >= &self.best {
                return;
            }
            if count == self.items {
                let mut total = excess.clone();
                let mut picks = self.selected.clone();
                for (j, used) in self.used.iter().enumerate() {
                    if !used {
                        match self.empty[j] {
                            Some(k) => {
                                total += &self.extra[k];
                                picks.push(k);
                            }
                            None => return,
                        }
                    }
                }
                if total < self.best {
                    self.best = total;
                    self.answer = Some(picks);
                }
                return;
            }
            // Branch on the uncovered item with the fewest compatible patterns.
            let mut options: Option<Vec<usize>> = None;
            for i in 0..self.items {
                if self.covered >> i & 1 == 1 {
                    continue;
                }
                let candidates: Vec<usize> = self.containing[i]
                    .iter()
                    .copied()
                    .filter(|&p| !self.used[self.station[p]] && self.mask[p] & self.covered == 0)
                    .collect();
                if candidates.is_empty() {
                    return;
                }
                if options.as_ref().is_none_or(|o| candidates.len() < o.len()) {
                    options = Some(candidates);
                }
            }
            for p in options.unwrap_or_default() {
                let next = excess + &self.extra[p];
                if next >= self.best {
                    break; // the candidates are sorted by excess
                }
                self.used[self.station[p]] = true;
                self.covered |= self.mask[p];
                self.selected.push(p);
                self.walk(&next, count + self.size[p]);
                self.selected.pop();
                self.covered &= !self.mask[p];
                self.used[self.station[p]] = false;
            }
        }
    }
    let mut s = Search {
        items,
        station: &station,
        mask: &mask,
        size: &size,
        extra: &extra,
        containing: &containing,
        empty: &empty,
        used: vec![false; stations],
        covered: 0,
        selected: Vec::new(),
        best: gap,
        answer: None,
        nodes: 0,
        node_limit,
        end,
        complete: true,
    };
    s.walk(&BigRational::zero(), 0);
    let answer = s.answer.map(|picks| {
        (
            s.best.numer().to_string(),
            s.best.denom().to_string(),
            picks,
        )
    });
    Ok((answer, s.nodes, s.complete))
}
