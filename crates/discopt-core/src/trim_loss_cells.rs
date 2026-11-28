//! Cost-ordered, bounded search over certified interchangeable pattern slots.
//!
//! This module owns only the discrete search. Its input is NOT a certificate
//! for a native solver model: a caller must first prove recognition, complete
//! domains and patterns, and the native acceptance envelope. The returned exact
//! cost still needs the objective allowance, original-row witness checks and
//! outward publication. Native solver integration belongs to the Python adapter.
//!
//! Work counts scalar arithmetic/comparisons, array accesses and explicit loop
//! control. Fixed conservative tariffs for short formulas are documented at
//! their use sites. Pointer ownership and counter maintenance are excluded.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use std::cmp::Ordering;
use std::time::{Duration, Instant};

/// Maximum charged scalar work for the entire native attempt.
pub const WORK_LIMIT: u64 = 10_000_000_000;
const MEMORY_LIMIT: usize = 512 * 1024 * 1024;
const EXACT_BITS: u64 = 2048;

/// A decoded problem whose source-model certificate belongs to the caller.
#[derive(Clone, Debug)]
pub struct Problem {
    /// Nonincreasing positive slot caps.
    pub caps: Vec<i64>,
    /// Positive item widths.
    pub weights: Vec<i64>,
    /// Nonnegative demands, at least one positive.
    pub demand: Vec<i64>,
    /// Complete, nonempty common set of nonnegative integer content vectors.
    pub patterns: Vec<Vec<i64>>,
    /// Positive width upper bound satisfied by every pattern.
    pub width: i64,
    /// Optional positive knife upper bound satisfied by every pattern.
    pub knife: Option<i64>,
    /// Exact stored objective offset.
    pub offset: BigRational,
    /// Exact positive common roll cost.
    pub alpha: BigRational,
    /// Exact nondecreasing slot fees, including negative fees.
    pub fees: Vec<BigRational>,
}

/// Why a search stopped without deciding the current cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stop {
    /// Common charged work exhausted.
    Work,
    /// Common feature time share exhausted.
    Time,
    /// Extra storage would exceed the common memory limit.
    Memory,
    /// Native cancellation requested; no publication is permitted.
    Cancelled,
    /// The input or an intermediate exact value could not be certified.
    Arithmetic,
    /// Every candidate cell was refuted; the first adapter must refuse this case.
    AllCellsRefuted,
}

/// A selected multiplicity and its original content vector.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Column {
    /// Positive multiplicity.
    pub multiplicity: i64,
    /// Pattern in the input item order.
    pub pattern: Vec<i64>,
}

/// A decided cell; useful for independently pinning every cheaper refutation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Verdict {
    /// Total multiplicity.
    pub rolls: i64,
    /// Number of positive columns.
    pub slots: usize,
    /// Whether a complete witness was found.
    pub feasible: bool,
}

/// Transactional result of the discrete search only.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// All cheaper cells were refuted and these columns attain the exact cost.
    Witness {
        /// Exact stored cost, before native objective allowances.
        cost: BigRational,
        /// Selected columns, sorted for assignment to the first slots.
        columns: Vec<Column>,
        /// Complete cell decisions in exact cost order.
        verdicts: Vec<Verdict>,
    },
    /// An undecided cell remains on the frontier. This is an exact-state bound.
    Frontier {
        /// Cheapest unresolved exact cost, never advanced on interruption.
        cost: BigRational,
        /// Protective limit exhausted.
        reason: Stop,
        /// Only completed decisions.
        verdicts: Vec<Verdict>,
    },
    /// No usable certificate from this attempt.
    Refused(Stop),
}

/// The common attempt budget, created BEFORE source recognition.
pub struct Budget {
    start: Instant,
    share: Duration,
    work: u64,
    checks: u64,
    source_storage: usize,
    reserved_work: u64,
    reserved_time: Duration,
}
impl Budget {
    /// Start the budget with the solve's remaining time allowance.
    pub fn new(remaining: Duration) -> Self {
        Self {
            start: Instant::now(),
            share: remaining.div_f64(10.0).min(Duration::from_secs(5)),
            work: 0,
            checks: 0,
            source_storage: 0,
            reserved_work: 0,
            reserved_time: Duration::ZERO,
        }
    }
    /// Resume the same attempt after caller-owned source recognition.
    pub fn resume(
        remaining: Duration,
        elapsed: Duration,
        charged: u64,
        source_storage: usize,
    ) -> Result<Self, Stop> {
        let mut b = Self::new(remaining);
        b.start = Instant::now()
            .checked_sub(elapsed)
            .ok_or(Stop::Arithmetic)?;
        b.work = charged;
        b.source_storage = source_storage;
        if source_storage > MEMORY_LIMIT {
            return Err(Stop::Memory);
        }
        b.check()?;
        Ok(b)
    }
    /// Charge caller-owned recognition, domain, lifting or verification work.
    pub fn charge(&mut self, units: u64) {
        self.work = self.work.saturating_add(units);
    }
    /// Reserve common work and time before entering search; this never raises
    /// either common limit. The adapter must derive sufficient verification
    /// work from its captured model and still poll both limits while verifying.
    pub fn reserve_verification(&mut self, work: u64, time: Duration) -> Result<(), Stop> {
        if work > WORK_LIMIT || time > self.share {
            return Err(Stop::Arithmetic);
        }
        self.reserved_work = work;
        self.reserved_time = time;
        self.check()
    }
    /// Release the search reservation when entering original-model verification.
    pub fn begin_verification(&mut self) {
        self.reserved_work = 0;
        self.reserved_time = Duration::ZERO;
    }
    /// Total charged work, including the caller's charges.
    pub fn work(&self) -> u64 {
        self.work
    }
    /// Elapsed time since the start of recognition.
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
    /// Test work and time, including before entering a new attempt stage.
    pub fn check(&self) -> Result<(), Stop> {
        if self.work > WORK_LIMIT - self.reserved_work {
            Err(Stop::Work)
        } else if self.elapsed() >= self.share - self.reserved_time {
            Err(Stop::Time)
        } else {
            Ok(())
        }
    }
    fn poll(&mut self, cancelled: &mut dyn FnMut() -> bool) -> Result<(), Stop> {
        if self.work > WORK_LIMIT - self.reserved_work {
            return Err(Stop::Work);
        }
        self.checks += 1;
        if self.checks % 256 == 0 {
            self.check()?;
            if cancelled() {
                return Err(Stop::Cancelled);
            }
        }
        Ok(())
    }
    fn exact(&mut self, x: BigRational) -> Result<BigRational, Stop> {
        self.charge(3); // numerator/denominator reads and size comparison
        if x.numer().bits() > EXACT_BITS || x.denom().bits() > EXACT_BITS {
            Err(Stop::Arithmetic)
        } else {
            Ok(x)
        }
    }
}

fn plus(a: i64, b: i64, budget: &mut Budget) -> Result<i64, Stop> {
    budget.charge(2);
    a.checked_add(b).ok_or(Stop::Arithmetic)
}
fn times(a: i64, b: i64, budget: &mut Budget) -> Result<i64, Stop> {
    budget.charge(2);
    a.checked_mul(b).ok_or(Stop::Arithmetic)
}

// Certify all i64 intermediates once, before unchecked hot formulas. For a
// residual 0 <= rho <= d, ceil(rho/cap) <= d. Pattern feasibility bounds the
// filtered column's weighted production by W*mu. Positive partial sums cannot
// overflow if their checked complete sums fit. Every remaining roll count is
// at most sum(caps). This proves all hot products, sums and subtractions fit.
fn validate(p: &Problem, b: &mut Budget, cancelled: &mut dyn FnMut() -> bool) -> Result<(), Stop> {
    b.check()?;
    b.charge(25);
    let (i, j) = (p.weights.len(), p.caps.len());
    if i == 0
        || j == 0
        || i > 20_000
        || j > 20_000
        || p.patterns.is_empty()
        || p.patterns.len() > 200_000
        || p.demand.len() != i
        || p.fees.len() != j
        || p.width < 1
        || p.alpha <= BigRational::zero()
        || p.knife.is_some_and(|q| q < 1)
    {
        return Err(Stop::Arithmetic);
    }
    let mut max_rolls = 0;
    for t in 0..j {
        b.charge(15);
        if p.caps[t] < 1
            || p.caps[t] > 10_000
            || (t > 0 && (p.caps[t] > p.caps[t - 1] || p.fees[t] < p.fees[t - 1]))
        {
            return Err(Stop::Arithmetic);
        }
        b.exact(p.fees[t].clone())?;
        max_rolls = plus(max_rolls, p.caps[t], b)?;
    }
    b.exact(p.alpha.clone())?;
    b.exact(p.offset.clone())?;
    times(p.width, max_rolls, b)?;
    times(p.width, j as i64, b)?;
    if let Some(q) = p.knife {
        times(q, j as i64, b)?;
    }
    let (mut mass, mut total) = (0, 0);
    for t in 0..i {
        b.charge(10);
        if p.weights[t] < 1 || p.demand[t] < 0 {
            return Err(Stop::Arithmetic);
        }
        mass = plus(mass, times(p.weights[t], p.demand[t], b)?, b)?;
        total = plus(total, p.demand[t], b)?;
        plus(p.demand[t], p.caps[0] - 1, b)?;
    }
    b.charge(2);
    if total == 0 {
        return Err(Stop::Arithmetic);
    }
    plus(mass, p.width - 1, b)?;
    if let Some(q) = p.knife {
        plus(total, q - 1, b)?;
    }
    for pattern in &p.patterns {
        b.poll(cancelled)?;
        b.charge(4);
        if pattern.len() != i {
            return Err(Stop::Arithmetic);
        }
        let (mut load, mut count) = (0, 0);
        for t in 0..i {
            b.charge(9);
            if pattern[t] < 0 {
                return Err(Stop::Arithmetic);
            }
            load = plus(load, times(pattern[t], p.weights[t], b)?, b)?;
            count = plus(count, pattern[t], b)?;
            times(pattern[t], p.caps[0], b)?;
        }
        b.charge(5);
        if load > p.width || p.knife.is_some_and(|q| count > q) {
            return Err(Stop::Arithmetic);
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Candidate {
    mu: i64,
    waste: i64,
    pattern: usize,
}
fn compare(a: &Candidate, c: &Candidate, p: &Problem, b: &mut Budget) -> Ordering {
    b.charge(7);
    let order = c.mu.cmp(&a.mu);
    if order != Ordering::Equal {
        return order;
    }
    b.charge(5);
    let order = a.waste.cmp(&c.waste);
    if order != Ordering::Equal {
        return order;
    }
    for i in 0..p.weights.len() {
        b.charge(8);
        let order = p.patterns[a.pattern][i].cmp(&p.patterns[c.pattern][i]);
        if order != Ordering::Equal {
            return order;
        }
    }
    b.charge(1);
    Ordering::Equal
}
// Explicit heap sort permits cancellation during sorting. Candidate moves copy
// three scalar entries; patterns stay in the certified input pool.
fn sift(
    cols: &mut [Candidate],
    mut root: usize,
    end: usize,
    p: &Problem,
    b: &mut Budget,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<(), Stop> {
    loop {
        b.poll(cancelled)?;
        b.charge(7);
        let left = 2 * root + 1;
        if left >= end {
            return Ok(());
        }
        let mut child = left;
        b.charge(3);
        if left + 1 < end && compare(&cols[left], &cols[left + 1], p, b) == Ordering::Less {
            child = left + 1;
            b.charge(1);
        }
        if compare(&cols[root], &cols[child], p, b) != Ordering::Less {
            return Ok(());
        }
        b.charge(12);
        cols.swap(root, child);
        root = child;
    }
}
fn sort(
    cols: &mut [Candidate],
    p: &Problem,
    b: &mut Budget,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<(), Stop> {
    for root in (0..cols.len() / 2).rev() {
        b.charge(3);
        sift(cols, root, cols.len(), p, b, cancelled)?;
    }
    for end in (1..cols.len()).rev() {
        b.charge(15);
        cols.swap(0, end);
        sift(cols, 0, end, p, b, cancelled)?;
    }
    b.charge(2);
    Ok(())
}
struct Frame {
    rolls: i64,
    last: i64,
    next: usize,
    residual: Vec<i64>,
    entered: bool,
}
fn prefix(p: &Problem, k: usize, depth: usize, f: &Frame, b: &mut Budget) -> bool {
    b.charge(6);
    let left = k - depth;
    if left == 0 {
        if f.rolls != 0 {
            return false;
        }
        for r in &f.residual {
            b.charge(4);
            if *r != 0 {
                return false;
            }
        }
        b.charge(1);
        return true;
    }
    let mut upper = 0;
    for t in depth..k {
        b.charge(7);
        upper += f.last.min(p.caps[t]);
    }
    b.charge(7);
    if f.rolls < left as i64 || f.rolls > upper {
        return false;
    }
    let cap = f.last.min(p.caps[depth]);
    let (mut mass, mut support, mut count) = (0, 0, 0);
    for i in 0..p.weights.len() {
        // Eight arithmetic operations and four source-entry reads, plus loop
        // control, Frame reads and scalar write allowances.
        b.charge(22);
        let r = f.residual[i];
        let n = (r + cap - 1) / cap;
        mass += p.weights[i] * r;
        support += p.weights[i] * n;
        count += n;
    }
    b.charge(12);
    mass <= p.width * f.rolls
        && support <= left as i64 * p.width
        && p.knife.is_none_or(|q| count <= left as i64 * q)
}
fn decide(
    p: &Problem,
    r: i64,
    k: usize,
    b: &mut Budget,
    cancelled: &mut dyn FnMut() -> bool,
    input_bytes: usize,
) -> Result<Option<Vec<Column>>, Stop> {
    let mut mass = 0;
    for i in 0..p.weights.len() {
        b.charge(7);
        mass += p.weights[i] * p.demand[i];
    }
    b.charge(4);
    let excess = p.width * r - mass;
    if excess < 0 {
        return Ok(None);
    }
    let frame_bytes = (k + 1)
        .checked_mul(p.weights.len().checked_mul(8).ok_or(Stop::Memory)? + 64)
        .ok_or(Stop::Memory)?;
    let available = MEMORY_LIMIT
        .checked_sub(input_bytes)
        .and_then(|n| n.checked_sub(2 * frame_bytes))
        .ok_or(Stop::Memory)?;
    let mut cols = Vec::new();
    for mu in (1..=p.caps[0]).rev() {
        b.charge(3);
        for (index, pattern) in p.patterns.iter().enumerate() {
            b.poll(cancelled)?;
            b.charge(6);
            let mut waste = p.width * mu;
            for i in 0..p.weights.len() {
                b.charge(12);
                waste -= p.weights[i] * (mu * pattern[i]).min(p.demand[i]);
            }
            b.charge(3);
            if waste <= excess {
                // Reserve checks the new allocation's peak, including both old
                // and new buffers if Vec has to move its backing allocation.
                if cols.len() == cols.capacity() {
                    let capacity = (cols.capacity().max(4) * 2)
                        .min(available / std::mem::size_of::<Candidate>());
                    b.charge(8);
                    if capacity <= cols.len()
                        || (capacity + cols.capacity()) * std::mem::size_of::<Candidate>()
                            > available
                    {
                        return Err(Stop::Memory);
                    }
                    cols.try_reserve_exact(capacity - cols.len())
                        .map_err(|_| Stop::Memory)?;
                }
                b.charge(3);
                cols.push(Candidate {
                    mu,
                    waste,
                    pattern: index,
                });
            }
        }
        b.charge(1);
    }
    sort(&mut cols, p, b, cancelled)?;
    b.charge(2 * p.demand.len() as u64 + 12);
    let mut frames = Vec::new();
    frames.try_reserve_exact(k + 1).map_err(|_| Stop::Memory)?;
    frames.push(Frame {
        rolls: r,
        last: p.caps[0],
        next: 0,
        residual: p.demand.clone(),
        entered: false,
    });
    let mut chosen = Vec::new();
    chosen.try_reserve_exact(k).map_err(|_| Stop::Memory)?;
    while !frames.is_empty() {
        b.poll(cancelled)?;
        b.charge(8);
        let depth = frames.len() - 1;
        let f = frames.last_mut().unwrap();
        if !f.entered {
            if !prefix(p, k, depth, f, b) {
                b.charge(2);
                frames.pop();
                if depth > 0 {
                    chosen.pop();
                }
                continue;
            }
            b.charge(2);
            f.entered = true;
            if depth == k {
                let mut result = Vec::new();
                for &idx in &chosen {
                    let c: &Candidate = &cols[idx];
                    b.charge(2 * p.weights.len() as u64 + 8);
                    result.push(Column {
                        multiplicity: c.mu,
                        pattern: p.patterns[c.pattern].clone(),
                    });
                }
                b.charge(1);
                return Ok(Some(result));
            }
        }
        b.charge(4);
        if f.next == cols.len() {
            frames.pop();
            if depth > 0 {
                chosen.pop();
            }
            continue;
        }
        let index = f.next;
        f.next += 1;
        let c = &cols[index];
        let left = k - depth;
        b.charge(21);
        if c.mu > p.caps[depth] || c.mu > f.rolls - left as i64 + 1 {
            continue;
        }
        b.charge(5);
        if f.rolls - c.mu > (left as i64 - 1) * c.mu {
            f.next = cols.len();
            b.charge(1);
            continue;
        }
        let mut residual = Vec::with_capacity(p.weights.len());
        for i in 0..p.weights.len() {
            b.charge(13);
            residual.push((f.residual[i] - c.mu * p.patterns[c.pattern][i]).max(0));
        }
        let next = Frame {
            rolls: f.rolls - c.mu,
            last: c.mu,
            next: index,
            residual,
            entered: false,
        };
        b.charge(10);
        frames.push(next);
        chosen.push(index);
    }
    b.charge(1);
    Ok(None)
}
#[derive(Clone)]
struct Stream {
    cost: BigRational,
    r: i64,
    k: usize,
    upper: i64,
    fee: BigRational,
}

// Min-heap over exact (cost, rolls, slots), with every comparison and logical
// move charged. Costs increase strictly along each stream because alpha > 0.
fn stream_less(a: &Stream, c: &Stream, b: &mut Budget) -> bool {
    b.charge(18);
    (&a.cost, a.r, a.k) < (&c.cost, c.r, c.k)
}
fn stream_sift(streams: &mut [Stream], mut root: usize, b: &mut Budget) {
    loop {
        b.charge(8);
        let left = 2 * root + 1;
        if left >= streams.len() {
            return;
        }
        let mut child = left;
        if left + 1 < streams.len() && stream_less(&streams[left + 1], &streams[left], b) {
            child += 1;
            b.charge(2);
        }
        if !stream_less(&streams[child], &streams[root], b) {
            return;
        }
        b.charge(20);
        streams.swap(root, child);
        root = child;
    }
}

fn record(
    log: &mut Vec<Verdict>,
    v: Verdict,
    other_bytes: usize,
    b: &mut Budget,
) -> Result<(), Stop> {
    b.charge(5);
    if log.len() == log.capacity() {
        let new_cap = log.capacity().max(4) * 2;
        let peak = (new_cap + log.capacity()) * std::mem::size_of::<Verdict>();
        b.charge(6);
        if other_bytes
            .checked_add(peak)
            .is_none_or(|n| n > MEMORY_LIMIT)
        {
            return Err(Stop::Memory);
        }
        b.charge(6 * log.len() as u64);
        log.try_reserve_exact(new_cap - log.len())
            .map_err(|_| Stop::Memory)?;
    }
    b.charge(3);
    log.push(v);
    Ok(())
}

/// Search an already certified decoded model, charging the common budget.
///
/// Cancellation and arithmetic failures discard the whole result. Work, time
/// and storage exits preserve only an already completed floor or frontier.
/// The caller must reserve enough common work and time for original-model
/// verification and publication before allowing this search to consume them.
pub fn search(p: &Problem, b: &mut Budget, cancelled: &mut dyn FnMut() -> bool) -> Outcome {
    if cancelled() {
        return Outcome::Refused(Stop::Cancelled);
    }
    let mut run = || -> Result<Outcome, Stop> {
        validate(p, b, cancelled)?;
        let entries = p
            .patterns
            .len()
            .checked_mul(p.weights.len())
            .and_then(|n| n.checked_add(4 * p.caps.len() + 2 * p.weights.len()))
            .ok_or(Stop::Memory)?;
        // 2048 bytes per slot conservatively cover maximum-size fee, heap
        // cost and fee rationals, their containers, and setup temporaries.
        let bytes = entries
            .checked_mul(8)
            .and_then(|n| {
                n.checked_add(p.patterns.len() * 24 + 2048 * p.caps.len() + b.source_storage)
            })
            .ok_or(Stop::Memory)?;
        if bytes > MEMORY_LIMIT {
            return Err(Stop::Memory);
        }
        let (mut mass, mut support, mut count) = (0, 0, 0);
        for i in 0..p.weights.len() {
            b.charge(24);
            let q = (p.demand[i] + p.caps[0] - 1) / p.caps[0];
            mass += p.weights[i] * p.demand[i];
            support += p.weights[i] * q;
            count += q;
        }
        b.charge(18);
        let min_r = ((mass + p.width - 1) / p.width).max(1);
        let mut min_k = ((support + p.width - 1) / p.width).max(1) as usize;
        if let Some(q) = p.knife {
            min_k = min_k.max(((count + q - 1) / q) as usize);
            b.charge(5);
        }
        let (mut upper, mut fee) = (0, BigRational::zero());
        let mut streams = Vec::new();
        for k in 1..=p.caps.len() {
            b.poll(cancelled)?;
            b.charge(20);
            upper += p.caps[k - 1];
            fee = b.exact(fee + &p.fees[k - 1])?;
            let r = min_r.max(k as i64);
            if k >= min_k && r <= upper {
                let cost = b.exact(&p.offset + &p.alpha * BigInt::from(r) + &fee)?;
                b.charge(8);
                streams.push(Stream {
                    cost,
                    r,
                    k,
                    upper,
                    fee: fee.clone(),
                });
            }
        }
        for root in (0..streams.len() / 2).rev() {
            b.charge(3);
            stream_sift(&mut streams, root, b);
        }
        let mut verdicts = Vec::new();
        loop {
            b.charge(4);
            if streams.is_empty() {
                return Err(Stop::AllCellsRefuted);
            }
            let best = 0;
            b.charge(5);
            let active = streams[best].clone();
            let log_bytes = verdicts.capacity() * std::mem::size_of::<Verdict>();
            match b
                .check()
                .and_then(|_| decide(p, active.r, active.k, b, cancelled, bytes + log_bytes))
            {
                Ok(Some(columns)) => {
                    if cancelled() {
                        return Err(Stop::Cancelled);
                    }
                    if let Err(reason) = b.check() {
                        return Ok(Outcome::Frontier {
                            cost: active.cost,
                            reason,
                            verdicts,
                        });
                    }
                    let output_bytes = columns.len() * (p.weights.len() * 8 + 32);
                    if let Err(reason) = record(
                        &mut verdicts,
                        Verdict {
                            rolls: active.r,
                            slots: active.k,
                            feasible: true,
                        },
                        bytes + output_bytes,
                        b,
                    ) {
                        return Ok(Outcome::Frontier {
                            cost: active.cost,
                            reason,
                            verdicts,
                        });
                    }
                    if let Err(reason) = b.check() {
                        verdicts.pop();
                        return Ok(Outcome::Frontier {
                            cost: active.cost,
                            reason,
                            verdicts,
                        });
                    }
                    return Ok(Outcome::Witness {
                        cost: active.cost,
                        columns,
                        verdicts,
                    });
                }
                Ok(None) => {
                    if let Err(reason) = record(
                        &mut verdicts,
                        Verdict {
                            rolls: active.r,
                            slots: active.k,
                            feasible: false,
                        },
                        bytes,
                        b,
                    ) {
                        return Ok(Outcome::Frontier {
                            cost: active.cost,
                            reason,
                            verdicts,
                        });
                    }
                    b.charge(13);
                    if active.r == active.upper {
                        streams.swap_remove(best);
                        b.charge(10);
                    } else {
                        let r = active.r + 1;
                        let cost = b.exact(&p.offset + &p.alpha * BigInt::from(r) + &active.fee)?;
                        streams[best] = Stream { cost, r, ..active };
                    }
                    stream_sift(&mut streams, 0, b);
                }
                Err(reason @ (Stop::Work | Stop::Time | Stop::Memory)) => {
                    return Ok(Outcome::Frontier {
                        cost: active.cost,
                        reason,
                        verdicts,
                    })
                }
                Err(reason) => return Err(reason),
            }
        }
    };
    match run() {
        Ok(value) => value,
        Err(reason) => Outcome::Refused(reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::One;
    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }
    fn tiny() -> Problem {
        Problem {
            caps: vec![3, 3],
            weights: vec![1, 1],
            demand: vec![3, 3],
            patterns: vec![
                vec![0, 2],
                vec![0, 3],
                vec![1, 1],
                vec![1, 2],
                vec![2, 0],
                vec![2, 1],
                vec![3, 0],
            ],
            width: 3,
            knife: None,
            offset: q(0),
            alpha: q(1),
            fees: vec![q(0), q(10)],
        }
    }
    fn optimum(p: &Problem) -> BigRational {
        let mut b = Budget::new(Duration::from_secs(60));
        match search(p, &mut b, &mut || false) {
            Outcome::Witness { cost, .. } => cost,
            x => panic!("{x:?}"),
        }
    }
    #[test]
    fn cost_order_beats_roll_order() {
        assert_eq!(optimum(&tiny()), q(3));
    }
    #[test]
    fn exact_dyadic_ties() {
        let mut p = tiny();
        p.alpha = BigRational::new(
            BigInt::from(3602879701896397u64),
            BigInt::from(36028797018963968u64),
        );
        p.fees[1] = &p.alpha + BigRational::new(1.into(), BigInt::one() << 56);
        assert_eq!(optimum(&p), &p.alpha * q(3));
    }
    #[test]
    fn repeated_columns_and_signed_fees() {
        let p = Problem {
            caps: vec![1, 1],
            weights: vec![1],
            demand: vec![2],
            patterns: vec![vec![1]],
            width: 1,
            knife: Some(1),
            offset: q(-3),
            alpha: q(1),
            fees: vec![q(-2), q(-1)],
        };
        assert_eq!(optimum(&p), q(-4));
    }
    #[test]
    fn arithmetic_and_all_cells_refusal() {
        let mut p = tiny();
        p.width = i64::MAX;
        assert!(matches!(
            search(&p, &mut Budget::new(Duration::from_secs(60)), &mut || false),
            Outcome::Refused(Stop::Arithmetic)
        ));
        p = tiny();
        p.demand = vec![100, 100];
        assert!(matches!(
            search(&p, &mut Budget::new(Duration::from_secs(60)), &mut || false),
            Outcome::Refused(Stop::AllCellsRefuted)
        ));
    }
    #[test]
    fn cancellation_and_zero_time_publish_nothing() {
        assert!(matches!(
            search(
                &tiny(),
                &mut Budget::new(Duration::from_secs(60)),
                &mut || true
            ),
            Outcome::Refused(Stop::Cancelled)
        ));
        assert!(matches!(
            search(&tiny(), &mut Budget::new(Duration::ZERO), &mut || false),
            Outcome::Refused(Stop::Time)
        ));
    }
    #[test]
    fn formula_tariffs_and_work_frontier() {
        let p = Problem {
            caps: vec![1],
            weights: vec![1],
            demand: vec![1],
            patterns: vec![vec![1]],
            width: 1,
            knife: None,
            offset: q(0),
            alpha: q(1),
            fees: vec![q(0)],
        };
        let f = Frame {
            rolls: 1,
            last: 1,
            next: 0,
            residual: vec![1],
            entered: false,
        };
        let mut b = Budget::new(Duration::from_secs(60));
        assert!(prefix(&p, 1, 0, &f, &mut b));
        // 6 setup + 7 cap + 7 roll tests + 22 coordinate + 12 final tests.
        assert_eq!(b.work(), 54);
        let a = Candidate {
            mu: 1,
            waste: 0,
            pattern: 0,
        };
        b.work = 0;
        assert_eq!(compare(&a, &a, &p, &mut b), Ordering::Equal);
        assert_eq!(b.work(), 7 + 5 + 8 + 1);
        // Stop while the first cell is active, after stream setup.
        let mut probes = 0;
        let mut b = Budget::new(Duration::from_secs(60));
        b.reserve_verification(WORK_LIMIT - 300, Duration::ZERO)
            .unwrap();
        let got = search(&p, &mut b, &mut || {
            probes += 1;
            false
        });
        match got {
            Outcome::Frontier {
                cost,
                reason: Stop::Work,
                verdicts,
            } => {
                assert_eq!(cost, q(1));
                assert!(verdicts.is_empty());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(probes, 1);
    }
    // Independent labelled brute-force oracle: no cells, sorted assignment,
    // column filter, capacity floor or residual pruning.
    fn oracle(p: &Problem) -> Option<BigRational> {
        fn rec(
            p: &Problem,
            j: usize,
            prod: &mut [i64],
            cost: BigRational,
            best: &mut Option<BigRational>,
        ) {
            if j == p.caps.len() {
                if prod.iter().zip(&p.demand).all(|(a, d)| a >= d)
                    && best.as_ref().is_none_or(|z| cost < *z)
                {
                    *best = Some(cost);
                }
                return;
            }
            rec(p, j + 1, prod, cost.clone(), best);
            for m in 1..=p.caps[j] {
                for pattern in &p.patterns {
                    for i in 0..prod.len() {
                        prod[i] += m * pattern[i];
                    }
                    rec(
                        p,
                        j + 1,
                        prod,
                        &cost + &p.alpha * BigInt::from(m) + &p.fees[j],
                        best,
                    );
                    for i in 0..prod.len() {
                        prod[i] -= m * pattern[i];
                    }
                }
            }
        }
        let mut best = None;
        rec(
            p,
            0,
            &mut vec![0; p.weights.len()],
            p.offset.clone(),
            &mut best,
        );
        best
    }
    #[test]
    fn labelled_oracle() {
        for c1 in 1..=3 {
            for c2 in 1..=c1 {
                for f1 in -2..=1 {
                    for f2 in f1..=2 {
                        for d1 in 1..=3 {
                            for d2 in 0..=2 {
                                let mut p = tiny();
                                p.caps = vec![c1, c2];
                                p.fees = vec![q(f1), q(f2)];
                                p.demand = vec![d1, d2];
                                let expected = oracle(&p);
                                let got = search(
                                    &p,
                                    &mut Budget::new(Duration::from_secs(60)),
                                    &mut || false,
                                );
                                match (expected, got) {
                                    (Some(z), Outcome::Witness { cost, .. }) => assert_eq!(z, cost),
                                    (None, Outcome::Refused(Stop::AllCellsRefuted)) => {}
                                    x => panic!("{x:?}"),
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn rank_caps_bind_and_oracle_covers_resources() {
        let mut p = tiny();
        p.caps = vec![10, 2, 2];
        p.fees = vec![q(0); 3];
        p.weights = vec![1, 1];
        p.width = 1;
        p.knife = Some(1);
        p.patterns = vec![vec![1, 0], vec![0, 1]];
        p.demand = vec![6, 6];
        assert!(oracle(&p).is_none());
        assert!(matches!(
            search(&p, &mut Budget::new(Duration::from_secs(60)), &mut || false),
            Outcome::Refused(Stop::AllCellsRefuted)
        ));
        // The valid optimum uses (9,2,2). Removing the per-rank guard
        // returns (9,3,1) at the same cost, with an invalid second column.
        p.weights = vec![2, 1];
        p.width = 2;
        p.knife = Some(2);
        p.patterns = vec![vec![1, 0], vec![0, 2]];
        p.demand = vec![9, 7];
        let expected = oracle(&p).unwrap();
        match search(&p, &mut Budget::new(Duration::from_secs(60)), &mut || false) {
            Outcome::Witness { cost, columns, .. } => {
                assert_eq!(cost, expected);
                assert!(columns
                    .iter()
                    .zip(&p.caps)
                    .all(|(c, u)| c.multiplicity <= *u));
            }
            other => panic!("rank-cap witness missing: {other:?}"),
        }
        for caps in [vec![3, 3], vec![3, 1], vec![3, 2, 1], vec![2, 2, 1]] {
            for fees in [vec![-1, 0, 1], vec![0, 0, 0], vec![0, 2, 2]] {
                for weights in [vec![1, 1], vec![1, 2]] {
                    for knife in [1, 2] {
                        for a in 1..=4 {
                            for b in 0..=3 {
                                p.caps = caps.clone();
                                p.fees = fees[..caps.len()].iter().map(|v| q(*v)).collect();
                                p.weights = weights.clone();
                                p.width = 3;
                                p.knife = Some(knife);
                                p.demand = vec![a, b];
                                p.patterns = (0..=2)
                                    .flat_map(|x| (0..=2).map(move |y| vec![x, y]))
                                    .filter(|v| {
                                        v.iter().sum::<i64>() > 0
                                            && v.iter().sum::<i64>() <= knife
                                            && weights[0] * v[0] + weights[1] * v[1] <= 3
                                    })
                                    .collect();
                                match (
                                    oracle(&p),
                                    search(
                                        &p,
                                        &mut Budget::new(Duration::from_secs(60)),
                                        &mut || false,
                                    ),
                                ) {
                                    (Some(z), Outcome::Witness { cost, columns, .. }) => {
                                        assert_eq!(z, cost);
                                        assert!(columns
                                            .iter()
                                            .zip(&p.caps)
                                            .all(|(c, u)| c.multiplicity <= *u));
                                    }
                                    (None, Outcome::Refused(Stop::AllCellsRefuted)) => {}
                                    x => panic!("{x:?}"),
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
