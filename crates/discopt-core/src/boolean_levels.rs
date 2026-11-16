//! Bounded exact frontier optimization of a quadratic spin polynomial.
//!
//! The caller proposes two orders. This module independently verifies scopes,
//! profiles, integer ranges and resource limits, computes both complete minima,
//! and checks an exact traceback. An interrupted attempt returns no certificate.
use std::time::Instant;

/// An optional result, proved complete by both orders and an attaining point.
pub struct Solution {
    /// Minimum of the nonconstant integer spin terms.
    pub value: i64,
    /// Boolean bits, with spin equal to twice the bit minus one.
    pub point: Vec<u8>,
    /// Maximum frontier size of the first order.
    pub width: usize,
    /// Whether global complementation halves the tables.
    pub flip: bool,
    /// Conservative peak storage including the fixed metadata reservation.
    pub bytes: u64,
}

#[derive(Clone)]
struct Profile {
    width: usize,
    trace: u64,
}
fn pow(n: usize) -> Option<u64> {
    if n < 60 {
        Some(1u64 << n)
    } else {
        None
    }
}
fn profile(graph: &[Vec<usize>], order: &[usize]) -> Option<Profile> {
    let n = graph.len();
    if order.len() != n {
        return None;
    }
    let mut pos = vec![usize::MAX; n];
    for (i, &v) in order.iter().enumerate() {
        if v >= n || pos[v] != usize::MAX {
            return None;
        }
        pos[v] = i;
    }
    let last: Vec<_> = (0..n)
        .map(|v| graph[v].iter().fold(pos[v], |a, &u| a.max(pos[u])))
        .collect();
    let mut active = Vec::new();
    let mut trace = 0u64;
    let mut width = 0;
    for (step, &v) in order.iter().enumerate() {
        active.push(v);
        let full = pow(active.len())?;
        active.retain(|&u| last[u] > step);
        width = width.max(active.len());
        trace = trace.checked_add(full - pow(active.len())?)?;
    }
    Some(Profile { width, trace })
}
fn canon(bits: u64, n: usize, flip: bool) -> u64 {
    if n == 0 {
        0
    } else if !flip {
        bits
    } else {
        let mask = (1u64 << (n - 1)) - 1;
        (bits & mask) ^ if bits >> (n - 1) != 0 { mask } else { 0 }
    }
}
fn get(bits: &[u64], offset: u64, n: usize) -> u64 {
    if n == 0 {
        return 0;
    }
    let i = (offset / 64) as usize;
    let shift = (offset % 64) as usize;
    let mut value = bits[i] >> shift;
    if shift + n > 64 {
        value |= bits[i + 1] << (64 - shift);
    }
    value & ((1u64 << n) - 1)
}
fn put(bits: &mut [u64], offset: u64, n: usize, value: u64) {
    if n == 0 {
        return;
    }
    let i = (offset / 64) as usize;
    let shift = (offset % 64) as usize;
    let mask = (1u64 << n) - 1;
    bits[i] = (bits[i] & !(mask << shift)) | ((value & mask) << shift);
    if shift + n > 64 {
        let mask = (1u64 << (shift + n - 64)) - 1;
        bits[i + 1] = (bits[i + 1] & !mask) | ((value >> (64 - shift)) & mask);
    }
}
trait Cost: Copy {
    fn narrow(x: i64) -> Self;
    fn wide(self) -> i64;
}
impl Cost for i16 {
    fn narrow(x: i64) -> Self {
        x as Self
    }
    fn wide(self) -> i64 {
        self as i64
    }
}
impl Cost for i32 {
    fn narrow(x: i64) -> Self {
        x as Self
    }
    fn wide(self) -> i64 {
        self as i64
    }
}
fn filled<T: Copy>(n: usize, value: T) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    v.resize(n, value);
    Some(v)
}
struct Progress {
    began: Instant,
    seconds: f64,
    total: u64,
    checkpoint: u64,
    completed: u64,
    decided: bool,
}
impl Progress {
    fn check(&mut self) -> Option<()> {
        let elapsed = self.began.elapsed().as_secs_f64();
        if elapsed >= self.seconds {
            return None;
        }
        if !self.decided
            && self.completed > 0
            && (self.completed >= self.checkpoint || elapsed >= 0.02 * self.seconds)
        {
            self.decided = true;
            if elapsed * (self.total as f64) / (self.completed as f64) > self.seconds {
                return None;
            }
        }
        Some(())
    }
}
struct Trace {
    kept: Vec<usize>,
    left: Vec<usize>,
    offset: u64,
    count: usize,
}
struct Pass<'a> {
    fields: &'a [i64],
    edges: &'a [(usize, usize, i64)],
    graph: &'a [Vec<usize>],
    order: &'a [usize],
    flip: bool,
    scale: i64,
    gauge: bool,
    recover: bool,
    tracebound: u64,
    width: usize,
}
fn run<T: Cost>(p: Pass<'_>, progress: &mut Progress) -> Option<(i64, Vec<u8>)> {
    let n = p.graph.len();
    let mut pos = vec![0; n];
    for (i, &v) in p.order.iter().enumerate() {
        pos[v] = i;
    }
    let last: Vec<_> = (0..n)
        .map(|v| p.graph[v].iter().fold(pos[v], |a, &u| a.max(pos[u])))
        .collect();
    let mut incoming = vec![Vec::new(); n];
    let mut range = 0i64;
    for &h in p.fields {
        range += h.abs() * p.scale;
    }
    for &(u, v, c) in p.edges {
        range += c.abs() * p.scale;
        let (before, after) = if pos[u] < pos[v] { (u, v) } else { (v, u) };
        let sign = if p.gauge && ((u == 0) != (v == 0)) {
            -1
        } else {
            1
        };
        incoming[after].push((before, c * p.scale * sign));
    }
    let maxsize = pow(p.width - usize::from(p.flip))? as usize;
    let mut old = filled(maxsize, T::narrow(0))?;
    let mut next = filled(maxsize, T::narrow(0))?;
    let mut bits = filled(
        if p.recover {
            ((p.tracebound + 63) / 64) as usize
        } else {
            0
        },
        0u64,
    )?;
    let mut traces = Vec::new();
    let mut offset = 0u64;
    let mut active = Vec::new();
    for (step, &v) in p.order.iter().enumerate() {
        progress.check()?;
        let previous = active.len();
        let mut ext = active.clone();
        ext.push(v);
        let mut kept = Vec::new();
        let mut left = Vec::new();
        let mut keepbit = vec![0u64; ext.len()];
        let mut leftbit = vec![0u64; ext.len()];
        for (i, &u) in ext.iter().enumerate() {
            if last[u] > step {
                keepbit[i] = 1 << kept.len();
                kept.push(u);
            } else {
                leftbit[i] = 1 << left.len();
                left.push(u);
            }
        }
        let nk = kept.len();
        let nl = left.len();
        let count = if nk > 0 { nl } else { nl - usize::from(p.flip) };
        let size = if nk > 0 {
            pow(nk - usize::from(p.flip))?
        } else {
            1
        };
        next[..size as usize].fill(T::narrow(range));
        if p.recover {
            let need = size.checked_mul(count as u64)?;
            if need > p.tracebound.checked_sub(offset)? {
                return None;
            }
        }
        let mut terms = Vec::new();
        for &(u, c) in &incoming[v] {
            terms.push((active.iter().position(|&j| j == u)?, c));
        }
        let field = p.fields[v] * p.scale * if p.gauge && v == 0 { -1 } else { 1 };
        let visits = pow(ext.len() - usize::from(p.flip))?;
        let oldmask = pow(previous)? - 1;
        let (mut gray, mut keep, mut leave) = (0u64, 0u64, 0u64);
        let mut accounted = 0;
        for j in 0..visits {
            if j > 0 {
                let changed = j.trailing_zeros() as usize;
                gray ^= 1 << changed;
                keep ^= keepbit[changed];
                leave ^= leftbit[changed];
            }
            if j & 4095 == 0 {
                progress.completed += j - accounted;
                accounted = j;
                progress.check()?;
            }
            let sign = if (gray >> previous) & 1 == 1 { 1 } else { -1 };
            let mut local = field * sign;
            for &(b, c) in &terms {
                local += c * sign * if (gray >> b) & 1 == 1 { 1 } else { -1 };
            }
            let value = old[canon(gray & oldmask, previous, p.flip) as usize].wide() + local;
            if value < -range || value > range {
                return None;
            }
            let index = canon(keep, nk, p.flip);
            let mut choice = leave;
            if p.flip && nk > 0 && keep >> (nk - 1) != 0 {
                choice ^= (1 << nl) - 1;
            }
            let loc = offset + index * count as u64;
            if value < next[index as usize].wide()
                || (p.recover
                    && value == next[index as usize].wide()
                    && choice < get(&bits, loc, count))
            {
                next[index as usize] = T::narrow(value);
                if p.recover {
                    put(&mut bits, loc, count, choice);
                }
            }
        }
        progress.completed += visits - accounted;
        if p.recover {
            traces.push(Trace {
                kept: kept.clone(),
                left,
                offset,
                count,
            });
            offset += size * count as u64;
        }
        std::mem::swap(&mut old, &mut next);
        active = kept;
    }
    let mut point = vec![0u8; n];
    if p.recover {
        for t in traces.iter().rev() {
            let mut state = 0u64;
            for (b, &u) in t.kept.iter().enumerate() {
                state |= u64::from(point[u]) << b;
            }
            let invert = p.flip && !t.kept.is_empty() && state >> (t.kept.len() - 1) != 0;
            let mut choice = get(
                &bits,
                t.offset + canon(state, t.kept.len(), p.flip) * t.count as u64,
                t.count,
            );
            if invert {
                choice ^= (1u64 << t.left.len()) - 1;
            }
            for (b, &u) in t.left.iter().enumerate() {
                point[u] = ((choice >> b) & 1) as u8;
            }
        }
    }
    Some((old[0].wide(), point))
}

/// Compute two complete exact minima, or refuse without exposing a partial bound.
///
/// `orders` must be permutations. The second pass has nonconstant gauge (-1,1,...)
/// and scale three. `max_bytes` includes a one-sixteenth metadata reservation.
/// The function is single threaded and uses a hard wall budget throughout.
pub fn solve(
    fields: &[i64],
    edges: &[(usize, usize, i64)],
    orders: [&[usize]; 2],
    seconds: f64,
    max_bytes: u64,
) -> Option<Solution> {
    let began = Instant::now();
    let n = fields.len();
    if n < 2
        || n > 40000
        || edges.is_empty()
        || edges.len() > 40000
        || !seconds.is_finite()
        || seconds <= 0.0
        || max_bytes > (1 << 30)
    {
        return None;
    }
    let mut range = 0u64;
    let mut graph = vec![Vec::new(); n];
    let mut scopes = std::collections::HashSet::new();
    for &h in fields {
        range = range.checked_add(h.unsigned_abs())?;
    }
    for &(u, v, c) in edges {
        if u >= v || v >= n || c == 0 || !scopes.insert((u, v)) {
            return None;
        }
        range = range.checked_add(c.unsigned_abs())?;
        graph[u].push(v);
        graph[v].push(u);
    }
    if range > i32::MAX as u64 / 3 {
        return None;
    }
    let mut seen = vec![false; n];
    let mut todo = vec![0];
    seen[0] = true;
    for k in 0..n {
        if k >= todo.len() {
            break;
        }
        for &u in &graph[todo[k]] {
            if !seen[u] {
                seen[u] = true;
                todo.push(u);
            }
        }
    }
    if todo.len() != n {
        return None;
    }
    let first = profile(&graph, orders[0])?;
    let second = profile(&graph, orders[1])?;
    let width = first.width.max(second.width);
    if width >= 30 {
        return None;
    }
    let flip = fields.iter().all(|&h| h == 0);
    let l1 = if flip {
        (first.trace - 1) / 2
    } else {
        first.trace
    };
    let l2 = if flip {
        (second.trace - 1) / 2
    } else {
        second.trace
    };
    // Half of the metadata reservation belongs to the Python source owner.
    // Bound graph/trace vectors, their capacities and allocator overhead here.
    let native_metadata =
        (n as u64) * (512 + 16 * (width as u64 + 1)) + (edges.len() as u64) * 512 + 4096;
    if native_metadata > (max_bytes / 16) / 2 {
        return None;
    }
    let e = if 3 * range <= i16::MAX as u64 { 2 } else { 4 };
    let reserve = max_bytes / 16;
    let bytes = 2 * e * pow(width - usize::from(flip))? + (l1 + 63) / 64 * 8 + reserve;
    if bytes > max_bytes || l1.checked_add(l2)? > 8 * (max_bytes - reserve) {
        return None;
    }
    let pass = |order, scale, gauge, recover, tracebound| Pass {
        fields,
        edges,
        graph: &graph,
        order,
        flip,
        scale,
        gauge,
        recover,
        tracebound,
        width,
    };
    let divisor = if flip { 2 } else { 1 };
    let mut progress = Progress {
        began,
        seconds,
        total: 2 * (first.trace + second.trace) / divisor,
        checkpoint: (2 * first.trace / divisor / 50).max(1),
        completed: 0,
        decided: false,
    };
    let (value, point) = if e == 2 {
        run::<i16>(pass(orders[0], 1, false, true, l1), &mut progress)?
    } else {
        run::<i32>(pass(orders[0], 1, false, true, l1), &mut progress)?
    };
    let other = if e == 2 {
        run::<i16>(pass(orders[1], 3, true, false, 0), &mut progress)?
    } else {
        run::<i32>(pass(orders[1], 3, true, false, 0), &mut progress)?
    };
    if other.0 != 3 * value {
        return None;
    }
    let spin = |i: usize| if point[i] == 1 { 1 } else { -1 };
    let actual: i64 = fields
        .iter()
        .enumerate()
        .map(|(i, &h)| h * spin(i))
        .sum::<i64>()
        + edges
            .iter()
            .map(|&(u, v, c)| c * spin(u) * spin(v))
            .sum::<i64>();
    if actual != value || began.elapsed().as_secs_f64() >= seconds {
        return None;
    }
    Some(Solution {
        value,
        point,
        width: first.width,
        flip,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_full_and_flip_against_enumeration() {
        let mut seed = 29u64;
        for n in 2..10 {
            for trial in 0..30 {
                let mut fields = vec![0; n];
                let mut edges = Vec::new();
                for i in 0..n {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if trial % 2 == 1 {
                        fields[i] = (seed % 7) as i64 - 3;
                    }
                    if i > 0 {
                        edges.push((i - 1, i, (seed % 5) as i64 + 1));
                    }
                }
                let order: Vec<_> = (0..n).collect();
                let reverse: Vec<_> = (0..n).rev().collect();
                let expected = (0..(1 << n))
                    .map(|bits| {
                        let s = |i| if bits & (1 << i) != 0 { 1 } else { -1 };
                        fields
                            .iter()
                            .enumerate()
                            .map(|(i, &h)| h * s(i))
                            .sum::<i64>()
                            + edges.iter().map(|&(u, v, c)| c * s(u) * s(v)).sum::<i64>()
                    })
                    .min()
                    .unwrap();
                let got = solve(&fields, &edges, [&order, &reverse], 10.0, 1 << 30).unwrap();
                assert_eq!(got.value, expected);
                assert_eq!(got.flip, trial % 2 == 0);
            }
        }
    }
    #[test]
    fn refusal_contracts() {
        assert!(solve(&[0, 0], &[(0, 1, 1)], [&[0, 0], &[1, 0]], 1.0, 1 << 30).is_none());
        assert!(solve(
            &[0, 0],
            &[(0, 1, 1), (0, 1, 2)],
            [&[0, 1], &[1, 0]],
            1.0,
            1 << 30
        )
        .is_none());
        assert!(solve(
            &[0, 0],
            &[(0, 1, i64::MIN)],
            [&[0, 1], &[1, 0]],
            1.0,
            1 << 30
        )
        .is_none());
        assert!(solve(&[0, 0], &[(0, 1, 1)], [&[0, 1], &[1, 0]], 0.0, 1 << 30).is_none());
        assert!(solve(&[0, 0], &[(0, 1, 1)], [&[0, 1], &[1, 0]], 1.0, 1).is_none());
    }
}
