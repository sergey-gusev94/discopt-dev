//! Budgeted graph searches. All returned packings and rows are untrusted proposals.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

#[derive(Clone, Copy)]
struct Edge {
    u: usize,
    v: usize,
    capacity: f64,
    odd: bool,
}

#[derive(Clone, Copy)]
struct Label(f64, usize);
impl PartialEq for Label {
    fn eq(&self, rhs: &Self) -> bool {
        self.0 == rhs.0 && self.1 == rhs.1
    }
}
impl Eq for Label {}
impl PartialOrd for Label {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl Ord for Label {
    fn cmp(&self, rhs: &Self) -> Ordering {
        rhs.0.total_cmp(&self.0).then_with(|| rhs.1.cmp(&self.1))
    }
}

struct Graph {
    edges: Vec<Edge>,
    adjacency: Vec<Vec<(usize, usize)>>,
}
impl Graph {
    fn new(n: usize, input: Vec<(usize, usize, f64, bool)>) -> PyResult<Self> {
        if n > 400_002 || input.len() > 200_000 {
            return Err(PyValueError::new_err("graph budget"));
        }
        let mut graph = Self {
            edges: Vec::with_capacity(input.len()),
            adjacency: vec![vec![]; n],
        };
        let mut seen = HashMap::new();
        for (u, v, capacity, odd) in input {
            if u >= n
                || v >= n
                || u == v
                || !capacity.is_finite()
                || capacity <= 0.0
                || seen.insert((u.min(v), u.max(v)), ()).is_some()
            {
                return Err(PyValueError::new_err("invalid atom graph"));
            }
            let id = graph.edges.len();
            graph.edges.push(Edge {
                u,
                v,
                capacity,
                odd,
            });
            graph.adjacency[u].push((v, id));
            graph.adjacency[v].push((u, id));
        }
        for neighbours in &mut graph.adjacency {
            neighbours.sort_unstable();
        }
        Ok(graph)
    }

    // Recover a simple odd part of a closed walk. The second coordinate records
    // its actual parity choices, including those chosen by the separation oracle.
    fn odd_part(states: &[usize], steps: &[(usize, bool)]) -> Option<Vec<(usize, bool)>> {
        let mut vertices = states.to_vec();
        let mut arcs = steps.to_vec();
        loop {
            let mut first = HashMap::new();
            let mut split = None;
            for (j, state) in vertices.iter().enumerate() {
                if let Some(&i) = first.get(&(state / 2)) {
                    if i == 0 && j == vertices.len() - 1 {
                        continue;
                    }
                    split = Some((i, j));
                    break;
                }
                first.insert(state / 2, j);
            }
            if let Some((i, j)) = split {
                if (vertices[i] ^ vertices[j]) & 1 == 1 {
                    vertices = vertices[i..=j].to_vec();
                    arcs = arcs[i..j].to_vec();
                } else {
                    vertices.drain(i..j);
                    arcs.drain(i..j);
                }
            } else {
                return (arcs.len() >= 3 && arcs.iter().filter(|(_, p)| *p).count() % 2 == 1)
                    .then_some(arcs);
            }
        }
    }

    fn shortest(
        &self,
        root: usize,
        lengths: &[f64],
        separation: bool,
        threshold: f64,
        scans: &mut usize,
        limit: usize,
    ) -> Option<Vec<(usize, bool)>> {
        let start = 2 * root;
        let target = start + 1;
        let mut distance = vec![f64::INFINITY; 2 * self.adjacency.len()];
        let mut parent = vec![None; distance.len()];
        let mut heap = BinaryHeap::new();
        distance[start] = 0.;
        heap.push(Label(0., start));
        while let Some(Label(cost, state)) = heap.pop() {
            if cost != distance[state] {
                continue;
            }
            if cost >= threshold {
                break;
            }
            if state == target {
                let mut vertices = vec![target];
                let mut arcs = vec![];
                let mut cursor = target;
                while cursor != start {
                    let (before, edge, odd) = parent[cursor]?;
                    arcs.push((edge, odd));
                    vertices.push(before);
                    cursor = before;
                }
                arcs.reverse();
                vertices.reverse();
                return Self::odd_part(&vertices, &arcs);
            }
            for &(next, edge) in &self.adjacency[state / 2] {
                let choices = if separation { 2 } else { 1 };
                for choice in 0..choices {
                    if *scans >= limit {
                        return None;
                    }
                    *scans += 1;
                    let odd = if separation {
                        choice == 1
                    } else {
                        self.edges[edge].odd
                    };
                    let weight = if separation && odd {
                        1. - lengths[edge]
                    } else {
                        lengths[edge]
                    };
                    let candidate = cost + weight;
                    let destination = 2 * next + ((state & 1) ^ usize::from(odd));
                    if candidate < threshold && candidate < distance[destination] {
                        distance[destination] = candidate;
                        parent[destination] = Some((state, edge, odd));
                        heap.push(Label(candidate, destination));
                    }
                }
            }
        }
        None
    }
}

type Support = Vec<(Vec<usize>, f64)>;

fn route(
    cycle: Vec<usize>,
    residual: &mut [f64],
    support: &mut Support,
    incidences: &mut usize,
    cap: usize,
) {
    if *incidences + cycle.len() > cap {
        return;
    }
    let gamma = cycle
        .iter()
        .map(|&e| residual[e])
        .fold(f64::INFINITY, f64::min);
    if !gamma.is_finite() || gamma <= 0. {
        return;
    }
    for &edge in &cycle {
        residual[edge] = (residual[edge] - gamma).max(0.);
    }
    *incidences += cycle.len();
    support.push((cycle, gamma));
}

fn short_packing(graph: &Graph, wedge_limit: usize, incidence_limit: usize) -> (Support, usize) {
    let wedges = graph
        .adjacency
        .iter()
        .map(|a| a.len().saturating_mul(a.len()))
        .sum::<usize>();
    if wedges > wedge_limit {
        return (vec![], 0);
    }
    let mut residual = graph.edges.iter().map(|e| e.capacity).collect::<Vec<_>>();
    let mut support = vec![];
    let mut incidence = 0;
    let mut scans = 0;
    let index = graph
        .edges
        .iter()
        .enumerate()
        .map(|(i, e)| ((e.u.min(e.v), e.u.max(e.v)), i))
        .collect::<HashMap<_, _>>();
    for u in 0..graph.adjacency.len() {
        for &(v, a) in &graph.adjacency[u] {
            if v <= u {
                continue;
            }
            for &(w, b) in &graph.adjacency[v] {
                if scans >= wedge_limit {
                    return (support, scans);
                }
                scans += 1;
                if w <= v {
                    continue;
                }
                if let Some(&c) = index.get(&(u, w)) {
                    if graph.edges[a].odd ^ graph.edges[b].odd ^ graph.edges[c].odd {
                        route(
                            vec![a, b, c],
                            &mut residual,
                            &mut support,
                            &mut incidence,
                            incidence_limit,
                        );
                    }
                }
            }
        }
    }
    for u in 0..graph.adjacency.len() {
        let mut paths: HashMap<usize, [Vec<(usize, usize)>; 2]> = HashMap::new();
        for &(middle, a) in &graph.adjacency[u] {
            for &(v, b) in &graph.adjacency[middle] {
                if scans >= wedge_limit {
                    return (support, scans);
                }
                scans += 1;
                if v <= u {
                    continue;
                }
                let parity = usize::from(graph.edges[a].odd ^ graph.edges[b].odd);
                paths.entry(v).or_default()[parity].push((a, b));
            }
        }
        // Hash iteration must not make proposals depend on randomized hash seeds.
        let mut ends = paths.keys().copied().collect::<Vec<_>>();
        ends.sort_unstable();
        for v in ends {
            let pair = &paths[&v];
            let mut i = 0;
            let mut j = 0;
            while i < pair[0].len() && j < pair[1].len() && incidence + 4 <= incidence_limit {
                let (a, b) = pair[0][i];
                let (c, d) = pair[1][j];
                if residual[a] <= 0. || residual[b] <= 0. {
                    i += 1;
                    continue;
                }
                if residual[c] <= 0. || residual[d] <= 0. {
                    j += 1;
                    continue;
                }
                route(
                    vec![a, b, c, d],
                    &mut residual,
                    &mut support,
                    &mut incidence,
                    incidence_limit,
                );
            }
        }
    }
    (support, scans)
}

/// Propose short and long fractional packings with counted work and storage.
/// Python independently certifies every returned support and its exact loads.
/// `seconds` bounds the wall time of the long search; on expiry it returns the
/// cycles found so far, which remain proposals for the independent check.
#[pyfunction]
#[pyo3(signature = (n, edges, arc_limit, wedge_limit, incidence_limit, seconds=f64::INFINITY))]
pub fn frustrated_cycle_pack(
    n: usize,
    edges: Vec<(usize, usize, f64, bool)>,
    arc_limit: usize,
    wedge_limit: usize,
    incidence_limit: usize,
    seconds: f64,
) -> PyResult<(Support, Support, usize, usize, bool)> {
    let started = Instant::now();
    let expired = || seconds.is_nan() || started.elapsed().as_secs_f64() >= seconds;
    let graph = Graph::new(n, edges)?;
    let (short, wedges) = short_packing(
        &graph,
        wedge_limit.min(50_000_000),
        incidence_limit.min(1_000_000),
    );
    let mut long = vec![];
    let mut scans = 0;
    let mut incidences = 0;
    if graph.edges.is_empty() {
        return Ok((short, long, wedges, scans, true));
    }
    let cmax = graph.edges.iter().map(|e| e.capacity).fold(0., f64::max);
    let retained = graph
        .edges
        .iter()
        .map(|e| e.capacity >= cmax * 2f64.powi(-30))
        .collect::<Vec<_>>();
    let cmin = graph
        .edges
        .iter()
        .zip(&retained)
        .filter(|(_, r)| **r)
        .map(|(e, _)| e.capacity)
        .fold(f64::INFINITY, f64::min);
    let m = retained.iter().filter(|&&r| r).count() as f64;
    let delta = 1.2 * (1.2 * m * cmax / cmin).powf(-5.);
    if !delta.is_normal() {
        return Ok((short, long, wedges, scans, false));
    }
    let mut lengths = graph
        .edges
        .iter()
        .zip(&retained)
        .map(|(e, &r)| {
            if r {
                delta * cmax / e.capacity
            } else {
                f64::INFINITY
            }
        })
        .collect::<Vec<_>>();
    if lengths
        .iter()
        .zip(&retained)
        .any(|(d, &r)| r && !d.is_normal())
    {
        return Ok((short, long, wedges, scans, false));
    }
    let mut phase = delta;
    let limit = arc_limit.min(100_000_000);
    while phase < 1. && scans < limit && incidences < incidence_limit.min(1_000_000) {
        let threshold = (1.2 * phase).min(1.);
        for root in 0..n {
            loop {
                let Some(cycle) =
                    graph.shortest(root, &lengths, false, threshold, &mut scans, limit)
                else {
                    break;
                };
                if incidences + cycle.len() > incidence_limit.min(1_000_000) {
                    return Ok((short, long, wedges, scans, false));
                }
                let gamma = cycle
                    .iter()
                    .map(|&(e, _)| graph.edges[e].capacity)
                    .fold(f64::INFINITY, f64::min);
                if !gamma.is_finite() || gamma <= 0. {
                    return Err(PyValueError::new_err("invalid cycle capacity"));
                }
                for &(edge, _) in &cycle {
                    lengths[edge] *= 1. + 0.2 * gamma / graph.edges[edge].capacity;
                }
                incidences += cycle.len();
                long.push((cycle.into_iter().map(|(e, _)| e).collect(), gamma));
                if scans >= limit {
                    break;
                }
                if expired() {
                    return Ok((short, long, wedges, scans, false));
                }
            }
            if scans >= limit {
                break;
            }
            if expired() {
                return Ok((short, long, wedges, scans, false));
            }
        }
        phase *= 1.2;
    }
    Ok((short, long, wedges, scans, phase >= 1.))
}

/// Propose bounded odd-mask cycle rows at a clipped LP point; never a certificate.
#[pyfunction]
pub fn frustrated_cycle_separate(
    n: usize,
    edges: Vec<(usize, usize, f64, bool)>,
    values: Vec<f64>,
    arc_limit: usize,
    row_limit: usize,
    length_limit: usize,
) -> PyResult<(Vec<Vec<(usize, bool)>>, usize)> {
    let graph = Graph::new(n, edges)?;
    if values.len() != graph.edges.len() || values.iter().any(|t| !t.is_finite()) {
        return Err(PyValueError::new_err("invalid LP vector"));
    }
    let clipped = values
        .into_iter()
        .map(|t| t.clamp(0., 1.))
        .collect::<Vec<_>>();
    let mut rows = vec![];
    let mut scans = 0;
    for root in 0..n {
        if scans >= arc_limit || rows.len() >= row_limit {
            break;
        }
        if let Some(cycle) = graph.shortest(root, &clipped, true, 1. - 1e-6, &mut scans, arc_limit)
        {
            if cycle.len() <= length_limit.min(32) {
                rows.push(cycle);
            }
        }
    }
    Ok((rows, scans))
}
