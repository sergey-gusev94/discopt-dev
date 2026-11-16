//! Small typed interface for neighborhood cycle-cover certificates.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Return a conservative geometric lower bound and counted search activity.
#[pyfunction]
#[pyo3(signature=(n, d, centers, radius2, edges, rows, lhs, rhs, seconds, maxnodes=16777216, maxevals=4194304))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn neighborhood_tours_bound(
    py: Python<'_>,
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
) -> PyResult<(f64, u64, u64, u64, bool, bool)> {
    let proof = py
        .allow_threads(move || {
            discopt_core::neighborhood_tours::bound(
                n, d, centers, radius2, edges, rows, lhs, rhs, seconds, maxnodes, maxevals,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        proof.lower,
        proof.nodes,
        proof.leaves,
        proof.evaluations,
        proof.complete,
        proof.wall_stop,
    ))
}
