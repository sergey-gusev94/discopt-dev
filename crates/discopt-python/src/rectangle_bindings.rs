//! Untrusted floating proposals for the checked rectangle-layout route.
use pyo3::prelude::*;

/// Return untrusted coordinate-dual proposals for the checked Python route.
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn rectangle_layout_proposal_py(
    c: Vec<f64>,
    e: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    rows: Vec<(usize, usize, f64)>,
    tau: Vec<f64>,
    mu: Vec<f64>,
    sweeps: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    discopt_core::rectangle_layouts::propose(&c, &e, &lo, &hi, &edges, &rows, &tau, &mu, sweeps)
}
