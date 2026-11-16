//! The bounded integer frontier certificate binding.
use pyo3::prelude::*;

/// Return a complete two-pass certificate, or None on unsupported input/budget exhaustion.
#[pyfunction]
pub fn boolean_levels_solve(
    py: Python<'_>,
    fields: Vec<i64>,
    edges: Vec<(usize, usize, i64)>,
    first: Vec<usize>,
    second: Vec<usize>,
    seconds: f64,
) -> Option<(i64, Vec<u8>, usize, bool, u64)> {
    py.allow_threads(move || {
        discopt_core::boolean_levels::solve(&fields, &edges, [&first, &second], seconds, 1 << 30)
            .map(|r| (r.value, r.point, r.width, r.flip, r.bytes))
    })
}
