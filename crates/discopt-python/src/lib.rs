//! PyO3 bindings for the discopt MINLP solver.
//!
//! Provides Python-accessible wrappers for the Rust B&B tree manager,
//! expression IR, batch dispatch, and .nl parser. The IPM NLP solver
//! is POUNCE (https://github.com/jkitchin/pounce), used from Python.

#![deny(missing_docs)]

mod boolean_levels;

use pyo3::prelude::*;

mod batch;
mod bnb_bindings;
mod convex_bindings;
mod decomp_bindings;
mod dual_gap_bindings;
mod expr_bindings;
mod frustrated_cycles;
mod lp_bindings;
mod nl_bindings;
mod partition_bindings;
mod neighborhood_tours_bindings;
mod service_bindings;
mod spatial_bindings;
mod trim_loss_bindings;
mod rectangle_bindings;

extern "C" {
    fn ld_minimize(input: *const std::ffi::c_void, output: *mut std::ffi::c_void) -> i32;
    fn ld_minimize_packed(
        packed: *const std::ffi::c_void,
        input: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
    ) -> i32;
    fn ld_version() -> *const std::ffi::c_char;
}

/// Entry points for the internal certified-box ctypes adapter.
#[pyfunction]
fn lowdim_api() -> (usize, usize, usize) {
    (
        ld_minimize as *const () as usize,
        ld_minimize_packed as *const () as usize,
        ld_version as *const () as usize,
    )
}

/// Returns the discopt version.
#[pyfunction]
fn version() -> &'static str {
    discopt_core::version()
}

/// The discopt Rust extension module.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boolean_levels::boolean_levels_solve, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(lowdim_api, m)?)?;
    m.add_function(wrap_pyfunction!(trim_loss_bindings::trim_loss_search, m)?)?;
    m.add_function(wrap_pyfunction!(frustrated_cycles::frustrated_cycle_pack, m)?)?;
    m.add_function(wrap_pyfunction!(frustrated_cycles::frustrated_cycle_separate, m)?)?;
    m.add_class::<partition_bindings::PartitionPool>()?;
    m.add_function(wrap_pyfunction!(dual_gap_bindings::dual_gap_preview, m)?)?;
    m.add_function(wrap_pyfunction!(rectangle_bindings::rectangle_layout_proposal_py, m)?)?;
    m.add_function(wrap_pyfunction!(neighborhood_tours_bindings::neighborhood_tours_bound, m)?)?;
    m.add_function(wrap_pyfunction!(service_bindings::service_propose, m)?)?;
    m.add_function(wrap_pyfunction!(service_bindings::service_price, m)?)?;
    m.add_function(wrap_pyfunction!(service_bindings::service_cover, m)?)?;
    m.add_class::<batch::PyBatchDispatcher>()?;
    m.add_class::<bnb_bindings::PyTreeManager>()?;
    m.add_class::<expr_bindings::PyModelRepr>()?;
    m.add_class::<expr_bindings::PySubstitutionChain>()?;
    m.add_class::<expr_bindings::PyModelBuilder>()?;
    m.add_function(wrap_pyfunction!(expr_bindings::model_to_repr, m)?)?;
    m.add_function(wrap_pyfunction!(nl_bindings::parse_nl_file, m)?)?;
    m.add_function(wrap_pyfunction!(nl_bindings::parse_nl_string, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::crossover_to_vertex_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::recover_basis_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::gomory_cuts_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::profile_counters_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::profile_reset_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::mir_cuts_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_warm_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_warm_csc_py, m)?)?;
    m.add_function(wrap_pyfunction!(convex_bindings::solve_convex_node_py, m)?)?;
    m.add_function(wrap_pyfunction!(convex_bindings::solve_convex_tree_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        convex_bindings::convex_warmlp_probe_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        spatial_bindings::solve_spatial_tree_py,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_lp_batch_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_csc_py, m)?)?;
    m.add_function(wrap_pyfunction!(lp_bindings::ns_safe_bound_csc_py, m)?)?;
    // The relative margin `ns_safe_bound*` subtracts (issue #1230). Exported so the
    // Python side asserts against the real constant instead of a copy that can drift.
    m.add(
        "NS_MARGIN_REL",
        discopt_core::lp::simplex::refine::NS_MARGIN_REL,
    )?;
    m.add_function(wrap_pyfunction!(lp_bindings::solve_milp_lazy_csc_py, m)?)?;
    m.add_function(wrap_pyfunction!(
        decomp_bindings::decomp_connected_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        decomp_bindings::decomp_strongly_connected_components,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        decomp_bindings::decomp_articulation_and_bridges,
        m
    )?)?;
    Ok(())
}
