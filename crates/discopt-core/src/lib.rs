//! discopt-core: Core MINLP solver engine
//!
//! This crate provides the Branch-and-Bound engine, expression IR,
//! and preprocessing for the discopt MINLP solver.

#![deny(missing_docs)]

pub mod boolean_levels;

pub mod bnb;
pub mod decomp;
pub mod expand;
pub mod expr;
pub mod lp;
pub mod nl_parser;
pub mod nl_writer;
pub mod numeric;
pub mod neighborhood_tours;
pub mod parallel;
pub mod presolve;
pub mod profile;
pub mod term_classifier;
pub mod trim_loss_cells;

/// Returns the version string.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert_eq!(version(), "0.2.0");
    }
}

/// Proposal engine for independently certified fixed-separation layouts.
pub mod rectangle_layouts;
