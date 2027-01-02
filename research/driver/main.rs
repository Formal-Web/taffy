//! Stage registry for the shared layout-discovery driver.
//!
//! Usage:
//!   cargo run --release --features <stage-feature> --example layout_discovery_driver -- <stage> [--compare-only|--benchmark]

#[path = "candidate_adapters.rs"]
mod candidate_adapters;
#[path = "mod.rs"]
pub mod driver;
#[path = "fixtures.rs"]
mod fixtures;
#[path = "stock_adapters.rs"]
mod stock_adapters;

use driver::{Paired, RunMode, run_stage};

fn main() {
    let stage = std::env::args().nth(1).unwrap_or_default();
    let mode = match std::env::args().nth(2).as_deref() {
        Some("--compare-only") => RunMode::CompareOnly,
        Some("--benchmark") | None => RunMode::Full,
        Some(other) => {
            eprintln!("unknown mode: {other}");
            std::process::exit(2);
        }
    };
    macro_rules! stage {
        ($stock:path, $candidate:path) => {
            run_stage::<Paired<$stock, $candidate>>(mode)
        };
    }
    match stage.as_str() {
        #[cfg(feature = "research-grid-maximise")]
        "grid-maximise" => stage!(stock_adapters::grid_maximise::Stock, candidate_adapters::grid_maximise::Adapter),
        #[cfg(feature = "research-grid-fr")]
        "grid-fr" => stage!(stock_adapters::grid_fr::Stock, candidate_adapters::grid_fr::Adapter),
        #[cfg(feature = "research-grid-stretch")]
        "grid-stretch" => {
            stage!(stock_adapters::grid_stretch::Stock, candidate_adapters::grid_stretch::Adapter)
        }
        #[cfg(feature = "research-grid-align")]
        "grid-align" => stage!(stock_adapters::grid_align::Stock, candidate_adapters::grid_align::Adapter),
        #[cfg(feature = "research-flex-onepass")]
        "flex" => stage!(stock_adapters::flex::Stock, candidate_adapters::flex::Adapter),
        #[cfg(feature = "research-flex-base")]
        "flex-base" => stage!(stock_adapters::flex_base::Stock, candidate_adapters::flex_base::Adapter),
        #[cfg(feature = "research-flex-lines")]
        "flex-lines" => stage!(stock_adapters::flex_lines::Stock, candidate_adapters::flex_lines::Adapter),
        #[cfg(feature = "research-flex-cross")]
        "flex-cross" => stage!(stock_adapters::flex_cross::Stock, candidate_adapters::flex_cross::Adapter),
        #[cfg(feature = "research-flex-align")]
        "flex-align" => stage!(stock_adapters::flex_align::Stock, candidate_adapters::flex_align::Adapter),
        _ => {
            eprintln!("unknown or disabled stage: {stage}");
            eprintln!(
                "stages: grid-maximise, grid-fr, grid-stretch, grid-align, flex, flex-base, flex-lines, flex-cross, flex-align"
            );
            std::process::exit(2);
        }
    }
}
