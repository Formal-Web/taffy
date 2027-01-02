//! Mixed eight-stage GPU wave benchmark over a shared storage-buffer arena.
//!
//! Captures flex base-size containers, flex line-collection containers, flex
//! cross-size containers, flex flexible-length lines, grid maximize-tracks
//! axes, grid flexible-track axes, grid stretch-auto-tracks axes and grid
//! track-alignment axes from the same Taffy layout passes, then compares:
//! - stock CPU stage work,
//! - isolated GPU flex base, flex lines, flex cross, flex, maximize, grid, stretch and align submissions,
//! - one mixed submission over the shared arena with flex base, flex lines,
//!   flex cross, flex, maximize, grid, stretch then align waves.
//!
//! Run with:
//!   cargo run --release \
//!     --features research-flex-base-gpu,research-flex-lines-gpu,research-flex-cross-gpu,research-flex-gpu,research-grid-fr-gpu,research-grid-maximise-gpu,research-grid-stretch-gpu,research-grid-align-gpu \
//!     --example mixed_wave_bench
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::hint::black_box;
use std::time::{Duration, Instant};
use taffy::compute::flex_align_research::{
    FlexAlignContainerInput, PreparedFlexAlignBatch, solve_container_stock as solve_flex_align_stock,
    start_capture as start_flex_align_capture, stop_capture as stop_flex_align_capture,
};
use taffy::compute::flex_align_research_gpu::GpuFlexAlignSolver;
use taffy::compute::flex_base_research::{
    FlexBaseContainerInput, PreparedFlexBaseBatch, solve_container_stock as solve_flex_base_stock,
    start_capture as start_flex_base_capture, stop_capture as stop_flex_base_capture,
};
use taffy::compute::flex_base_research_gpu::GpuFlexBaseSolver;
use taffy::compute::flex_cross_research::{
    FlexCrossContainerInput, PreparedFlexCrossBatch, solve_container_stock as solve_flex_cross_stock,
    start_capture as start_flex_cross_capture, stop_capture as stop_flex_cross_capture,
};
use taffy::compute::flex_cross_research_gpu::GpuFlexCrossSolver;
use taffy::compute::flex_lines_research::{
    FlexLinesContainerInput, PreparedFlexLinesBatch, solve_container_stock as solve_flex_lines_stock,
    start_capture as start_flex_lines_capture, stop_capture as stop_flex_lines_capture,
};
use taffy::compute::flex_lines_research_gpu::GpuFlexLinesSolver;
use taffy::compute::flex_research::{
    PreparedFlexBatch, solve_line_stock, start_capture as start_flex_capture, stop_capture as stop_flex_capture,
};
use taffy::compute::flex_research_gpu::GpuFlexSolver;
use taffy::compute::grid_align_research::{
    GridAlignAxisInput, PreparedGridAlignBatch, solve_axis_stock as solve_align_stock,
    start_capture as start_align_capture, stop_capture as stop_align_capture,
};
use taffy::compute::grid_align_research_gpu::GpuGridAlignSolver;
use taffy::compute::grid_fr_research::{
    PreparedGridBatch, solve_axis_stock, start_capture as start_grid_capture, stop_capture as stop_grid_capture,
};
use taffy::compute::grid_fr_research_gpu::GpuGridFrSolver;
use taffy::compute::grid_maximise_research::{
    GridMaximiseAxisInput, PreparedGridMaximiseBatch, solve_axis_stock as solve_maximise_stock,
    start_capture as start_maximise_capture, stop_capture as stop_maximise_capture,
};
use taffy::compute::grid_maximise_research_gpu::GpuGridMaximiseSolver;
use taffy::compute::grid_stretch_research::{
    GridStretchAxisInput, PreparedGridStretchBatch, solve_axis_stock as solve_stretch_stock,
    start_capture as start_stretch_capture, stop_capture as stop_stretch_capture,
};
use taffy::compute::grid_stretch_research_gpu::GpuGridStretchSolver;
use taffy::compute::research_wave_gpu::MixedWaveSolver;
use taffy::prelude::*;

fn capture_mixed_workload() -> (
    Vec<taffy::compute::flex_research::FlexLineInput>,
    Vec<taffy::compute::grid_fr_research::GridFrAxisInput>,
    Vec<GridMaximiseAxisInput>,
    Vec<GridStretchAxisInput>,
    Vec<FlexBaseContainerInput>,
    Vec<GridAlignAxisInput>,
    Vec<FlexLinesContainerInput>,
    Vec<FlexCrossContainerInput>,
    Vec<FlexAlignContainerInput>,
) {
    start_flex_base_capture();
    start_flex_align_capture();
    start_flex_cross_capture();
    start_flex_lines_capture();
    start_align_capture();
    start_flex_capture();
    start_grid_capture();
    start_maximise_capture();
    start_stretch_capture();
    let mut trees = Vec::new();
    for _ in 0..200 {
        let mut tree: TaffyTree<()> = TaffyTree::new();
        let mut flex_roots = Vec::new();
        for container in 0..2 {
            let leaves: Vec<_> = (0..4)
                .map(|index| {
                    tree.new_leaf(Style {
                        flex_grow: 1.0 + index as f32,
                        flex_basis: length(20.0 + 10.0 * index as f32 + container as f32),
                        min_size: Size { width: length(5.0), height: auto() },
                        max_size: Size { width: if index == 2 { length(150.0) } else { auto() }, height: auto() },
                        ..Default::default()
                    })
                    .unwrap()
                })
                .collect();
            flex_roots.push(
                tree.new_with_children(
                    Style {
                        display: Display::Flex,
                        flex_direction: FlexDirection::Row,
                        size: Size { width: length(300.0), height: auto() },
                        ..Default::default()
                    },
                    &leaves,
                )
                .unwrap(),
            );
        }
        let root = tree
            .new_with_children(
                Style {
                    display: Display::Grid,
                    grid_template_columns: vec![auto(), fr(1.0), fr(2.0)],
                    grid_template_rows: vec![length(120.0)],
                    size: Size { width: length(700.0), height: length(120.0) },
                    ..Default::default()
                },
                &flex_roots,
            )
            .unwrap();
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
        trees.push(tree);
    }
    let flex_base_inputs = stop_flex_base_capture();
    let flex_cross_inputs = stop_flex_cross_capture();
    let flex_align_inputs = stop_flex_align_capture();
    let flex_lines_inputs = stop_flex_lines_capture();
    let align_inputs = stop_align_capture();
    let flex_inputs = stop_flex_capture();
    let grid_inputs = stop_grid_capture();
    let maximise_inputs = stop_maximise_capture();
    let stretch_inputs = stop_stretch_capture();
    let _ = trees;
    (
        flex_inputs,
        grid_inputs,
        maximise_inputs,
        stretch_inputs,
        flex_base_inputs,
        align_inputs,
        flex_lines_inputs,
        flex_cross_inputs,
        flex_align_inputs,
    )
}

fn assert_close(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!((a - e).abs() <= 0.1, "{context}: {index}: {a} vs {e}");
    }
}

fn measure_stock(
    flex_inputs: &[taffy::compute::flex_research::FlexLineInput],
    grid_inputs: &[taffy::compute::grid_fr_research::GridFrAxisInput],
    maximise_inputs: &[GridMaximiseAxisInput],
    stretch_inputs: &[GridStretchAxisInput],
    flex_base_inputs: &[FlexBaseContainerInput],
    align_inputs: &[GridAlignAxisInput],
    flex_lines_inputs: &[FlexLinesContainerInput],
    flex_cross_inputs: &[FlexCrossContainerInput],
    flex_align_inputs: &[FlexAlignContainerInput],
    iterations: usize,
) -> Duration {
    let mut flex_base_batch = PreparedFlexBaseBatch::new(flex_base_inputs);
    let mut flex_align_batch = PreparedFlexAlignBatch::new(flex_align_inputs);
    let mut flex_lines_batch = PreparedFlexLinesBatch::new(flex_lines_inputs);
    let mut flex_cross_batch = PreparedFlexCrossBatch::new(flex_cross_inputs);
    let mut align_batch = PreparedGridAlignBatch::new(align_inputs);
    let mut flex_batch = PreparedFlexBatch::new(flex_inputs);
    let mut grid_batch = PreparedGridBatch::new(grid_inputs);
    let mut maximise_batch = PreparedGridMaximiseBatch::new(maximise_inputs);
    let mut stretch_batch = PreparedGridStretchBatch::new(stretch_inputs);
    align_batch.reset();
    align_batch.solve_stock();
    flex_base_batch.reset();
    flex_base_batch.solve_stock();
    flex_lines_batch.reset();
    flex_lines_batch.solve_stock();
    flex_cross_batch.reset();
    flex_cross_batch.solve_stock();
    flex_align_batch.reset();
    flex_align_batch.solve_stock();
    flex_batch.reset();
    flex_batch.solve_stock();
    grid_batch.reset();
    grid_batch.solve_stock();
    maximise_batch.reset();
    maximise_batch.solve_stock();
    stretch_batch.reset();
    stretch_batch.solve_stock();
    let mut best = Duration::MAX;
    for _ in 0..iterations {
        flex_base_batch.reset();
        flex_lines_batch.reset();
        flex_cross_batch.reset();
        flex_align_batch.reset();
        flex_batch.reset();
        grid_batch.reset();
        maximise_batch.reset();
        stretch_batch.reset();
        align_batch.reset();
        let start = Instant::now();
        flex_base_batch.solve_stock();
        flex_lines_batch.solve_stock();
        flex_cross_batch.solve_stock();
        flex_align_batch.solve_stock();
        flex_batch.solve_stock();
        maximise_batch.solve_stock();
        grid_batch.solve_stock();
        stretch_batch.solve_stock();
        align_batch.solve_stock();
        let elapsed = start.elapsed();
        black_box(&flex_base_batch);
        black_box(&flex_lines_batch);
        black_box(&flex_cross_batch);
        black_box(&flex_align_batch);
        black_box(&flex_batch);
        black_box(&grid_batch);
        black_box(&maximise_batch);
        black_box(&stretch_batch);
        black_box(&align_batch);
        best = best.min(elapsed);
    }
    best
}

fn main() {
    let (
        flex_inputs,
        grid_inputs,
        maximise_inputs,
        stretch_inputs,
        flex_base_inputs,
        align_inputs,
        flex_lines_inputs,
        flex_cross_inputs,
        flex_align_inputs,
    ) = capture_mixed_workload();
    let flex_supported =
        flex_inputs.iter().filter(|input| taffy::compute::flex_research::onepass_supported(input)).count();
    let grid_supported =
        grid_inputs.iter().filter(|input| taffy::compute::grid_fr_research::research_supported(input)).count();
    let maximise_supported = maximise_inputs
        .iter()
        .filter(|input| taffy::compute::grid_maximise_research::research_supported(input))
        .count();
    let stretch_supported =
        stretch_inputs.iter().filter(|input| taffy::compute::grid_stretch_research::research_supported(input)).count();
    let flex_base_supported =
        flex_base_inputs.iter().filter(|input| taffy::compute::flex_base_research::research_supported(input)).count();
    let flex_lines_supported =
        flex_lines_inputs.iter().filter(|input| taffy::compute::flex_lines_research::research_supported(input)).count();
    let flex_cross_supported =
        flex_cross_inputs.iter().filter(|input| taffy::compute::flex_cross_research::research_supported(input)).count();
    let flex_align_supported =
        flex_align_inputs.iter().filter(|input| taffy::compute::flex_align_research::research_supported(input)).count();
    let align_supported =
        align_inputs.iter().filter(|input| taffy::compute::grid_align_research::research_supported(input)).count();
    println!(
        "captured mixed workload: {} flex base containers ({} supported), {} flex line containers ({} supported), {} flex cross containers ({} supported), {} flex align containers ({} supported), {} flex lines ({} supported), {} grid axes ({} supported), {} maximize axes ({} supported), {} stretch axes ({} supported), {} align axes ({} supported)",
        flex_base_inputs.len(),
        flex_base_supported,
        flex_lines_inputs.len(),
        flex_lines_supported,
        flex_cross_inputs.len(),
        flex_cross_supported,
        flex_align_inputs.len(),
        flex_align_supported,
        flex_inputs.len(),
        flex_supported,
        grid_inputs.len(),
        grid_supported,
        maximise_inputs.len(),
        maximise_supported,
        stretch_inputs.len(),
        stretch_supported,
        align_inputs.len(),
        align_supported,
    );

    let wave_solver = MixedWaveSolver::new().expect("mixed wave GPU device");
    let (
        wave_flex,
        wave_grid,
        wave_maximise,
        wave_stretch,
        wave_flex_base,
        wave_align,
        wave_flex_lines,
        wave_flex_cross,
        wave_flex_align,
        wave_timing,
    ) = wave_solver.solve_wave_with_flex_align_timed(
        &flex_inputs,
        &grid_inputs,
        &maximise_inputs,
        &stretch_inputs,
        &flex_base_inputs,
        &align_inputs,
        &flex_lines_inputs,
        &flex_cross_inputs,
        &flex_align_inputs,
    );
    for (index, (input, output)) in flex_inputs.iter().zip(wave_flex.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_line_stock(input);
            let a: Vec<f32> = actual.iter().flat_map(|o| [o.target_main, o.outer_target_main]).collect();
            let e: Vec<f32> = expected.iter().flat_map(|o| [o.target_main, o.outer_target_main]).collect();
            assert_close(&a, &e, &format!("wave flex {index}"));
        }
    }
    for (index, (input, output)) in grid_inputs.iter().zip(wave_grid.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_axis_stock(input);
            assert_close(actual, &expected, &format!("wave grid {index}"));
        }
    }
    for (index, (input, output)) in maximise_inputs.iter().zip(wave_maximise.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_maximise_stock(input);
            assert_close(actual, &expected, &format!("wave maximize {index}"));
        }
    }
    for (index, (input, output)) in stretch_inputs.iter().zip(wave_stretch.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_stretch_stock(input);
            assert_close(actual, &expected, &format!("wave stretch {index}"));
        }
    }
    for (index, (input, output)) in flex_base_inputs.iter().zip(wave_flex_base.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_base_stock(input);
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert!((a.flex_basis - e.flex_basis).abs() <= 0.1, "wave flex base {index} flex_basis");
                assert!(
                    (a.inner_flex_basis - e.inner_flex_basis).abs() <= 0.1,
                    "wave flex base {index} inner_flex_basis"
                );
                assert!(
                    (a.resolved_minimum_main_size - e.resolved_minimum_main_size).abs() <= 0.1,
                    "wave flex base {index} resolved_minimum_main_size"
                );
                assert!(
                    (a.hypothetical_inner_main - e.hypothetical_inner_main).abs() <= 0.1,
                    "wave flex base {index} hypothetical_inner_main"
                );
                assert!(
                    (a.hypothetical_outer_main - e.hypothetical_outer_main).abs() <= 0.1,
                    "wave flex base {index} hypothetical_outer_main"
                );
                assert_eq!(a.flex_basis_is_definite, e.flex_basis_is_definite);
            }
        }
    }
    for (index, (input, output)) in align_inputs.iter().zip(wave_align.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_align_stock(input);
            assert_close(actual, &expected, &format!("wave align {index}"));
        }
    }
    for (index, (input, output)) in flex_lines_inputs.iter().zip(wave_flex_lines.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_lines_stock(input);
            assert_eq!(*actual, expected, "wave flex lines container {index}");
        }
    }
    for (index, (input, output)) in flex_cross_inputs.iter().zip(wave_flex_cross.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_cross_stock(input);
            assert_eq!(actual.lines.len(), expected.lines.len());
            for (line_index, (a, e)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
                assert!((a.cross_size - e.cross_size).abs() <= 0.1, "wave flex cross {index}/{line_index} cross size");
                for (ai, ei) in a.items.iter().zip(e.items.iter()) {
                    assert!((ai.hypothetical_inner.width - ei.hypothetical_inner.width).abs() <= 0.1);
                    assert!((ai.hypothetical_inner.height - ei.hypothetical_inner.height).abs() <= 0.1);
                    assert!((ai.hypothetical_outer.width - ei.hypothetical_outer.width).abs() <= 0.1);
                    assert!((ai.hypothetical_outer.height - ei.hypothetical_outer.height).abs() <= 0.1);
                    assert!((ai.baseline - ei.baseline).abs() <= 0.1);
                }
            }
        }
    }
    for (index, (input, output)) in flex_align_inputs.iter().zip(wave_flex_align.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_align_stock(input);
            assert_eq!(actual.lines.len(), expected.lines.len());
            for (line_index, (a, e)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
                assert!(
                    (a.offset_cross - e.offset_cross).abs() <= 0.1,
                    "wave flex align {index}/{line_index} line offset"
                );
                for (ai, ei) in a.items.iter().zip(e.items.iter()) {
                    assert!((ai.margin.left - ei.margin.left).abs() <= 0.1);
                    assert!((ai.margin.right - ei.margin.right).abs() <= 0.1);
                    assert!((ai.margin.top - ei.margin.top).abs() <= 0.1);
                    assert!((ai.margin.bottom - ei.margin.bottom).abs() <= 0.1);
                    assert!((ai.offset_main - ei.offset_main).abs() <= 0.1);
                    assert!((ai.offset_cross - ei.offset_cross).abs() <= 0.1);
                }
            }
        }
    }
    black_box(wave_timing);

    let iterations = 5;
    let stock_time = measure_stock(
        &flex_inputs,
        &grid_inputs,
        &maximise_inputs,
        &stretch_inputs,
        &flex_base_inputs,
        &align_inputs,
        &flex_lines_inputs,
        &flex_cross_inputs,
        &flex_align_inputs,
        iterations,
    );

    let mut best_wave_wall = Duration::MAX;
    let mut best_wave_timing = None;
    for _ in 0..iterations {
        let start = Instant::now();
        let (_, _, _, _, _, _, _, _, _, timing) = wave_solver.solve_wave_with_flex_align_timed(
            &flex_inputs,
            &grid_inputs,
            &maximise_inputs,
            &stretch_inputs,
            &flex_base_inputs,
            &align_inputs,
            &flex_lines_inputs,
            &flex_cross_inputs,
            &flex_align_inputs,
        );
        let elapsed = start.elapsed();
        if elapsed < best_wave_wall {
            best_wave_wall = elapsed;
            best_wave_timing = timing;
        }
    }

    let flex_base_solver = GpuFlexBaseSolver::new().expect("flex base GPU device");
    let flex_lines_solver = GpuFlexLinesSolver::new().expect("flex lines GPU device");
    let flex_cross_solver = GpuFlexCrossSolver::new().expect("flex cross GPU device");
    let flex_align_solver = GpuFlexAlignSolver::new().expect("flex align GPU device");
    let flex_solver = GpuFlexSolver::new().expect("flex GPU device");
    let grid_solver = GpuGridFrSolver::new().expect("grid GPU device");
    let maximise_solver = GpuGridMaximiseSolver::new().expect("maximize GPU device");
    let stretch_solver = GpuGridStretchSolver::new().expect("stretch GPU device");
    let align_solver = GpuGridAlignSolver::new().expect("align GPU device");
    let mut best_flex_base_wall = Duration::MAX;
    let mut best_flex_base_ns = f64::INFINITY;
    let mut best_flex_lines_wall = Duration::MAX;
    let mut best_flex_lines_ns = f64::INFINITY;
    let mut best_flex_cross_wall = Duration::MAX;
    let mut best_flex_cross_ns = f64::INFINITY;
    let mut best_flex_align_wall = Duration::MAX;
    let mut best_flex_align_ns = f64::INFINITY;
    let mut best_flex_wall = Duration::MAX;
    let mut best_flex_ns = f64::INFINITY;
    let mut best_grid_wall = Duration::MAX;
    let mut best_grid_ns = f64::INFINITY;
    let mut best_maximise_wall = Duration::MAX;
    let mut best_maximise_ns = f64::INFINITY;
    let mut best_stretch_wall = Duration::MAX;
    let mut best_stretch_ns = f64::INFINITY;
    let mut best_align_wall = Duration::MAX;
    let mut best_align_ns = f64::INFINITY;
    for _ in 0..iterations {
        let start = Instant::now();
        let (_, flex_base_ns) = flex_base_solver.solve_batch_timed(&flex_base_inputs);
        let elapsed = start.elapsed();
        best_flex_base_wall = best_flex_base_wall.min(elapsed);
        if let Some(ns) = flex_base_ns {
            best_flex_base_ns = best_flex_base_ns.min(ns);
        }
        let start = Instant::now();
        let (_, flex_lines_ns) = flex_lines_solver.solve_batch_timed(&flex_lines_inputs);
        let elapsed = start.elapsed();
        best_flex_lines_wall = best_flex_lines_wall.min(elapsed);
        if let Some(ns) = flex_lines_ns {
            best_flex_lines_ns = best_flex_lines_ns.min(ns);
        }
        let start = Instant::now();
        let (_, flex_cross_ns) = flex_cross_solver.solve_batch_timed(&flex_cross_inputs);
        let elapsed = start.elapsed();
        best_flex_cross_wall = best_flex_cross_wall.min(elapsed);
        if let Some(ns) = flex_cross_ns {
            best_flex_cross_ns = best_flex_cross_ns.min(ns);
        }
        let start = Instant::now();
        let (_, flex_align_ns) = flex_align_solver.solve_batch_timed(&flex_align_inputs);
        let elapsed = start.elapsed();
        best_flex_align_wall = best_flex_align_wall.min(elapsed);
        if let Some(ns) = flex_align_ns {
            best_flex_align_ns = best_flex_align_ns.min(ns);
        }
        let start = Instant::now();
        let (_, flex_ns) = flex_solver.solve_batch_timed(&flex_inputs);
        let elapsed = start.elapsed();
        best_flex_wall = best_flex_wall.min(elapsed);
        if let Some(ns) = flex_ns {
            best_flex_ns = best_flex_ns.min(ns);
        }
        let start = Instant::now();
        let (_, grid_ns) = grid_solver.solve_batch_timed(&grid_inputs);
        let elapsed = start.elapsed();
        best_grid_wall = best_grid_wall.min(elapsed);
        if let Some(ns) = grid_ns {
            best_grid_ns = best_grid_ns.min(ns);
        }
        let start = Instant::now();
        let (_, maximise_ns) = maximise_solver.solve_batch_timed(&maximise_inputs);
        let elapsed = start.elapsed();
        best_maximise_wall = best_maximise_wall.min(elapsed);
        if let Some(ns) = maximise_ns {
            best_maximise_ns = best_maximise_ns.min(ns);
        }
        let start = Instant::now();
        let (_, stretch_ns) = stretch_solver.solve_batch_timed(&stretch_inputs);
        let elapsed = start.elapsed();
        best_stretch_wall = best_stretch_wall.min(elapsed);
        if let Some(ns) = stretch_ns {
            best_stretch_ns = best_stretch_ns.min(ns);
        }
        let start = Instant::now();
        let (_, align_ns) = align_solver.solve_batch_timed(&align_inputs);
        let elapsed = start.elapsed();
        best_align_wall = best_align_wall.min(elapsed);
        if let Some(ns) = align_ns {
            best_align_ns = best_align_ns.min(ns);
        }
    }

    let isolated_wall = best_flex_wall
        + best_grid_wall
        + best_maximise_wall
        + best_stretch_wall
        + best_flex_base_wall
        + best_flex_lines_wall
        + best_flex_cross_wall
        + best_flex_align_wall
        + best_align_wall;
    let wave_wall = best_wave_wall;
    let isolated_compute = best_flex_ns
        + best_grid_ns
        + best_maximise_ns
        + best_stretch_ns
        + best_flex_base_ns
        + best_flex_lines_ns
        + best_flex_cross_ns
        + best_flex_align_ns
        + best_align_ns;
    let wave_compute = best_wave_timing
        .map(|timing| {
            timing.flex_base_ns.unwrap_or(0.0)
                + timing.flex_lines_ns.unwrap_or(0.0)
                + timing.flex_cross_ns.unwrap_or(0.0)
                + timing.flex_align_ns.unwrap_or(0.0)
                + timing.flex_ns.unwrap_or(0.0)
                + timing.grid_maximise_ns.unwrap_or(0.0)
                + timing.grid_ns.unwrap_or(0.0)
                + timing.grid_stretch_ns.unwrap_or(0.0)
                + timing.grid_align_ns.unwrap_or(0.0)
        })
        .unwrap_or(f64::NAN);
    let wave_flex_base_ns = best_wave_timing.and_then(|timing| timing.flex_base_ns).unwrap_or(f64::NAN);
    let wave_flex_lines_ns = best_wave_timing.and_then(|timing| timing.flex_lines_ns).unwrap_or(f64::NAN);
    let wave_flex_cross_ns = best_wave_timing.and_then(|timing| timing.flex_cross_ns).unwrap_or(f64::NAN);
    let wave_flex_align_ns = best_wave_timing.and_then(|timing| timing.flex_align_ns).unwrap_or(f64::NAN);
    let wave_flex_ns = best_wave_timing.and_then(|timing| timing.flex_ns).unwrap_or(f64::NAN);
    let wave_maximise_ns = best_wave_timing.and_then(|timing| timing.grid_maximise_ns).unwrap_or(f64::NAN);
    let wave_grid_ns = best_wave_timing.and_then(|timing| timing.grid_ns).unwrap_or(f64::NAN);
    let wave_stretch_ns = best_wave_timing.and_then(|timing| timing.grid_stretch_ns).unwrap_or(f64::NAN);
    let wave_align_ns = best_wave_timing.and_then(|timing| timing.grid_align_ns).unwrap_or(f64::NAN);

    println!("prepared core comparison (best of {iterations}, single submission per run):");
    println!("  stock CPU total        {:>9.3} ms", stock_time.as_secs_f64() * 1e3);
    println!(
        "  isolated GPU wall      {:>9.3} ms (flex base {:.3} ms, flex lines {:.3} ms, flex cross {:.3} ms, flex align {:.3} ms, flex {:.3} ms, maximize {:.3} ms, grid {:.3} ms, stretch {:.3} ms, align {:.3} ms)",
        isolated_wall.as_secs_f64() * 1e3,
        best_flex_base_wall.as_secs_f64() * 1e3,
        best_flex_lines_wall.as_secs_f64() * 1e3,
        best_flex_cross_wall.as_secs_f64() * 1e3,
        best_flex_align_wall.as_secs_f64() * 1e3,
        best_flex_wall.as_secs_f64() * 1e3,
        best_maximise_wall.as_secs_f64() * 1e3,
        best_grid_wall.as_secs_f64() * 1e3,
        best_stretch_wall.as_secs_f64() * 1e3,
        best_align_wall.as_secs_f64() * 1e3,
    );
    println!(
        "  mixed wave wall        {:>9.3} ms ({:.2}x vs stock, {:.2}x vs isolated wall)",
        wave_wall.as_secs_f64() * 1e3,
        stock_time.as_secs_f64() / wave_wall.as_secs_f64(),
        isolated_wall.as_secs_f64() / wave_wall.as_secs_f64(),
    );
    println!(
        "  mixed wave compute     flex base {:.1} us, flex lines {:.1} us, flex cross {:.1} us, flex align {:.1} us, flex {:.1} us, maximize {:.1} us, grid {:.1} us, stretch {:.1} us, align {:.1} us, total {:.1} us",
        wave_flex_base_ns / 1e3,
        wave_flex_lines_ns / 1e3,
        wave_flex_cross_ns / 1e3,
        wave_flex_align_ns / 1e3,
        wave_flex_ns / 1e3,
        wave_maximise_ns / 1e3,
        wave_grid_ns / 1e3,
        wave_stretch_ns / 1e3,
        wave_align_ns / 1e3,
        wave_compute / 1e3,
    );
    println!(
        "  isolated compute       flex base {:.1} us, flex lines {:.1} us, flex cross {:.1} us, flex align {:.1} us, flex {:.1} us, maximize {:.1} us, grid {:.1} us, stretch {:.1} us, align {:.1} us, total {:.1} us ({:.2}x wave/isolated)",
        best_flex_base_ns / 1e3,
        best_flex_lines_ns / 1e3,
        best_flex_cross_ns / 1e3,
        best_flex_align_ns / 1e3,
        best_flex_ns / 1e3,
        best_maximise_ns / 1e3,
        best_grid_ns / 1e3,
        best_stretch_ns / 1e3,
        best_align_ns / 1e3,
        isolated_compute / 1e3,
        wave_compute / isolated_compute,
    );
    println!(
        "  transfer+dispatch wall wave {:.1} us, isolated {:.1} us",
        (wave_wall.as_secs_f64() * 1e9 - wave_compute) / 1e3,
        (isolated_wall.as_secs_f64() * 1e9 - isolated_compute) / 1e3,
    );
}
