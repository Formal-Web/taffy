//! Mixed four-stage GPU wave benchmark over a shared storage-buffer arena.
//!
//! Captures flex lines, grid maximize-tracks axes, grid flexible-track axes and
//! grid stretch-auto-tracks axes from the same Taffy layout passes (flex
//! children sized inside grid containers), then compares:
//! - stock CPU stage work,
//! - isolated GPU flex, maximize, grid and stretch submissions,
//! - one mixed submission over the shared arena with flex, maximize, grid then
//!   stretch waves.
//!
//! Run with:
//!   cargo run --release \
//!     --features research-flex-gpu,research-grid-fr-gpu,research-grid-maximise-gpu,research-grid-stretch-gpu \
//!     --example mixed_wave_bench

use std::hint::black_box;
use std::time::{Duration, Instant};
use taffy::compute::flex_research::{
    PreparedFlexBatch, solve_line_stock, start_capture as start_flex_capture, stop_capture as stop_flex_capture,
};
use taffy::compute::flex_research_gpu::GpuFlexSolver;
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
) {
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
    let flex_inputs = stop_flex_capture();
    let grid_inputs = stop_grid_capture();
    let maximise_inputs = stop_maximise_capture();
    let stretch_inputs = stop_stretch_capture();
    let _ = trees;
    (flex_inputs, grid_inputs, maximise_inputs, stretch_inputs)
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
    iterations: usize,
) -> Duration {
    let mut flex_batch = PreparedFlexBatch::new(flex_inputs);
    let mut grid_batch = PreparedGridBatch::new(grid_inputs);
    let mut maximise_batch = PreparedGridMaximiseBatch::new(maximise_inputs);
    let mut stretch_batch = PreparedGridStretchBatch::new(stretch_inputs);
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
        flex_batch.reset();
        grid_batch.reset();
        maximise_batch.reset();
        stretch_batch.reset();
        let start = Instant::now();
        flex_batch.solve_stock();
        maximise_batch.solve_stock();
        grid_batch.solve_stock();
        stretch_batch.solve_stock();
        let elapsed = start.elapsed();
        black_box(&flex_batch);
        black_box(&grid_batch);
        black_box(&maximise_batch);
        black_box(&stretch_batch);
        best = best.min(elapsed);
    }
    best
}

fn main() {
    let (flex_inputs, grid_inputs, maximise_inputs, stretch_inputs) = capture_mixed_workload();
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
    println!(
        "captured mixed workload: {} flex lines ({} supported), {} grid axes ({} supported), {} maximize axes ({} supported), {} stretch axes ({} supported)",
        flex_inputs.len(),
        flex_supported,
        grid_inputs.len(),
        grid_supported,
        maximise_inputs.len(),
        maximise_supported,
        stretch_inputs.len(),
        stretch_supported,
    );

    let wave_solver = MixedWaveSolver::new().expect("mixed wave GPU device");
    let (wave_flex, wave_grid, wave_maximise, wave_stretch, wave_timing) =
        wave_solver.solve_wave_with_stretch_timed(&flex_inputs, &grid_inputs, &maximise_inputs, &stretch_inputs);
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
    black_box(wave_timing);

    let iterations = 5;
    let stock_time = measure_stock(&flex_inputs, &grid_inputs, &maximise_inputs, &stretch_inputs, iterations);

    let mut best_wave_wall = Duration::MAX;
    let mut best_wave_timing = None;
    for _ in 0..iterations {
        let start = Instant::now();
        let (_, _, _, _, timing) =
            wave_solver.solve_wave_with_stretch_timed(&flex_inputs, &grid_inputs, &maximise_inputs, &stretch_inputs);
        let elapsed = start.elapsed();
        if elapsed < best_wave_wall {
            best_wave_wall = elapsed;
            best_wave_timing = timing;
        }
    }

    let flex_solver = GpuFlexSolver::new().expect("flex GPU device");
    let grid_solver = GpuGridFrSolver::new().expect("grid GPU device");
    let maximise_solver = GpuGridMaximiseSolver::new().expect("maximize GPU device");
    let stretch_solver = GpuGridStretchSolver::new().expect("stretch GPU device");
    let mut best_flex_wall = Duration::MAX;
    let mut best_flex_ns = f64::INFINITY;
    let mut best_grid_wall = Duration::MAX;
    let mut best_grid_ns = f64::INFINITY;
    let mut best_maximise_wall = Duration::MAX;
    let mut best_maximise_ns = f64::INFINITY;
    let mut best_stretch_wall = Duration::MAX;
    let mut best_stretch_ns = f64::INFINITY;
    for _ in 0..iterations {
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
    }

    let isolated_wall = best_flex_wall + best_grid_wall + best_maximise_wall + best_stretch_wall;
    let wave_wall = best_wave_wall;
    let isolated_compute = best_flex_ns + best_grid_ns + best_maximise_ns + best_stretch_ns;
    let wave_compute = best_wave_timing
        .map(|timing| {
            timing.flex_ns.unwrap_or(0.0)
                + timing.grid_maximise_ns.unwrap_or(0.0)
                + timing.grid_ns.unwrap_or(0.0)
                + timing.grid_stretch_ns.unwrap_or(0.0)
        })
        .unwrap_or(f64::NAN);
    let wave_flex_ns = best_wave_timing.and_then(|timing| timing.flex_ns).unwrap_or(f64::NAN);
    let wave_maximise_ns = best_wave_timing.and_then(|timing| timing.grid_maximise_ns).unwrap_or(f64::NAN);
    let wave_grid_ns = best_wave_timing.and_then(|timing| timing.grid_ns).unwrap_or(f64::NAN);
    let wave_stretch_ns = best_wave_timing.and_then(|timing| timing.grid_stretch_ns).unwrap_or(f64::NAN);

    println!("prepared core comparison (best of {iterations}, single submission per run):");
    println!("  stock CPU total        {:>9.3} ms", stock_time.as_secs_f64() * 1e3);
    println!(
        "  isolated GPU wall      {:>9.3} ms (flex {:.3} ms, maximize {:.3} ms, grid {:.3} ms, stretch {:.3} ms)",
        isolated_wall.as_secs_f64() * 1e3,
        best_flex_wall.as_secs_f64() * 1e3,
        best_maximise_wall.as_secs_f64() * 1e3,
        best_grid_wall.as_secs_f64() * 1e3,
        best_stretch_wall.as_secs_f64() * 1e3,
    );
    println!(
        "  mixed wave wall        {:>9.3} ms ({:.2}x vs stock, {:.2}x vs isolated wall)",
        wave_wall.as_secs_f64() * 1e3,
        stock_time.as_secs_f64() / wave_wall.as_secs_f64(),
        isolated_wall.as_secs_f64() / wave_wall.as_secs_f64(),
    );
    println!(
        "  mixed wave compute     flex {:.1} us, maximize {:.1} us, grid {:.1} us, stretch {:.1} us, total {:.1} us",
        wave_flex_ns / 1e3,
        wave_maximise_ns / 1e3,
        wave_grid_ns / 1e3,
        wave_stretch_ns / 1e3,
        wave_compute / 1e3,
    );
    println!(
        "  isolated compute       flex {:.1} us, maximize {:.1} us, grid {:.1} us, stretch {:.1} us, total {:.1} us ({:.2}x wave/isolated)",
        best_flex_ns / 1e3,
        best_maximise_ns / 1e3,
        best_grid_ns / 1e3,
        best_stretch_ns / 1e3,
        isolated_compute / 1e3,
        wave_compute / isolated_compute,
    );
    println!(
        "  transfer+dispatch wall wave {:.1} us, isolated {:.1} us",
        (wave_wall.as_secs_f64() * 1e9 - wave_compute) / 1e3,
        (isolated_wall.as_secs_f64() * 1e9 - isolated_compute) / 1e3,
    );
}
