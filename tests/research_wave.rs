#![cfg(all(feature = "research-flex-gpu", feature = "research-grid-fr-gpu", feature = "research-grid-maximise-gpu"))]

use taffy::compute::flex_research::{
    solve_line_stock, start_capture as start_flex_capture, stop_capture as stop_flex_capture,
};
use taffy::compute::grid_fr_research::{
    solve_axis_stock, start_capture as start_grid_capture, stop_capture as stop_grid_capture,
};
use taffy::compute::grid_maximise_research::{
    solve_axis_stock as solve_maximise_stock, start_capture as start_maximise_capture,
    stop_capture as stop_maximise_capture,
};
use taffy::compute::grid_stretch_research::{
    solve_axis_stock as solve_stretch_stock, start_capture as start_stretch_capture,
    stop_capture as stop_stretch_capture,
};
use taffy::compute::research_wave_gpu::MixedWaveSolver;
use taffy::prelude::*;

fn assert_close(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!((a - e).abs() <= 0.1, "{context}: track {index}: {a} vs {e}");
    }
}

#[test]
fn mixed_wave_matches_stock_on_captured_flex_and_grid_inputs() {
    let solver = match MixedWaveSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping mixed wave GPU test: {error}");
            return;
        }
    };

    start_flex_capture();
    start_grid_capture();
    start_maximise_capture();
    start_stretch_capture();
    let mut trees = Vec::new();
    for _ in 0..8 {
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
                    grid_template_columns: vec![fr(1.0), fr(2.0)],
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
    assert!(!flex_inputs.is_empty(), "captured workload should include flex lines");
    assert!(!grid_inputs.is_empty(), "captured workload should include grid axes");
    assert!(!maximise_inputs.is_empty(), "captured workload should include maximize-tracks axes");
    assert!(!stretch_inputs.is_empty(), "captured workload should include stretch-auto-tracks axes");

    let (flex_outputs, grid_outputs, maximise_outputs, stretch_outputs, timing) =
        solver.solve_wave_with_stretch_timed(&flex_inputs, &grid_inputs, &maximise_inputs, &stretch_inputs);
    assert_eq!(flex_outputs.len(), flex_inputs.len());
    assert_eq!(grid_outputs.len(), grid_inputs.len());
    assert_eq!(maximise_outputs.len(), maximise_inputs.len());
    assert_eq!(stretch_outputs.len(), stretch_inputs.len());
    for (index, (input, output)) in flex_inputs.iter().zip(flex_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_line_stock(input);
            let actual_flat: Vec<f32> =
                actual.iter().flat_map(|item| [item.target_main, item.outer_target_main]).collect();
            let expected_flat: Vec<f32> =
                expected.iter().flat_map(|item| [item.target_main, item.outer_target_main]).collect();
            assert_close(&actual_flat, &expected_flat, &format!("wave flex line {index}"));
        }
    }
    for (index, (input, output)) in grid_inputs.iter().zip(grid_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_axis_stock(input);
            assert_close(actual, &expected, &format!("wave grid axis {index}"));
        }
    }
    for (index, (input, output)) in maximise_inputs.iter().zip(maximise_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_maximise_stock(input);
            assert_close(actual, &expected, &format!("wave maximize axis {index}"));
        }
    }
    for (index, (input, output)) in stretch_inputs.iter().zip(stretch_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_stretch_stock(input);
            assert_close(actual, &expected, &format!("wave stretch axis {index}"));
        }
    }
    if let Some(timing) = timing {
        assert!(timing.flex_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_maximise_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_stretch_ns.unwrap_or(0.0) >= 0.0);
    }
}
