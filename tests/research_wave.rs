#![cfg(all(
    feature = "research-flex-align-gpu",
    feature = "research-flex-base-gpu",
    feature = "research-flex-cross-gpu",
    feature = "research-flex-lines-gpu",
    feature = "research-grid-align-gpu",
    feature = "research-flex-gpu",
    feature = "research-grid-fr-gpu",
    feature = "research-grid-maximise-gpu",
    feature = "research-grid-stretch-gpu"
))]

use taffy::compute::flex_align_research::{
    solve_container_stock as solve_flex_align_stock, start_capture as start_flex_align_capture,
    stop_capture as stop_flex_align_capture,
};
use taffy::compute::flex_base_research::{
    solve_container_stock as solve_flex_base_stock, start_capture as start_flex_base_capture,
    stop_capture as stop_flex_base_capture,
};
use taffy::compute::flex_cross_research::{
    solve_container_stock as solve_flex_cross_stock, start_capture as start_flex_cross_capture,
    stop_capture as stop_flex_cross_capture,
};
use taffy::compute::flex_lines_research::{
    solve_container_stock as solve_flex_lines_stock, start_capture as start_flex_lines_capture,
    stop_capture as stop_flex_lines_capture,
};
use taffy::compute::flex_research::{
    solve_line_stock, start_capture as start_flex_capture, stop_capture as stop_flex_capture,
};
use taffy::compute::grid_align_research::{
    solve_axis_stock as solve_align_stock, start_capture as start_align_capture, stop_capture as stop_align_capture,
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
    for _ in 0..8 {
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
    let flex_base_inputs = stop_flex_base_capture();
    let flex_cross_inputs = stop_flex_cross_capture();
    let flex_align_inputs = stop_flex_align_capture();
    let flex_lines_inputs = stop_flex_lines_capture();
    let align_inputs = stop_align_capture();
    let flex_inputs = stop_flex_capture();
    let grid_inputs = stop_grid_capture();
    let maximise_inputs = stop_maximise_capture();
    let stretch_inputs = stop_stretch_capture();
    assert!(!flex_base_inputs.is_empty(), "captured workload should include flex base containers");
    assert!(!flex_cross_inputs.is_empty(), "captured workload should include flex cross containers");
    assert!(!flex_align_inputs.is_empty(), "captured workload should include flex alignment containers");
    assert!(!flex_lines_inputs.is_empty(), "captured workload should include flex line containers");
    assert!(!align_inputs.is_empty(), "captured workload should include track-alignment axes");
    assert!(!flex_inputs.is_empty(), "captured workload should include flex lines");
    assert!(!grid_inputs.is_empty(), "captured workload should include grid axes");
    assert!(!maximise_inputs.is_empty(), "captured workload should include maximize-tracks axes");
    assert!(!stretch_inputs.is_empty(), "captured workload should include stretch-auto-tracks axes");

    let (
        flex_outputs,
        grid_outputs,
        maximise_outputs,
        stretch_outputs,
        flex_base_outputs,
        align_outputs,
        flex_lines_outputs,
        flex_cross_outputs,
        flex_align_outputs,
        timing,
    ) = solver.solve_wave_with_flex_align_timed(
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
    assert_eq!(align_outputs.len(), align_inputs.len());
    assert_eq!(flex_base_outputs.len(), flex_base_inputs.len());
    assert_eq!(flex_lines_outputs.len(), flex_lines_inputs.len());
    assert_eq!(flex_cross_outputs.len(), flex_cross_inputs.len());
    assert_eq!(flex_align_outputs.len(), flex_align_inputs.len());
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
    for (index, (input, output)) in flex_base_inputs.iter().zip(flex_base_outputs.iter()).enumerate() {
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
    for (index, (input, output)) in align_inputs.iter().zip(align_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_align_stock(input);
            assert_close(actual, &expected, &format!("wave align axis {index}"));
        }
    }
    for (index, (input, output)) in flex_lines_inputs.iter().zip(flex_lines_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_lines_stock(input);
            assert_eq!(*actual, expected, "wave flex lines container {index}");
        }
    }
    for (index, (input, output)) in flex_cross_inputs.iter().zip(flex_cross_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_cross_stock(input);
            assert_eq!(actual.lines.len(), expected.lines.len(), "wave flex cross container {index} line count");
            for (line_index, (a, e)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
                assert!(
                    (a.cross_size - e.cross_size).abs() <= 0.1,
                    "wave flex cross {index}/{line_index} cross size: {} vs {}",
                    a.cross_size,
                    e.cross_size
                );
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
    for (index, (input, output)) in flex_align_inputs.iter().zip(flex_align_outputs.iter()).enumerate() {
        if let Some(actual) = output {
            let expected = solve_flex_align_stock(input);
            assert_eq!(actual.lines.len(), expected.lines.len(), "wave flex align container {index} line count");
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
    if let Some(timing) = timing {
        assert!(timing.flex_lines_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.flex_cross_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.flex_align_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_align_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.flex_base_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.flex_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_maximise_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_ns.unwrap_or(0.0) >= 0.0);
        assert!(timing.grid_stretch_ns.unwrap_or(0.0) >= 0.0);
    }
}
