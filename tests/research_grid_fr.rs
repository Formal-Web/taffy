#![cfg(feature = "research-grid-fr")]

use taffy::compute::grid_fr_research::{
    GridFrAxisInput, GridFrTrackInput, PreparedGridBatch, research_supported, solve_axis_dispatch, solve_axis_research,
    solve_axis_research_within_unit_parallel, solve_axis_stock, solve_batch_dispatch, solve_batch_dispatch_parallel,
    solve_batch_stock, start_capture, stop_capture,
};
use taffy::prelude::*;

const ABS_TOLERANCE: f32 = 0.1;

fn assert_output_close(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: track count");
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - expected).abs() <= ABS_TOLERANCE,
            "{context}: track {index}: actual {actual}, expected {expected} (diff {}, tolerance {ABS_TOLERANCE})",
            (actual - expected).abs(),
        );
    }
}

fn assert_dispatch_matches_stock(input: &GridFrAxisInput, context: &str) {
    let stock = solve_axis_stock(input);
    let dispatch = solve_axis_dispatch(input);
    assert_output_close(&dispatch, &stock, &format!("{context} input={input:?}"));
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)
    }
    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + self.unit() * (high - low)
    }
    fn below(&mut self, limit: usize) -> usize {
        (self.next_u64() % (limit as u64)) as usize
    }
}

fn track_in_domain(base: f32, factor: Option<f32>) -> GridFrTrackInput {
    GridFrTrackInput { base_size: base, flex_factor: factor }
}

fn line_in_domain(track_count: usize, rng: &mut Rng) -> GridFrAxisInput {
    let tracks: Vec<_> = (0..track_count)
        .map(|_| {
            let base = rng.range(0.0, 120.0);
            let flex = if rng.below(3) == 0 { None } else { Some(1.0 + rng.below(4) as f32 + rng.range(0.0, 0.5)) };
            track_in_domain(base, flex)
        })
        .collect();
    let used: f32 = tracks.iter().map(|track| track.base_size).sum();
    GridFrAxisInput { available_space: used + rng.range(-50.0, 600.0), tracks }
}

#[test]
fn exhaustive_sweep_matches_stock_over_tla_domain() {
    const FACTORS: [f32; 3] = [1.0, 2.0, 3.0];
    const BASES: [f32; 2] = [0.0, 2.0];
    const WIDTHS: [f32; 3] = [1.0, 3.0, 7.0];
    const U: f32 = 2520.0;

    let mut track_types = Vec::new();
    for base in BASES {
        track_types.push(track_in_domain(base * U, None));
        for factor in FACTORS {
            track_types.push(track_in_domain(base * U, Some(factor)));
        }
    }

    let mut checked = 0usize;
    let mut max_diff = 0.0f32;
    for left in &track_types {
        for right in &track_types {
            for width in WIDTHS {
                let input = GridFrAxisInput { available_space: width * U, tracks: vec![*left, *right] };
                assert!(research_supported(&input), "exact domain input not supported: {input:?}");
                let stock = solve_axis_stock(&input);
                let candidate = solve_axis_research(&input).expect("exact domain input must use candidate");
                for (a, e) in candidate.iter().zip(stock.iter()) {
                    max_diff = max_diff.max((a - e).abs());
                }
                assert_output_close(&candidate, &stock, "exact TLA+ domain");
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
    eprintln!("exact-domain axes checked: {checked}, max diff: {max_diff}");
}

#[test]
fn random_f32_differential_on_domain_and_general_inputs() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported_checked = 0usize;
    let mut fallback_checked = 0usize;

    for track_count in 1..=12 {
        for _ in 0..200 {
            let input = line_in_domain(track_count, &mut rng);
            assert!(research_supported(&input));
            assert!(solve_axis_research(&input).is_some());
            assert_dispatch_matches_stock(&input, "random domain input");
            supported_checked += 1;
        }
    }

    for _ in 0..5000 {
        let track_count = 1 + rng.below(12);
        let tracks: Vec<_> = (0..track_count)
            .map(|_| {
                let base = rng.range(0.0, 300.0);
                let flex = if rng.below(3) == 0 {
                    None
                } else {
                    let factor = if rng.below(4) == 0 { rng.range(0.0, 1.0) } else { rng.range(1.0, 4.0) };
                    Some(factor)
                };
                track_in_domain(base, flex)
            })
            .collect();
        let input = GridFrAxisInput { available_space: rng.range(-100.0, 1200.0), tracks };
        if solve_axis_research(&input).is_some() {
            supported_checked += 1;
        } else {
            fallback_checked += 1;
        }
        assert_eq!(research_supported(&input), solve_axis_research(&input).is_some());
        assert_dispatch_matches_stock(&input, "random general input");
    }

    // Explicitly exercise unsupported boundaries.
    let huge_flex = GridFrAxisInput {
        available_space: 300.0,
        tracks: vec![track_in_domain(0.0, Some(1.0e8)), track_in_domain(0.0, Some(1.0))],
    };
    assert!(!research_supported(&huge_flex));
    assert!(solve_axis_research(&huge_flex).is_none());
    let empty = GridFrAxisInput { available_space: 300.0, tracks: Vec::new() };
    assert!(!research_supported(&empty));
    let negative_base = GridFrAxisInput { available_space: 300.0, tracks: vec![track_in_domain(-1.0, Some(1.0))] };
    assert!(!research_supported(&negative_base));
    let infinite_space =
        GridFrAxisInput { available_space: f32::INFINITY, tracks: vec![track_in_domain(0.0, Some(1.0))] };
    assert!(!research_supported(&infinite_space));

    assert!(supported_checked > 0);
    assert!(fallback_checked > 0 || supported_checked > 0);
}

#[test]
fn fallback_inputs_use_stock_exactly() {
    let cases = [
        GridFrAxisInput { available_space: 100.0, tracks: Vec::new() },
        GridFrAxisInput { available_space: 100.0, tracks: vec![track_in_domain(10.0, Some(f32::NAN))] },
        GridFrAxisInput { available_space: 100.0, tracks: vec![track_in_domain(f32::INFINITY, None)] },
        GridFrAxisInput {
            available_space: 100.0,
            tracks: vec![track_in_domain(0.0, Some(1.0e8)), track_in_domain(0.0, Some(1.0))],
        },
        GridFrAxisInput { available_space: f32::INFINITY, tracks: vec![track_in_domain(0.0, Some(1.0))] },
    ];
    for (index, input) in cases.iter().enumerate() {
        assert!(!research_supported(input), "case {index} should fall back");
        assert!(solve_axis_research(input).is_none(), "case {index} should fall back");
        let dispatch = solve_axis_dispatch(input);
        let stock = solve_axis_stock(input);
        assert_eq!(dispatch.len(), stock.len(), "case {index}");
        for (actual, expected) in dispatch.iter().zip(stock.iter()) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "case {index}");
        }
    }
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..64).map(|index| line_in_domain(1 + (index % 8), &mut rng)).collect();
    let stock = solve_batch_stock(&inputs);
    let sequential = solve_batch_dispatch(&inputs);
    let parallel = solve_batch_dispatch_parallel(&inputs, 4);
    assert_eq!(sequential.len(), stock.len());
    assert_eq!(parallel.len(), stock.len());
    for (index, expected) in stock.iter().enumerate() {
        assert_output_close(&sequential[index], expected, "sequential batch");
        assert_output_close(&parallel[index], expected, "parallel batch");
    }
}

#[test]
fn prepared_batch_core_matches_public_solutions_and_resets() {
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let inputs: Vec<_> = (0..32).map(|index| line_in_domain(1 + index % 12, &mut rng)).collect();
    let stock_expected: Vec<_> = inputs.iter().map(solve_axis_stock).collect();
    let research_expected: Vec<_> = inputs.iter().map(solve_axis_dispatch).collect();

    let mut prepared = PreparedGridBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert_eq!(prepared.supported_count(), inputs.iter().filter(|line| research_supported(line)).count());

    prepared.reset();
    prepared.solve_stock();
    for (actual, expected) in prepared.outputs().iter().zip(stock_expected.iter()) {
        assert_output_close(actual, expected, "prepared stock core");
    }

    for _ in 0..2 {
        prepared.reset();
        prepared.solve_research();
        for (actual, expected) in prepared.outputs().iter().zip(research_expected.iter()) {
            assert_output_close(actual, expected, "prepared research core");
        }
    }
}

#[test]
fn captures_real_taffy_axes_and_dispatch_matches_stock() {
    let mut tree: TaffyTree<()> = TaffyTree::new();
    let children: Vec<_> = (0..4)
        .map(|index| {
            tree.new_leaf(Style {
                grid_column: Line { start: GridPlacement::Auto, end: GridPlacement::Auto },
                size: Size { width: length(if index == 0 { 80.0 } else { 20.0 }), height: length(30.0) },
                ..Default::default()
            })
            .unwrap()
        })
        .collect();
    let root = tree
        .new_with_children(
            Style {
                display: Display::Grid,
                grid_template_columns: vec![fr(1.0), fr(2.0), length(40.0)],
                size: Size { width: length(500.0), height: auto() },
                ..Default::default()
            },
            &children,
        )
        .unwrap();

    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should call expand_flexible_tracks");
    let supported = captured.iter().filter(|axis| research_supported(axis)).count();
    assert!(supported > 0, "captured standard grid axis should be supported");
    for input in &captured {
        assert_dispatch_matches_stock(input, "captured grid axis");
    }
}

#[cfg(feature = "research-grid-fr-gpu")]
#[test]
fn gpu_batch_matches_stock_on_supported_axes() {
    use taffy::compute::grid_fr_research_gpu::{GpuGridFrKernel, GpuGridFrSolver};

    let solver = match GpuGridFrSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> = (0..64).map(|index| line_in_domain(1 + (index % 8), &mut rng)).collect();
    inputs.push(GridFrAxisInput { available_space: 100.0, tracks: Vec::new() });
    let outputs = solver.solve_batch(&inputs);
    assert_eq!(outputs.len(), inputs.len());
    for (index, (input, output)) in inputs.iter().zip(outputs.iter()).enumerate() {
        if research_supported(input) {
            let actual = output.as_ref().unwrap_or_else(|| panic!("axis {index} should have GPU output"));
            let expected = solve_axis_stock(input);
            assert_output_close(actual, &expected, &format!("GPU axis {index}"));
        } else {
            assert!(output.is_none(), "unsupported axis {index} should return None");
        }
    }

    // Exercise the workgroup-per-axis kernel over every track count from 1 to 128.
    let workgroup_inputs: Vec<_> = (1..=128).map(|track_count| line_in_domain(track_count, &mut rng)).collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuGridFrKernel::WorkgroupPerAxis);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output
            .as_ref()
            .unwrap_or_else(|| panic!("workgroup axis {index} ({} tracks) should have GPU output", input.tracks.len()));
        let expected = solve_axis_stock(input);
        assert_output_close(actual, &expected, &format!("GPU workgroup axis {index} ({} tracks)", input.tracks.len()));
    }

    // Explicit serial/workgroup kernels and Auto dispatch on a larger axis.
    let serial_inputs = vec![line_in_domain(4, &mut rng), line_in_domain(100, &mut rng), line_in_domain(200, &mut rng)];
    for kernel in [GpuGridFrKernel::Auto, GpuGridFrKernel::SerialPerAxis, GpuGridFrKernel::WorkgroupPerAxis] {
        let outputs = solver.solve_batch_timed_with_kernel(&serial_inputs, kernel).0;
        for (index, input) in serial_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported axis should have GPU output");
            let expected = solve_axis_stock(input);
            assert_output_close(actual, &expected, &format!("GPU kernel {kernel:?} axis {index}"));
        }
    }
}

#[test]
fn within_unit_parallel_sweep_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_8765_4321);
    for track_count in [1usize, 3, 4, 16, 64, 100] {
        let input = line_in_domain(track_count, &mut rng);
        let expected = solve_axis_stock(&input);
        for threads in [1usize, 2, 4] {
            let actual = solve_axis_research_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-axis worker");
            assert_output_close(&actual, &expected, &format!("within-axis {threads} threads ({track_count} tracks)"));
        }
    }
    for _ in 0..50 {
        let track_count = 1 + rng.below(120);
        let input = line_in_domain(track_count, &mut rng);
        let expected = solve_axis_stock(&input);
        for threads in [2usize, 4] {
            let actual = solve_axis_research_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-axis worker");
            assert_output_close(&actual, &expected, "random within-axis parallel");
        }
    }
}
