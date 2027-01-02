#![cfg(feature = "research-grid-stretch")]

use taffy::compute::grid_stretch_research::{
    GridStretchAxisInput, GridStretchTrackInput, PreparedGridStretchBatch, research_supported, solve_axis_dispatch,
    solve_axis_research, solve_axis_research_within_unit_parallel, solve_axis_stock, solve_batch_dispatch,
    solve_batch_dispatch_parallel, solve_batch_stock, start_capture, stop_capture,
};
use taffy::prelude::*;
use taffy::style::AvailableSpace;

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

fn assert_dispatch_matches_stock(input: &GridStretchAxisInput, context: &str) {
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

fn track_in_domain(base: f32, is_auto: bool) -> GridStretchTrackInput {
    GridStretchTrackInput { base_size: base, is_auto }
}

fn axis_in_domain(track_count: usize, rng: &mut Rng) -> GridStretchAxisInput {
    let tracks: Vec<_> = (0..track_count)
        .map(|_| {
            let base = rng.range(0.0, 120.0);
            track_in_domain(base, rng.below(3) != 0)
        })
        .collect();
    let used: f32 = tracks.iter().map(|track| track.base_size).sum();
    let (available_space, min_size) = if rng.below(2) == 0 {
        (AvailableSpace::Definite(used + rng.range(-50.0, 600.0)), None)
    } else {
        let constraint = if rng.below(2) == 0 { AvailableSpace::MinContent } else { AvailableSpace::MaxContent };
        (constraint, Some(used + rng.range(-50.0, 600.0)))
    };
    GridStretchAxisInput { available_space, min_size, tracks }
}

#[test]
fn exhaustive_refinement_matches_stock_over_tla_domain() {
    const BASES: [f32; 2] = [0.0, 2.0];
    const SPACES: [f32; 2] = [1.0, 3.0];
    const MIN_SIZES: [Option<f32>; 3] = [None, Some(1.0), Some(3.0)];
    const U: f32 = 2520.0;

    let mut track_types = Vec::new();
    for base in BASES {
        for is_auto in [false, true] {
            track_types.push(track_in_domain(base * U, is_auto));
        }
    }

    let mut checked = 0usize;
    let mut supported_checked = 0usize;
    let mut max_diff = 0.0f32;
    for first in &track_types {
        for second in &track_types {
            for third in &track_types {
                let tracks = vec![*first, *second, *third];
                for space in SPACES {
                    let input = GridStretchAxisInput {
                        available_space: AvailableSpace::Definite(space * U),
                        min_size: None,
                        tracks: tracks.clone(),
                    };
                    assert!(research_supported(&input), "definite exact domain input not supported: {input:?}");
                    let stock = solve_axis_stock(&input);
                    let candidate =
                        solve_axis_research(&input).expect("definite exact domain input must use candidate");
                    for (a, e) in candidate.iter().zip(stock.iter()) {
                        max_diff = max_diff.max((a - e).abs());
                    }
                    assert_output_close(&candidate, &stock, "definite exact TLA+ domain");
                    checked += 1;
                    supported_checked += 1;
                }
                for min_size in MIN_SIZES {
                    for available_space in [AvailableSpace::MinContent, AvailableSpace::MaxContent] {
                        let input = GridStretchAxisInput {
                            available_space,
                            min_size: min_size.map(|value| value * U),
                            tracks: tracks.clone(),
                        };
                        assert_eq!(research_supported(&input), min_size.is_some());
                        if let Some(candidate) = solve_axis_research(&input) {
                            let stock = solve_axis_stock(&input);
                            for (a, e) in candidate.iter().zip(stock.iter()) {
                                max_diff = max_diff.max((a - e).abs());
                            }
                            assert_output_close(&candidate, &stock, "indefinite exact TLA+ domain");
                            supported_checked += 1;
                        }
                        assert_dispatch_matches_stock(&input, "indefinite exact TLA+ domain");
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 0);
    eprintln!("exact-domain axes checked: {checked} ({supported_checked} supported), max diff: {max_diff}");
}

#[test]
fn random_f32_differential_on_domain_and_general_inputs() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported_checked = 0usize;
    let mut fallback_checked = 0usize;

    for track_count in 1..=12 {
        for _ in 0..200 {
            let input = axis_in_domain(track_count, &mut rng);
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
                let base = rng.range(-20.0, 300.0);
                let is_auto = rng.below(3) != 0;
                track_in_domain(base, is_auto)
            })
            .collect();
        let available_space = match rng.below(10) {
            0 => AvailableSpace::MinContent,
            1 => AvailableSpace::MaxContent,
            _ => AvailableSpace::Definite(rng.range(-100.0, 1200.0)),
        };
        let min_size = match rng.below(4) {
            0 => None,
            1 => Some(rng.range(-100.0, 1200.0)),
            _ => Some(rng.range(0.0, 1200.0)),
        };
        let input = GridStretchAxisInput { available_space, min_size, tracks };
        if solve_axis_research(&input).is_some() {
            supported_checked += 1;
        } else {
            fallback_checked += 1;
        }
        assert_eq!(research_supported(&input), solve_axis_research(&input).is_some());
        assert_dispatch_matches_stock(&input, "random general input");
    }

    // Explicitly exercise unsupported boundaries.
    let empty =
        GridStretchAxisInput { available_space: AvailableSpace::Definite(300.0), min_size: None, tracks: Vec::new() };
    assert!(!research_supported(&empty));
    assert!(solve_axis_research(&empty).is_none());
    let indefinite_no_min = GridStretchAxisInput {
        available_space: AvailableSpace::MaxContent,
        min_size: None,
        tracks: vec![track_in_domain(0.0, true)],
    };
    assert!(!research_supported(&indefinite_no_min));
    let negative_base = GridStretchAxisInput {
        available_space: AvailableSpace::Definite(300.0),
        min_size: None,
        tracks: vec![track_in_domain(-1.0, true)],
    };
    assert!(!research_supported(&negative_base));
    let infinite_space = GridStretchAxisInput {
        available_space: AvailableSpace::Definite(f32::INFINITY),
        min_size: None,
        tracks: vec![track_in_domain(0.0, true)],
    };
    assert!(!research_supported(&infinite_space));
    let infinite_min = GridStretchAxisInput {
        available_space: AvailableSpace::MinContent,
        min_size: Some(f32::INFINITY),
        tracks: vec![track_in_domain(0.0, true)],
    };
    assert!(!research_supported(&infinite_min));

    assert!(supported_checked > 0);
    assert!(fallback_checked > 0);
}

#[test]
fn fallback_inputs_use_stock_exactly() {
    let cases = [
        GridStretchAxisInput { available_space: AvailableSpace::Definite(100.0), min_size: None, tracks: Vec::new() },
        GridStretchAxisInput {
            available_space: AvailableSpace::MinContent,
            min_size: None,
            tracks: vec![track_in_domain(10.0, true)],
        },
        GridStretchAxisInput {
            available_space: AvailableSpace::MaxContent,
            min_size: None,
            tracks: vec![track_in_domain(10.0, true)],
        },
        GridStretchAxisInput {
            available_space: AvailableSpace::Definite(f32::INFINITY),
            min_size: None,
            tracks: vec![track_in_domain(0.0, true)],
        },
        GridStretchAxisInput {
            available_space: AvailableSpace::MaxContent,
            min_size: Some(f32::INFINITY),
            tracks: vec![track_in_domain(0.0, true)],
        },
        GridStretchAxisInput {
            available_space: AvailableSpace::Definite(100.0),
            min_size: Some(f32::NAN),
            tracks: vec![track_in_domain(0.0, true)],
        },
        GridStretchAxisInput {
            available_space: AvailableSpace::Definite(100.0),
            min_size: None,
            tracks: vec![track_in_domain(f32::INFINITY, true)],
        },
    ];
    for (index, input) in cases.iter().enumerate() {
        assert!(!research_supported(input), "case {index} should fall back");
        assert!(solve_axis_research(input).is_none(), "case {index} should fall back");
        let stock = solve_axis_stock(input);
        let dispatch = solve_axis_dispatch(input);
        assert_eq!(dispatch.len(), stock.len(), "case {index}");
        for (a, e) in dispatch.iter().zip(stock.iter()) {
            assert_eq!(a.to_bits(), e.to_bits(), "case {index}");
        }
    }
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..64).map(|index| axis_in_domain(1 + (index % 8), &mut rng)).collect();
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
    let inputs: Vec<_> = (0..32).map(|index| axis_in_domain(1 + index % 12, &mut rng)).collect();
    let stock_expected: Vec<_> = inputs.iter().map(solve_axis_stock).collect();
    let research_expected: Vec<_> = inputs.iter().map(solve_axis_dispatch).collect();

    let mut prepared = PreparedGridStretchBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert_eq!(prepared.supported_count(), inputs.iter().filter(|axis| research_supported(axis)).count());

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
                grid_template_columns: vec![auto(), length(40.0), auto()],
                grid_template_rows: vec![auto(), length(25.0)],
                size: Size { width: length(500.0), height: length(120.0) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();

    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should call stretch_auto_tracks");
    let supported = captured.iter().filter(|axis| research_supported(axis)).count();
    assert!(supported > 0, "captured definite grid axes should be supported");
    for input in &captured {
        assert_dispatch_matches_stock(input, "captured grid axis");
    }
}

#[test]
fn within_unit_parallel_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_8765_4321);
    for track_count in [1usize, 3, 4, 16, 64, 100] {
        let input = axis_in_domain(track_count, &mut rng);
        let expected = solve_axis_stock(&input);
        for threads in [1usize, 2, 4] {
            let actual = solve_axis_research_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-axis worker");
            assert_output_close(&actual, &expected, &format!("within-axis {threads} threads ({track_count} tracks)"));
        }
    }
    for _ in 0..50 {
        let track_count = 1 + rng.below(120);
        let input = axis_in_domain(track_count, &mut rng);
        let expected = solve_axis_stock(&input);
        for threads in [2usize, 4] {
            let actual = solve_axis_research_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-axis worker");
            assert_output_close(&actual, &expected, "random within-axis parallel");
        }
    }
}

#[cfg(feature = "research-grid-stretch-gpu")]
#[test]
fn gpu_batch_matches_stock_on_supported_axes() {
    use taffy::compute::grid_stretch_research_gpu::{GpuGridStretchKernel, GpuGridStretchSolver};

    let solver = match GpuGridStretchSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> = (0..64).map(|index| axis_in_domain(1 + (index % 8), &mut rng)).collect();
    inputs.push(GridStretchAxisInput {
        available_space: AvailableSpace::MinContent,
        min_size: None,
        tracks: Vec::new(),
    });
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
    let workgroup_inputs: Vec<_> = (1..=128).map(|track_count| axis_in_domain(track_count, &mut rng)).collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuGridStretchKernel::WorkgroupPerAxis);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output
            .as_ref()
            .unwrap_or_else(|| panic!("workgroup axis {index} ({} tracks) should have GPU output", input.tracks.len()));
        let expected = solve_axis_stock(input);
        assert_output_close(actual, &expected, &format!("GPU workgroup axis {index} ({} tracks)", input.tracks.len()));
    }

    // Explicit serial/workgroup kernels and Auto dispatch on shorter and longer axes.
    let mixed_inputs = vec![axis_in_domain(4, &mut rng), axis_in_domain(100, &mut rng), axis_in_domain(300, &mut rng)];
    for kernel in
        [GpuGridStretchKernel::Auto, GpuGridStretchKernel::SerialPerAxis, GpuGridStretchKernel::WorkgroupPerAxis]
    {
        let outputs = solver.solve_batch_timed_with_kernel(&mixed_inputs, kernel).0;
        for (index, input) in mixed_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported axis should have GPU output");
            let expected = solve_axis_stock(input);
            assert_output_close(actual, &expected, &format!("GPU kernel {kernel:?} axis {index}"));
        }
    }
}
