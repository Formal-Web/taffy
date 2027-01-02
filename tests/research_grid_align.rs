#![cfg(feature = "research-grid-align")]

use taffy::compute::grid_align_research::{
    GridAlignAxisInput, GridAlignTrackInput, PreparedGridAlignBatch, research_supported, solve_axis_dispatch,
    solve_axis_research, solve_axis_research_within_unit_parallel, solve_axis_stock, solve_batch_dispatch,
    solve_batch_dispatch_parallel, solve_batch_stock, start_capture, stop_capture,
};
use taffy::geometry::Line;
use taffy::prelude::*;
use taffy::style::AlignContent;

const ABS_TOLERANCE: f32 = 0.1;

fn assert_output_close(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: track count");
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            actual.to_bits() == expected.to_bits() || (actual - expected).abs() <= ABS_TOLERANCE,
            "{context}: track {index}: actual {actual}, expected {expected} (diff {}, tolerance {ABS_TOLERANCE})",
            (actual - expected).abs(),
        );
    }
}

fn assert_dispatch_matches_stock(input: &GridAlignAxisInput, context: &str) {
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

const ALIGNMENTS: [AlignContent; 9] = [
    AlignContent::START,
    AlignContent::END,
    AlignContent::FLEX_START,
    AlignContent::FLEX_END,
    AlignContent::CENTER,
    AlignContent::STRETCH,
    AlignContent::SPACE_BETWEEN,
    AlignContent::SPACE_AROUND,
    AlignContent::SPACE_EVENLY,
];

fn track_list(base_sizes: &[f32], collapsed: &[bool]) -> Vec<GridAlignTrackInput> {
    base_sizes
        .iter()
        .zip(collapsed.iter())
        .map(|(base_size, is_collapsed)| GridAlignTrackInput { base_size: *base_size, is_collapsed: *is_collapsed })
        .collect()
}

fn axis_in_domain(track_count: usize, rng: &mut Rng) -> GridAlignAxisInput {
    let mut tracks = Vec::with_capacity(track_count);
    for index in 0..track_count {
        let is_gutter = index % 2 == 0;
        tracks.push(GridAlignTrackInput {
            base_size: if is_gutter { rng.range(0.0, 20.0) } else { rng.range(0.0, 100.0) },
            is_collapsed: rng.below(8) == 0,
        });
    }
    let used: f32 = tracks.iter().map(|track| track.base_size).sum();
    let content = used + rng.range(-100.0, 400.0);
    let alignment = ALIGNMENTS[rng.below(ALIGNMENTS.len())];
    GridAlignAxisInput {
        content_box_size: content,
        padding: Line { start: rng.range(0.0, 30.0), end: rng.range(0.0, 30.0) },
        border: Line { start: rng.range(0.0, 10.0), end: rng.range(0.0, 10.0) },
        tracks,
        alignment,
        axis_is_reversed: rng.below(2) == 0,
    }
}

#[test]
fn exhaustive_offset_sweep_matches_stock() {
    let track_lists = [
        track_list(&[8.0, 4.0, 8.0], &[true, false, true]),
        track_list(&[0.0, 2.0, 0.0], &[true, false, true]),
        track_list(&[8.0, 4.0, 8.0, 2.0, 8.0], &[true, false, false, false, true]),
        track_list(&[0.0, 2.0, 0.0, 3.0, 0.0], &[true, false, true, false, true]),
        track_list(&[8.0, 4.0, 8.0, 2.0, 8.0], &[true, true, true, true, true]),
    ];
    let mut checked = 0usize;
    let mut max_diff = 0.0f32;
    for tracks in &track_lists {
        let used: f32 = tracks.iter().map(|track| track.base_size).sum();
        for content in [used, used - 4.0, used + 12.0, used + 40.0] {
            for alignment in ALIGNMENTS {
                for axis_is_reversed in [false, true] {
                    for (pad_start, border_start) in [(0.0, 0.0), (2.0, 1.0)] {
                        let input = GridAlignAxisInput {
                            content_box_size: content,
                            padding: Line { start: pad_start, end: 3.0 },
                            border: Line { start: border_start, end: 2.0 },
                            tracks: tracks.clone(),
                            alignment,
                            axis_is_reversed,
                        };
                        assert!(research_supported(&input), "exact input not supported: {input:?}");
                        let stock = solve_axis_stock(&input);
                        let candidate = solve_axis_research(&input).expect("supported input must use candidate");
                        for (a, e) in candidate.iter().zip(stock.iter()) {
                            max_diff = max_diff.max((a - e).abs());
                        }
                        assert_output_close(&candidate, &stock, "exact offset sweep");
                        checked += 1;
                    }
                }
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
    for _ in 0..5000 {
        let track_count = 1 + rng.below(40);
        let mut input = axis_in_domain(track_count, &mut rng);
        if rng.below(30) == 0 {
            input.tracks[0].base_size = rng.range(-10.0, 0.0);
        }
        if rng.below(50) == 0 {
            input.content_box_size = f32::NAN;
        }
        if rng.below(60) == 0 {
            input.alignment = AlignContent::NORMAL;
        }
        if solve_axis_research(&input).is_some() {
            supported_checked += 1;
        } else {
            fallback_checked += 1;
        }
        assert_eq!(research_supported(&input), solve_axis_research(&input).is_some());
        if research_supported(&input) {
            assert_dispatch_matches_stock(&input, "random domain input");
        } else if input.alignment.keyword() != taffy::style::AlignContentKeyword::Normal {
            assert_dispatch_matches_stock(&input, "random general input");
        } else {
            assert!(solve_axis_research(&input).is_none());
        }
    }
    assert!(supported_checked > 0);
    assert!(fallback_checked > 0);
}

#[test]
fn fallback_inputs_use_stock_exactly() {
    let valid_track = GridAlignTrackInput { base_size: 10.0, is_collapsed: false };
    let cases = [
        GridAlignAxisInput {
            content_box_size: 100.0,
            padding: Line { start: 0.0, end: 0.0 },
            border: Line { start: 0.0, end: 0.0 },
            tracks: Vec::new(),
            alignment: AlignContent::START,
            axis_is_reversed: false,
        },
        GridAlignAxisInput {
            content_box_size: 100.0,
            padding: Line { start: 0.0, end: 0.0 },
            border: Line { start: 0.0, end: 0.0 },
            tracks: vec![valid_track],
            alignment: AlignContent::NORMAL,
            axis_is_reversed: false,
        },
        GridAlignAxisInput {
            content_box_size: f32::INFINITY,
            padding: Line { start: 0.0, end: 0.0 },
            border: Line { start: 0.0, end: 0.0 },
            tracks: vec![valid_track],
            alignment: AlignContent::START,
            axis_is_reversed: false,
        },
        GridAlignAxisInput {
            content_box_size: 100.0,
            padding: Line { start: f32::NAN, end: 0.0 },
            border: Line { start: 0.0, end: 0.0 },
            tracks: vec![valid_track],
            alignment: AlignContent::START,
            axis_is_reversed: false,
        },
        GridAlignAxisInput {
            content_box_size: 100.0,
            padding: Line { start: 0.0, end: 0.0 },
            border: Line { start: 0.0, end: 0.0 },
            tracks: vec![GridAlignTrackInput { base_size: f32::NAN, is_collapsed: false }],
            alignment: AlignContent::START,
            axis_is_reversed: false,
        },
    ];
    for (index, input) in cases.iter().enumerate() {
        if input.alignment.keyword() != taffy::style::AlignContentKeyword::Normal {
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
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..64)
        .map(|index| {
            let mut input = axis_in_domain(1 + index % 12, &mut rng);
            if index % 13 == 0 {
                input.alignment = AlignContent::SPACE_BETWEEN;
            }
            input
        })
        .collect();
    let stock = solve_batch_stock(&inputs);
    let sequential = solve_batch_dispatch(&inputs);
    let parallel = solve_batch_dispatch_parallel(&inputs, 4);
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
    let mut prepared = PreparedGridAlignBatch::new(&inputs);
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
                size: Size { width: length(30.0 + index as f32 * 10.0), height: length(20.0) },
                ..Default::default()
            })
            .unwrap()
        })
        .collect();
    let root = tree
        .new_with_children(
            Style {
                display: Display::Grid,
                grid_template_columns: vec![length(40.0), auto(), fr(1.0)],
                grid_template_rows: vec![auto(), length(25.0)],
                gap: Size { width: length(10.0), height: length(8.0) },
                justify_content: AlignContent::SPACE_BETWEEN,
                align_content: AlignContent::SPACE_AROUND,
                size: Size { width: length(500.0), height: length(160.0) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should call align_tracks");
    let supported = captured.iter().filter(|axis| research_supported(axis)).count();
    assert!(supported > 0, "captured grid axes should be supported");
    for input in &captured {
        assert_dispatch_matches_stock(input, "captured grid axis");
    }
}

#[test]
fn within_unit_parallel_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_8765_4321);
    for track_count in [1usize, 2, 3, 4, 15, 64, 100] {
        let input = axis_in_domain(track_count, &mut rng);
        let expected = solve_axis_stock(&input);
        for threads in [1usize, 2, 4] {
            let actual = solve_axis_research_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-axis worker");
            assert_output_close(&actual, &expected, &format!("within-axis {threads} threads ({track_count} tracks)"));
        }
    }
    for _ in 0..50 {
        let input = axis_in_domain(1 + rng.below(120), &mut rng);
        let expected = solve_axis_stock(&input);
        for threads in [2usize, 4] {
            let actual = solve_axis_research_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-axis worker");
            assert_output_close(&actual, &expected, "random within-axis parallel");
        }
    }
}

#[cfg(feature = "research-grid-align-gpu")]
#[test]
fn gpu_batch_matches_stock_on_supported_axes() {
    use taffy::compute::grid_align_research_gpu::{GpuGridAlignKernel, GpuGridAlignSolver};

    let solver = match GpuGridAlignSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> = (0..64).map(|index| axis_in_domain(1 + index % 8, &mut rng)).collect();
    inputs.push(GridAlignAxisInput {
        content_box_size: 100.0,
        padding: Line { start: 0.0, end: 0.0 },
        border: Line { start: 0.0, end: 0.0 },
        tracks: Vec::new(),
        alignment: AlignContent::START,
        axis_is_reversed: false,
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

    let workgroup_inputs: Vec<_> = (1..=128).map(|track_count| axis_in_domain(track_count, &mut rng)).collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuGridAlignKernel::WorkgroupPerAxis);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output.as_ref().unwrap_or_else(|| panic!("workgroup axis {index} should have GPU output"));
        let expected = solve_axis_stock(input);
        assert_output_close(actual, &expected, &format!("GPU workgroup axis {index}"));
    }

    let mixed_inputs = vec![
        axis_in_domain(3, &mut rng),
        axis_in_domain(15, &mut rng),
        axis_in_domain(100, &mut rng),
        axis_in_domain(300, &mut rng),
    ];
    for kernel in [GpuGridAlignKernel::Auto, GpuGridAlignKernel::SerialPerAxis, GpuGridAlignKernel::WorkgroupPerAxis] {
        let outputs = solver.solve_batch_timed_with_kernel(&mixed_inputs, kernel).0;
        for (index, input) in mixed_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported axis should have GPU output");
            let expected = solve_axis_stock(input);
            assert_output_close(actual, &expected, &format!("GPU kernel {kernel:?} axis {index}"));
        }
    }
}
