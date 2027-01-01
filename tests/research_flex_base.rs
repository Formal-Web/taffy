#![cfg(feature = "research-flex-base")]

use taffy::compute::flex_base_research::{
    FlexBaseContainerInput, FlexBaseItemInput, FlexBaseItemOutput, FlexBasisInput, PreparedFlexBaseBatch,
    research_supported, solve_batch_dispatch, solve_batch_dispatch_parallel, solve_batch_stock,
    solve_container_dispatch, solve_container_research, solve_container_research_items_parallel, solve_container_stock,
    start_capture, stop_capture,
};
use taffy::geometry::{Point, Rect, Size};
use taffy::prelude::*;
use taffy::style::{AlignSelf, AvailableSpace, FlexDirection, Overflow};

const ABS_TOLERANCE: f32 = 0.1;

fn assert_outputs_close(actual: &[FlexBaseItemOutput], expected: &[FlexBaseItemOutput], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: item count");
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let fields = [
            ("flex_basis", actual.flex_basis, expected.flex_basis),
            ("inner_flex_basis", actual.inner_flex_basis, expected.inner_flex_basis),
            ("resolved_minimum_main_size", actual.resolved_minimum_main_size, expected.resolved_minimum_main_size),
            ("hypothetical_inner_main", actual.hypothetical_inner_main, expected.hypothetical_inner_main),
            ("hypothetical_outer_main", actual.hypothetical_outer_main, expected.hypothetical_outer_main),
        ];
        for (name, a, e) in fields {
            assert!(
                (a - e).abs() <= ABS_TOLERANCE,
                "{context}: item {index} {name}: actual {a}, expected {e} (diff {}, tolerance {ABS_TOLERANCE})",
                (a - e).abs(),
            );
        }
        assert_eq!(actual.flex_basis_is_definite, expected.flex_basis_is_definite, "{context}: item {index} definite");
    }
}

fn assert_dispatch_matches_stock(input: &FlexBaseContainerInput, context: &str) {
    let stock = solve_container_stock(input);
    let dispatch = solve_container_dispatch(input);
    assert_outputs_close(&dispatch, &stock, &format!("{context} input={input:?}"));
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

fn empty_container(dir: FlexDirection, items: Vec<FlexBaseItemInput>) -> FlexBaseContainerInput {
    FlexBaseContainerInput {
        dir,
        available_space: Size::MAX_CONTENT,
        cross_axis_parent_size: Some(200.0),
        has_definite_cross_size: true,
        is_wrap: false,
        line_count: None,
        gap_cross: 0.0,
        items,
    }
}

fn item_from_parts(
    dir: FlexDirection,
    basis: f32,
    min_style: Option<f32>,
    max_main: Option<f32>,
    padding_border_sum: f32,
    margin_main: f32,
    overflow: Point<Overflow>,
) -> FlexBaseItemInput {
    let mut min_size = Size::NONE;
    let mut max_size = Size::NONE;
    let mut padding = Rect::ZERO;
    let mut margin = Rect::ZERO;
    if matches!(dir, FlexDirection::Row | FlexDirection::RowReverse) {
        min_size.width = min_style;
        max_size.width = max_main;
        padding.left = padding_border_sum;
        margin.left = margin_main;
    } else {
        min_size.height = min_style;
        max_size.height = max_main;
        padding.top = padding_border_sum;
        margin.top = margin_main;
    }
    FlexBaseItemInput {
        size: Size::NONE,
        min_size,
        max_size,
        aspect_ratio: None,
        align_self: AlignSelf::NORMAL,
        overflow,
        margin,
        margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
        padding,
        border: Rect::ZERO,
        flex_basis: FlexBasisInput::Definite(basis),
        measured_max_content_main: 0.0,
        measured_min_content_main: 0.0,
    }
}

fn random_item(dir: FlexDirection, rng: &mut Rng) -> FlexBaseItemInput {
    let basis = if rng.below(6) == 0 { rng.range(-20.0, 0.0) } else { rng.range(0.0, 200.0) };
    let style_min = if rng.below(5) == 0 {
        None
    } else if rng.below(6) == 0 {
        // Overflow scroll/auto yields a definite automatic minimum of zero.
        None
    } else {
        Some(rng.range(0.0, 80.0))
    };
    let overflow = if style_min.is_none() && rng.below(2) == 0 {
        Point { x: Overflow::Scroll, y: Overflow::Visible }
    } else {
        Point { x: Overflow::Visible, y: Overflow::Visible }
    };
    let max_main = if rng.below(3) == 0 { None } else { Some(rng.range(0.0, 300.0)) };
    let pbs = rng.range(0.0, 30.0);
    let margin = rng.range(-10.0, 30.0);
    let mut item = item_from_parts(dir, basis, style_min, max_main, pbs, margin, overflow);
    if rng.below(2) == 0 {
        item.border.right = rng.range(0.0, 10.0);
        item.padding.left += 0.0;
    }
    if rng.below(3) == 0 {
        item.aspect_ratio = Some(rng.range(0.5, 2.0));
    }
    if drifts_to_unsupported(rng) {
        item.flex_basis = FlexBasisInput::Measure(None);
    }
    item
}

fn drifts_to_unsupported(rng: &mut Rng) -> bool {
    rng.below(20) == 0
}

fn random_container(dir: FlexDirection, item_count: usize, rng: &mut Rng) -> FlexBaseContainerInput {
    let items: Vec<_> = (0..item_count).map(|_| random_item(dir, rng)).collect();
    let mut container = empty_container(dir, items);
    container.available_space = match rng.below(4) {
        0 => Size::MAX_CONTENT,
        1 => Size::MIN_CONTENT,
        _ => Size {
            width: AvailableSpace::Definite(rng.range(0.0, 800.0)),
            height: AvailableSpace::Definite(rng.range(0.0, 600.0)),
        },
    };
    container.cross_axis_parent_size = if rng.below(4) == 0 { None } else { Some(rng.range(0.0, 600.0)) };
    container.has_definite_cross_size = rng.below(2) == 0;
    container.is_wrap = rng.below(2) == 0;
    container.line_count = if rng.below(4) == 0 { Some(1 + rng.below(3) as u16) } else { None };
    container.gap_cross = rng.range(0.0, 20.0);
    container
}

#[test]
fn exhaustive_fast_path_matches_stock_over_tla_domain() {
    const BASES: [f32; 2] = [0.0, 2.0];
    const MIN_STYLES: [f32; 2] = [0.0, 3.0];
    const MAXS: [Option<f32>; 2] = [None, Some(2.0)];
    const PBS: [f32; 2] = [0.0, 1.0];
    const MARGINS: [f32; 2] = [0.0, 1.0];

    let mut checked = 0usize;
    let mut max_diff = 0.0f32;
    for dir in [FlexDirection::Row, FlexDirection::Column] {
        let mut item_types = Vec::new();
        for basis in BASES {
            for min_style in MIN_STYLES {
                for max_main in MAXS {
                    for pbs in PBS {
                        for margin in MARGINS {
                            item_types.push(item_from_parts(
                                dir,
                                basis,
                                Some(min_style),
                                max_main,
                                pbs,
                                margin,
                                Point { x: Overflow::Visible, y: Overflow::Visible },
                            ));
                        }
                    }
                }
            }
        }
        for first in &item_types {
            for second in &item_types {
                let input = empty_container(dir, vec![*first, *second]);
                assert!(research_supported(&input), "exact domain input not supported: {input:?}");
                let stock = solve_container_stock(&input);
                let candidate = solve_container_research(&input).expect("exact domain input must use candidate");
                for (a, e) in candidate.iter().zip(stock.iter()) {
                    max_diff = max_diff
                        .max((a.flex_basis - e.flex_basis).abs())
                        .max((a.inner_flex_basis - e.inner_flex_basis).abs())
                        .max((a.resolved_minimum_main_size - e.resolved_minimum_main_size).abs())
                        .max((a.hypothetical_inner_main - e.hypothetical_inner_main).abs())
                        .max((a.hypothetical_outer_main - e.hypothetical_outer_main).abs());
                }
                assert_outputs_close(&candidate, &stock, "exact TLA+ domain");
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
    eprintln!("exact-domain containers checked: {checked}, max diff: {max_diff}");
}

#[test]
fn random_f32_differential_on_domain_and_general_inputs() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported_containers = 0usize;
    let mut fallback_containers = 0usize;
    for _ in 0..3000 {
        let dir = if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
        let input = random_container(dir, 1 + rng.below(12), &mut rng);
        if research_supported(&input) {
            assert!(solve_container_research(&input).is_some());
            supported_containers += 1;
        } else {
            assert!(solve_container_research(&input).is_none());
            fallback_containers += 1;
        }
        assert_eq!(research_supported(&input), solve_container_research(&input).is_some());
        assert_dispatch_matches_stock(&input, "random general input");
    }
    assert!(supported_containers > 0);
    assert!(fallback_containers > 0);
}

#[test]
fn fallback_inputs_use_stock_exactly() {
    let dir = FlexDirection::Row;
    let valid_item = item_from_parts(
        dir,
        10.0,
        Some(5.0),
        Some(20.0),
        2.0,
        3.0,
        Point { x: Overflow::Visible, y: Overflow::Visible },
    );
    let mut measured = valid_item;
    measured.flex_basis = FlexBasisInput::Measure(None);
    let mut no_min = valid_item;
    no_min.min_size = Size::NONE;
    let mut nonfinite = valid_item;
    nonfinite.flex_basis = FlexBasisInput::Definite(f32::NAN);
    let mut bad_aspect = valid_item;
    bad_aspect.aspect_ratio = Some(0.0);
    let cases = [
        empty_container(dir, Vec::new()),
        empty_container(dir, vec![measured]),
        empty_container(dir, vec![no_min]),
        empty_container(dir, vec![nonfinite]),
        empty_container(dir, vec![bad_aspect]),
        FlexBaseContainerInput {
            available_space: Size {
                width: AvailableSpace::Definite(f32::INFINITY),
                height: AvailableSpace::MaxContent,
            },
            ..empty_container(dir, vec![valid_item])
        },
    ];
    for (index, input) in cases.iter().enumerate() {
        assert!(!research_supported(input), "case {index} should fall back");
        assert!(solve_container_research(input).is_none(), "case {index} should fall back");
        let stock = solve_container_stock(input);
        let dispatch = solve_container_dispatch(input);
        assert_eq!(dispatch.len(), stock.len(), "case {index}");
        for (a, e) in dispatch.iter().zip(stock.iter()) {
            assert_eq!(a.flex_basis.to_bits(), e.flex_basis.to_bits(), "case {index}");
            assert_eq!(a.inner_flex_basis.to_bits(), e.inner_flex_basis.to_bits(), "case {index}");
            assert_eq!(a.resolved_minimum_main_size.to_bits(), e.resolved_minimum_main_size.to_bits(), "case {index}");
            assert_eq!(a.hypothetical_inner_main.to_bits(), e.hypothetical_inner_main.to_bits(), "case {index}");
            assert_eq!(a.hypothetical_outer_main.to_bits(), e.hypothetical_outer_main.to_bits(), "case {index}");
            assert_eq!(a.flex_basis_is_definite, e.flex_basis_is_definite, "case {index}");
        }
    }
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..64)
        .map(|index| {
            let dir = if index % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column };
            random_container(dir, 1 + index % 8, &mut rng)
        })
        .collect();
    let stock = solve_batch_stock(&inputs);
    let sequential = solve_batch_dispatch(&inputs);
    let parallel = solve_batch_dispatch_parallel(&inputs, 4);
    assert_eq!(sequential.len(), stock.len());
    assert_eq!(parallel.len(), stock.len());
    for (index, expected) in stock.iter().enumerate() {
        assert_outputs_close(&sequential[index], expected, "sequential batch");
        assert_outputs_close(&parallel[index], expected, "parallel batch");
    }
}

#[test]
fn prepared_batch_core_matches_public_solutions_and_resets() {
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let inputs: Vec<_> = (0..32)
        .map(|index| {
            let dir = if index % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column };
            random_container(dir, 1 + index % 12, &mut rng)
        })
        .collect();
    let stock_expected: Vec<_> = inputs.iter().map(solve_container_stock).collect();
    let research_expected: Vec<_> = inputs.iter().map(solve_container_dispatch).collect();

    let mut prepared = PreparedFlexBaseBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert!(prepared.item_count() >= inputs.len());
    assert!(prepared.supported_count() > 0);

    prepared.reset();
    prepared.solve_stock();
    for (actual, expected) in prepared.outputs().iter().zip(stock_expected.iter()) {
        assert_outputs_close(actual, expected, "prepared stock core");
    }
    for _ in 0..2 {
        prepared.reset();
        prepared.solve_research();
        for (actual, expected) in prepared.outputs().iter().zip(research_expected.iter()) {
            assert_outputs_close(actual, expected, "prepared research core");
        }
    }
}

#[test]
fn captures_real_taffy_containers_and_dispatch_matches_stock() {
    let mut tree: TaffyTree<()> = TaffyTree::new();
    let children: Vec<_> = (0..4)
        .map(|index| {
            tree.new_leaf(Style {
                size: Size { width: length(40.0 + index as f32 * 10.0), height: length(30.0) },
                min_size: Size { width: length(10.0), height: auto() },
                flex_grow: 1.0 + index as f32,
                ..Default::default()
            })
            .unwrap()
        })
        .collect();
    let root = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: FlexDirection::Row,
                size: Size { width: length(500.0), height: length(120.0) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();

    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should call determine_flex_base_size");
    let supported_containers = captured.iter().filter(|container| research_supported(container)).count();
    assert!(supported_containers > 0, "captured definite flex containers should be supported");
    for input in &captured {
        assert_dispatch_matches_stock(input, "captured flex container");
    }
}

#[test]
fn within_container_item_parallel_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_8765_4321);
    for item_count in [1usize, 3, 4, 16, 64, 100] {
        let input = random_container(FlexDirection::Row, item_count, &mut rng);
        if !research_supported(&input) {
            continue;
        }
        let expected = solve_container_stock(&input);
        for threads in [1usize, 2, 4] {
            let actual = solve_container_research_items_parallel(&input, threads)
                .expect("supported input should solve with item workers");
            assert_outputs_close(&actual, &expected, &format!("item parallel {threads} threads ({item_count} items)"));
        }
    }
    for _ in 0..50 {
        let input = random_container(FlexDirection::Column, 1 + rng.below(120), &mut rng);
        if !research_supported(&input) {
            continue;
        }
        let expected = solve_container_stock(&input);
        for threads in [2usize, 4] {
            let actual = solve_container_research_items_parallel(&input, threads)
                .expect("supported input should solve with item workers");
            assert_outputs_close(&actual, &expected, "random item parallel");
        }
    }
}

#[cfg(feature = "research-flex-base-gpu")]
#[test]
fn gpu_batch_matches_stock_on_supported_containers() {
    use taffy::compute::flex_base_research_gpu::{GpuFlexBaseKernel, GpuFlexBaseSolver};

    let solver = match GpuFlexBaseSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> =
        (0..64).map(|index| random_container(FlexDirection::Row, 1 + index % 8, &mut rng)).collect();
    inputs.push(empty_container(FlexDirection::Row, Vec::new()));
    let outputs = solver.solve_batch(&inputs);
    assert_eq!(outputs.len(), inputs.len());
    for (index, (input, output)) in inputs.iter().zip(outputs.iter()).enumerate() {
        if research_supported(input) {
            let actual = output.as_ref().unwrap_or_else(|| panic!("container {index} should have GPU output"));
            let expected = solve_container_stock(input);
            assert_outputs_close(actual, &expected, &format!("GPU container {index}"));
        } else {
            assert!(output.is_none(), "unsupported container {index} should return None");
        }
    }

    // Exercise the workgroup-per-container kernel over every item count from 1 to 128.
    let workgroup_inputs: Vec<_> = (1..=128)
        .map(|item_count| {
            let item = item_from_parts(
                FlexDirection::Row,
                rng.range(0.0, 100.0),
                Some(rng.range(0.0, 20.0)),
                Some(rng.range(20.0, 150.0)),
                rng.range(0.0, 10.0),
                rng.range(0.0, 10.0),
                Point { x: Overflow::Visible, y: Overflow::Visible },
            );
            empty_container(FlexDirection::Row, vec![item; item_count])
        })
        .collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuFlexBaseKernel::WorkgroupPerContainer);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output.as_ref().unwrap_or_else(|| panic!("workgroup container {index} should have GPU output"));
        let expected = solve_container_stock(input);
        assert_outputs_close(actual, &expected, &format!("GPU workgroup container {index}"));
    }

    let make_valid_container = |dir: FlexDirection, count: usize, rng: &mut Rng| {
        let item = item_from_parts(
            dir,
            rng.range(0.0, 100.0),
            Some(rng.range(0.0, 20.0)),
            Some(rng.range(20.0, 150.0)),
            rng.range(0.0, 10.0),
            rng.range(0.0, 10.0),
            Point { x: Overflow::Visible, y: Overflow::Visible },
        );
        empty_container(dir, vec![item; count])
    };
    let mixed_inputs = vec![
        make_valid_container(FlexDirection::Row, 4, &mut rng),
        make_valid_container(FlexDirection::Row, 100, &mut rng),
        make_valid_container(FlexDirection::Column, 200, &mut rng),
    ];
    for kernel in [GpuFlexBaseKernel::Auto, GpuFlexBaseKernel::SerialPerItem, GpuFlexBaseKernel::WorkgroupPerContainer]
    {
        let outputs = solver.solve_batch_timed_with_kernel(&mixed_inputs, kernel).0;
        for (index, input) in mixed_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported container should have GPU output");
            let expected = solve_container_stock(input);
            assert_outputs_close(actual, &expected, &format!("GPU kernel {kernel:?} container {index}"));
        }
    }
}
