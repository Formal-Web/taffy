#![cfg(feature = "research-flex-align")]

use taffy::compute::flex_align_research::{
    FlexAlignContainerInput, FlexAlignItemInput, FlexAlignLineInput, FlexAlignOutput, PreparedFlexAlignBatch,
    research_supported, solve_batch_dispatch, solve_batch_dispatch_parallel, solve_batch_stock,
    solve_container_dispatch, solve_container_research, solve_container_research_line_parallel, solve_container_stock,
    start_capture, stop_capture,
};
use taffy::geometry::{Point, Rect, Size};
use taffy::prelude::*;
use taffy::style::{
    AlignContent, AlignContentKeyword, AlignItems, AlignItemsKeyword, AlignSelf, AlignmentSafety, Direction,
    FlexDirection, Overflow,
};

const ABS_TOLERANCE: f32 = 0.1;

fn same_or_close(actual: f32, expected: f32) -> bool {
    actual.to_bits() == expected.to_bits() || actual == expected || (actual - expected).abs() <= ABS_TOLERANCE
}

fn same_exact(actual: f32, expected: f32) -> bool {
    actual.to_bits() == expected.to_bits() || actual == expected
}

fn assert_outputs_close(actual: &FlexAlignOutput, expected: &FlexAlignOutput, context: &str) {
    assert_eq!(actual.lines.len(), expected.lines.len(), "{context}: line count");
    for (line_index, (a_line, e_line)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
        let offset = [("offset_cross", a_line.offset_cross, e_line.offset_cross)];
        for (name, a, e) in offset {
            assert!(same_or_close(a, e), "{context}: line {line_index} {name}: actual {a}, expected {e}");
        }
        assert_eq!(a_line.items.len(), e_line.items.len(), "{context}: line {line_index} item count");
        for (item_index, (a, e)) in a_line.items.iter().zip(e_line.items.iter()).enumerate() {
            let fields = [
                ("margin.left", a.margin.left, e.margin.left),
                ("margin.right", a.margin.right, e.margin.right),
                ("margin.top", a.margin.top, e.margin.top),
                ("margin.bottom", a.margin.bottom, e.margin.bottom),
                ("offset_main", a.offset_main, e.offset_main),
                ("offset_cross", a.offset_cross, e.offset_cross),
            ];
            for (name, av, ev) in fields {
                assert!(
                    same_or_close(av, ev),
                    "{context}: line {line_index} item {item_index} {name}: actual {av}, expected {ev}"
                );
            }
        }
    }
}

fn assert_outputs_exact(actual: &FlexAlignOutput, expected: &FlexAlignOutput, context: &str) {
    assert_eq!(actual.lines.len(), expected.lines.len(), "{context}: line count");
    for (line_index, (a_line, e_line)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
        assert!(same_exact(a_line.offset_cross, e_line.offset_cross), "{context}: line {line_index} offset_cross");
        assert_eq!(a_line.items.len(), e_line.items.len(), "{context}: line {line_index} item count");
        for (item_index, (a, e)) in a_line.items.iter().zip(e_line.items.iter()).enumerate() {
            let fields = [
                ("margin.left", a.margin.left, e.margin.left),
                ("margin.right", a.margin.right, e.margin.right),
                ("margin.top", a.margin.top, e.margin.top),
                ("margin.bottom", a.margin.bottom, e.margin.bottom),
                ("offset_main", a.offset_main, e.offset_main),
                ("offset_cross", a.offset_cross, e.offset_cross),
            ];
            for (name, av, ev) in fields {
                assert!(same_exact(av, ev), "{context}: line {line_index} item {item_index} {name}: {av} vs {ev}");
            }
        }
    }
}

fn assert_dispatch_matches_stock(input: &FlexAlignContainerInput, context: &str) {
    let stock = solve_container_stock(input);
    let dispatch = solve_container_dispatch(input);
    if research_supported(input) {
        assert_outputs_close(&dispatch, &stock, &format!("{context} input={input:?}"));
    } else {
        assert_outputs_exact(&dispatch, &stock, &format!("{context} fallback input={input:?}"));
    }
}

fn keyword(kind: AlignContentKeyword, safe: bool) -> AlignContent {
    AlignContent { keyword: kind, safety: if safe { AlignmentSafety::Safe } else { AlignmentSafety::Default } }
}

fn self_align(kind: AlignItemsKeyword, safe: bool) -> AlignSelf {
    AlignItems { keyword: kind, safety: if safe { AlignmentSafety::Safe } else { AlignmentSafety::Default } }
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

#[derive(Clone, Copy)]
struct TlaVariant {
    outer_main: f32,
    outer_cross: f32,
    baseline: f32,
    auto_left: bool,
    auto_right: bool,
    auto_top: bool,
    auto_bottom: bool,
    align: u32,
    safe: bool,
}

const TLA_VARIANTS: [TlaVariant; 3] = [
    TlaVariant {
        outer_main: 12.0,
        outer_cross: 12.0,
        baseline: 0.0,
        auto_left: false,
        auto_right: false,
        auto_top: false,
        auto_bottom: false,
        align: 0,
        safe: false,
    },
    TlaVariant {
        outer_main: 24.0,
        outer_cross: 12.0,
        baseline: 0.0,
        auto_left: true,
        auto_right: false,
        auto_top: false,
        auto_bottom: false,
        align: 0,
        safe: false,
    },
    TlaVariant {
        outer_main: 12.0,
        outer_cross: 24.0,
        baseline: 12.0,
        auto_left: false,
        auto_right: false,
        auto_top: false,
        auto_bottom: true,
        align: 5,
        safe: true,
    },
];

fn align_self_from_code(code: u32) -> AlignItemsKeyword {
    match code {
        0 => AlignItemsKeyword::Start,
        1 => AlignItemsKeyword::FlexStart,
        2 => AlignItemsKeyword::End,
        3 => AlignItemsKeyword::FlexEnd,
        4 => AlignItemsKeyword::Center,
        5 => AlignItemsKeyword::Baseline,
        6 => AlignItemsKeyword::Stretch,
        _ => unreachable!("TLA align-self code"),
    }
}

fn build_tla_item(variant: TlaVariant, dir: FlexDirection) -> FlexAlignItemInput {
    let outer = if matches!(dir, FlexDirection::Row | FlexDirection::RowReverse) {
        Size { width: variant.outer_main, height: variant.outer_cross }
    } else {
        Size { width: variant.outer_cross, height: variant.outer_main }
    };
    FlexAlignItemInput {
        outer_target_size: outer,
        margin: Rect::ZERO,
        margin_is_auto: Rect {
            left: variant.auto_left,
            right: variant.auto_right,
            top: variant.auto_top,
            bottom: variant.auto_bottom,
        },
        offset_main: 0.0,
        offset_cross: 0.0,
        baseline: variant.baseline,
        align_self: self_align(align_self_from_code(variant.align), variant.safe),
    }
}

fn build_tla_container(
    is_row: bool,
    dir_reverse: bool,
    wrap_reverse: bool,
    rtl: bool,
    justify: AlignContent,
    align_content: AlignContent,
    inner_main: f32,
    first_line: [usize; 2],
    second_line: [usize; 2],
) -> FlexAlignContainerInput {
    let dir = match (is_row, dir_reverse) {
        (true, false) => FlexDirection::Row,
        (true, true) => FlexDirection::RowReverse,
        (false, false) => FlexDirection::Column,
        (false, true) => FlexDirection::ColumnReverse,
    };
    let inner =
        if is_row { Size { width: inner_main, height: 12.0 } } else { Size { width: 12.0, height: inner_main } };
    let make_line = |indices: [usize; 2]| FlexAlignLineInput {
        cross_size: 12.0,
        items: indices.iter().map(|&i| build_tla_item(TLA_VARIANTS[i], dir)).collect(),
    };
    FlexAlignContainerInput {
        dir,
        layout_direction: if rtl { Direction::Rtl } else { Direction::Ltr },
        is_wrap_reverse: wrap_reverse,
        is_wrap: true,
        gap_main: 12.0,
        gap_cross: 12.0,
        inner_container_size: inner,
        justify_content: justify,
        align_content,
        total_line_cross_size: 12.0,
        lines: vec![make_line(first_line), make_line(second_line)],
    }
}

#[test]
fn exhaustive_tla_domain_matches_stock() {
    let justifies = [1u32, 6, 7];
    let align_contents = [0u32, 4, 6];
    let justify_from_code = |code: u32| match code {
        1 => keyword(AlignContentKeyword::FlexStart, false),
        6 => keyword(AlignContentKeyword::SpaceBetween, false),
        7 => keyword(AlignContentKeyword::SpaceAround, false),
        _ => unreachable!(),
    };
    let align_content_from_code = |code: u32| match code {
        0 => keyword(AlignContentKeyword::Start, false),
        4 => keyword(AlignContentKeyword::Center, false),
        6 => keyword(AlignContentKeyword::SpaceBetween, false),
        _ => unreachable!(),
    };
    let line_choices: Vec<[usize; 2]> = (0..3).flat_map(|a| (0..3).map(move |b| [a, b])).collect();
    let mut checked = 0usize;
    for is_row in [true, false] {
        for dir_reverse in [true, false] {
            for wrap_reverse in [true, false] {
                for rtl in [true, false] {
                    for &justify in &justifies {
                        for &align_content in &align_contents {
                            for inner_main in [12.0f32, 24.0] {
                                for first_line in &line_choices {
                                    for second_line in &line_choices {
                                        let input = build_tla_container(
                                            is_row,
                                            dir_reverse,
                                            wrap_reverse,
                                            rtl,
                                            justify_from_code(justify),
                                            align_content_from_code(align_content),
                                            inner_main,
                                            *first_line,
                                            *second_line,
                                        );
                                        assert!(research_supported(&input));
                                        let stock = solve_container_stock(&input);
                                        let candidate = solve_container_research(&input).expect("supported");
                                        assert_outputs_exact(&candidate, &stock, "exhaustive TLA domain");
                                        checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 10_000);
    eprintln!("exact-domain containers checked: {checked}");
}

fn align_content_random(kind: AlignContentKeyword, safe: bool) -> AlignContent {
    keyword(kind, safe)
}

fn random_justify_align_content(rng: &mut Rng) -> AlignContent {
    let kinds = [
        AlignContentKeyword::Start,
        AlignContentKeyword::FlexStart,
        AlignContentKeyword::End,
        AlignContentKeyword::FlexEnd,
        AlignContentKeyword::Center,
        AlignContentKeyword::Stretch,
        AlignContentKeyword::SpaceBetween,
        AlignContentKeyword::SpaceAround,
        AlignContentKeyword::SpaceEvenly,
    ];
    let kind = kinds[rng.below(kinds.len())];
    align_content_random(kind, rng.below(3) == 0)
}

fn random_align_self(rng: &mut Rng) -> AlignSelf {
    let keys = [
        AlignItemsKeyword::Start,
        AlignItemsKeyword::FlexStart,
        AlignItemsKeyword::End,
        AlignItemsKeyword::FlexEnd,
        AlignItemsKeyword::Center,
        AlignItemsKeyword::Baseline,
        AlignItemsKeyword::Stretch,
    ];
    self_align(keys[rng.below(keys.len())], rng.below(4) == 0)
}

fn random_item(rng: &mut Rng) -> FlexAlignItemInput {
    FlexAlignItemInput {
        outer_target_size: Size { width: rng.range(0.0, 120.0), height: rng.range(0.0, 120.0) },
        margin: Rect {
            left: rng.range(0.0, 10.0),
            right: rng.range(0.0, 10.0),
            top: rng.range(0.0, 10.0),
            bottom: rng.range(0.0, 10.0),
        },
        margin_is_auto: Rect {
            left: rng.below(5) == 0,
            right: rng.below(5) == 0,
            top: rng.below(5) == 0,
            bottom: rng.below(5) == 0,
        },
        offset_main: rng.range(-5.0, 5.0),
        offset_cross: rng.range(-5.0, 5.0),
        baseline: rng.range(0.0, 90.0),
        align_self: random_align_self(rng),
    }
}

fn random_container(rng: &mut Rng) -> FlexAlignContainerInput {
    let dir = match rng.below(4) {
        0 => FlexDirection::Row,
        1 => FlexDirection::Column,
        2 => FlexDirection::RowReverse,
        _ => FlexDirection::ColumnReverse,
    };
    let line_count = 1 + rng.below(4);
    let lines = (0..line_count)
        .map(|_| {
            let item_count = 1 + rng.below(6);
            FlexAlignLineInput {
                cross_size: rng.range(0.0, 200.0),
                items: (0..item_count).map(|_| random_item(rng)).collect(),
            }
        })
        .collect();
    FlexAlignContainerInput {
        dir,
        layout_direction: if rng.below(3) == 0 { Direction::Rtl } else { Direction::Ltr },
        is_wrap_reverse: rng.below(2) == 0,
        is_wrap: rng.below(2) == 0,
        gap_main: rng.range(0.0, 12.0),
        gap_cross: rng.range(0.0, 12.0),
        inner_container_size: Size { width: rng.range(0.0, 300.0), height: rng.range(0.0, 300.0) },
        justify_content: random_justify_align_content(rng),
        align_content: random_justify_align_content(rng),
        total_line_cross_size: rng.range(0.0, 200.0),
        lines,
    }
}

#[test]
fn random_differential_and_fallback() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported = 0usize;
    let mut fallback = 0usize;
    for case in 0..1500 {
        let mut input = random_container(&mut rng);
        match rng.below(30) {
            0 => input.lines[0].items[0].outer_target_size.width = f32::NAN,
            1 => input.total_line_cross_size = f32::INFINITY,
            2 => input.lines[0].cross_size = f32::NAN,
            3 => input.lines.clear(),
            4 => input.lines[0].items.clear(),
            _ => {}
        }
        if research_supported(&input) {
            assert!(solve_container_research(&input).is_some());
            assert!(solve_container_research_line_parallel(&input, 4).is_some());
            supported += 1;
        } else {
            assert!(solve_container_research(&input).is_none());
            assert!(solve_container_research_line_parallel(&input, 4).is_none());
            fallback += 1;
        }
        assert_dispatch_matches_stock(&input, &format!("random case {case}"));
    }
    assert!(supported > 0);
    assert!(fallback > 0);
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..60).map(|_| random_container(&mut rng)).collect();
    let stock = solve_batch_stock(&inputs);
    let sequential = solve_batch_dispatch(&inputs);
    let parallel = solve_batch_dispatch_parallel(&inputs, 4);
    for (index, (actual, expected)) in sequential.iter().zip(stock.iter()).enumerate() {
        assert_outputs_close(actual, expected, &format!("sequential batch {index}"));
    }
    for (index, (actual, expected)) in parallel.iter().zip(stock.iter()).enumerate() {
        assert_outputs_close(actual, expected, &format!("parallel batch {index}"));
    }
}

#[test]
fn prepared_batch_matches_public_solutions_and_resets() {
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let inputs: Vec<_> = (0..32).map(|_| random_container(&mut rng)).collect();
    let expected_stock = solve_batch_stock(&inputs);
    let expected_research: Vec<_> = inputs.iter().map(solve_container_dispatch).collect();
    let mut prepared = PreparedFlexAlignBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert!(prepared.item_count() >= inputs.len());
    assert!(prepared.line_count() >= inputs.len());
    assert_eq!(prepared.supported_count(), inputs.iter().filter(|i| research_supported(i)).count());
    for _ in 0..2 {
        prepared.reset();
        prepared.solve_stock();
        for (actual, expected) in prepared.outputs().iter().zip(expected_stock.iter()) {
            assert_outputs_close(actual, expected, "prepared stock core");
        }
        prepared.reset();
        prepared.solve_research();
        for (actual, expected) in prepared.outputs().iter().zip(expected_research.iter()) {
            assert_outputs_close(actual, expected, "prepared research core");
        }
    }
}

#[test]
fn within_container_line_parallel_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_8765_4321);
    for line_count in [1usize, 2, 4, 8, 16] {
        let input = FlexAlignContainerInput {
            dir: if line_count % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column },
            layout_direction: if line_count % 3 == 0 { Direction::Rtl } else { Direction::Ltr },
            is_wrap_reverse: line_count % 4 == 0,
            is_wrap: true,
            gap_main: 4.0,
            gap_cross: 3.0,
            inner_container_size: Size { width: 300.0, height: 200.0 },
            justify_content: keyword(AlignContentKeyword::SpaceBetween, false),
            align_content: keyword(AlignContentKeyword::SpaceAround, false),
            total_line_cross_size: rng.range(0.0, 100.0),
            lines: (0..line_count)
                .map(|_| {
                    let count = 1 + rng.below(6);
                    FlexAlignLineInput {
                        cross_size: rng.range(0.0, 100.0),
                        items: (0..count).map(|_| random_item(&mut rng)).collect(),
                    }
                })
                .collect(),
        };
        if !research_supported(&input) {
            continue;
        }
        let expected = solve_container_stock(&input);
        for threads in [1usize, 2, 4] {
            let actual =
                solve_container_research_line_parallel(&input, threads).expect("supported container should solve");
            assert_outputs_close(&actual, &expected, &format!("line parallel {threads} threads ({line_count} lines)"));
        }
    }
}

#[cfg(feature = "research-flex-align-gpu")]
#[test]
fn gpu_batch_matches_stock_on_prepared_containers() {
    use taffy::compute::flex_align_research_gpu::{GpuFlexAlignKernel, GpuFlexAlignSolver};

    let solver = match GpuFlexAlignSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> = (0..48).map(|_| random_container(&mut rng)).collect();
    let mut empty = random_container(&mut rng);
    empty.lines.clear();
    inputs.push(empty);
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

    let make_valid_container = |count: usize, rng: &mut Rng| {
        let items = (0..count).map(|_| random_item(rng)).collect();
        FlexAlignContainerInput {
            dir: FlexDirection::Row,
            layout_direction: Direction::Ltr,
            is_wrap_reverse: rng.below(2) == 0,
            is_wrap: true,
            gap_main: rng.range(0.0, 8.0),
            gap_cross: rng.range(0.0, 8.0),
            inner_container_size: Size { width: 400.0, height: 200.0 },
            justify_content: random_justify_align_content(rng),
            align_content: random_justify_align_content(rng),
            total_line_cross_size: rng.range(0.0, 120.0),
            lines: vec![FlexAlignLineInput { cross_size: rng.range(0.0, 100.0), items }],
        }
    };
    let workgroup_inputs: Vec<_> = (1..=128).map(|count| make_valid_container(count, &mut rng)).collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuFlexAlignKernel::WorkgroupPerLine);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output.as_ref().unwrap_or_else(|| panic!("workgroup container {index} should have GPU output"));
        let expected = solve_container_stock(input);
        assert_outputs_close(actual, &expected, &format!("GPU workgroup container {index}"));
    }

    let mixed_inputs = vec![
        make_valid_container(4, &mut rng),
        make_valid_container(100, &mut rng),
        make_valid_container(200, &mut rng),
        make_valid_container(300, &mut rng),
    ];
    for kernel in [GpuFlexAlignKernel::Auto, GpuFlexAlignKernel::SerialPerLine, GpuFlexAlignKernel::WorkgroupPerLine] {
        let outputs = solver.solve_batch_timed_with_kernel(&mixed_inputs, kernel).0;
        for (index, input) in mixed_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported container should have GPU output");
            let expected = solve_container_stock(input);
            assert_outputs_close(actual, &expected, &format!("GPU kernel {kernel:?} container {index}"));
        }
    }
}

#[test]
fn captures_real_taffy_flex_containers_and_dispatch_matches_stock() {
    let mut tree: TaffyTree<()> = TaffyTree::new();
    let children: Vec<_> = (0..5)
        .map(|index| {
            tree.new_leaf(Style {
                size: Size { width: length(30.0 + index as f32 * 12.0), height: length(20.0 + index as f32 * 6.0) },
                align_self: Some(if index % 2 == 0 { AlignSelf::BASELINE } else { AlignSelf::CENTER }),
                margin: Rect {
                    left: if index % 3 == 0 { auto() } else { length(1.0) },
                    right: length(2.0),
                    top: if index == 1 { auto() } else { length(1.0) },
                    bottom: length(0.0),
                },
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
                flex_wrap: FlexWrap::WrapReverse,
                align_items: AlignItems::BASELINE,
                justify_content: JustifyContent::SPACE_BETWEEN,
                align_content: AlignContent::SPACE_AROUND,
                size: Size { width: length(180.0), height: length(120.0) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should capture alignment containers");
    let supported = captured.iter().filter(|input| research_supported(input)).count();
    assert!(supported > 0, "captured container should be supported");
    for input in &captured {
        assert_dispatch_matches_stock(input, "captured flex container");
    }
    let _ = Point { x: Overflow::Visible, y: Overflow::Visible };
}
