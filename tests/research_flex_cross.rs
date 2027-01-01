#![cfg(feature = "research-flex-cross")]

use taffy::compute::flex_cross_research::{
    CrossSizeStyle, FlexCrossContainerInput, FlexCrossItemInput, FlexCrossLineInput, FlexCrossOutput,
    PreparedFlexCrossBatch, research_supported, solve_batch_dispatch, solve_batch_dispatch_parallel, solve_batch_stock,
    solve_container_dispatch, solve_container_research, solve_container_research_line_parallel, solve_container_stock,
    start_capture, stop_capture,
};
use taffy::geometry::{Point, Rect, Size};
use taffy::prelude::*;
use taffy::style::{AlignSelf, AvailableSpace, FlexDirection, Overflow};

const ABS_TOLERANCE: f32 = 0.1;

fn is_row(dir: FlexDirection) -> bool {
    matches!(dir, FlexDirection::Row | FlexDirection::RowReverse)
}

fn assert_outputs_close(actual: &FlexCrossOutput, expected: &FlexCrossOutput, context: &str) {
    assert_eq!(actual.lines.len(), expected.lines.len(), "{context}: line count");
    for (line_index, (actual_line, expected_line)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
        let cross_close = actual_line.cross_size.to_bits() == expected_line.cross_size.to_bits()
            || ((actual_line.cross_size - expected_line.cross_size).abs() <= ABS_TOLERANCE);
        assert!(
            cross_close,
            "{context}: line {line_index} cross_size: actual {}, expected {}",
            actual_line.cross_size, expected_line.cross_size
        );
        assert_eq!(actual_line.items.len(), expected_line.items.len(), "{context}: line {line_index} item count");
        for (item_index, (actual_item, expected_item)) in
            actual_line.items.iter().zip(expected_line.items.iter()).enumerate()
        {
            let fields = [
                (
                    "hypothetical_inner.width",
                    actual_item.hypothetical_inner.width,
                    expected_item.hypothetical_inner.width,
                ),
                (
                    "hypothetical_inner.height",
                    actual_item.hypothetical_inner.height,
                    expected_item.hypothetical_inner.height,
                ),
                (
                    "hypothetical_outer.width",
                    actual_item.hypothetical_outer.width,
                    expected_item.hypothetical_outer.width,
                ),
                (
                    "hypothetical_outer.height",
                    actual_item.hypothetical_outer.height,
                    expected_item.hypothetical_outer.height,
                ),
                ("baseline", actual_item.baseline, expected_item.baseline),
            ];
            for (name, a, e) in fields {
                let close = a.to_bits() == e.to_bits() || ((a - e).abs() <= ABS_TOLERANCE);
                assert!(close, "{context}: line {line_index} item {item_index} {name}: actual {a}, expected {e}");
            }
        }
    }
}

fn assert_dispatch_matches_stock(input: &FlexCrossContainerInput, context: &str) {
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

fn item_from_parts(
    dir: FlexDirection,
    size_cross: Option<f32>,
    measured_cross: f32,
    padding_border_cross: f32,
    margin_cross: f32,
    align_self: AlignSelf,
    baseline_height: f32,
    baseline_first: Option<f32>,
    participates: bool,
    cross_style: CrossSizeStyle,
) -> FlexCrossItemInput {
    let mut size = Size::NONE;
    let mut padding = Rect::ZERO;
    let border = Rect::ZERO;
    let mut margin = Rect::ZERO;
    if is_row(dir) {
        size.height = size_cross;
        padding.top = padding_border_cross;
        margin.bottom = margin_cross;
        margin.top = 2.0;
    } else {
        size.width = size_cross;
        padding.left = padding_border_cross;
        margin.right = margin_cross;
        margin.left = 2.0;
    }
    let _ = border;
    FlexCrossItemInput {
        target_size: Size { width: 60.0, height: 40.0 },
        size,
        cross_size_style: cross_style,
        min_size: Size::NONE,
        max_size: Size::NONE,
        aspect_ratio: None,
        align_self,
        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
        margin,
        margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
        padding,
        border,
        flex_basis_is_definite: true,
        hypothetical_inner_size: Size { width: 60.0, height: 0.0 },
        hypothetical_outer_size: Size { width: 60.0, height: 0.0 },
        measured_cross_size: measured_cross,
        baseline_height,
        baseline_first,
        baseline: 0.0,
    }
    .with_participation(dir, participates)
}

trait WithParticipation {
    fn with_participation(self, dir: FlexDirection, participates: bool) -> Self;
}

impl WithParticipation for FlexCrossItemInput {
    fn with_participation(mut self, dir: FlexDirection, participates: bool) -> Self {
        if participates {
            self.align_self = AlignSelf::BASELINE;
        }
        if !is_row(dir) && participates {
            self.align_self = AlignSelf::BASELINE;
        }
        self
    }
}

fn container(
    dir: FlexDirection,
    is_wrap: bool,
    node_cross: Option<f32>,
    min_cross: Option<f32>,
    max_cross: Option<f32>,
    padding_border_cross: f32,
    lines: Vec<Vec<FlexCrossItemInput>>,
) -> FlexCrossContainerInput {
    let mut node_size = Size::NONE;
    let mut min_size = Size::NONE;
    let mut max_size = Size::NONE;
    let mut content_box_inset = Rect::ZERO;
    if is_row(dir) {
        node_size.height = node_cross;
        min_size.height = min_cross;
        max_size.height = max_cross;
        content_box_inset.top = padding_border_cross / 2.0;
        content_box_inset.bottom = padding_border_cross / 2.0;
    } else {
        node_size.width = node_cross;
        min_size.width = min_cross;
        max_size.width = max_cross;
        content_box_inset.left = padding_border_cross / 2.0;
        content_box_inset.right = padding_border_cross / 2.0;
    }
    FlexCrossContainerInput {
        dir,
        is_wrap,
        line_count: None,
        gap_cross: 0.0,
        node_size,
        min_size,
        max_size,
        content_box_inset,
        node_inner_size: Size { width: Some(300.0), height: Some(200.0) },
        container_size: Size { width: 300.0, height: 200.0 },
        available_space: Size { width: AvailableSpace::Definite(300.0), height: AvailableSpace::Definite(200.0) },
        has_definite_main_size: node_cross.is_some(),
        has_definite_cross_size: node_cross.is_some(),
        lines: lines.into_iter().map(|items| FlexCrossLineInput { items }).collect(),
    }
}

fn random_item(dir: FlexDirection, rng: &mut Rng) -> FlexCrossItemInput {
    let style = match rng.below(7) {
        0 => CrossSizeStyle::Auto,
        1 => CrossSizeStyle::Stretch,
        2 => CrossSizeStyle::MinContent,
        3 => CrossSizeStyle::MaxContent,
        4 => CrossSizeStyle::FitContentPx(rng.range(0.0, 100.0)),
        _ => CrossSizeStyle::Auto,
    };
    let size_cross = if rng.below(3) == 0 { Some(rng.range(0.0, 120.0)) } else { None };
    let align_self = if rng.below(3) == 0 {
        AlignSelf::BASELINE
    } else if rng.below(4) == 0 {
        AlignSelf::STRETCH
    } else {
        AlignSelf::NORMAL
    };
    let mut item = item_from_parts(
        dir,
        size_cross,
        rng.range(0.0, 120.0),
        rng.range(0.0, 20.0),
        rng.range(0.0, 12.0),
        align_self,
        rng.range(0.0, 80.0),
        if rng.below(2) == 0 { Some(rng.range(0.0, 40.0)) } else { None },
        align_self == AlignSelf::BASELINE,
        style,
    );
    let mut min_size = Size::NONE;
    let mut max_size = Size::NONE;
    if rng.below(3) == 0 {
        if is_row(dir) {
            min_size.height = Some(rng.range(0.0, 80.0));
        } else {
            min_size.width = Some(rng.range(0.0, 80.0));
        }
    }
    if rng.below(3) == 0 {
        if is_row(dir) {
            max_size.height = Some(rng.range(20.0, 160.0));
        } else {
            max_size.width = Some(rng.range(20.0, 160.0));
        }
    }
    item.min_size = min_size;
    item.max_size = max_size;
    if rng.below(5) == 0 {
        if is_row(dir) {
            item.margin_is_auto.left = true;
        } else {
            item.margin_is_auto.top = true;
        }
    }
    if rng.below(4) == 0 {
        item.aspect_ratio = Some(rng.range(0.5, 2.0));
    }
    item
}

fn random_container(dir: FlexDirection, rng: &mut Rng) -> FlexCrossContainerInput {
    let line_count = 1 + rng.below(3);
    let lines = (0..line_count)
        .map(|_| {
            let item_count = 1 + rng.below(6);
            (0..item_count).map(|_| random_item(dir, rng)).collect()
        })
        .collect();
    let node_cross = if rng.below(3) == 0 { Some(rng.range(0.0, 250.0)) } else { None };
    let is_wrap = if line_count > 1 { true } else { rng.below(2) == 0 };
    container(
        dir,
        is_wrap,
        node_cross,
        if rng.below(3) == 0 { Some(rng.range(0.0, 100.0)) } else { None },
        if rng.below(3) == 0 { Some(rng.range(50.0, 300.0)) } else { None },
        rng.range(0.0, 20.0),
        lines,
    )
}

#[test]
fn exhaustive_tla_domain_matches_stock() {
    // Mirrors the MC_FlexCross finite domain: N=2 items,
    // sizeCross {None,2}, measured {0}, pbs {0}, marginCross {0},
    // baselineMeasure {0,1}, marginTop {0}, participates/skip bool,
    // nodeCross {None,2}, minCross {None,0}, maxCross {None,2},
    // padding {0,1}, row/wrap bool.
    #[derive(Clone, Copy)]
    struct Variant {
        size_cross: Option<f32>,
        baseline_measure: f32,
        participates: bool,
        skip: bool,
    }
    let mut variants = Vec::new();
    for size_cross in [None, Some(2.0)] {
        for baseline_measure in [0.0, 1.0] {
            for participates in [false, true] {
                for skip in [false, true] {
                    if skip && participates {
                        continue;
                    }
                    variants.push(Variant { size_cross, baseline_measure, participates, skip });
                }
            }
        }
    }
    let build_item = |dir: FlexDirection, variant: Variant| {
        let align_self = if variant.participates { AlignSelf::BASELINE } else { AlignSelf::NORMAL };
        let cross_style = if variant.skip { CrossSizeStyle::Stretch } else { CrossSizeStyle::Auto };
        item_from_parts(
            dir,
            variant.size_cross,
            variant.baseline_measure,
            0.0,
            0.0,
            align_self,
            variant.baseline_measure,
            None,
            variant.participates,
            cross_style,
        )
    };
    let mut checked = 0usize;
    for row in [true, false] {
        let dir = if row { FlexDirection::Row } else { FlexDirection::Column };
        for wrap in [false, true] {
            for node_cross in [None, Some(2.0)] {
                for min_cross in [None, Some(0.0)] {
                    for max_cross in [None, Some(2.0)] {
                        for padding in [0.0, 1.0] {
                            let line_known = !wrap && node_cross.is_some();
                            for first in &variants {
                                for second in &variants {
                                    if (first.skip || second.skip) && !line_known {
                                        continue;
                                    }
                                    let mut a = build_item(dir, *first);
                                    let mut b = build_item(dir, *second);
                                    // item_from_parts sets margin edges for row; the TLA domain has marginCross=0,
                                    // marginTop=0, and baseline_height participates only via measured baseline.
                                    a.margin = Rect::ZERO;
                                    b.margin = Rect::ZERO;
                                    a.baseline_height = if first.participates { first.baseline_measure } else { 0.0 };
                                    b.baseline_height = if second.participates { second.baseline_measure } else { 0.0 };
                                    let input = container(
                                        dir,
                                        wrap,
                                        node_cross,
                                        min_cross,
                                        max_cross,
                                        padding,
                                        vec![vec![a, b]],
                                    );
                                    assert!(research_supported(&input));
                                    let stock = solve_container_stock(&input);
                                    let candidate = solve_container_research(&input).expect("supported");
                                    assert_outputs_close(&candidate, &stock, "exhaustive TLA domain");
                                    assert_eq!(candidate.lines[0].cross_size, stock.lines[0].cross_size);
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 0);
    eprintln!("exact-domain containers checked: {checked}");
}

#[test]
fn random_differential_and_fallback() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported = 0usize;
    let mut fallback = 0usize;
    for case in 0..1500 {
        let dir = if rng.below(4) == 0 { FlexDirection::Column } else { FlexDirection::Row };
        let mut input = random_container(dir, &mut rng);
        if rng.below(20) == 0 {
            input.lines[0].items[0].measured_cross_size = f32::NAN;
        } else if rng.below(20) == 0 {
            input.lines[0].items[0].cross_size_style = CrossSizeStyle::UnsupportedCalc;
        }
        if research_supported(&input) {
            assert!(solve_container_research(&input).is_some());
            supported += 1;
        } else {
            assert!(solve_container_research(&input).is_none());
            fallback += 1;
        }
        assert_dispatch_matches_stock(&input, &format!("random case {case}"));
    }
    assert!(supported > 0);
    assert!(fallback > 0);
    let fallback_cases = vec![
        container(FlexDirection::Row, false, None, None, None, 0.0, Vec::new()),
        container(
            FlexDirection::Row,
            false,
            None,
            None,
            None,
            0.0,
            vec![vec![item_from_parts(
                FlexDirection::Row,
                None,
                f32::NAN,
                0.0,
                0.0,
                AlignSelf::NORMAL,
                0.0,
                None,
                false,
                CrossSizeStyle::Auto,
            )]],
        ),
        container(
            FlexDirection::Row,
            false,
            Some(f32::INFINITY),
            None,
            None,
            0.0,
            vec![vec![item_from_parts(
                FlexDirection::Row,
                Some(10.0),
                10.0,
                0.0,
                0.0,
                AlignSelf::NORMAL,
                0.0,
                None,
                false,
                CrossSizeStyle::Auto,
            )]],
        ),
    ];
    for (index, input) in fallback_cases.iter().enumerate() {
        assert!(!research_supported(input), "fallback case {index}");
        assert!(solve_container_research(input).is_none(), "fallback case {index}");
        assert_dispatch_matches_stock(input, &format!("fallback case {index}"));
    }
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..60)
        .map(|index| {
            random_container(if index % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column }, &mut rng)
        })
        .collect();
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
    let inputs: Vec<_> = (0..32)
        .map(|index| {
            random_container(if index % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column }, &mut rng)
        })
        .collect();
    let expected_stock = solve_batch_stock(&inputs);
    let expected_research: Vec<_> = inputs.iter().map(solve_container_dispatch).collect();
    let mut prepared = PreparedFlexCrossBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert!(prepared.item_count() >= inputs.len());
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
        let dir = if line_count % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column };
        let input = container(
            dir,
            true,
            None,
            None,
            None,
            rng.range(0.0, 10.0),
            (0..line_count)
                .map(|_| {
                    let count = 1 + rng.below(6);
                    (0..count).map(|_| random_item(dir, &mut rng)).collect()
                })
                .collect(),
        );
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

#[cfg(feature = "research-flex-cross-gpu")]
#[test]
fn gpu_batch_matches_stock_on_prepared_containers() {
    use taffy::compute::flex_cross_research_gpu::{GpuFlexCrossKernel, GpuFlexCrossSolver};

    let solver = match GpuFlexCrossSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> = (0..48)
        .map(|index| {
            random_container(if index % 2 == 0 { FlexDirection::Row } else { FlexDirection::Column }, &mut rng)
        })
        .collect();
    inputs.push(container(FlexDirection::Row, false, None, None, None, 0.0, Vec::new()));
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

    let workgroup_inputs: Vec<_> = (1..=128)
        .map(|item_count| {
            let items = (0..item_count).map(|_| random_item(FlexDirection::Row, &mut rng)).collect();
            container(FlexDirection::Row, true, None, None, None, rng.range(0.0, 12.0), vec![items])
        })
        .collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuFlexCrossKernel::WorkgroupPerLine);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output.as_ref().unwrap_or_else(|| panic!("workgroup container {index} should have GPU output"));
        let expected = solve_container_stock(input);
        assert_outputs_close(actual, &expected, &format!("GPU workgroup container {index}"));
    }

    let make_valid_container = |count: usize, rng: &mut Rng| {
        let items = (0..count).map(|_| random_item(FlexDirection::Row, rng)).collect();
        container(FlexDirection::Row, true, None, None, None, rng.range(0.0, 10.0), vec![items])
    };
    let mixed_inputs = vec![
        make_valid_container(4, &mut rng),
        make_valid_container(100, &mut rng),
        make_valid_container(200, &mut rng),
        make_valid_container(300, &mut rng),
    ];
    for kernel in [GpuFlexCrossKernel::Auto, GpuFlexCrossKernel::SerialPerLine, GpuFlexCrossKernel::WorkgroupPerLine] {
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
                size: Size { width: length(40.0 + index as f32 * 12.0), height: length(20.0 + index as f32 * 6.0) },
                align_self: if index % 2 == 0 { Some(AlignSelf::BASELINE) } else { None },
                margin: Rect { left: length(0.0), right: length(0.0), top: length(2.0), bottom: length(0.0) },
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
                flex_wrap: FlexWrap::Wrap,
                align_items: AlignItems::BASELINE,
                size: Size { width: length(180.0), height: length(120.0) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should capture cross-size containers");
    let supported = captured.iter().filter(|input| research_supported(input)).count();
    assert!(supported > 0, "captured container should be supported");
    for input in &captured {
        assert_dispatch_matches_stock(input, "captured flex container");
    }
}
