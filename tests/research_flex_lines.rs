#![cfg(feature = "research-flex-lines")]

use taffy::compute::flex_lines_research::{
    FlexLinesContainerInput, PreparedFlexLinesBatch, research_supported, solve_batch_dispatch,
    solve_batch_dispatch_parallel, solve_batch_stock, solve_container_dispatch, solve_container_research,
    solve_container_research_items_parallel, solve_container_stock, start_capture, stop_capture,
};
use taffy::prelude::*;
use taffy::style::AvailableSpace;

fn make_container(
    dir: FlexDirection,
    is_wrap: bool,
    known_main_size_is_definite: bool,
    has_definite_main_size: bool,
    available_space_main: AvailableSpace,
    min_size_main: Option<f32>,
    max_size_main: Option<f32>,
    gap_main: f32,
    items: Vec<f32>,
) -> FlexLinesContainerInput {
    FlexLinesContainerInput {
        dir,
        is_wrap,
        known_main_size_is_definite,
        has_definite_main_size,
        available_space_main,
        min_size_main,
        max_size_main,
        gap_main,
        item_hypothetical_outer_main: items,
    }
}

fn assert_matches_stock(input: &FlexLinesContainerInput, context: &str) {
    let stock = solve_container_stock(input);
    let dispatch = solve_container_dispatch(input);
    assert_eq!(dispatch, stock, "{context}: dispatch mismatch for {input:?}");
    match solve_container_research(input) {
        Some(candidate) => assert_eq!(candidate, stock, "{context}: candidate mismatch for {input:?}"),
        None => assert!(!research_supported(input), "{context}: supported input returned None: {input:?}"),
    }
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

fn item_assignments(n: usize, sizes: &[f32]) -> Vec<Vec<f32>> {
    let mut result = vec![Vec::new()];
    for _ in 0..n {
        let mut next = Vec::new();
        for prefix in &result {
            for &size in sizes {
                let mut values = prefix.clone();
                values.push(size);
                next.push(values);
            }
        }
        result = next;
    }
    result
}

#[test]
fn exhaustive_tla_domain_matches_stock() {
    let size_options = [0.0f32, 2.0];
    let gap_options = [0.0f32, 1.0];
    let space_options = [AvailableSpace::Definite(2.0), AvailableSpace::MinContent, AvailableSpace::MaxContent];
    let max_options = [None, Some(2.0)];
    let min_options = [None, Some(2.0)];
    let dirs = [FlexDirection::Row, FlexDirection::Column];
    let flags = [false, true];
    let mut checked = 0usize;
    for items in item_assignments(2, &size_options) {
        for gap in gap_options {
            for space in space_options {
                for max_size in max_options {
                    for min_size in min_options {
                        for dir in dirs {
                            for is_wrap in flags {
                                for known in flags {
                                    for has_definite in flags {
                                        let input = make_container(
                                            dir,
                                            is_wrap,
                                            known,
                                            has_definite,
                                            space,
                                            min_size,
                                            max_size,
                                            gap,
                                            items.clone(),
                                        );
                                        assert!(research_supported(&input));
                                        assert_matches_stock(&input, "exact TLA+ domain");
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
    assert!(checked > 0);
    eprintln!("exact-domain containers checked: {checked}");
}

fn random_container(rng: &mut Rng, item_count: usize) -> FlexLinesContainerInput {
    let dir = if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
    let space = match rng.below(5) {
        0 => AvailableSpace::MaxContent,
        1 => AvailableSpace::MinContent,
        _ => AvailableSpace::Definite(if rng.below(10) == 0 { f32::INFINITY } else { rng.range(-20.0, 400.0) }),
    };
    let items = (0..item_count)
        .map(|_| {
            if rng.below(20) == 0 {
                f32::NAN
            } else if rng.below(5) == 0 {
                rng.range(-30.0, 0.0)
            } else {
                rng.range(0.0, 180.0)
            }
        })
        .collect();
    let min_size_main = if rng.below(3) == 0 { None } else { Some(rng.range(-10.0, 100.0)) };
    let max_size_main = if rng.below(3) == 0 { None } else { Some(rng.range(0.0, 300.0)) };
    make_container(
        dir,
        rng.below(4) != 0,
        rng.below(4) != 0,
        rng.below(2) == 0,
        space,
        min_size_main,
        max_size_main,
        if rng.below(20) == 0 { f32::INFINITY } else { rng.range(0.0, 20.0) },
        items,
    )
}

#[test]
fn random_f32_differential_and_fallback() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported = 0usize;
    let mut fallback = 0usize;
    for case in 0..4000 {
        let item_count = 1 + rng.below(20);
        let input = random_container(&mut rng, item_count);
        if research_supported(&input) {
            assert!(solve_container_research(&input).is_some());
            supported += 1;
        } else {
            assert!(solve_container_research(&input).is_none());
            fallback += 1;
        }
        assert_eq!(research_supported(&input), solve_container_research(&input).is_some());
        assert_matches_stock(&input, &format!("random case {case}"));
    }
    assert!(supported > 0);
    assert!(fallback > 0);
}

#[test]
fn fallback_inputs_use_stock_exactly() {
    let cases = [
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(100.0),
            None,
            None,
            4.0,
            Vec::new(),
        ),
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(100.0),
            None,
            None,
            4.0,
            vec![f32::NAN],
        ),
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(f32::INFINITY),
            None,
            None,
            4.0,
            vec![10.0, 20.0],
        ),
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(100.0),
            None,
            None,
            f32::INFINITY,
            vec![10.0, 20.0],
        ),
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(100.0),
            Some(f32::NAN),
            None,
            4.0,
            vec![10.0, 20.0],
        ),
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(100.0),
            None,
            Some(f32::INFINITY),
            4.0,
            vec![10.0, 20.0],
        ),
    ];
    for (index, input) in cases.iter().enumerate() {
        assert!(!research_supported(input), "case {index}");
        assert!(solve_container_research(input).is_none(), "case {index}");
        assert_eq!(solve_container_dispatch(input), solve_container_stock(input), "case {index}");
    }
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    let inputs: Vec<_> = (0..80).map(|index| random_container(&mut rng, 1 + index % 16)).collect();
    let stock = solve_batch_stock(&inputs);
    let sequential = solve_batch_dispatch(&inputs);
    let parallel = solve_batch_dispatch_parallel(&inputs, 4);
    assert_eq!(sequential, stock);
    assert_eq!(parallel, stock);
}

#[test]
fn prepared_batch_core_matches_public_solutions_and_resets() {
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let inputs: Vec<_> = (0..40).map(|index| random_container(&mut rng, 1 + index % 12)).collect();
    let expected = solve_batch_stock(&inputs);
    let mut prepared = PreparedFlexLinesBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert!(prepared.item_count() >= inputs.len());
    assert!(prepared.supported_count() > 0);
    for _ in 0..2 {
        prepared.reset();
        prepared.solve_research();
        assert_eq!(prepared.outputs(), expected);
        prepared.reset();
        prepared.solve_stock();
        assert_eq!(prepared.outputs(), expected);
    }
}

#[test]
fn captures_real_taffy_flex_containers_and_dispatch_matches_stock() {
    let mut tree: TaffyTree<()> = TaffyTree::new();
    let children: Vec<_> = (0..9)
        .map(|index| {
            tree.new_leaf(Style {
                size: Size { width: length(35.0 + (index % 4) as f32 * 11.0), height: length(20.0) },
                flex_grow: 1.0,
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
                size: Size { width: length(180.0), height: auto() },
                gap: Size { width: length(6.0), height: length(0.0) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should call collect_flex_lines");
    let supported_containers = captured.iter().filter(|input| research_supported(input)).count();
    assert!(supported_containers > 0, "captured wrapping container should be supported");
    for input in &captured {
        assert_matches_stock(input, "captured flex container");
    }
}

#[test]
fn within_container_prefix_parallel_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_8765_4321);
    // Integer inputs exercise the parallel prefix path.
    for item_count in [1usize, 2, 3, 4, 16, 64, 100] {
        for _ in 0..20 {
            let gap = rng.below(5) as f32;
            let available = rng.range(-5.0, 80.0).floor();
            let items: Vec<f32> = (0..item_count).map(|_| rng.range(-10.0, 40.0).floor()).collect();
            let input = make_container(
                FlexDirection::Row,
                true,
                true,
                true,
                AvailableSpace::Definite(available),
                None,
                None,
                gap,
                items,
            );
            let expected = solve_container_stock(&input);
            for threads in [1usize, 2, 4] {
                let actual =
                    solve_container_research_items_parallel(&input, threads).expect("supported input should solve");
                assert_eq!(actual, expected, "prefix parallel {threads} threads ({item_count} items)");
            }
        }
    }
    // Non-integer values exercise the sequential fallback.
    for _ in 0..100 {
        let item_count = 1 + rng.below(30);
        let input = random_container(&mut rng, item_count);
        if !research_supported(&input) {
            continue;
        }
        let expected = solve_container_stock(&input);
        for threads in [2usize, 4] {
            let actual =
                solve_container_research_items_parallel(&input, threads).expect("supported input should solve");
            assert_eq!(actual, expected, "within-container fallback");
        }
    }
}

#[cfg(feature = "research-flex-lines-gpu")]
#[test]
fn gpu_batch_matches_stock_on_supported_containers() {
    use taffy::compute::flex_lines_research_gpu::{GpuFlexLinesKernel, GpuFlexLinesSolver};

    let solver = match GpuFlexLinesSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    let mut inputs: Vec<_> = (0..80).map(|index| random_container(&mut rng, 1 + index % 12)).collect();
    inputs.push(make_container(
        FlexDirection::Row,
        true,
        true,
        true,
        AvailableSpace::Definite(10.0),
        None,
        None,
        0.0,
        Vec::new(),
    ));
    let outputs = solver.solve_batch(&inputs);
    assert_eq!(outputs.len(), inputs.len());
    for (index, (input, output)) in inputs.iter().zip(outputs.iter()).enumerate() {
        if research_supported(input) {
            let actual = output.as_ref().unwrap_or_else(|| panic!("container {index} should have GPU output"));
            let expected = solve_container_stock(input);
            assert_eq!(*actual, expected, "GPU container {index}");
        } else {
            assert!(output.is_none(), "unsupported container {index} should return None");
        }
    }

    // Exercise the workgroup-per-container kernel over every item count from 1 to 128.
    let workgroup_inputs: Vec<_> = (1..=128)
        .map(|item_count| {
            let items: Vec<f32> =
                (0..item_count).map(|index| rng.range(0.0, 60.0) + (index % 3) as f32 * 5.0).collect();
            make_container(
                FlexDirection::Row,
                true,
                true,
                true,
                AvailableSpace::Definite(rng.range(40.0, 160.0)),
                None,
                None,
                rng.range(0.0, 8.0),
                items,
            )
        })
        .collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuFlexLinesKernel::WorkgroupPerContainer);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output.as_ref().unwrap_or_else(|| panic!("workgroup container {index} should have GPU output"));
        let expected = solve_container_stock(input);
        assert_eq!(*actual, expected, "GPU workgroup container {index}");
    }

    let make_valid_container = |count: usize, rng: &mut Rng| {
        let items = (0..count).map(|_| rng.range(0.0, 90.0)).collect();
        make_container(
            FlexDirection::Row,
            true,
            true,
            true,
            AvailableSpace::Definite(rng.range(50.0, 220.0)),
            None,
            None,
            rng.range(0.0, 12.0),
            items,
        )
    };
    let mixed_inputs = vec![
        make_valid_container(4, &mut rng),
        make_valid_container(100, &mut rng),
        make_valid_container(200, &mut rng),
        make_valid_container(300, &mut rng),
    ];
    for kernel in
        [GpuFlexLinesKernel::Auto, GpuFlexLinesKernel::SerialPerContainer, GpuFlexLinesKernel::WorkgroupPerContainer]
    {
        let outputs = solver.solve_batch_timed_with_kernel(&mixed_inputs, kernel).0;
        for (index, input) in mixed_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported container should have GPU output");
            let expected = solve_container_stock(input);
            assert_eq!(*actual, expected, "GPU kernel {kernel:?} container {index}");
        }
    }
}
