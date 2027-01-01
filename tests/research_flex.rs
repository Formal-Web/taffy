#![cfg(feature = "research-flex-onepass")]

use taffy::compute::flex_research::{
    FlexItemInput, FlexItemOutput, FlexLineInput, PreparedFlexBatch, onepass_supported, solve_batch_research,
    solve_batch_research_parallel, solve_batch_stock, solve_line_onepass, solve_line_onepass_within_unit_parallel,
    solve_line_research, solve_line_stock, start_capture, stop_capture,
};
use taffy::prelude::*;

const ABS_TOLERANCE: f32 = 0.1;

fn assert_output_close(actual: &[FlexItemOutput], expected: &[FlexItemOutput], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: item count");
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        for (field, a, e) in [
            ("target_main", actual.target_main, expected.target_main),
            ("outer_target_main", actual.outer_target_main, expected.outer_target_main),
        ] {
            assert!(
                (a - e).abs() <= ABS_TOLERANCE,
                "{context}: item {index} {field}: actual {a}, expected {e} (diff {}, tolerance {ABS_TOLERANCE})",
                (a - e).abs(),
            );
        }
    }
}

fn assert_line_research_matches_stock(input: &FlexLineInput, context: &str) {
    let stock = solve_line_stock(input);
    let research = solve_line_research(input);
    assert_output_close(&research, &stock, &format!("{context} input={input:?}"));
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

fn direction(is_row: bool) -> FlexDirection {
    if is_row { FlexDirection::Row } else { FlexDirection::Column }
}

fn item_in_domain(basis: f32, grow: f32, lo: f32, hi: Option<f32>) -> FlexItemInput {
    let clamped = hi.map_or(basis.max(lo), |max| basis.min(max).max(lo));
    FlexItemInput {
        flex_basis: basis,
        inner_flex_basis: basis,
        flex_grow: grow,
        flex_shrink: 1.0,
        min_main: lo,
        max_main: hi,
        margin_main: 0.0,
        hypothetical_inner_main: clamped,
        hypothetical_outer_main: clamped,
    }
}

fn line_in_domain(item_count: usize, is_row: bool) -> FlexLineInput {
    let mut rng = Rng(0x9e3779b97f4a7c15 ^ (item_count as u64) ^ (u64::from(is_row) << 32));
    let items: Vec<_> = (0..item_count)
        .map(|_| {
            let basis = (rng.below(40) as f32) * 10.0;
            let lo = (rng.below(30) as f32) * 10.0;
            let hi = Some(lo + (rng.below(100) as f32) * 10.0);
            let grow = 1.0 + rng.below(8) as f32;
            item_in_domain(basis, grow, lo, hi)
        })
        .collect();
    let used: f32 = items
        .iter()
        .map(|item| {
            item.max_main.map_or(item.hypothetical_inner_main.max(item.min_main), |max| {
                item.hypothetical_inner_main.min(max).max(item.min_main)
            })
        })
        .sum();
    FlexLineInput {
        dir: direction(is_row),
        gap_main: 0.0,
        inner_main_size: Some(used + 1.0 + rng.range(0.0, 500.0)),
        items,
    }
}

#[test]
fn exhaustive_onepass_matches_stock_over_tla_domain() {
    const FACTORS: [f32; 3] = [1.0, 2.0, 3.0];
    const BASES: [f32; 3] = [0.0, 2.0, 4.0];
    const BOUNDS: [(f32, f32); 4] = [(0.0, 3.0), (0.0, 100.0), (3.0, 3.0), (3.0, 6.0)];
    const WIDTHS: [f32; 3] = [5.0, 9.0, 13.0];
    const U: f32 = 2520.0;

    let mut domain_item_count = 0usize;
    let mut checked = 0usize;
    let mut max_diff = 0.0f32;
    for factor_a in 0..FACTORS.len() {
        for factor_b in 0..FACTORS.len() {
            for factor_c in 0..FACTORS.len() {
                for base_a in 0..BASES.len() {
                    for base_b in 0..BASES.len() {
                        for base_c in 0..BASES.len() {
                            for bound_a in 0..BOUNDS.len() {
                                for bound_b in 0..BOUNDS.len() {
                                    for bound_c in 0..BOUNDS.len() {
                                        domain_item_count += 1;
                                        let specs = [
                                            (FACTORS[factor_a], BASES[base_a], BOUNDS[bound_a]),
                                            (FACTORS[factor_b], BASES[base_b], BOUNDS[bound_b]),
                                            (FACTORS[factor_c], BASES[base_c], BOUNDS[bound_c]),
                                        ];
                                        let items: Vec<_> = specs
                                            .iter()
                                            .map(|&(factor, base, (lo, hi))| {
                                                item_in_domain(base * U, factor, lo * U, Some(hi * U))
                                            })
                                            .collect();
                                        let min_total: f32 =
                                            items.iter().map(|item| item.hypothetical_inner_main).sum();
                                        for width in WIDTHS {
                                            let width = width * U;
                                            if !(min_total < width) {
                                                continue;
                                            }
                                            let input = FlexLineInput {
                                                dir: FlexDirection::Row,
                                                gap_main: 0.0,
                                                inner_main_size: Some(width),
                                                items: items.clone(),
                                            };
                                            assert!(
                                                onepass_supported(&input),
                                                "exact domain input not supported: {input:?}"
                                            );
                                            let stock = solve_line_stock(&input);
                                            let candidate = solve_line_onepass(&input)
                                                .expect("exact domain input must use the one-pass candidate");
                                            for (a, e) in candidate.iter().zip(stock.iter()) {
                                                max_diff = max_diff
                                                    .max((a.target_main - e.target_main).abs())
                                                    .max((a.outer_target_main - e.outer_target_main).abs());
                                            }
                                            assert_output_close(&candidate, &stock, "exact TLA+ domain");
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
    }
    assert!(domain_item_count > 0);
    assert!(checked > 0);
    eprintln!("exact-domain lines checked: {checked}, max diff: {max_diff}");
}

#[test]
fn random_f32_differential_on_domain_and_general_inputs() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut supported_checked = 0usize;
    let mut fallback_checked = 0usize;

    for item_count in 1..=12 {
        for _ in 0..200 {
            let input = line_in_domain(item_count, rng.below(2) == 0);
            assert!(onepass_supported(&input));
            assert!(solve_line_onepass(&input).is_some());
            assert_line_research_matches_stock(&input, "random domain input");
            supported_checked += 1;
        }
    }

    for _ in 0..5000 {
        let item_count = 1 + rng.below(12);
        let is_row = rng.below(2) == 0;
        let dir = direction(is_row);
        let gap = if rng.below(4) == 0 { rng.range(0.0, 30.0) } else { 0.0 };
        let margin_default = if rng.below(4) == 0 { rng.range(-20.0, 30.0) } else { 0.0 };
        let items: Vec<_> = (0..item_count)
            .map(|_| {
                let basis = rng.range(0.0, 400.0);
                let lo = rng.range(0.0, 100.0);
                let hi = Some(lo + rng.range(0.0, 400.0));
                let grow = if rng.below(3) == 0 { rng.range(0.0, 1.0) } else { rng.range(1.0, 4.0) };
                let shrink = rng.range(0.0, 3.0);
                let margin = if rng.below(2) == 0 { margin_default } else { 0.0 };
                let clamped = basis.min(hi.unwrap()).max(lo);
                FlexItemInput {
                    flex_basis: basis,
                    inner_flex_basis: basis,
                    flex_grow: grow,
                    flex_shrink: shrink,
                    min_main: lo,
                    max_main: hi,
                    margin_main: margin,
                    hypothetical_inner_main: clamped,
                    hypothetical_outer_main: clamped + margin,
                }
            })
            .collect();
        let hypothetical_total: f32 = items.iter().map(|item| item.hypothetical_outer_main).sum();
        let width = hypothetical_total + rng.range(-100.0, 400.0);
        let input = FlexLineInput { dir, gap_main: gap, inner_main_size: Some(width.max(0.0)), items };
        if solve_line_onepass(&input).is_some() {
            supported_checked += 1;
        } else {
            fallback_checked += 1;
        }
        assert_eq!(onepass_supported(&input), solve_line_onepass(&input).is_some());
        assert_line_research_matches_stock(&input, "random general input");
    }

    assert!(supported_checked > 0);
    assert!(fallback_checked > 0);
}

#[test]
fn large_lines_cover_heap_and_sweep_paths() {
    let mut rng = Rng(0xfeed_beef_1234_5678);
    for item_count in [1usize, 3, 16, 64, 65, 100, 200] {
        let input = line_in_domain(item_count, item_count % 2 == 0);
        assert!(onepass_supported(&input));
        assert_line_research_matches_stock(&input, &format!("large line ({item_count} items)"));
    }
    for _ in 0..20 {
        let item_count = 65 + rng.below(150);
        let input = line_in_domain(item_count, rng.below(2) == 0);
        assert_line_research_matches_stock(&input, &format!("random large line ({item_count} items)"));
    }
}

#[test]
fn fallback_inputs_use_stock_exactly() {
    let cases = [
        // Gap disqualifies the candidate.
        FlexLineInput {
            dir: FlexDirection::Row,
            gap_main: 5.0,
            inner_main_size: Some(300.0),
            items: vec![item_in_domain(50.0, 1.0, 0.0, None), item_in_domain(50.0, 1.0, 0.0, None)],
        },
        // Margin disqualifies the candidate.
        FlexLineInput {
            dir: FlexDirection::Row,
            gap_main: 0.0,
            inner_main_size: Some(300.0),
            items: vec![
                FlexItemInput {
                    margin_main: 10.0,
                    hypothetical_outer_main: 60.0,
                    ..item_in_domain(50.0, 1.0, 0.0, None)
                },
                item_in_domain(50.0, 1.0, 0.0, None),
            ],
        },
        // Grow factor below 1 disqualifies the candidate.
        FlexLineInput {
            dir: FlexDirection::Row,
            gap_main: 0.0,
            inner_main_size: Some(300.0),
            items: vec![item_in_domain(50.0, 0.5, 0.0, None), item_in_domain(50.0, 1.0, 0.0, None)],
        },
        // Shrinking line disqualifies the candidate.
        FlexLineInput {
            dir: FlexDirection::Row,
            gap_main: 0.0,
            inner_main_size: Some(50.0),
            items: vec![item_in_domain(100.0, 1.0, 0.0, None), item_in_domain(100.0, 1.0, 0.0, None)],
        },
    ];
    for (index, input) in cases.iter().enumerate() {
        assert!(!onepass_supported(input), "case {index} should fall back");
        assert!(solve_line_onepass(input).is_none(), "case {index} should fall back");
        assert_eq!(solve_line_research(input), solve_line_stock(input), "case {index}");
    }
}

#[test]
fn large_grow_factor_keeps_small_slope() {
    let input = FlexLineInput {
        dir: FlexDirection::Row,
        gap_main: 0.0,
        inner_main_size: Some(300.0),
        items: vec![item_in_domain(0.0, 1.0, 0.0, None), item_in_domain(0.0, 10_000.0, 0.0, Some(50.0))],
    };
    assert!(onepass_supported(&input));
    let stock = solve_line_stock(&input);
    let candidate = solve_line_onepass(&input).expect("large grow factors are supported");
    assert!(
        (stock[0].target_main - 250.0).abs() <= ABS_TOLERANCE && (stock[1].target_main - 50.0).abs() <= ABS_TOLERANCE,
        "reproduction stock output changed: {stock:?}"
    );
    assert_output_close(&candidate, &stock, "large grow factor");
}

#[test]
fn grow_total_over_cap_falls_back_to_stock() {
    let input = FlexLineInput {
        dir: FlexDirection::Row,
        gap_main: 0.0,
        inner_main_size: Some(300.0),
        items: vec![item_in_domain(0.0, 1.0, 0.0, None), item_in_domain(0.0, 1.0e8, 0.0, None)],
    };
    assert!(!onepass_supported(&input), "grow total above the f32 precision cap must fall back");
    assert!(solve_line_onepass(&input).is_none());
    assert_eq!(solve_line_research(&input), solve_line_stock(&input));
}

#[test]
fn batch_and_parallel_paths_match_stock() {
    let inputs: Vec<_> = (0..64).map(|index| line_in_domain(1 + (index % 8), index % 2 == 0)).collect();
    let stock = solve_batch_stock(&inputs);
    let sequential = solve_batch_research(&inputs);
    let parallel = solve_batch_research_parallel(&inputs, 4);
    assert_eq!(sequential.len(), stock.len());
    assert_eq!(parallel.len(), stock.len());
    for (index, expected) in stock.iter().enumerate() {
        assert_output_close(&sequential[index], expected, "sequential batch");
        assert_output_close(&parallel[index], expected, "parallel batch");
    }
}

#[test]
fn prepared_batch_core_matches_public_solutions_and_resets() {
    let inputs: Vec<_> = (0..32).map(|index| line_in_domain(1 + index % 12, index % 2 == 0)).collect();
    let stock_expected: Vec<_> = inputs.iter().map(solve_line_stock).collect();
    let research_expected: Vec<_> = inputs.iter().map(solve_line_research).collect();

    let mut prepared = PreparedFlexBatch::new(&inputs);
    assert_eq!(prepared.len(), inputs.len());
    assert_eq!(prepared.supported_count(), inputs.iter().filter(|line| onepass_supported(line)).count());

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
fn captures_real_taffy_lines_and_dispatch_matches_stock() {
    let mut tree: TaffyTree<()> = TaffyTree::new();
    let children: Vec<_> = (0..4)
        .map(|index| {
            tree.new_leaf(Style {
                flex_grow: 1.0 + index as f32,
                flex_basis: length(20.0 * index as f32),
                max_size: Size { width: if index == 2 { length(120.0) } else { auto() }, height: auto() },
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
                size: Size { width: length(500.0), height: auto() },
                ..Default::default()
            },
            &children,
        )
        .unwrap();

    start_capture();
    tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    let captured = stop_capture();
    assert!(!captured.is_empty(), "layout should call resolve_flexible_lengths");
    let supported = captured.iter().filter(|line| onepass_supported(line)).count();
    assert!(supported > 0, "captured standard flex line should be supported");
    for input in &captured {
        assert_line_research_matches_stock(input, "captured line");
    }
}

#[cfg(feature = "research-flex-gpu")]
#[test]
fn gpu_batch_matches_stock_on_supported_lines() {
    use taffy::compute::flex_research_gpu::{GpuFlexKernel, GpuFlexSolver};

    let solver = match GpuFlexSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            eprintln!("skipping GPU differential test: {error}");
            return;
        }
    };
    let mut inputs: Vec<_> = (0..64).map(|index| line_in_domain(1 + (index % 8), index % 2 == 0)).collect();
    // Add one unsupported line to check the per-line fallback result shape.
    inputs.push(FlexLineInput {
        dir: FlexDirection::Row,
        gap_main: 4.0,
        inner_main_size: Some(100.0),
        items: vec![item_in_domain(20.0, 1.0, 0.0, None), item_in_domain(20.0, 1.0, 0.0, None)],
    });
    let outputs = solver.solve_batch(&inputs);
    assert_eq!(outputs.len(), inputs.len());
    for (index, (input, output)) in inputs.iter().zip(outputs.iter()).enumerate() {
        if onepass_supported(input) {
            let actual = output.as_ref().unwrap_or_else(|| panic!("line {index} should have GPU output"));
            let expected = solve_line_stock(input);
            assert_output_close(actual, &expected, &format!("GPU line {index}"));
        } else {
            assert!(output.is_none(), "unsupported line {index} should return None");
        }
    }

    // Exercise the workgroup-per-line kernel over every supported line length
    // from 1 to its 128-item limit in a single batch.
    let workgroup_inputs: Vec<_> =
        (1..=128).map(|item_count| line_in_domain(item_count, item_count % 2 == 0)).collect();
    let (workgroup_outputs, _) =
        solver.solve_batch_timed_with_kernel(&workgroup_inputs, GpuFlexKernel::WorkgroupPerLine);
    for (index, (input, output)) in workgroup_inputs.iter().zip(workgroup_outputs.iter()).enumerate() {
        let actual = output
            .as_ref()
            .unwrap_or_else(|| panic!("workgroup line {index} ({} items) should have GPU output", input.items.len()));
        let expected = solve_line_stock(input);
        assert_output_close(actual, &expected, &format!("GPU workgroup line {index} ({} items)", input.items.len()));
    }

    // Lines over the workgroup limit still produce correct output through the
    // serial fallback, including in mixed batches.
    let serial_inputs = vec![line_in_domain(4, true), line_in_domain(100, true), line_in_domain(200, true)];
    for kernel in [GpuFlexKernel::Auto, GpuFlexKernel::SerialPerLine, GpuFlexKernel::WorkgroupPerLine] {
        let outputs = solver.solve_batch_timed_with_kernel(&serial_inputs, kernel).0;
        for (index, input) in serial_inputs.iter().enumerate() {
            let actual = outputs[index].as_ref().expect("supported line should have GPU output");
            let expected = solve_line_stock(input);
            assert_output_close(actual, &expected, &format!("GPU kernel {kernel:?} line {index}"));
        }
    }
}

#[test]
fn within_unit_parallel_onepass_matches_stock() {
    let mut rng = Rng(0x0bad_f00d_1234_5678);
    for item_count in [1usize, 3, 16, 64, 65, 100, 200] {
        let input = line_in_domain(item_count, item_count % 2 == 0);
        assert!(onepass_supported(&input));
        let expected = solve_line_stock(&input);
        for threads in [1usize, 2, 4] {
            let actual = solve_line_onepass_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-line worker");
            assert_output_close(&actual, &expected, &format!("within-line {threads} threads ({item_count} items)"));
        }
    }
    for _ in 0..50 {
        let item_count = 1 + rng.below(120);
        let input = line_in_domain(item_count, rng.below(2) == 0);
        let expected = solve_line_stock(&input);
        for threads in [2usize, 4] {
            let actual = solve_line_onepass_within_unit_parallel(&input, threads)
                .expect("supported input should solve with within-line worker");
            assert_output_close(&actual, &expected, "random within-line parallel");
        }
    }
}
