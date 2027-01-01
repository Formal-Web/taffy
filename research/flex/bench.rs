//! Fine-grained benchmark for CSS Flexbox 9.7 flexible-length resolution.
//!
//! Run with:
//!   cargo run --release --features research-flex-onepass --example flex_research_bench

use std::hint::black_box;
use std::time::{Duration, Instant};
use taffy::compute::flex_research::{
    FlexItemInput, FlexItemOutput, FlexLineInput, onepass_supported, solve_batch_research,
    solve_batch_research_parallel, solve_batch_stock, start_capture, stop_capture,
};
#[cfg(feature = "research-flex-gpu")]
use taffy::compute::flex_research_gpu::GpuFlexSolver;
use taffy::prelude::*;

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
    fn below(&mut self, limit: usize) -> usize {
        (self.next_u64() % (limit as u64)) as usize
    }
    fn range(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        low + unit * (high - low)
    }
}

fn random_flex_tree(rng: &mut Rng) -> (TaffyTree<()>, NodeId) {
    let mut tree = TaffyTree::new();
    let child_count = 1 + rng.below(10);
    let use_gap = rng.below(4) == 0;
    let use_margins = rng.below(4) == 0;
    let use_fractional_grow = rng.below(4) == 0;
    let mut children = Vec::with_capacity(child_count);
    for _ in 0..child_count {
        let flex_basis = if rng.below(3) == 0 { auto() } else { length(rng.range(0.0, 160.0)) };
        let flex_grow =
            if use_fractional_grow && rng.below(2) == 0 { rng.range(0.2, 0.9) } else { 1.0 + rng.below(4) as f32 };
        let margin = if use_margins { rng.range(0.0, 12.0) } else { 0.0 };
        let child = tree
            .new_leaf(Style {
                flex_basis,
                flex_grow,
                flex_shrink: rng.range(0.0, 2.0),
                min_size: Size { width: length(rng.range(0.0, 40.0)), height: auto() },
                max_size: Size {
                    width: if rng.below(4) == 0 { length(rng.range(80.0, 400.0)) } else { auto() },
                    height: auto(),
                },
                margin: Rect { left: length(margin), right: length(margin), top: zero(), bottom: zero() },
                ..Default::default()
            })
            .unwrap();
        children.push(child);
    }
    let is_row = rng.below(2) == 0;
    let dir = if is_row { FlexDirection::Row } else { FlexDirection::Column };
    let wrap = if rng.below(4) == 0 { FlexWrap::Wrap } else { FlexWrap::NoWrap };
    let root = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: dir,
                flex_wrap: wrap,
                gap: Size {
                    width: if use_gap { length(rng.range(0.0, 20.0)) } else { zero() },
                    height: if use_gap { length(rng.range(0.0, 20.0)) } else { zero() },
                },
                size: Size {
                    width: if is_row { length(rng.range(100.0, 800.0)) } else { auto() },
                    height: if is_row { auto() } else { length(rng.range(100.0, 800.0)) },
                },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    (tree, root)
}

fn capture_taffy_workload() -> Vec<FlexLineInput> {
    let mut rng = Rng(0x5eed_f1e8_0000_0001);
    start_capture();
    for _ in 0..200 {
        let (mut tree, root) = random_flex_tree(&mut rng);
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    }
    stop_capture()
}

fn in_domain_line(item_count: usize, rng: &mut Rng) -> FlexLineInput {
    let items: Vec<_> = (0..item_count)
        .map(|_| {
            let basis = rng.range(0.0, 200.0);
            let lo = rng.range(0.0, 80.0);
            let hi = Some(lo + rng.range(0.0, 500.0));
            let clamped = basis.min(hi.unwrap()).max(lo);
            FlexItemInput {
                flex_basis: basis,
                inner_flex_basis: basis,
                flex_grow: 1.0 + rng.range(0.0, 3.0),
                flex_shrink: 1.0,
                min_main: lo,
                max_main: hi,
                margin_main: 0.0,
                hypothetical_inner_main: clamped,
                hypothetical_outer_main: clamped,
            }
        })
        .collect();
    let used: f32 = items.iter().map(|item| item.hypothetical_inner_main).sum();
    FlexLineInput { dir: FlexDirection::Row, gap_main: 0.0, inner_main_size: Some(used + rng.range(1.0, 400.0)), items }
}

fn max_difference(actual: &[FlexItemOutput], expected: &[FlexItemOutput]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .flat_map(|(actual, expected)| {
            [
                (actual.target_main - expected.target_main).abs(),
                (actual.outer_target_main - expected.outer_target_main).abs(),
            ]
        })
        .fold(0.0f32, f32::max)
}

fn repeat_to_size(lines: &[FlexLineInput], count: usize) -> Vec<FlexLineInput> {
    let mut batch = Vec::with_capacity(count);
    while batch.len() < count {
        batch.extend(lines.iter().cloned());
    }
    batch.truncate(count);
    batch
}

fn measure_batch<F>(mut run: F, iterations: usize) -> Duration
where
    F: FnMut() -> Vec<Vec<FlexItemOutput>>,
{
    let warmup = black_box(run());
    drop(warmup);
    let mut best = Duration::MAX;
    for _ in 0..iterations {
        let start = Instant::now();
        let output = run();
        let elapsed = start.elapsed();
        black_box(output);
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

fn report_suite(name: &str, lines: &[FlexLineInput], iterations: usize, threads: usize) {
    let line_count = lines.len();
    let item_count: usize = lines.iter().map(|line| line.items.len()).sum();
    let stock = solve_batch_stock(lines);
    for (input, expected) in lines.iter().zip(stock.iter()) {
        let actual = taffy::compute::flex_research::solve_line_research(input);
        let diff = max_difference(&actual, expected);
        assert!(diff <= 1e-3, "{name}: candidate differs by {diff} on {input:?}");
    }

    let stock_time = measure_batch(|| solve_batch_stock(black_box(lines)), iterations);
    let research_time = measure_batch(|| solve_batch_research(black_box(lines)), iterations);
    let parallel_time = measure_batch(|| solve_batch_research_parallel(black_box(lines), threads), iterations);

    let print = |label: &str, duration: Duration| {
        let ns_per_line = duration.as_secs_f64() * 1e9 / line_count as f64;
        let ns_per_item = duration.as_secs_f64() * 1e9 / item_count as f64;
        println!(
            "  {label:<18} {:>9.3} ms  {:>8.1} ns/line  {:>7.1} ns/item",
            duration.as_secs_f64() * 1e3,
            ns_per_line,
            ns_per_item,
        );
    };
    println!(
        "{name}: {} lines, {} items, {:.2} items/line, {} threads",
        line_count,
        item_count,
        item_count as f64 / line_count as f64,
        threads
    );
    print("stock", stock_time);
    print("research", research_time);
    print("research parallel", parallel_time);
    println!(
        "  speedup vs stock: sequential {:.2}x, parallel {:.2}x",
        stock_time.as_secs_f64() / research_time.as_secs_f64(),
        stock_time.as_secs_f64() / parallel_time.as_secs_f64(),
    );
}

#[cfg(feature = "research-flex-gpu")]
fn report_gpu_suite(name: &str, lines: &[FlexLineInput], iterations: usize, threads: usize) {
    let solver = match GpuFlexSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("{name}: GPU unavailable: {error}");
            return;
        }
    };
    let stock = solve_batch_stock(lines);
    let mut best_gpu_ns = f64::INFINITY;
    for _ in 0..iterations {
        let (gpu_outputs, gpu_ns) = solver.solve_batch_timed(lines);
        for (index, expected) in stock.iter().enumerate() {
            let actual = gpu_outputs[index].as_ref().expect("supported line should produce GPU output");
            let diff = max_difference(actual, expected);
            assert!(diff <= 1e-3, "{name}: GPU candidate differs by {diff}");
        }
        if let Some(gpu_ns) = gpu_ns {
            best_gpu_ns = best_gpu_ns.min(gpu_ns);
        }
    }
    let stock_time = measure_batch(|| solve_batch_stock(black_box(lines)), iterations);
    let parallel_time = measure_batch(|| solve_batch_research_parallel(black_box(lines), threads), iterations);
    let line_count = lines.len();
    let item_count: usize = lines.iter().map(|line| line.items.len()).sum();
    let print = |label: &str, seconds: f64| {
        let ns_per_line = seconds * 1e9 / line_count as f64;
        let ns_per_item = seconds * 1e9 / item_count as f64;
        println!("  {label:<18} {:>9.3} ms  {:>8.1} ns/line  {:>7.1} ns/item", seconds * 1e3, ns_per_line, ns_per_item,);
    };
    println!("{name} (GPU compute-pass time from timestamp queries, roundtrip excluded):");
    print("stock", stock_time.as_secs_f64());
    print("cpu parallel", parallel_time.as_secs_f64());
    if best_gpu_ns.is_finite() {
        let gpu_seconds = best_gpu_ns / 1e9;
        print("gpu kernel", gpu_seconds);
        println!(
            "  speedup vs stock: cpu parallel {:.2}x, gpu kernel {:.2}x",
            stock_time.as_secs_f64() / parallel_time.as_secs_f64(),
            stock_time.as_secs_f64() / gpu_seconds,
        );
    } else {
        println!("  gpu kernel unavailable (timestamp queries unsupported)");
    }
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let captured = capture_taffy_workload();
    let supported_count = captured.iter().filter(|line| onepass_supported(line)).count();
    let item_count: usize = captured.iter().map(|line| line.items.len()).sum();
    let mut histogram = vec![0usize; 12];
    for line in &captured {
        let index = line.items.len().min(11);
        histogram[index] += 1;
    }
    println!(
        "captured workload: {} lines, {} items, {} supported lines ({:.1}%)",
        captured.len(),
        item_count,
        supported_count,
        100.0 * supported_count as f64 / captured.len().max(1) as f64,
    );
    println!("line-length histogram (1..=10, 11+): {:?}", &histogram[1..]);
    let fallback_count = captured.len() - supported_count;
    println!("fallback lines: {fallback_count}");

    let supported: Vec<_> = captured.iter().filter(|line| onepass_supported(line)).cloned().collect();
    let corpus_all = repeat_to_size(&captured, 20_000);
    let corpus_supported = repeat_to_size(&supported, 20_000);

    report_suite("captured mixed corpus", &corpus_all, 5, threads);
    report_suite("captured supported lines", &corpus_supported, 5, threads);

    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let short_lines: Vec<_> = (0..20_000).map(|_| in_domain_line(4, &mut rng)).collect();
    report_suite("synthetic 4-item lines", &short_lines, 5, threads);

    let long_lines: Vec<_> = (0..2_000).map(|_| in_domain_line(100, &mut rng)).collect();
    report_suite("synthetic 100-item lines", &long_lines, 5, threads);

    #[cfg(feature = "research-flex-gpu")]
    {
        report_gpu_suite("captured supported lines", &corpus_supported, 5, threads);
        report_gpu_suite("synthetic 4-item lines", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-item lines", &long_lines, 5, threads);
    }
}
