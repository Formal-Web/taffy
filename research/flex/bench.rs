//! Fine-grained benchmark for CSS Flexbox 9.7 flexible-length resolution.
//!
//! The benchmark measures the solver core on prepared batches: input conversion,
//! per-call allocations, and thread-pool setup happen outside the timed region.
//! GPU time is the compute-pass time from timestamp queries.
//!
//! Run with:
//!   cargo run --release --features research-flex-onepass --example flex_research_bench
//!   cargo run --release --features research-flex-gpu     --example flex_research_bench

use std::hint::black_box;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use taffy::compute::flex_research::{
    FlexItemInput, FlexItemOutput, FlexLineInput, PreparedFlexBatch, onepass_supported,
    solve_line_onepass_within_unit_parallel, start_capture, stop_capture,
};
#[cfg(feature = "research-flex-gpu")]
use taffy::compute::flex_research_gpu::{GpuFlexKernel, GpuFlexSolver};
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
            let hi_value = lo + rng.range(0.0, 500.0);
            let clamped = basis.min(hi_value).max(lo);
            FlexItemInput {
                flex_basis: basis,
                inner_flex_basis: basis,
                flex_grow: 1.0 + rng.range(0.0, 3.0),
                flex_shrink: 1.0,
                min_main: lo,
                max_main: Some(hi_value),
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

fn measure_prepared_sequential(lines: &[FlexLineInput], stock: bool, iterations: usize) -> Duration {
    let mut batch = PreparedFlexBatch::new(lines);
    let solve = |batch: &mut PreparedFlexBatch| {
        if stock {
            batch.solve_stock();
        } else {
            batch.solve_research();
        }
    };
    batch.reset();
    solve(&mut batch);
    let mut best = Duration::MAX;
    for _ in 0..iterations {
        batch.reset();
        let start = Instant::now();
        solve(&mut batch);
        let elapsed = start.elapsed();
        black_box(&batch);
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

#[derive(Clone, Copy)]
enum WorkerCommand {
    Solve,
    Shutdown,
}

/// Measure the prepared core solver across persistent worker threads. The
/// thread pool and per-thread prepared data are built before timing; only the
/// solve dispatch/compute/join is timed.
fn measure_prepared_parallel(lines: &[FlexLineInput], threads: usize, iterations: usize) -> Duration {
    if lines.is_empty() {
        return Duration::ZERO;
    }
    let threads = threads.max(1).min(lines.len());
    let chunk_size = lines.len().div_ceil(threads);
    let input_shards: Vec<Vec<FlexLineInput>> = lines.chunks(chunk_size).map(|chunk| chunk.to_vec()).collect();
    let worker_count = input_shards.len();

    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let mut command_senders = Vec::with_capacity(worker_count);
        for inputs in input_shards {
            let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>();
            command_senders.push(command_tx);
            let ready_tx = ready_tx.clone();
            let done_tx = done_tx.clone();
            scope.spawn(move || {
                // Preparation and warm-up happen inside the worker before the first Ready.
                let mut batch = PreparedFlexBatch::new(&inputs);
                batch.reset();
                batch.solve_research();
                batch.reset();
                if ready_tx.send(()).is_err() {
                    return;
                }
                while let Ok(command) = command_rx.recv() {
                    match command {
                        WorkerCommand::Solve => {
                            batch.solve_research();
                            if done_tx.send(()).is_err() {
                                return;
                            }
                            batch.reset();
                            if ready_tx.send(()).is_err() {
                                return;
                            }
                        }
                        WorkerCommand::Shutdown => break,
                    }
                }
            });
        }
        drop(ready_tx);
        drop(done_tx);

        let wait_for_ready = || {
            for _ in 0..worker_count {
                if ready_rx.recv().is_err() {
                    panic!("worker ready channel closed");
                }
            }
        };
        let wait_for_done = || {
            for _ in 0..worker_count {
                if done_rx.recv().is_err() {
                    panic!("worker done channel closed");
                }
            }
        };

        wait_for_ready();

        let mut best = Duration::MAX;
        for _ in 0..iterations {
            let start = Instant::now();
            for sender in &command_senders {
                let _ = sender.send(WorkerCommand::Solve);
            }
            wait_for_done();
            let elapsed = start.elapsed();
            if elapsed < best {
                best = elapsed;
            }
            wait_for_ready();
        }
        for sender in &command_senders {
            let _ = sender.send(WorkerCommand::Shutdown);
        }
        best
    })
}

fn report_suite(name: &str, lines: &[FlexLineInput], iterations: usize, threads: usize) {
    let line_count = lines.len();
    let item_count: usize = lines.iter().map(|line| line.items.len()).sum();
    let mut stock_batch = PreparedFlexBatch::new(lines);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut research_batch = PreparedFlexBatch::new(lines);
    research_batch.reset();
    research_batch.solve_research();
    let research_outputs = research_batch.outputs();
    for (index, (expected, actual)) in stock_outputs.iter().zip(research_outputs.iter()).enumerate() {
        let diff = max_difference(actual, expected);
        assert!(diff <= 0.1, "{name}: candidate differs by {diff} on line {index}");
    }

    let stock_time = measure_prepared_sequential(lines, true, iterations);
    let research_time = measure_prepared_sequential(lines, false, iterations);
    let parallel_time = measure_prepared_parallel(lines, threads, iterations);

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
        "{name}: {} lines, {} items, {:.2} items/line, {} threads (prepared core)",
        line_count,
        item_count,
        item_count as f64 / line_count as f64,
        threads
    );
    print("stock core", stock_time);
    print("research core", research_time);
    print("parallel core", parallel_time);
    println!(
        "  speedup vs stock: sequential {:.2}x, parallel {:.2}x",
        stock_time.as_secs_f64() / research_time.as_secs_f64(),
        stock_time.as_secs_f64() / parallel_time.as_secs_f64(),
    );
}

fn report_within_unit_cpu() {
    let mut rng = Rng(0x1a2b_3c4d_5e6f_7788);
    println!("within-line CPU parallel candidate (threads spawned per line, 2 trials):");
    for item_count in [4usize, 100] {
        let lines: Vec<_> = (0..128).map(|_| in_domain_line(item_count, &mut rng)).collect();
        let sequential = measure_prepared_sequential(&lines, false, 2);
        let seq_ns = sequential.as_secs_f64() * 1e9 / lines.len() as f64;
        let mut best_two = Duration::MAX;
        let mut best_four = Duration::MAX;
        for _ in 0..2 {
            let start = Instant::now();
            for line in &lines {
                black_box(solve_line_onepass_within_unit_parallel(line, 2).expect("supported line"));
            }
            best_two = best_two.min(start.elapsed());
            let start = Instant::now();
            for line in &lines {
                black_box(solve_line_onepass_within_unit_parallel(line, 4).expect("supported line"));
            }
            best_four = best_four.min(start.elapsed());
        }
        println!(
            "  {item_count:>3} items: sequential {:.1} ns/line, within-line 2 threads {:.1} ns/line, 4 threads {:.1} ns/line",
            seq_ns,
            best_two.as_secs_f64() * 1e9 / lines.len() as f64,
            best_four.as_secs_f64() * 1e9 / lines.len() as f64,
        );
    }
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
    let mut stock_batch = PreparedFlexBatch::new(lines);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut best_serial_ns = f64::INFINITY;
    let mut best_workgroup_ns = f64::INFINITY;
    for _ in 0..iterations {
        let (serial_outputs, serial_ns) = solver.solve_batch_timed_with_kernel(lines, GpuFlexKernel::SerialPerLine);
        let (workgroup_outputs, workgroup_ns) =
            solver.solve_batch_timed_with_kernel(lines, GpuFlexKernel::WorkgroupPerLine);
        for (index, expected) in stock_outputs.iter().enumerate() {
            let serial = serial_outputs[index].as_ref().expect("supported line should produce GPU output");
            let serial_diff = max_difference(serial, expected);
            assert!(serial_diff <= 0.1, "{name}: GPU serial differs by {serial_diff}");
            let workgroup = workgroup_outputs[index].as_ref().expect("supported line should produce GPU output");
            let workgroup_diff = max_difference(workgroup, expected);
            assert!(workgroup_diff <= 0.1, "{name}: GPU workgroup differs by {workgroup_diff}");
        }
        if let Some(ns) = serial_ns {
            best_serial_ns = best_serial_ns.min(ns);
        }
        if let Some(ns) = workgroup_ns {
            best_workgroup_ns = best_workgroup_ns.min(ns);
        }
    }
    let stock_time = measure_prepared_sequential(lines, true, iterations);
    let parallel_time = measure_prepared_parallel(lines, threads, iterations);
    let line_count = lines.len();
    let item_count: usize = lines.iter().map(|line| line.items.len()).sum();
    let print = |label: &str, seconds: f64| {
        let ns_per_line = seconds * 1e9 / line_count as f64;
        let ns_per_item = seconds * 1e9 / item_count as f64;
        println!("  {label:<18} {:>9.3} ms  {:>8.1} ns/line  {:>7.1} ns/item", seconds * 1e3, ns_per_line, ns_per_item,);
    };
    println!("{name} (prepared core; GPU compute-pass time only, roundtrip excluded):");
    print("stock core", stock_time.as_secs_f64());
    print("parallel core", parallel_time.as_secs_f64());
    if best_serial_ns.is_finite() {
        let serial_seconds = best_serial_ns / 1e9;
        print("gpu serial/line", serial_seconds);
        println!(
            "  speedup vs stock: cpu parallel {:.2}x, gpu serial {:.2}x",
            stock_time.as_secs_f64() / parallel_time.as_secs_f64(),
            stock_time.as_secs_f64() / serial_seconds,
        );
    } else {
        println!("  gpu serial unavailable (timestamp queries unsupported)");
    }
    if best_workgroup_ns.is_finite() {
        let workgroup_seconds = best_workgroup_ns / 1e9;
        print("gpu workgroup/line", workgroup_seconds);
        println!("  speedup vs stock: gpu workgroup {:.2}x", stock_time.as_secs_f64() / workgroup_seconds);
    }
}

#[cfg(feature = "research-flex-gpu")]
fn report_kernel_crossover(iterations: usize) {
    let solver = match GpuFlexSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("GPU crossover unavailable: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    println!("GPU kernel crossover (2000 lines per size, compute-pass ns/line):");
    for item_count in [4usize, 8, 16, 24, 32, 48, 64, 96, 128] {
        let lines: Vec<_> = (0..2_000).map(|_| in_domain_line(item_count, &mut rng)).collect();
        let mut serial_ns = f64::INFINITY;
        let mut workgroup_ns = f64::INFINITY;
        for _ in 0..iterations {
            let serial = solver.solve_batch_timed_with_kernel(&lines, GpuFlexKernel::SerialPerLine).1;
            let workgroup = solver.solve_batch_timed_with_kernel(&lines, GpuFlexKernel::WorkgroupPerLine).1;
            if let Some(ns) = serial {
                serial_ns = serial_ns.min(ns);
            }
            if let Some(ns) = workgroup {
                workgroup_ns = workgroup_ns.min(ns);
            }
        }
        if serial_ns.is_finite() && workgroup_ns.is_finite() {
            println!(
                "  {item_count:>3} items: serial {:.1} ns/line, workgroup {:.1} ns/line, workgroup/serial {:.2}x",
                serial_ns / 2_000.0,
                workgroup_ns / 2_000.0,
                workgroup_ns / serial_ns,
            );
        }
    }
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let captured = capture_taffy_workload();
    let supported_count = captured.iter().filter(|line| onepass_supported(line)).count();
    let item_count: usize = captured.iter().map(|line| line.items.len()).sum();
    let mut histogram = [0usize; 12];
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
    report_within_unit_cpu();

    #[cfg(feature = "research-flex-gpu")]
    {
        report_gpu_suite("captured supported lines", &corpus_supported, 5, threads);
        report_gpu_suite("synthetic 4-item lines", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-item lines", &long_lines, 5, threads);
        report_kernel_crossover(5);
    }
}
