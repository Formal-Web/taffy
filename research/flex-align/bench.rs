//! Fine-grained benchmark for CSS Flexbox §9.5/§9.6 main-axis distribution
//! and cross-axis alignment on prepared line/item state.
//!
//! Run with:
//!   cargo run --release --features research-flex-align --example flex_align_research_bench
//!   cargo run --release --features research-flex-align-gpu --example flex_align_research_bench

use std::hint::black_box;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use taffy::compute::flex_align_research::{
    FlexAlignContainerInput, FlexAlignItemInput, FlexAlignLineInput, PreparedFlexAlignBatch, research_supported,
    solve_container_research_line_parallel, start_capture, stop_capture,
};
#[cfg(feature = "research-flex-align-gpu")]
use taffy::compute::flex_align_research_gpu::{GpuFlexAlignKernel, GpuFlexAlignSolver};
use taffy::geometry::{Rect, Size};
use taffy::prelude::*;
use taffy::style::{
    AlignContent, AlignContentKeyword, AlignItems, AlignItemsKeyword, AlignmentSafety, Direction, FlexDirection,
};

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

fn keyword(kind: AlignContentKeyword, safe: bool) -> AlignContent {
    AlignContent { keyword: kind, safety: if safe { AlignmentSafety::Safe } else { AlignmentSafety::Default } }
}

fn self_align(kind: AlignItemsKeyword, safe: bool) -> AlignItems {
    AlignItems { keyword: kind, safety: if safe { AlignmentSafety::Safe } else { AlignmentSafety::Default } }
}

fn joint_keyword(rng: &mut Rng) -> AlignContent {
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
    keyword(kinds[rng.below(kinds.len())], rng.below(4) == 0)
}

fn synthetic_item(rng: &mut Rng) -> FlexAlignItemInput {
    let kinds = [
        AlignItemsKeyword::Start,
        AlignItemsKeyword::FlexStart,
        AlignItemsKeyword::End,
        AlignItemsKeyword::FlexEnd,
        AlignItemsKeyword::Center,
        AlignItemsKeyword::Baseline,
        AlignItemsKeyword::Stretch,
    ];
    FlexAlignItemInput {
        outer_target_size: Size { width: rng.range(20.0, 120.0), height: rng.range(20.0, 120.0) },
        margin: Rect {
            left: rng.range(0.0, 6.0),
            right: rng.range(0.0, 6.0),
            top: rng.range(0.0, 6.0),
            bottom: rng.range(0.0, 6.0),
        },
        margin_is_auto: Rect {
            left: rng.below(6) == 0,
            right: rng.below(6) == 0,
            top: rng.below(6) == 0,
            bottom: rng.below(6) == 0,
        },
        offset_main: rng.range(-2.0, 2.0),
        offset_cross: rng.range(-2.0, 2.0),
        baseline: rng.range(0.0, 80.0),
        align_self: self_align(kinds[rng.below(kinds.len())], rng.below(4) == 0),
    }
}

fn synthetic_container(item_count: usize, line_count: usize, rng: &mut Rng) -> FlexAlignContainerInput {
    let dir = match rng.below(4) {
        0 => FlexDirection::Row,
        1 => FlexDirection::Column,
        2 => FlexDirection::RowReverse,
        _ => FlexDirection::ColumnReverse,
    };
    let per_line = (item_count / line_count).max(1);
    let mut remaining = item_count;
    let lines = (0..line_count)
        .map(|_| {
            let count = remaining.min(per_line);
            remaining -= count;
            FlexAlignLineInput {
                cross_size: rng.range(50.0, 150.0),
                items: (0..count).map(|_| synthetic_item(rng)).collect(),
            }
        })
        .filter(|line| !line.items.is_empty())
        .collect();
    FlexAlignContainerInput {
        dir,
        layout_direction: if rng.below(3) == 0 { Direction::Rtl } else { Direction::Ltr },
        is_wrap_reverse: rng.below(2) == 0,
        is_wrap: true,
        gap_main: rng.range(0.0, 8.0),
        gap_cross: rng.range(0.0, 8.0),
        inner_container_size: Size { width: rng.range(150.0, 400.0), height: rng.range(100.0, 300.0) },
        justify_content: joint_keyword(rng),
        align_content: joint_keyword(rng),
        total_line_cross_size: rng.range(40.0, 140.0),
        lines,
    }
}

fn random_flex_tree(rng: &mut Rng) -> (TaffyTree<()>, NodeId) {
    let mut tree = TaffyTree::new();
    let child_count = 1 + rng.below(8);
    let children: Vec<_> = (0..child_count)
        .map(|index| {
            tree.new_leaf(Style {
                size: Size {
                    width: if rng.below(3) == 0 { auto() } else { length(rng.range(20.0, 110.0)) },
                    height: if rng.below(3) == 0 { auto() } else { length(rng.range(20.0, 90.0)) },
                },
                align_self: Some(match rng.below(5) {
                    0 => AlignSelf::BASELINE,
                    1 => AlignSelf::CENTER,
                    2 => AlignSelf::FLEX_END,
                    _ => AlignSelf::STRETCH,
                }),
                margin: Rect {
                    left: if index % 4 == 0 { auto() } else { length(rng.range(0.0, 6.0)) },
                    right: if index % 5 == 0 { auto() } else { length(rng.range(0.0, 6.0)) },
                    top: if index % 3 == 0 { auto() } else { length(rng.range(0.0, 6.0)) },
                    bottom: if index % 6 == 0 { auto() } else { length(rng.range(0.0, 6.0)) },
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
                flex_direction: if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column },
                flex_wrap: match rng.below(3) {
                    0 => FlexWrap::Wrap,
                    1 => FlexWrap::WrapReverse,
                    _ => FlexWrap::NoWrap,
                },
                align_items: if rng.below(2) == 0 { AlignItems::BASELINE } else { AlignItems::CENTER },
                justify_content: if rng.below(2) == 0 { JustifyContent::SPACE_AROUND } else { JustifyContent::CENTER },
                align_content: if rng.below(2) == 0 { AlignContent::SPACE_BETWEEN } else { AlignContent::CENTER },
                size: Size {
                    width: if rng.below(4) == 0 { auto() } else { length(rng.range(120.0, 420.0)) },
                    height: if rng.below(4) == 0 { auto() } else { length(rng.range(100.0, 320.0)) },
                },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    (tree, root)
}

fn capture_taffy_workload() -> Vec<FlexAlignContainerInput> {
    let mut rng = Rng(0x5eed_a11a_0000_0001);
    start_capture();
    for _ in 0..400 {
        let (mut tree, root) = random_flex_tree(&mut rng);
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    }
    stop_capture()
}

fn repeat_to_size(containers: &[FlexAlignContainerInput], count: usize) -> Vec<FlexAlignContainerInput> {
    let mut batch = Vec::with_capacity(count);
    while batch.len() < count {
        batch.extend(containers.iter().cloned());
    }
    batch.truncate(count);
    batch
}

fn item_count(containers: &[FlexAlignContainerInput]) -> usize {
    containers.iter().map(|c| c.lines.iter().map(|l| l.items.len()).sum::<usize>()).sum()
}

fn line_count(containers: &[FlexAlignContainerInput]) -> usize {
    containers.iter().map(|c| c.lines.len()).sum()
}

fn measure_prepared_sequential(containers: &[FlexAlignContainerInput], stock: bool, iterations: usize) -> Duration {
    let mut batch = PreparedFlexAlignBatch::new(containers);
    let solve = |batch: &mut PreparedFlexAlignBatch| {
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
        best = best.min(elapsed);
    }
    best
}

#[derive(Clone, Copy)]
enum WorkerCommand {
    Solve,
    Shutdown,
}

fn measure_prepared_parallel(containers: &[FlexAlignContainerInput], threads: usize, iterations: usize) -> Duration {
    if containers.is_empty() {
        return Duration::ZERO;
    }
    let threads = threads.max(1).min(containers.len());
    let chunk_size = containers.len().div_ceil(threads);
    let shards: Vec<Vec<FlexAlignContainerInput>> = containers.chunks(chunk_size).map(|c| c.to_vec()).collect();
    let worker_count = shards.len();
    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let mut command_senders = Vec::with_capacity(worker_count);
        for inputs in shards {
            let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>();
            command_senders.push(command_tx);
            let ready_tx = ready_tx.clone();
            let done_tx = done_tx.clone();
            scope.spawn(move || {
                let mut batch = PreparedFlexAlignBatch::new(&inputs);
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
            best = best.min(start.elapsed());
            wait_for_ready();
        }
        for sender in &command_senders {
            let _ = sender.send(WorkerCommand::Shutdown);
        }
        best
    })
}

fn outputs_close(
    actual: &taffy::compute::flex_align_research::FlexAlignOutput,
    expected: &taffy::compute::flex_align_research::FlexAlignOutput,
) -> bool {
    actual.lines.len() == expected.lines.len()
        && actual.lines.iter().zip(expected.lines.iter()).all(|(al, el)| {
            (al.offset_cross - el.offset_cross).abs() <= 0.1
                && al.items.len() == el.items.len()
                && al.items.iter().zip(el.items.iter()).all(|(a, e)| {
                    (a.margin.left - e.margin.left).abs() <= 0.1
                        && (a.margin.right - e.margin.right).abs() <= 0.1
                        && (a.margin.top - e.margin.top).abs() <= 0.1
                        && (a.margin.bottom - e.margin.bottom).abs() <= 0.1
                        && (a.offset_main - e.offset_main).abs() <= 0.1
                        && (a.offset_cross - e.offset_cross).abs() <= 0.1
                })
        })
}

fn report_suite(name: &str, containers: &[FlexAlignContainerInput], iterations: usize, threads: usize) {
    let container_count = containers.len();
    let items = item_count(containers);
    let lines = line_count(containers);
    let mut stock_batch = PreparedFlexAlignBatch::new(containers);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut research_batch = PreparedFlexAlignBatch::new(containers);
    research_batch.reset();
    research_batch.solve_research();
    let research_outputs = research_batch.outputs();
    for (index, (actual, expected)) in research_outputs.iter().zip(stock_outputs.iter()).enumerate() {
        assert!(outputs_close(actual, expected), "{name}: container {index} mismatch");
    }
    let stock_time = measure_prepared_sequential(containers, true, iterations);
    let research_time = measure_prepared_sequential(containers, false, iterations);
    let parallel_time = measure_prepared_parallel(containers, threads, iterations);
    let print = |label: &str, duration: Duration| {
        println!(
            "  {label:<18} {:>9.3} ms  {:>8.1} ns/container  {:>7.1} ns/item  {:>7.1} ns/line",
            duration.as_secs_f64() * 1e3,
            duration.as_secs_f64() * 1e9 / container_count as f64,
            duration.as_secs_f64() * 1e9 / items as f64,
            duration.as_secs_f64() * 1e9 / lines as f64,
        );
    };
    println!(
        "{name}: {} containers, {} lines, {} items ({:.2} items/line), {} threads (prepared core)",
        container_count,
        lines,
        items,
        items as f64 / lines.max(1) as f64,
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
    let mut rng = Rng(0x1a2b_3c4d_5e6f_7799);
    println!("within-container line-parallel candidate (threads spawned per container, 2 trials):");
    for item_count in [4usize, 100] {
        let containers: Vec<_> = (0..128).map(|_| synthetic_container(item_count, 4, &mut rng)).collect();
        let sequential = measure_prepared_sequential(&containers, false, 2);
        let seq_ns = sequential.as_secs_f64() * 1e9 / containers.len() as f64;
        let mut best_two = Duration::MAX;
        let mut best_four = Duration::MAX;
        for _ in 0..2 {
            let start = Instant::now();
            for container in &containers {
                black_box(solve_container_research_line_parallel(container, 2).expect("supported container"));
            }
            best_two = best_two.min(start.elapsed());
            let start = Instant::now();
            for container in &containers {
                black_box(solve_container_research_line_parallel(container, 4).expect("supported container"));
            }
            best_four = best_four.min(start.elapsed());
        }
        println!(
            "  {item_count:>3} items: sequential {:.1} ns/container, 2 threads {:.1} ns/container, 4 threads {:.1} ns/container",
            seq_ns,
            best_two.as_secs_f64() * 1e9 / containers.len() as f64,
            best_four.as_secs_f64() * 1e9 / containers.len() as f64,
        );
    }
}

#[cfg(feature = "research-flex-align-gpu")]
fn report_gpu_suite(name: &str, containers: &[FlexAlignContainerInput], iterations: usize, threads: usize) {
    let solver = match GpuFlexAlignSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("{name}: GPU unavailable: {error}");
            return;
        }
    };
    let mut stock_batch = PreparedFlexAlignBatch::new(containers);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut best_serial_ns = f64::INFINITY;
    let mut best_serial_wall = Duration::MAX;
    let mut best_workgroup_ns = f64::INFINITY;
    let mut best_workgroup_wall = Duration::MAX;
    for _ in 0..iterations {
        let start = Instant::now();
        let (serial_outputs, serial_ns) =
            solver.solve_batch_timed_with_kernel(containers, GpuFlexAlignKernel::SerialPerLine);
        best_serial_wall = best_serial_wall.min(start.elapsed());
        let start = Instant::now();
        let (workgroup_outputs, workgroup_ns) =
            solver.solve_batch_timed_with_kernel(containers, GpuFlexAlignKernel::WorkgroupPerLine);
        best_workgroup_wall = best_workgroup_wall.min(start.elapsed());
        for (index, expected) in stock_outputs.iter().enumerate() {
            let serial = serial_outputs[index].as_ref().expect("supported container should produce GPU output");
            assert!(outputs_close(serial, expected), "{name}: GPU serial mismatch {index}");
            let workgroup = workgroup_outputs[index].as_ref().expect("supported container should produce GPU output");
            assert!(outputs_close(workgroup, expected), "{name}: GPU workgroup mismatch {index}");
        }
        if let Some(ns) = serial_ns {
            best_serial_ns = best_serial_ns.min(ns);
        }
        if let Some(ns) = workgroup_ns {
            best_workgroup_ns = best_workgroup_ns.min(ns);
        }
    }
    let stock_time = measure_prepared_sequential(containers, true, iterations);
    let parallel_time = measure_prepared_parallel(containers, threads, iterations);
    let container_count = containers.len();
    let items = item_count(containers);
    let lines = line_count(containers);
    let print = |label: &str, seconds: f64| {
        println!(
            "  {label:<19} {:>9.3} ms  {:>8.1} ns/container  {:>7.1} ns/item  {:>7.1} ns/line",
            seconds * 1e3,
            seconds * 1e9 / container_count as f64,
            seconds * 1e9 / items as f64,
            seconds * 1e9 / lines as f64,
        );
    };
    println!("{name} (prepared core; GPU compute-pass time excludes transfer/upload/readback):");
    print("stock core", stock_time.as_secs_f64());
    print("parallel core", parallel_time.as_secs_f64());
    if best_serial_ns.is_finite() {
        print("gpu serial compute", best_serial_ns / 1e9);
        print("gpu serial transfer", best_serial_wall.as_secs_f64());
        println!(
            "  speedup vs stock: cpu parallel {:.2}x, gpu serial compute {:.2}x",
            stock_time.as_secs_f64() / parallel_time.as_secs_f64(),
            stock_time.as_secs_f64() / (best_serial_ns / 1e9),
        );
    } else {
        println!("  gpu serial unavailable (timestamp queries unsupported)");
    }
    if best_workgroup_ns.is_finite() {
        print("gpu workgroup compute", best_workgroup_ns / 1e9);
        print("gpu workgroup xfer", best_workgroup_wall.as_secs_f64());
        println!(
            "  speedup vs stock: gpu workgroup compute {:.2}x",
            stock_time.as_secs_f64() / (best_workgroup_ns / 1e9),
        );
    }
}

#[cfg(feature = "research-flex-align-gpu")]
fn report_kernel_crossover(iterations: usize) {
    let solver = match GpuFlexAlignSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("GPU crossover unavailable: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    println!("GPU kernel crossover (1000 containers per size, compute-pass ns/item):");
    for container_items in [1usize, 2, 4, 8, 16, 32, 64, 100, 128, 200, 256, 512] {
        let containers: Vec<_> = (0..1000).map(|_| synthetic_container(container_items, 1, &mut rng)).collect();
        let items = item_count(containers.as_slice());
        let mut serial_ns = f64::INFINITY;
        let mut workgroup_ns = f64::INFINITY;
        for _ in 0..iterations {
            let serial = solver.solve_batch_timed_with_kernel(&containers, GpuFlexAlignKernel::SerialPerLine).1;
            let workgroup = solver.solve_batch_timed_with_kernel(&containers, GpuFlexAlignKernel::WorkgroupPerLine).1;
            if let Some(ns) = serial {
                serial_ns = serial_ns.min(ns);
            }
            if let Some(ns) = workgroup {
                workgroup_ns = workgroup_ns.min(ns);
            }
        }
        if serial_ns.is_finite() && workgroup_ns.is_finite() {
            println!(
                "  {container_items:>3} items/line: serial {:.1} ns/item, workgroup {:.1} ns/item, workgroup/serial {:.2}x",
                serial_ns / items as f64,
                workgroup_ns / items as f64,
                workgroup_ns / serial_ns,
            );
        }
    }
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let captured = capture_taffy_workload();
    let all_items = item_count(&captured);
    let supported: Vec<_> = captured.iter().filter(|c| research_supported(c)).cloned().collect();
    let supported_items: usize = item_count(&supported);
    println!(
        "captured workload: {} containers, {} items, {} supported containers, {} supported items ({:.1}% item coverage)",
        captured.len(),
        all_items,
        supported.len(),
        supported_items,
        100.0 * supported_items as f64 / all_items.max(1) as f64,
    );

    let corpus_all = repeat_to_size(&captured, 5000);
    report_suite("captured mixed corpus", &corpus_all, 5, threads);
    let supported_source: &[FlexAlignContainerInput] = if supported.is_empty() { &captured } else { &supported };
    let corpus_supported = repeat_to_size(supported_source, 5000);
    report_suite("captured supported containers", &corpus_supported, 5, threads);

    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let short_lines: Vec<_> = (0..5000).map(|_| synthetic_container(4, 1, &mut rng)).collect();
    report_suite("synthetic 4-item lines", &short_lines, 5, threads);
    let long_lines: Vec<_> = (0..2000).map(|_| synthetic_container(100, 1, &mut rng)).collect();
    report_suite("synthetic 100-item lines", &long_lines, 5, threads);
    report_within_unit_cpu();

    #[cfg(feature = "research-flex-align-gpu")]
    {
        report_gpu_suite("captured supported containers", &corpus_supported, 5, threads);
        report_gpu_suite("synthetic 4-item lines", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-item lines", &long_lines, 5, threads);
        report_kernel_crossover(5);
    }
}
