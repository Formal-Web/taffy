//! Fine-grained benchmark for CSS Flexbox §9.2 flex base sizes on the
//! fully-definite prepared domain.
//!
//! Measures solver cores on prepared containers; input conversion, per-call
//! allocations, and thread-pool setup happen outside the timed region. GPU
//! compute time is timestamp-query kernel time only; conversion, upload,
//! dispatch and readback are reported separately and are architecture-level.
//!
//! Run with:
//!   cargo run --release --features research-flex-base --example flex_base_research_bench
//!   cargo run --release --features research-flex-base-gpu --example flex_base_research_bench

use std::hint::black_box;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use taffy::compute::flex_base_research::{
    FlexBaseContainerInput, FlexBaseItemInput, FlexBaseItemOutput, FlexBasisInput, PreparedFlexBaseBatch,
    research_supported, solve_container_research_items_parallel, start_capture, stop_capture,
};
#[cfg(feature = "research-flex-base-gpu")]
use taffy::compute::flex_base_research_gpu::{GpuFlexBaseKernel, GpuFlexBaseSolver};
use taffy::geometry::{Point, Rect, Size};
use taffy::prelude::*;
use taffy::style::{AlignSelf, AvailableSpace, Overflow};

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

fn main_direction_row(dir: FlexDirection) -> bool {
    matches!(dir, FlexDirection::Row | FlexDirection::RowReverse)
}

fn synthetic_item(dir: FlexDirection, rng: &mut Rng) -> FlexBaseItemInput {
    let basis = rng.range(0.0, 150.0);
    let min_style = rng.range(0.0, 40.0);
    let max_main = if rng.below(3) == 0 { None } else { Some(rng.range(40.0, 300.0)) };
    let padding_sum = rng.range(0.0, 20.0);
    let margin_main = rng.range(0.0, 20.0);
    let mut min_size = Size::NONE;
    let mut max_size = Size::NONE;
    let mut padding = Rect::ZERO;
    let mut margin = Rect::ZERO;
    if main_direction_row(dir) {
        min_size.width = Some(min_style);
        max_size.width = max_main;
        padding.left = padding_sum;
        margin.left = margin_main;
    } else {
        min_size.height = Some(min_style);
        max_size.height = max_main;
        padding.top = padding_sum;
        margin.top = margin_main;
    }
    FlexBaseItemInput {
        size: Size::NONE,
        min_size,
        max_size,
        aspect_ratio: None,
        align_self: AlignSelf::NORMAL,
        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
        margin,
        margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
        padding,
        border: Rect::ZERO,
        flex_basis: FlexBasisInput::Definite(basis),
        measured_max_content_main: 0.0,
        measured_min_content_main: 0.0,
    }
}

fn synthetic_container(dir: FlexDirection, item_count: usize, rng: &mut Rng) -> FlexBaseContainerInput {
    let items: Vec<_> = (0..item_count).map(|_| synthetic_item(dir, rng)).collect();
    let available = if rng.below(2) == 0 {
        Size::MAX_CONTENT
    } else {
        Size {
            width: AvailableSpace::Definite(rng.range(100.0, 900.0)),
            height: AvailableSpace::Definite(rng.range(100.0, 700.0)),
        }
    };
    FlexBaseContainerInput {
        dir,
        available_space: available,
        cross_axis_parent_size: Some(rng.range(100.0, 700.0)),
        has_definite_cross_size: rng.below(2) == 0,
        is_wrap: rng.below(2) == 0,
        line_count: None,
        gap_cross: rng.range(0.0, 16.0),
        items,
    }
}

fn random_flex_tree(rng: &mut Rng, supported_ratio: usize) -> (TaffyTree<()>, NodeId) {
    let mut tree = TaffyTree::new();
    let dir = if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
    let child_count = 1 + rng.below(8);
    let children: Vec<_> = (0..child_count)
        .map(|_| {
            let supported = rng.below(10) < supported_ratio;
            let mut style = Style { flex_grow: rng.range(0.0, 3.0), ..Default::default() };
            if supported {
                let main = rng.range(20.0, 160.0);
                let min_main = rng.range(0.0, 30.0);
                let max_main = if rng.below(3) == 0 { auto() } else { length(rng.range(main, 220.0)) };
                if main_direction_row(dir) {
                    style.size = Size { width: length(main), height: auto() };
                    style.min_size = Size { width: length(min_main), height: auto() };
                    style.max_size = Size { width: max_main, height: auto() };
                } else {
                    style.size = Size { width: auto(), height: length(main) };
                    style.min_size = Size { width: auto(), height: length(min_main) };
                    style.max_size = Size { width: auto(), height: max_main };
                }
            } else {
                style.size = Size { width: auto(), height: auto() };
            }
            tree.new_leaf(style).unwrap()
        })
        .collect();
    let root = tree
        .new_with_children(
            Style {
                display: Display::Flex,
                flex_direction: dir,
                size: Size { width: length(rng.range(200.0, 700.0)), height: length(rng.range(150.0, 500.0)) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    (tree, root)
}

fn capture_taffy_workload(supported_ratio: usize) -> Vec<FlexBaseContainerInput> {
    let mut rng = Rng(0x5eed_f1e6_0000_0001 ^ supported_ratio as u64);
    start_capture();
    for _ in 0..300 {
        let (mut tree, root) = random_flex_tree(&mut rng, supported_ratio);
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    }
    stop_capture()
}

fn field_max_difference(actual: &[FlexBaseItemOutput], expected: &[FlexBaseItemOutput]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0.0f32;
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert_eq!(a.flex_basis_is_definite, e.flex_basis_is_definite);
        max = max
            .max((a.flex_basis - e.flex_basis).abs())
            .max((a.inner_flex_basis - e.inner_flex_basis).abs())
            .max((a.resolved_minimum_main_size - e.resolved_minimum_main_size).abs())
            .max((a.hypothetical_inner_main - e.hypothetical_inner_main).abs())
            .max((a.hypothetical_outer_main - e.hypothetical_outer_main).abs());
    }
    max
}

fn item_count(containers: &[FlexBaseContainerInput]) -> usize {
    containers.iter().map(|container| container.items.len()).sum()
}

fn repeat_to_size(lines: &[FlexBaseContainerInput], count: usize) -> Vec<FlexBaseContainerInput> {
    let mut batch = Vec::with_capacity(count);
    while batch.len() < count {
        batch.extend(lines.iter().cloned());
    }
    batch.truncate(count);
    batch
}

fn measure_prepared_sequential(lines: &[FlexBaseContainerInput], stock: bool, iterations: usize) -> Duration {
    let mut batch = PreparedFlexBaseBatch::new(lines);
    let solve = |batch: &mut PreparedFlexBaseBatch| {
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

fn measure_prepared_parallel(lines: &[FlexBaseContainerInput], threads: usize, iterations: usize) -> Duration {
    if lines.is_empty() {
        return Duration::ZERO;
    }
    let threads = threads.max(1).min(lines.len());
    let chunk_size = lines.len().div_ceil(threads);
    let input_shards: Vec<Vec<FlexBaseContainerInput>> = lines.chunks(chunk_size).map(|chunk| chunk.to_vec()).collect();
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
                let mut batch = PreparedFlexBaseBatch::new(&inputs);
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

fn report_suite(name: &str, lines: &[FlexBaseContainerInput], iterations: usize, threads: usize) {
    let container_count = lines.len();
    let items = item_count(lines);
    let mut stock_batch = PreparedFlexBaseBatch::new(lines);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut research_batch = PreparedFlexBaseBatch::new(lines);
    research_batch.reset();
    research_batch.solve_research();
    let research_outputs = research_batch.outputs();
    for (index, (expected, actual)) in stock_outputs.iter().zip(research_outputs.iter()).enumerate() {
        let diff = field_max_difference(actual, expected);
        assert!(diff <= 0.1, "{name}: candidate differs by {diff} on container {index}");
    }
    let stock_time = measure_prepared_sequential(lines, true, iterations);
    let research_time = measure_prepared_sequential(lines, false, iterations);
    let parallel_time = measure_prepared_parallel(lines, threads, iterations);
    let print = |label: &str, duration: Duration| {
        let ns_per_container = duration.as_secs_f64() * 1e9 / container_count as f64;
        let ns_per_item = duration.as_secs_f64() * 1e9 / items as f64;
        println!(
            "  {label:<18} {:>9.3} ms  {:>8.1} ns/container  {:>7.1} ns/item",
            duration.as_secs_f64() * 1e3,
            ns_per_container,
            ns_per_item,
        );
    };
    println!(
        "{name}: {} containers, {} items, {:.2} items/container, {} threads (prepared core)",
        container_count,
        items,
        items as f64 / container_count.max(1) as f64,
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
    println!("within-container item-parallel candidate (threads spawned per container, 2 trials):");
    for item_count in [4usize, 100] {
        let lines: Vec<_> = (0..128).map(|_| synthetic_container(FlexDirection::Row, item_count, &mut rng)).collect();
        let sequential = measure_prepared_sequential(&lines, false, 2);
        let seq_ns = sequential.as_secs_f64() * 1e9 / lines.len() as f64;
        let mut best_two = Duration::MAX;
        let mut best_four = Duration::MAX;
        for _ in 0..2 {
            let start = Instant::now();
            for line in &lines {
                black_box(solve_container_research_items_parallel(line, 2).expect("supported container"));
            }
            best_two = best_two.min(start.elapsed());
            let start = Instant::now();
            for line in &lines {
                black_box(solve_container_research_items_parallel(line, 4).expect("supported container"));
            }
            best_four = best_four.min(start.elapsed());
        }
        println!(
            "  {item_count:>3} items: sequential {:.1} ns/container, 2 threads {:.1} ns/container, 4 threads {:.1} ns/container",
            seq_ns,
            best_two.as_secs_f64() * 1e9 / lines.len() as f64,
            best_four.as_secs_f64() * 1e9 / lines.len() as f64,
        );
    }
}

#[cfg(feature = "research-flex-base-gpu")]
fn report_gpu_suite(name: &str, lines: &[FlexBaseContainerInput], iterations: usize, threads: usize) {
    let solver = match GpuFlexBaseSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("{name}: GPU unavailable: {error}");
            return;
        }
    };
    let mut stock_batch = PreparedFlexBaseBatch::new(lines);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut best_serial_ns = f64::INFINITY;
    let mut best_serial_wall = Duration::MAX;
    let mut best_workgroup_ns = f64::INFINITY;
    let mut best_workgroup_wall = Duration::MAX;
    for _ in 0..iterations {
        let start = Instant::now();
        let (serial_outputs, serial_ns) = solver.solve_batch_timed_with_kernel(lines, GpuFlexBaseKernel::SerialPerItem);
        best_serial_wall = best_serial_wall.min(start.elapsed());
        let start = Instant::now();
        let (workgroup_outputs, workgroup_ns) =
            solver.solve_batch_timed_with_kernel(lines, GpuFlexBaseKernel::WorkgroupPerContainer);
        best_workgroup_wall = best_workgroup_wall.min(start.elapsed());
        for (index, expected) in stock_outputs.iter().enumerate() {
            let serial = serial_outputs[index].as_ref().expect("supported container should produce GPU output");
            let serial_diff = field_max_difference(serial, expected);
            assert!(serial_diff <= 0.1, "{name}: GPU serial differs by {serial_diff}");
            let workgroup = workgroup_outputs[index].as_ref().expect("supported container should produce GPU output");
            let workgroup_diff = field_max_difference(workgroup, expected);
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
    let container_count = lines.len();
    let items = item_count(lines);
    let print = |label: &str, seconds: f64| {
        let ns_per_container = seconds * 1e9 / container_count as f64;
        let ns_per_item = seconds * 1e9 / items as f64;
        println!(
            "  {label:<19} {:>9.3} ms  {:>8.1} ns/container  {:>7.1} ns/item",
            seconds * 1e3,
            ns_per_container,
            ns_per_item,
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

#[cfg(feature = "research-flex-base-gpu")]
fn report_kernel_crossover(iterations: usize) {
    let solver = match GpuFlexBaseSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("GPU crossover unavailable: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    println!("GPU kernel crossover (1000 containers per size, compute-pass ns/item):");
    for container_items in [1usize, 2, 4, 8, 16, 32, 64, 100, 128, 200, 512] {
        let lines: Vec<_> =
            (0..1000).map(|_| synthetic_container(FlexDirection::Row, container_items, &mut rng)).collect();
        let items = item_count(lines.as_slice());
        let mut serial_ns = f64::INFINITY;
        let mut workgroup_ns = f64::INFINITY;
        for _ in 0..iterations {
            let serial = solver.solve_batch_timed_with_kernel(&lines, GpuFlexBaseKernel::SerialPerItem).1;
            let workgroup = solver.solve_batch_timed_with_kernel(&lines, GpuFlexBaseKernel::WorkgroupPerContainer).1;
            if let Some(ns) = serial {
                serial_ns = serial_ns.min(ns);
            }
            if let Some(ns) = workgroup {
                workgroup_ns = workgroup_ns.min(ns);
            }
        }
        if serial_ns.is_finite() && workgroup_ns.is_finite() {
            println!(
                "  {container_items:>3} items/container: serial {:.1} ns/item, workgroup {:.1} ns/item, workgroup/serial {:.2}x",
                serial_ns / items as f64,
                workgroup_ns / items as f64,
                workgroup_ns / serial_ns,
            );
        }
    }
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let captured_all = capture_taffy_workload(7);
    let all_items = item_count(&captured_all);
    let supported_items: usize = captured_all
        .iter()
        .map(|container| {
            container
                .items
                .iter()
                .filter(|item| {
                    let mut single = container.clone();
                    single.items = vec![**item];
                    research_supported(&single)
                })
                .count()
        })
        .sum();
    let supported_containers: Vec<_> =
        capture_taffy_workload(10).into_iter().filter(|container| research_supported(container)).collect();
    println!(
        "captured workload: {} containers, {} items, {} fully-supported containers, {} supported items ({:.1}% item coverage)",
        captured_all.len(),
        all_items,
        captured_all.iter().filter(|container| research_supported(container)).count(),
        supported_items,
        100.0 * supported_items as f64 / all_items.max(1) as f64,
    );
    println!(
        "captured all-supported corpus: {} containers, {} items",
        supported_containers.len(),
        item_count(&supported_containers)
    );

    let corpus_all = repeat_to_size(&captured_all, 5000);
    report_suite("captured mixed corpus", &corpus_all, 5, threads);
    let corpus_supported = repeat_to_size(&supported_containers, 5000);
    report_suite("captured supported containers", &corpus_supported, 5, threads);

    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let short_lines: Vec<_> = (0..5000).map(|_| synthetic_container(FlexDirection::Row, 4, &mut rng)).collect();
    report_suite("synthetic 4-item containers", &short_lines, 5, threads);

    let long_lines: Vec<_> = (0..2000).map(|_| synthetic_container(FlexDirection::Row, 100, &mut rng)).collect();
    report_suite("synthetic 100-item containers", &long_lines, 5, threads);
    report_within_unit_cpu();

    #[cfg(feature = "research-flex-base-gpu")]
    {
        report_gpu_suite("captured supported containers", &corpus_supported, 5, threads);
        report_gpu_suite("synthetic 4-item containers", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-item containers", &long_lines, 5, threads);
        report_kernel_crossover(5);
    }
}
