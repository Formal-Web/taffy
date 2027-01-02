//! Fine-grained benchmark for CSS Flexbox §9.3 flex line collection on
//! prepared item hypothetical outer main sizes.
//!
//! Measures solver cores on prepared containers; input conversion, per-call
//! allocations, and thread-pool setup happen outside the timed region. GPU
//! compute time is timestamp-query kernel time only; conversion, upload,
//! dispatch and readback are reported separately and are architecture-level.
//!
//! Run with:
//!   cargo run --release --features research-flex-lines --example flex_lines_research_bench
//!   cargo run --release --features research-flex-lines-gpu --example flex_lines_research_bench

use std::hint::black_box;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use taffy::compute::flex_lines_research::{
    FlexLinesContainerInput, PreparedFlexLinesBatch, research_supported, solve_container_research_items_parallel,
    start_capture, stop_capture,
};
#[cfg(feature = "research-flex-lines-gpu")]
use taffy::compute::flex_lines_research_gpu::{GpuFlexLinesKernel, GpuFlexLinesSolver};
use taffy::prelude::*;
use taffy::style::AvailableSpace;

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

fn synthetic_container(item_count: usize, rng: &mut Rng) -> FlexLinesContainerInput {
    let avg_item = rng.range(20.0, 70.0);
    let gap = rng.range(0.0, 12.0);
    let available = (avg_item + gap) * (1.0 + rng.range(0.6, 2.0) * (item_count.min(8) as f32));
    let items = (0..item_count).map(|_| rng.range(avg_item * 0.5, avg_item * 1.5)).collect();
    FlexLinesContainerInput {
        dir: FlexDirection::Row,
        is_wrap: true,
        known_main_size_is_definite: true,
        has_definite_main_size: true,
        available_space_main: AvailableSpace::Definite(available),
        min_size_main: None,
        max_size_main: None,
        gap_main: gap,
        item_hypothetical_outer_main: items,
    }
}

fn random_flex_tree(rng: &mut Rng) -> (TaffyTree<()>, NodeId) {
    let mut tree = TaffyTree::new();
    let child_count = 1 + rng.below(10);
    let children: Vec<_> = (0..child_count)
        .map(|index| {
            let width = rng.range(20.0, 120.0);
            tree.new_leaf(Style {
                size: Size { width: length(width), height: length(20.0 + (index % 4) as f32 * 8.0) },
                flex_grow: if rng.below(2) == 0 { rng.range(0.0, 2.0) } else { 0.0 },
                flex_shrink: rng.range(0.0, 2.0),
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
                flex_wrap: if rng.below(2) == 0 { FlexWrap::Wrap } else { FlexWrap::NoWrap },
                size: Size {
                    width: if rng.below(4) == 0 { auto() } else { length(rng.range(120.0, 420.0)) },
                    height: if rng.below(4) == 0 { auto() } else { length(rng.range(100.0, 320.0)) },
                },
                gap: Size { width: length(rng.range(0.0, 14.0)), height: length(rng.range(0.0, 14.0)) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    (tree, root)
}

fn capture_taffy_workload() -> Vec<FlexLinesContainerInput> {
    let mut rng = Rng(0x5eed_11e5_0000_0001);
    start_capture();
    for _ in 0..400 {
        let (mut tree, root) = random_flex_tree(&mut rng);
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    }
    stop_capture()
}

fn repeat_to_size(containers: &[FlexLinesContainerInput], count: usize) -> Vec<FlexLinesContainerInput> {
    let mut batch = Vec::with_capacity(count);
    while batch.len() < count {
        batch.extend(containers.iter().cloned());
    }
    batch.truncate(count);
    batch
}

fn item_count(containers: &[FlexLinesContainerInput]) -> usize {
    containers.iter().map(|container| container.item_hypothetical_outer_main.len()).sum()
}

fn measure_prepared_sequential(containers: &[FlexLinesContainerInput], stock: bool, iterations: usize) -> Duration {
    let mut batch = PreparedFlexLinesBatch::new(containers);
    let solve = |batch: &mut PreparedFlexLinesBatch| {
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

fn measure_prepared_parallel(containers: &[FlexLinesContainerInput], threads: usize, iterations: usize) -> Duration {
    if containers.is_empty() {
        return Duration::ZERO;
    }
    let threads = threads.max(1).min(containers.len());
    let chunk_size = containers.len().div_ceil(threads);
    let input_shards: Vec<Vec<FlexLinesContainerInput>> =
        containers.chunks(chunk_size).map(|chunk| chunk.to_vec()).collect();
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
                let mut batch = PreparedFlexLinesBatch::new(&inputs);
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

fn report_suite(name: &str, containers: &[FlexLinesContainerInput], iterations: usize, threads: usize) {
    let container_count = containers.len();
    let items = item_count(containers);
    let mut stock_batch = PreparedFlexLinesBatch::new(containers);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut research_batch = PreparedFlexLinesBatch::new(containers);
    research_batch.reset();
    research_batch.solve_research();
    let research_outputs = research_batch.outputs();
    assert_eq!(research_outputs, stock_outputs, "{name}: candidate differs from stock");
    let stock_time = measure_prepared_sequential(containers, true, iterations);
    let research_time = measure_prepared_sequential(containers, false, iterations);
    let parallel_time = measure_prepared_parallel(containers, threads, iterations);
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
    println!("within-container prefix-parallel candidate (threads spawned per container, 2 trials):");
    for item_count in [4usize, 100] {
        let containers: Vec<_> = (0..128).map(|_| synthetic_container(item_count, &mut rng)).collect();
        let sequential = measure_prepared_sequential(&containers, false, 2);
        let seq_ns = sequential.as_secs_f64() * 1e9 / containers.len() as f64;
        let mut best_two = Duration::MAX;
        let mut best_four = Duration::MAX;
        let exact_containers: Vec<_> = containers
            .iter()
            .map(|container| {
                let mut exact = container.clone();
                exact.gap_main = container.gap_main.floor();
                exact.available_space_main = AvailableSpace::Definite(120.0);
                let items = exact
                    .item_hypothetical_outer_main
                    .iter()
                    .enumerate()
                    .map(|(index, value)| ((value.floor().abs() as usize + index) % 60) as f32)
                    .collect();
                exact.item_hypothetical_outer_main = items;
                exact
            })
            .collect();
        for _ in 0..2 {
            let start = Instant::now();
            for container in &exact_containers {
                black_box(solve_container_research_items_parallel(container, 2).expect("supported container"));
            }
            best_two = best_two.min(start.elapsed());
            let start = Instant::now();
            for container in &exact_containers {
                black_box(solve_container_research_items_parallel(container, 4).expect("supported container"));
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

#[cfg(feature = "research-flex-lines-gpu")]
fn report_gpu_suite(name: &str, containers: &[FlexLinesContainerInput], iterations: usize, threads: usize) {
    let solver = match GpuFlexLinesSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("{name}: GPU unavailable: {error}");
            return;
        }
    };
    let mut stock_batch = PreparedFlexLinesBatch::new(containers);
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
            solver.solve_batch_timed_with_kernel(containers, GpuFlexLinesKernel::SerialPerContainer);
        best_serial_wall = best_serial_wall.min(start.elapsed());
        let start = Instant::now();
        let (workgroup_outputs, workgroup_ns) =
            solver.solve_batch_timed_with_kernel(containers, GpuFlexLinesKernel::WorkgroupPerContainer);
        best_workgroup_wall = best_workgroup_wall.min(start.elapsed());
        for (index, expected) in stock_outputs.iter().enumerate() {
            let serial = serial_outputs[index].as_ref().expect("supported container should produce GPU output");
            assert_eq!(serial, expected, "{name}: GPU serial differs on container {index}");
            let workgroup = workgroup_outputs[index].as_ref().expect("supported container should produce GPU output");
            assert_eq!(workgroup, expected, "{name}: GPU workgroup differs on container {index}");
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

#[cfg(feature = "research-flex-lines-gpu")]
fn report_kernel_crossover(iterations: usize) {
    let solver = match GpuFlexLinesSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("GPU crossover unavailable: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    println!("GPU kernel crossover (1000 containers per size, compute-pass ns/item):");
    for container_items in [1usize, 2, 4, 8, 16, 32, 64, 100, 128, 200, 256, 512] {
        let containers: Vec<_> = (0..1000).map(|_| synthetic_container(container_items, &mut rng)).collect();
        let items = item_count(containers.as_slice());
        let mut serial_ns = f64::INFINITY;
        let mut workgroup_ns = f64::INFINITY;
        for _ in 0..iterations {
            let serial = solver.solve_batch_timed_with_kernel(&containers, GpuFlexLinesKernel::SerialPerContainer).1;
            let workgroup =
                solver.solve_batch_timed_with_kernel(&containers, GpuFlexLinesKernel::WorkgroupPerContainer).1;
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
    let captured = capture_taffy_workload();
    let all_items = item_count(&captured);
    let supported_containers: Vec<_> =
        captured.iter().filter(|container| research_supported(container)).cloned().collect();
    let supported_items: usize =
        supported_containers.iter().map(|container| container.item_hypothetical_outer_main.len()).sum();
    println!(
        "captured workload: {} containers, {} items, {} supported containers, {} supported items ({:.1}% item coverage)",
        captured.len(),
        all_items,
        supported_containers.len(),
        supported_items,
        100.0 * supported_items as f64 / all_items.max(1) as f64,
    );

    let corpus_all = repeat_to_size(&captured, 5000);
    report_suite("captured mixed corpus", &corpus_all, 5, threads);
    let supported_source: &[FlexLinesContainerInput] =
        if supported_containers.is_empty() { &captured } else { &supported_containers };
    let corpus_supported = repeat_to_size(supported_source, 5000);
    report_suite("captured supported containers", &corpus_supported, 5, threads);

    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let short_lines: Vec<_> = (0..5000).map(|_| synthetic_container(4, &mut rng)).collect();
    report_suite("synthetic 4-item containers", &short_lines, 5, threads);

    let long_lines: Vec<_> = (0..2000).map(|_| synthetic_container(100, &mut rng)).collect();
    report_suite("synthetic 100-item containers", &long_lines, 5, threads);
    report_within_unit_cpu();

    #[cfg(feature = "research-flex-lines-gpu")]
    {
        let supported = if supported_containers.is_empty() { &short_lines } else { &corpus_supported };
        report_gpu_suite("captured supported containers", supported, 5, threads);
        report_gpu_suite("synthetic 4-item containers", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-item containers", &long_lines, 5, threads);
        report_kernel_crossover(5);
    }
}
