//! Fine-grained benchmark for CSS Flexbox §9.4 cross size determination:
//! hypothetical item cross sizes, baselines, and line cross sizes on prepared
//! item measurements.
//!
//! Run with:
//!   cargo run --release --features research-flex-cross --example flex_cross_research_bench
//!   cargo run --release --features research-flex-cross-gpu --example flex_cross_research_bench

use std::hint::black_box;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use taffy::compute::flex_cross_research::{
    CrossSizeStyle, FlexCrossContainerInput, FlexCrossItemInput, FlexCrossLineInput, PreparedFlexCrossBatch,
    research_supported, solve_container_research_line_parallel, start_capture, stop_capture,
};
#[cfg(feature = "research-flex-cross-gpu")]
use taffy::compute::flex_cross_research_gpu::{GpuFlexCrossKernel, GpuFlexCrossSolver};
use taffy::geometry::{Point, Rect, Size};
use taffy::prelude::*;
use taffy::style::{AlignSelf, AvailableSpace, FlexDirection, Overflow};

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

fn is_row(dir: FlexDirection) -> bool {
    matches!(dir, FlexDirection::Row | FlexDirection::RowReverse)
}

fn synthetic_item(dir: FlexDirection, rng: &mut Rng) -> FlexCrossItemInput {
    let align_self = if rng.below(4) == 0 {
        AlignSelf::BASELINE
    } else if rng.below(4) == 0 {
        AlignSelf::STRETCH
    } else {
        AlignSelf::NORMAL
    };
    let mut item = FlexCrossItemInput {
        target_size: Size { width: 60.0, height: 40.0 },
        size: Size::NONE,
        cross_size_style: if rng.below(5) == 0 { CrossSizeStyle::MinContent } else { CrossSizeStyle::Auto },
        min_size: Size::NONE,
        max_size: Size::NONE,
        aspect_ratio: None,
        align_self,
        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
        margin: Rect::ZERO,
        margin_is_auto: Rect { left: false, right: false, top: false, bottom: false },
        padding: Rect::ZERO,
        border: Rect::ZERO,
        flex_basis_is_definite: true,
        hypothetical_inner_size: Size { width: 60.0, height: 0.0 },
        hypothetical_outer_size: Size { width: 60.0, height: 0.0 },
        measured_cross_size: rng.range(0.0, 120.0),
        baseline_height: rng.range(0.0, 80.0),
        baseline_first: if rng.below(2) == 0 { Some(rng.range(0.0, 40.0)) } else { None },
        baseline: 0.0,
    };
    if rng.below(3) == 0 {
        if is_row(dir) {
            item.size.height = Some(rng.range(0.0, 100.0));
        } else {
            item.size.width = Some(rng.range(0.0, 100.0));
        }
    }
    if rng.below(4) == 0 {
        if is_row(dir) {
            item.margin.top = 2.0;
            item.margin.bottom = rng.range(0.0, 8.0);
        } else {
            item.margin.left = 2.0;
            item.margin.right = rng.range(0.0, 8.0);
        }
    }
    item
}

fn synthetic_container(item_count: usize, lines: usize, rng: &mut Rng) -> FlexCrossContainerInput {
    let dir = if rng.below(2) == 0 { FlexDirection::Row } else { FlexDirection::Column };
    let per_line = (item_count / lines).max(1);
    let mut remaining = item_count;
    let line_inputs = (0..lines)
        .map(|_| {
            let count = remaining.min(per_line);
            remaining -= count;
            FlexCrossLineInput { items: (0..count).map(|_| synthetic_item(dir, rng)).collect() }
        })
        .filter(|line| !line.items.is_empty())
        .collect();
    let mut node_size = Size::NONE;
    let mut min_size = Size::NONE;
    let mut max_size = Size::NONE;
    let mut content_box_inset = Rect::ZERO;
    if is_row(dir) {
        node_size.height = if rng.below(2) == 0 { Some(rng.range(100.0, 300.0)) } else { None };
        min_size.height = if rng.below(3) == 0 { Some(rng.range(0.0, 80.0)) } else { None };
        max_size.height = if rng.below(3) == 0 { Some(rng.range(100.0, 320.0)) } else { None };
        content_box_inset.top = 4.0;
        content_box_inset.bottom = 4.0;
    } else {
        node_size.width = if rng.below(2) == 0 { Some(rng.range(100.0, 300.0)) } else { None };
        min_size.width = if rng.below(3) == 0 { Some(rng.range(0.0, 80.0)) } else { None };
        max_size.width = if rng.below(3) == 0 { Some(rng.range(100.0, 320.0)) } else { None };
        content_box_inset.left = 4.0;
        content_box_inset.right = 4.0;
    }
    FlexCrossContainerInput {
        dir,
        is_wrap: lines > 1 || rng.below(2) == 0,
        line_count: None,
        gap_cross: rng.range(0.0, 10.0),
        node_size,
        min_size,
        max_size,
        content_box_inset,
        node_inner_size: Size { width: Some(300.0), height: Some(200.0) },
        container_size: Size { width: 300.0, height: 200.0 },
        available_space: Size { width: AvailableSpace::Definite(300.0), height: AvailableSpace::Definite(200.0) },
        has_definite_main_size: true,
        has_definite_cross_size: (if is_row(dir) { node_size.height } else { node_size.width }).is_some(),
        lines: line_inputs,
    }
}

fn random_flex_tree(rng: &mut Rng) -> (TaffyTree<()>, NodeId) {
    let mut tree = TaffyTree::new();
    let child_count = 1 + rng.below(8);
    let children: Vec<_> = (0..child_count)
        .map(|_index| {
            tree.new_leaf(Style {
                size: Size {
                    width: if rng.below(3) == 0 { auto() } else { length(rng.range(20.0, 110.0)) },
                    height: if rng.below(3) == 0 { auto() } else { length(rng.range(20.0, 90.0)) },
                },
                align_self: if rng.below(3) == 0 { Some(AlignSelf::BASELINE) } else { None },
                margin: Rect {
                    left: length(rng.range(0.0, 6.0)),
                    right: length(rng.range(0.0, 6.0)),
                    top: length(rng.range(0.0, 6.0)),
                    bottom: length(rng.range(0.0, 6.0)),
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
                flex_wrap: if rng.below(2) == 0 { FlexWrap::Wrap } else { FlexWrap::NoWrap },
                align_items: if rng.below(2) == 0 { AlignItems::BASELINE } else { AlignItems::NORMAL },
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

fn capture_taffy_workload() -> Vec<FlexCrossContainerInput> {
    let mut rng = Rng(0x5eed_c205_0000_0001);
    start_capture();
    for _ in 0..400 {
        let (mut tree, root) = random_flex_tree(&mut rng);
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    }
    stop_capture()
}

fn repeat_to_size(containers: &[FlexCrossContainerInput], count: usize) -> Vec<FlexCrossContainerInput> {
    let mut batch = Vec::with_capacity(count);
    while batch.len() < count {
        batch.extend(containers.iter().cloned());
    }
    batch.truncate(count);
    batch
}

fn item_count(containers: &[FlexCrossContainerInput]) -> usize {
    containers.iter().map(|c| c.lines.iter().map(|l| l.items.len()).sum::<usize>()).sum()
}

fn line_count(containers: &[FlexCrossContainerInput]) -> usize {
    containers.iter().map(|c| c.lines.len()).sum()
}

fn measure_prepared_sequential(containers: &[FlexCrossContainerInput], stock: bool, iterations: usize) -> Duration {
    let mut batch = PreparedFlexCrossBatch::new(containers);
    let solve = |batch: &mut PreparedFlexCrossBatch| {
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

fn measure_prepared_parallel(containers: &[FlexCrossContainerInput], threads: usize, iterations: usize) -> Duration {
    if containers.is_empty() {
        return Duration::ZERO;
    }
    let threads = threads.max(1).min(containers.len());
    let chunk_size = containers.len().div_ceil(threads);
    let shards: Vec<Vec<FlexCrossContainerInput>> = containers.chunks(chunk_size).map(|c| c.to_vec()).collect();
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
                let mut batch = PreparedFlexCrossBatch::new(&inputs);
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

fn report_suite(name: &str, containers: &[FlexCrossContainerInput], iterations: usize, threads: usize) {
    let container_count = containers.len();
    let items = item_count(containers);
    let lines = line_count(containers);
    let mut stock_batch = PreparedFlexCrossBatch::new(containers);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut research_batch = PreparedFlexCrossBatch::new(containers);
    research_batch.reset();
    research_batch.solve_research();
    let research_outputs = research_batch.outputs();
    for (index, (actual, expected)) in research_outputs.iter().zip(stock_outputs.iter()).enumerate() {
        assert_eq!(actual.lines.len(), expected.lines.len(), "{name}: container {index} line count");
        for (line_index, (a, e)) in actual.lines.iter().zip(expected.lines.iter()).enumerate() {
            assert!(
                (a.cross_size - e.cross_size).abs() <= 0.1,
                "{name}: container {index} line {line_index} cross diff {} vs {}",
                a.cross_size,
                e.cross_size
            );
        }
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

#[cfg(feature = "research-flex-cross-gpu")]
fn report_gpu_suite(name: &str, containers: &[FlexCrossContainerInput], iterations: usize, threads: usize) {
    let solver = match GpuFlexCrossSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("{name}: GPU unavailable: {error}");
            return;
        }
    };
    let mut stock_batch = PreparedFlexCrossBatch::new(containers);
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
            solver.solve_batch_timed_with_kernel(containers, GpuFlexCrossKernel::SerialPerLine);
        best_serial_wall = best_serial_wall.min(start.elapsed());
        let start = Instant::now();
        let (workgroup_outputs, workgroup_ns) =
            solver.solve_batch_timed_with_kernel(containers, GpuFlexCrossKernel::WorkgroupPerLine);
        best_workgroup_wall = best_workgroup_wall.min(start.elapsed());
        for (index, expected) in stock_outputs.iter().enumerate() {
            let serial = serial_outputs[index].as_ref().expect("supported container should produce GPU output");
            assert_eq!(serial.lines.len(), expected.lines.len());
            let workgroup = workgroup_outputs[index].as_ref().expect("supported container should produce GPU output");
            assert_eq!(workgroup.lines.len(), expected.lines.len());
            for (line_index, (a, e)) in serial.lines.iter().zip(expected.lines.iter()).enumerate() {
                assert!((a.cross_size - e.cross_size).abs() <= 0.1, "{name}: GPU serial cross {index}/{line_index}");
                for (ai, ei) in a.items.iter().zip(e.items.iter()) {
                    assert!((ai.hypothetical_inner.width - ei.hypothetical_inner.width).abs() <= 0.1);
                    assert!((ai.hypothetical_inner.height - ei.hypothetical_inner.height).abs() <= 0.1);
                    assert!((ai.hypothetical_outer.width - ei.hypothetical_outer.width).abs() <= 0.1);
                    assert!((ai.hypothetical_outer.height - ei.hypothetical_outer.height).abs() <= 0.1);
                    assert!((ai.baseline - ei.baseline).abs() <= 0.1);
                }
            }
            for (line_index, (a, e)) in workgroup.lines.iter().zip(expected.lines.iter()).enumerate() {
                assert!((a.cross_size - e.cross_size).abs() <= 0.1, "{name}: GPU workgroup cross {index}/{line_index}");
                for (ai, ei) in a.items.iter().zip(e.items.iter()) {
                    assert!((ai.hypothetical_inner.width - ei.hypothetical_inner.width).abs() <= 0.1);
                    assert!((ai.hypothetical_inner.height - ei.hypothetical_inner.height).abs() <= 0.1);
                    assert!((ai.hypothetical_outer.width - ei.hypothetical_outer.width).abs() <= 0.1);
                    assert!((ai.hypothetical_outer.height - ei.hypothetical_outer.height).abs() <= 0.1);
                    assert!((ai.baseline - ei.baseline).abs() <= 0.1);
                }
            }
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

#[cfg(feature = "research-flex-cross-gpu")]
fn report_kernel_crossover(iterations: usize) {
    let solver = match GpuFlexCrossSolver::new() {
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
            let serial = solver.solve_batch_timed_with_kernel(&containers, GpuFlexCrossKernel::SerialPerLine).1;
            let workgroup = solver.solve_batch_timed_with_kernel(&containers, GpuFlexCrossKernel::WorkgroupPerLine).1;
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
    let supported_source: &[FlexCrossContainerInput] = if supported.is_empty() { &captured } else { &supported };
    let corpus_supported = repeat_to_size(supported_source, 5000);
    report_suite("captured supported containers", &corpus_supported, 5, threads);

    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let short_lines: Vec<_> = (0..5000).map(|_| synthetic_container(4, 1, &mut rng)).collect();
    report_suite("synthetic 4-item lines", &short_lines, 5, threads);
    let long_lines: Vec<_> = (0..2000).map(|_| synthetic_container(100, 1, &mut rng)).collect();
    report_suite("synthetic 100-item lines", &long_lines, 5, threads);
    report_within_unit_cpu();

    #[cfg(feature = "research-flex-cross-gpu")]
    {
        report_gpu_suite("captured supported containers", &corpus_supported, 5, threads);
        report_gpu_suite("synthetic 4-item lines", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-item lines", &long_lines, 5, threads);
        report_kernel_crossover(5);
    }
}
