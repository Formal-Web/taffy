//! Fine-grained benchmark for CSS Grid §12.8 track alignment on finite track
//! lists. GPU compute time is timestamp-query kernel time only; data-layout
//! conversion, upload, dispatch and readback are architectural costs reported
//! separately by the wave/integration work.

use std::hint::black_box;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use taffy::compute::grid_align_research::{
    GridAlignAxisInput, GridAlignTrackInput, PreparedGridAlignBatch, research_supported,
    solve_axis_research_within_unit_parallel, start_capture, stop_capture,
};
#[cfg(feature = "research-grid-align-gpu")]
use taffy::compute::grid_align_research_gpu::{GpuGridAlignKernel, GpuGridAlignSolver};
use taffy::geometry::Line;
use taffy::prelude::*;
use taffy::style::AlignContent;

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

const ALIGNMENTS: [AlignContent; 9] = [
    AlignContent::START,
    AlignContent::END,
    AlignContent::FLEX_START,
    AlignContent::FLEX_END,
    AlignContent::CENTER,
    AlignContent::STRETCH,
    AlignContent::SPACE_BETWEEN,
    AlignContent::SPACE_AROUND,
    AlignContent::SPACE_EVENLY,
];

fn random_track_component(rng: &mut Rng) -> GridTemplateComponent<String> {
    let track = match rng.below(3) {
        0 => TrackSizingFunction {
            min: MinTrackSizingFunction::AUTO,
            max: MaxTrackSizingFunction::length(rng.range(10.0, 100.0)),
        },
        1 => TrackSizingFunction {
            min: MinTrackSizingFunction::AUTO,
            max: MaxTrackSizingFunction::length(rng.range(10.0, 120.0)),
        },
        _ => TrackSizingFunction {
            min: MinTrackSizingFunction::AUTO,
            max: MaxTrackSizingFunction::fr(rng.range(0.5, 3.0)),
        },
    };
    GridTemplateComponent::Single(track)
}

fn random_grid_tree(rng: &mut Rng) -> (TaffyTree<()>, NodeId) {
    let mut tree = TaffyTree::new();
    let child_count = 1 + rng.below(12);
    let children: Vec<_> = (0..child_count)
        .map(|_| {
            tree.new_leaf(Style {
                size: Size { width: length(rng.range(5.0, 80.0)), height: length(rng.range(5.0, 80.0)) },
                ..Default::default()
            })
            .unwrap()
        })
        .collect();
    let column_count = 1 + rng.below(6);
    let row_count = 1 + rng.below(4);
    let columns: Vec<_> = (0..column_count).map(|_| random_track_component(rng)).collect();
    let rows: Vec<_> = (0..row_count).map(|_| random_track_component(rng)).collect();
    let root = tree
        .new_with_children(
            Style {
                display: Display::Grid,
                grid_template_columns: columns,
                grid_template_rows: rows,
                gap: Size { width: length(rng.range(0.0, 16.0)), height: length(rng.range(0.0, 12.0)) },
                justify_content: ALIGNMENTS[rng.below(ALIGNMENTS.len())],
                align_content: ALIGNMENTS[rng.below(ALIGNMENTS.len())],
                size: Size { width: length(rng.range(100.0, 900.0)), height: length(rng.range(100.0, 700.0)) },
                ..Default::default()
            },
            &children,
        )
        .unwrap();
    (tree, root)
}

fn capture_taffy_workload() -> Vec<GridAlignAxisInput> {
    let mut rng = Rng(0x5eed_a116_0000_0001);
    start_capture();
    for _ in 0..200 {
        let (mut tree, root) = random_grid_tree(&mut rng);
        tree.compute_layout(root, Size::MAX_CONTENT).unwrap();
    }
    stop_capture()
}

fn in_domain_axis(track_count: usize, rng: &mut Rng) -> GridAlignAxisInput {
    let tracks: Vec<_> = (0..track_count)
        .map(|index| {
            let is_gutter = index % 2 == 0;
            GridAlignTrackInput {
                base_size: if is_gutter { rng.range(0.0, 20.0) } else { rng.range(0.0, 200.0) },
                is_collapsed: rng.below(8) == 0,
            }
        })
        .collect();
    let used: f32 = tracks.iter().map(|track| track.base_size).sum();
    GridAlignAxisInput {
        content_box_size: used + rng.range(-100.0, 500.0),
        padding: Line { start: rng.range(0.0, 30.0), end: rng.range(0.0, 30.0) },
        border: Line { start: rng.range(0.0, 10.0), end: rng.range(0.0, 10.0) },
        tracks,
        alignment: ALIGNMENTS[rng.below(ALIGNMENTS.len())],
        axis_is_reversed: rng.below(2) == 0,
    }
}

fn max_difference(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual.iter().zip(expected.iter()).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max)
}

fn repeat_to_size(lines: &[GridAlignAxisInput], count: usize) -> Vec<GridAlignAxisInput> {
    let mut batch = Vec::with_capacity(count);
    while batch.len() < count {
        batch.extend(lines.iter().cloned());
    }
    batch.truncate(count);
    batch
}

fn measure_prepared_sequential(lines: &[GridAlignAxisInput], stock: bool, iterations: usize) -> Duration {
    let mut batch = PreparedGridAlignBatch::new(lines);
    let solve = |batch: &mut PreparedGridAlignBatch| {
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

fn measure_prepared_parallel(lines: &[GridAlignAxisInput], threads: usize, iterations: usize) -> Duration {
    if lines.is_empty() {
        return Duration::ZERO;
    }
    let threads = threads.max(1).min(lines.len());
    let chunk_size = lines.len().div_ceil(threads);
    let input_shards: Vec<Vec<GridAlignAxisInput>> = lines.chunks(chunk_size).map(|chunk| chunk.to_vec()).collect();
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
                let mut batch = PreparedGridAlignBatch::new(&inputs);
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

fn report_suite(name: &str, lines: &[GridAlignAxisInput], iterations: usize, threads: usize) {
    let line_count = lines.len();
    let track_count: usize = lines.iter().map(|line| line.tracks.len()).sum();
    let mut stock_batch = PreparedGridAlignBatch::new(lines);
    stock_batch.reset();
    stock_batch.solve_stock();
    let stock_outputs = stock_batch.outputs();
    let mut research_batch = PreparedGridAlignBatch::new(lines);
    research_batch.reset();
    research_batch.solve_research();
    let research_outputs = research_batch.outputs();
    for (index, (expected, actual)) in stock_outputs.iter().zip(research_outputs.iter()).enumerate() {
        let diff = max_difference(actual, expected);
        assert!(diff <= 0.1, "{name}: candidate differs by {diff} on axis {index}");
    }
    let stock_time = measure_prepared_sequential(lines, true, iterations);
    let research_time = measure_prepared_sequential(lines, false, iterations);
    let parallel_time = measure_prepared_parallel(lines, threads, iterations);
    let print = |label: &str, duration: Duration| {
        let ns_per_line = duration.as_secs_f64() * 1e9 / line_count as f64;
        let ns_per_track = duration.as_secs_f64() * 1e9 / track_count as f64;
        println!(
            "  {label:<18} {:>9.3} ms  {:>8.1} ns/axis  {:>7.1} ns/track",
            duration.as_secs_f64() * 1e3,
            ns_per_line,
            ns_per_track,
        );
    };
    println!(
        "{name}: {} axes, {} tracks, {:.2} tracks/axis, {} threads (prepared core)",
        line_count,
        track_count,
        track_count as f64 / line_count as f64,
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
    println!("within-axis CPU parallel candidate (threads spawned per axis, 2 trials):");
    for track_count in [5usize, 100] {
        let lines: Vec<_> = (0..128).map(|_| in_domain_axis(track_count, &mut rng)).collect();
        let sequential = measure_prepared_sequential(&lines, false, 2);
        let seq_ns = sequential.as_secs_f64() * 1e9 / lines.len() as f64;
        let mut best_two = Duration::MAX;
        let mut best_four = Duration::MAX;
        for _ in 0..2 {
            let start = Instant::now();
            for line in &lines {
                black_box(solve_axis_research_within_unit_parallel(line, 2).expect("supported axis"));
            }
            best_two = best_two.min(start.elapsed());
            let start = Instant::now();
            for line in &lines {
                black_box(solve_axis_research_within_unit_parallel(line, 4).expect("supported axis"));
            }
            best_four = best_four.min(start.elapsed());
        }
        println!(
            "  {track_count:>3} tracks: sequential {:.1} ns/axis, within-axis 2 threads {:.1} ns/axis, 4 threads {:.1} ns/axis",
            seq_ns,
            best_two.as_secs_f64() * 1e9 / lines.len() as f64,
            best_four.as_secs_f64() * 1e9 / lines.len() as f64,
        );
    }
}

#[cfg(feature = "research-grid-align-gpu")]
fn report_gpu_suite(name: &str, lines: &[GridAlignAxisInput], iterations: usize, threads: usize) {
    let solver = match GpuGridAlignSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("{name}: GPU unavailable: {error}");
            return;
        }
    };
    let mut stock_batch = PreparedGridAlignBatch::new(lines);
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
            solver.solve_batch_timed_with_kernel(lines, GpuGridAlignKernel::SerialPerAxis);
        best_serial_wall = best_serial_wall.min(start.elapsed());
        let start = Instant::now();
        let (workgroup_outputs, workgroup_ns) =
            solver.solve_batch_timed_with_kernel(lines, GpuGridAlignKernel::WorkgroupPerAxis);
        best_workgroup_wall = best_workgroup_wall.min(start.elapsed());
        for (index, expected) in stock_outputs.iter().enumerate() {
            let serial = serial_outputs[index].as_ref().expect("supported axis should produce GPU output");
            let serial_diff = max_difference(serial, expected);
            assert!(serial_diff <= 0.1, "{name}: GPU serial differs by {serial_diff}");
            let workgroup = workgroup_outputs[index].as_ref().expect("supported axis should produce GPU output");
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
    let track_count: usize = lines.iter().map(|line| line.tracks.len()).sum();
    let print = |label: &str, seconds: f64| {
        let ns_per_line = seconds * 1e9 / line_count as f64;
        let ns_per_track = seconds * 1e9 / track_count as f64;
        println!(
            "  {label:<19} {:>9.3} ms  {:>8.1} ns/axis  {:>7.1} ns/track",
            seconds * 1e3,
            ns_per_line,
            ns_per_track,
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

#[cfg(feature = "research-grid-align-gpu")]
fn report_kernel_crossover(iterations: usize) {
    let solver = match GpuGridAlignSolver::new() {
        Ok(solver) => solver,
        Err(error) => {
            println!("GPU crossover unavailable: {error}");
            return;
        }
    };
    let mut rng = Rng(0x0ddc_0ffe_e123_4567);
    println!("GPU kernel crossover (1000 axes per size, compute-pass ns/axis):");
    for track_count in [3usize, 5, 9, 15, 31, 63, 96, 128, 200, 512] {
        let lines: Vec<_> = (0..1_000).map(|_| in_domain_axis(track_count, &mut rng)).collect();
        let mut serial_ns = f64::INFINITY;
        let mut workgroup_ns = f64::INFINITY;
        for _ in 0..iterations {
            let serial = solver.solve_batch_timed_with_kernel(&lines, GpuGridAlignKernel::SerialPerAxis).1;
            let workgroup = solver.solve_batch_timed_with_kernel(&lines, GpuGridAlignKernel::WorkgroupPerAxis).1;
            if let Some(ns) = serial {
                serial_ns = serial_ns.min(ns);
            }
            if let Some(ns) = workgroup {
                workgroup_ns = workgroup_ns.min(ns);
            }
        }
        if serial_ns.is_finite() && workgroup_ns.is_finite() {
            println!(
                "  {track_count:>3} tracks: serial {:.1} ns/axis, workgroup {:.1} ns/axis, workgroup/serial {:.2}x",
                serial_ns / 1_000.0,
                workgroup_ns / 1_000.0,
                workgroup_ns / serial_ns,
            );
        }
    }
}

fn main() {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let captured = capture_taffy_workload();
    let supported: Vec<_> = captured.iter().filter(|line| research_supported(line)).cloned().collect();
    let track_count: usize = captured.iter().map(|line| line.tracks.len()).sum();
    let mut histogram = vec![0usize; 16];
    for line in &captured {
        let index = line.tracks.len().min(15);
        histogram[index] += 1;
    }
    println!(
        "captured workload: {} axes, {} tracks, {} supported axes ({:.1}%)",
        captured.len(),
        track_count,
        supported.len(),
        100.0 * supported.len() as f64 / captured.len().max(1) as f64,
    );
    println!("track-count histogram (1..=14, 15+): {:?}", &histogram[1..]);
    let corpus_all = repeat_to_size(&captured, 20_000);
    let corpus_supported = repeat_to_size(&supported, 20_000);
    report_suite("captured mixed corpus", &corpus_all, 5, threads);
    report_suite("captured supported axes", &corpus_supported, 5, threads);
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let short_lines: Vec<_> = (0..20_000).map(|_| in_domain_axis(5, &mut rng)).collect();
    report_suite("synthetic 5-track axes", &short_lines, 5, threads);
    let long_lines: Vec<_> = (0..2_000).map(|_| in_domain_axis(100, &mut rng)).collect();
    report_suite("synthetic 100-track axes", &long_lines, 5, threads);
    report_within_unit_cpu();

    #[cfg(feature = "research-grid-align-gpu")]
    {
        report_gpu_suite("captured supported axes", &corpus_supported, 5, threads);
        report_gpu_suite("synthetic 5-track axes", &short_lines, 5, threads);
        report_gpu_suite("synthetic 100-track axes", &long_lines, 5, threads);
        report_kernel_crossover(5);
    }
}
