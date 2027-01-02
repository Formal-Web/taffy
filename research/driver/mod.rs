//! Shared layout-discovery driver.
//!
//! Stock adapters (person-owned) and candidate adapters (agent-owned) live in
//! separate files. The driver prepares arguments outside the timed region with
//! Criterion's `iter_batched`, checks the timing clock with an empty run,
//! repeats measurements to record spread, uses captured Taffy fixtures, and
//! records the commit and whether the working tree was dirty.

use criterion::{BatchSize, Criterion};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

static EMPTY_CLOCK_SINK: AtomicUsize = AtomicUsize::new(0);

/// One GPU solve invocation: outputs plus optional kernel-only nanoseconds.
pub type GpuSolverFn<Input, Output> = Box<dyn FnMut(&[Input]) -> (Vec<Option<Output>>, Option<f64>)>;
/// GPU solver construction result.
pub type GpuSolverResult<Input, Output> = Result<Option<GpuSolverFn<Input, Output>>, String>;

/// Stock adapter: prepares stock arguments and calls Taffy's stock function.
pub trait StockAdapter {
    type Input: Clone + Send + Sync;
    type Output: Clone + Send;
    type Prepared;

    /// Build all stock arguments outside the timed region.
    fn prepare(inputs: &[Self::Input]) -> Self::Prepared;
    /// Call the stock stage functions over the whole prepared batch.
    fn run(prepared: &mut Self::Prepared);
    /// Extract observable outputs after `run`.
    fn collect(prepared: &Self::Prepared) -> Vec<Self::Output>;
}

/// Candidate adapter: generates inputs, prepares candidate arguments, calls the
/// candidate stage and reports supported-domain/call-count hooks.
pub trait CandidateAdapter {
    type Input: Clone + Send + Sync;
    type Output: Clone + Send;
    type Prepared;

    const NAME: &'static str;
    const MODEL_BOUNDS: &'static str;

    fn generate(size: usize, seed: u64) -> Self::Input;
    fn model_inputs() -> Vec<Self::Input> {
        Vec::new()
    }
    fn random_inputs() -> Vec<Self::Input> {
        let unit_sizes = [1usize, 4, 16, 64, 128];
        let mut inputs = Vec::new();
        for &size in &unit_sizes {
            for seed in 0..32u64 {
                inputs.push(Self::generate(size, seed));
            }
        }
        inputs
    }
    fn captured_inputs() -> Vec<Self::Input> {
        Vec::new()
    }
    fn unsupported_inputs() -> Vec<Self::Input> {
        Vec::new()
    }
    /// Number of independent units in an input (tracks/items/etc).
    fn input_size(input: &Self::Input) -> usize;
    /// Build all candidate arguments outside the timed region.
    fn prepare(inputs: &[Self::Input]) -> Self::Prepared;
    /// Call the candidate kernel/stage over the prepared batch.
    fn run(prepared: &mut Self::Prepared);
    /// Reset mutable stage outputs while retaining prepared arguments.
    fn reset(prepared: &mut Self::Prepared);
    /// Extract candidate outputs after `run` (`None` means stock fallback).
    fn collect(prepared: &Self::Prepared) -> Vec<Option<Self::Output>>;
    /// Extract every dispatch output, including stock fallbacks.
    fn collect_dispatch(prepared: &Self::Prepared) -> Vec<Self::Output>;
    const GPU_REQUIRED: bool = false;
    fn gpu_solver() -> GpuSolverResult<Self::Input, Self::Output> {
        Ok(None)
    }
    fn supported(input: &Self::Input) -> bool;
    fn measure(output: &Self::Output) -> Vec<f64>;
    fn distort(output: &mut Self::Output);
    fn reset_candidate_calls();
    fn candidate_calls() -> usize;
    fn tolerance() -> f64 {
        0.1
    }
}

/// Combined stock + candidate adapter pair used by the shared driver.
pub struct Paired<St, Ca>(PhantomData<(St, Ca)>);

/// Unified stage interface used internally by the driver.
pub trait Stage {
    type Input: Clone + Send + Sync;
    type Output: Clone + Send;
    type StockPrepared;
    type CandidatePrepared;

    const NAME: &'static str;
    const MODEL_BOUNDS: &'static str;

    fn generate(size: usize, seed: u64) -> Self::Input;
    fn model_inputs() -> Vec<Self::Input>;
    fn random_inputs() -> Vec<Self::Input>;
    fn captured_inputs() -> Vec<Self::Input>;
    fn unsupported_inputs() -> Vec<Self::Input>;
    fn input_size(input: &Self::Input) -> usize;
    fn prepare_stock(inputs: &[Self::Input]) -> Self::StockPrepared;
    fn run_stock(prepared: &mut Self::StockPrepared);
    fn collect_stock(prepared: &Self::StockPrepared) -> Vec<Self::Output>;
    fn prepare_candidate(inputs: &[Self::Input]) -> Self::CandidatePrepared;
    fn run_candidate(prepared: &mut Self::CandidatePrepared);
    fn reset_candidate(prepared: &mut Self::CandidatePrepared);
    fn collect_candidate(prepared: &Self::CandidatePrepared) -> Vec<Option<Self::Output>>;
    fn collect_candidate_dispatch(prepared: &Self::CandidatePrepared) -> Vec<Self::Output>;
    fn gpu_solver() -> GpuSolverResult<Self::Input, Self::Output>;
    fn gpu_required() -> bool;
    fn supported(input: &Self::Input) -> bool;
    fn measure(output: &Self::Output) -> Vec<f64>;
    fn distort(output: &mut Self::Output);
    fn reset_candidate_calls();
    fn candidate_calls() -> usize;
    fn tolerance() -> f64;
}

impl<St, Ca> Stage for Paired<St, Ca>
where
    St: StockAdapter,
    Ca: CandidateAdapter<Input = St::Input, Output = St::Output>,
{
    type Input = St::Input;
    type Output = St::Output;
    type StockPrepared = St::Prepared;
    type CandidatePrepared = Ca::Prepared;

    const NAME: &'static str = Ca::NAME;
    const MODEL_BOUNDS: &'static str = Ca::MODEL_BOUNDS;

    fn generate(size: usize, seed: u64) -> Self::Input {
        Ca::generate(size, seed)
    }
    fn model_inputs() -> Vec<Self::Input> {
        Ca::model_inputs()
    }
    fn random_inputs() -> Vec<Self::Input> {
        Ca::random_inputs()
    }
    fn captured_inputs() -> Vec<Self::Input> {
        Ca::captured_inputs()
    }
    fn unsupported_inputs() -> Vec<Self::Input> {
        Ca::unsupported_inputs()
    }
    fn input_size(input: &Self::Input) -> usize {
        Ca::input_size(input)
    }
    fn prepare_stock(inputs: &[Self::Input]) -> Self::StockPrepared {
        St::prepare(inputs)
    }
    fn run_stock(prepared: &mut Self::StockPrepared) {
        St::run(prepared);
    }
    fn collect_stock(prepared: &Self::StockPrepared) -> Vec<Self::Output> {
        St::collect(prepared)
    }
    fn prepare_candidate(inputs: &[Self::Input]) -> Self::CandidatePrepared {
        Ca::prepare(inputs)
    }
    fn run_candidate(prepared: &mut Self::CandidatePrepared) {
        Ca::run(prepared);
    }
    fn reset_candidate(prepared: &mut Self::CandidatePrepared) {
        Ca::reset(prepared);
    }
    fn collect_candidate(prepared: &Self::CandidatePrepared) -> Vec<Option<Self::Output>> {
        Ca::collect(prepared)
    }
    fn collect_candidate_dispatch(prepared: &Self::CandidatePrepared) -> Vec<Self::Output> {
        Ca::collect_dispatch(prepared)
    }
    fn gpu_solver() -> GpuSolverResult<Self::Input, Self::Output> {
        Ca::gpu_solver()
    }
    fn gpu_required() -> bool {
        Ca::GPU_REQUIRED
    }
    fn supported(input: &Self::Input) -> bool {
        Ca::supported(input)
    }
    fn measure(output: &Self::Output) -> Vec<f64> {
        Ca::measure(output)
    }
    fn distort(output: &mut Self::Output) {
        Ca::distort(output);
    }
    fn reset_candidate_calls() {
        Ca::reset_candidate_calls();
    }
    fn candidate_calls() -> usize {
        Ca::candidate_calls()
    }
    fn tolerance() -> f64 {
        Ca::tolerance()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunMode {
    CompareOnly,
    Full,
}

/// Comparison summary for one corpus or stage run.
#[derive(Clone, Debug, Default)]
pub struct Comparison {
    pub checked: usize,
    pub supported: usize,
    pub unsupported: usize,
    pub mismatches: usize,
    pub max_difference: f64,
}

impl Comparison {
    fn merge(&mut self, other: &Comparison) {
        self.checked += other.checked;
        self.supported += other.supported;
        self.unsupported += other.unsupported;
        self.mismatches += other.mismatches;
        self.max_difference = self.max_difference.max(other.max_difference);
    }
}

#[derive(Clone, Debug)]
pub struct CapturedStats {
    pub count: usize,
    pub min_units: usize,
    pub max_units: usize,
    pub total_units: usize,
    pub mean_units: f64,
    pub unit_sizes: Vec<usize>,
}

impl CapturedStats {
    fn from_inputs<S: Stage>(inputs: &[S::Input]) -> Self {
        let sizes: Vec<usize> = inputs.iter().map(S::input_size).collect();
        let total = sizes.iter().sum();
        Self {
            count: sizes.len(),
            min_units: sizes.iter().copied().min().unwrap_or(0),
            max_units: sizes.iter().copied().max().unwrap_or(0),
            total_units: total,
            mean_units: if sizes.is_empty() { 0.0 } else { total as f64 / sizes.len() as f64 },
            unit_sizes: sizes,
        }
    }
}

/// Timing summary for one unit/batch shape.
#[derive(Clone, Debug)]
pub struct Timing {
    pub corpus: String,
    pub unit_size: Option<usize>,
    pub batch_size: usize,
    pub threads: usize,
    pub stock_ns: f64,
    pub stock_spread_ns: f64,
    pub candidate_ns: f64,
    pub candidate_spread_ns: f64,
    pub parallel_ns: f64,
    pub parallel_spread_ns: f64,
    pub empty_ns: f64,
    pub reliable: bool,
    pub ratio: Option<f64>,
    pub parallel_ratio: Option<f64>,
    pub spread_ratio: Option<f64>,
    pub faster: bool,
    pub parallel_faster: bool,
    pub gpu_kernel_ns: Option<f64>,
    pub gpu_kernel_spread_ns: Option<f64>,
    pub gpu_wall_ns: Option<f64>,
    pub gpu_wall_spread_ns: Option<f64>,
    pub gpu_overhead_ns: Option<f64>,
    pub gpu_reliable: bool,
    pub gpu_ratio: Option<f64>,
    pub gpu_faster: bool,
}

/// Result written to `research/<stage>/results/<commit>.json`.
#[derive(Clone, Debug)]
pub struct StageResult {
    pub stage: String,
    pub commit: String,
    pub working_tree_dirty: bool,
    pub model_bounds: String,
    pub comparison: Comparison,
    pub corpus_model: Comparison,
    pub corpus_random: Comparison,
    pub corpus_captured: Comparison,
    pub corpus_unsupported: Comparison,
    pub captured_stats: CapturedStats,
    pub captured_supported: usize,
    pub altered_rejected: bool,
    pub stock_unchanged: bool,
    pub stock_candidate_calls: usize,
    pub candidate_calls: usize,
    pub call_isolation_passed: bool,
    pub timings: Vec<Timing>,
    pub gpu_required: bool,
    pub gpu_available: bool,
    pub gpu_checked: usize,
    pub gpu_mismatches: usize,
    pub cores: usize,
    pub os: String,
    pub arch: String,
}

fn values_equal(a: f64, b: f64, tolerance: f64) -> bool {
    if a.to_bits() == b.to_bits() {
        return true;
    }
    if a.is_nan() || b.is_nan() {
        return false;
    }
    (a - b).abs() <= tolerance
}

fn compare_measured(actual: &[f64], expected: &[f64], tolerance: f64, comparison: &mut Comparison) {
    comparison.checked += 1;
    if actual.len() != expected.len() {
        comparison.mismatches += 1;
        return;
    }
    let mut ok = true;
    for (a, e) in actual.iter().zip(expected.iter()) {
        if values_equal(*a, *e, tolerance) {
            if a.is_finite() && e.is_finite() {
                comparison.max_difference = comparison.max_difference.max((a - e).abs());
            }
        } else {
            ok = false;
        }
    }
    if !ok {
        comparison.mismatches += 1;
    }
}

fn stock_one<S: Stage>(input: &S::Input) -> S::Output {
    let mut prepared = S::prepare_stock(std::slice::from_ref(input));
    S::run_stock(&mut prepared);
    S::collect_stock(&prepared).into_iter().next().expect("stock adapter must produce one output")
}

fn candidate_batch<S: Stage>(inputs: &[S::Input]) -> Vec<Option<S::Output>> {
    let mut prepared = S::prepare_candidate(inputs);
    S::run_candidate(&mut prepared);
    S::collect_candidate(&prepared)
}

fn candidate_dispatch_batch<S: Stage>(inputs: &[S::Input]) -> Vec<S::Output> {
    let mut prepared = S::prepare_candidate(inputs);
    S::run_candidate(&mut prepared);
    S::collect_candidate_dispatch(&prepared)
}

fn compare_batch<S: Stage>(inputs: &[S::Input]) -> Comparison {
    let expected: Vec<Vec<f64>> = inputs.iter().map(|input| S::measure(&stock_one::<S>(input))).collect();
    let candidates = candidate_batch::<S>(inputs);
    let dispatch = candidate_dispatch_batch::<S>(inputs);
    assert_eq!(candidates.len(), inputs.len(), "{} candidate selection shape does not match the input batch", S::NAME);
    assert_eq!(dispatch.len(), inputs.len(), "{} candidate dispatch shape does not match the input batch", S::NAME);
    let mut comparison = Comparison::default();
    for ((input, expected_values), (candidate, dispatch_output)) in
        inputs.iter().zip(expected.iter()).zip(candidates.iter().zip(dispatch.iter()))
    {
        let supported = S::supported(input);
        if supported {
            comparison.supported += 1;
            if candidate.is_none() {
                comparison.mismatches += 1;
            }
        } else {
            comparison.unsupported += 1;
            if candidate.is_some() {
                comparison.mismatches += 1;
            }
        }
        if let Some(candidate_output) = candidate.as_ref() {
            compare_measured(&S::measure(candidate_output), expected_values, S::tolerance(), &mut comparison);
        } else if supported {
            comparison.checked += 1;
        }
        compare_measured(
            &S::measure(dispatch_output),
            expected_values,
            if supported { S::tolerance() } else { 0.0 },
            &mut comparison,
        );
    }
    comparison.checked = inputs.len();
    comparison
}

fn criterion_estimate(id: &str) -> f64 {
    let criterion_id = id.replace('/', "_");
    let path = PathBuf::from("target").join("criterion").join(criterion_id).join("new/estimates.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read Criterion estimate {}: {error}", path.display()));
    let value: serde_json::Value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("failed to parse Criterion estimate {}: {error}", path.display()));
    let estimate = value
        .pointer("/median/point_estimate")
        .and_then(|value| value.as_f64())
        .unwrap_or_else(|| panic!("Criterion estimate {} is missing median/point_estimate", path.display()));
    assert!(estimate.is_finite() && estimate > 0.0, "Criterion estimate {} is not positive", path.display());
    estimate
}

fn criterion_prepared<S: Stage, P>(
    criterion: &mut Criterion,
    id: &str,
    inputs: &[S::Input],
    prepare: impl Fn(&[S::Input]) -> P,
    run: impl Fn(&mut P),
) -> f64 {
    criterion.bench_function(id, |bencher| {
        bencher.iter_batched_ref(
            || prepare(inputs),
            |prepared| {
                run(prepared);
            },
            BatchSize::SmallInput,
        );
    });
    criterion_estimate(id)
}

fn repeated_stock<S: Stage>(criterion: &mut Criterion, id: &str, inputs: &[S::Input]) -> (f64, f64) {
    let mut samples = Vec::new();
    for repeat in 0..3 {
        samples.push(criterion_prepared::<S, S::StockPrepared>(
            criterion,
            &format!("{id}_r{repeat}"),
            inputs,
            S::prepare_stock,
            |prepared| S::run_stock(prepared),
        ));
    }
    let spread = samples.iter().copied().fold(f64::MIN, f64::max) - samples.iter().copied().fold(f64::MAX, f64::min);
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], spread)
}

fn repeated_candidate<S: Stage>(criterion: &mut Criterion, id: &str, inputs: &[S::Input]) -> (f64, f64) {
    let mut samples = Vec::new();
    for repeat in 0..3 {
        samples.push(criterion_prepared::<S, S::CandidatePrepared>(
            criterion,
            &format!("{id}_r{repeat}"),
            inputs,
            S::prepare_candidate,
            |prepared| S::run_candidate(prepared),
        ));
    }
    let spread = samples.iter().copied().fold(f64::MIN, f64::max) - samples.iter().copied().fold(f64::MAX, f64::min);
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], spread)
}

fn repeated_empty<S: Stage>(criterion: &mut Criterion, id: &str, inputs: &[S::Input]) -> f64 {
    let mut samples = Vec::new();
    for repeat in 0..3 {
        samples.push(criterion_prepared::<S, S::StockPrepared>(
            criterion,
            &format!("{id}_r{repeat}"),
            inputs,
            S::prepare_stock,
            |_prepared| {
                // A short chain of atomic operations keeps the empty clock
                // calibration above the platform timer resolution so Criterion
                // never records a zero-time sample, while staying far below
                // the 5% setup-overhead threshold.
                let mut sink = black_box(inputs.len());
                for _ in 0..8 {
                    sink = EMPTY_CLOCK_SINK.fetch_add(sink, Ordering::Relaxed);
                }
                black_box(sink);
            },
        ));
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn repeated_parallel<S: Stage>(criterion: &mut Criterion, id: &str, inputs: &[S::Input], threads: usize) -> (f64, f64) {
    let threads = threads.max(1).min(inputs.len().max(1));
    if threads <= 1 || inputs.len() <= 1 {
        return repeated_candidate::<S>(criterion, id, inputs);
    }
    let chunk_size = inputs.len().div_ceil(threads);
    let chunks: Vec<Vec<S::Input>> = inputs.chunks(chunk_size).map(|chunk| chunk.to_vec()).collect();
    let worker_count = chunks.len();
    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = mpsc::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let mut senders = Vec::with_capacity(worker_count);
        for chunk in chunks {
            let (command_tx, command_rx) = mpsc::channel::<ParallelCommand>();
            senders.push(command_tx);
            let ready_tx = ready_tx.clone();
            let done_tx = done_tx.clone();
            scope.spawn(move || {
                let mut prepared = S::prepare_candidate(&chunk);
                if ready_tx.send(()).is_err() {
                    return;
                }
                while let Ok(command) = command_rx.recv() {
                    match command {
                        ParallelCommand::Reset => S::reset_candidate(&mut prepared),
                        ParallelCommand::Run => {
                            S::run_candidate(&mut prepared);
                            black_box(&prepared);
                        }
                    }
                    if done_tx.send(()).is_err() {
                        return;
                    }
                }
            });
        }
        drop(ready_tx);
        drop(done_tx);
        for _ in 0..worker_count {
            ready_rx.recv().expect("parallel worker ready");
        }
        let mut samples = Vec::new();
        for repeat in 0..3 {
            let bench_id = format!("{id}_r{repeat}");
            criterion.bench_function(&bench_id, |bencher| {
                bencher.iter_batched_ref(
                    || {
                        for sender in &senders {
                            sender.send(ParallelCommand::Reset).expect("parallel worker reset");
                        }
                        for _ in 0..worker_count {
                            done_rx.recv().expect("parallel worker done");
                        }
                    },
                    |()| {
                        for sender in &senders {
                            sender.send(ParallelCommand::Run).expect("parallel worker run");
                        }
                        for _ in 0..worker_count {
                            done_rx.recv().expect("parallel worker done");
                        }
                    },
                    BatchSize::SmallInput,
                );
            });
            samples.push(criterion_estimate(&bench_id));
        }

        #[derive(Clone, Copy)]
        enum ParallelCommand {
            Reset,
            Run,
        }
        drop(senders);
        let spread =
            samples.iter().copied().fold(f64::MIN, f64::max) - samples.iter().copied().fold(f64::MAX, f64::min);
        samples.sort_by(f64::total_cmp);
        (samples[samples.len() / 2], spread)
    })
}

fn git_output(args: &[&str]) -> String {
    let output = std::process::Command::new("git")
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("failed to run git {}: {error}", args.join(" ")));
    assert!(
        output.status.success(),
        "git {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

fn git_commit() -> String {
    git_output(&["rev-parse", "HEAD"])
}

fn working_tree_dirty() -> bool {
    !git_output(&["status", "--porcelain"]).is_empty()
}

fn json_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn comparison_json(c: &Comparison) -> String {
    format!(
        "{{\"checked\": {}, \"supported\": {}, \"unsupported\": {}, \"mismatches\": {}, \"max_difference\": {}}}",
        c.checked, c.supported, c.unsupported, c.mismatches, c.max_difference
    )
}

fn captured_stats_json(stats: &CapturedStats) -> String {
    let mut histogram: BTreeMap<usize, usize> = BTreeMap::new();
    for size in &stats.unit_sizes {
        *histogram.entry(*size).or_insert(0) += 1;
    }
    let histogram_json =
        histogram.iter().map(|(size, count)| format!("\"{size}\": {count}")).collect::<Vec<_>>().join(", ");
    format!(
        "{{\"count\": {}, \"min_units\": {}, \"max_units\": {}, \"total_units\": {}, \"mean_units\": {:.3}, \"unit_histogram\": {{{}}}}}",
        stats.count, stats.min_units, stats.max_units, stats.total_units, stats.mean_units, histogram_json
    )
}

fn option_f64(value: Option<f64>, digits: usize) -> String {
    value.map(|v| format!("{v:.digits$}")).unwrap_or_else(|| "null".to_string())
}

fn option_usize(value: Option<usize>) -> String {
    value.map(|value| value.to_string()).unwrap_or_else(|| "null".to_string())
}

fn benchmark_batch<S: Stage>(
    criterion: &mut Criterion,
    gpu: &mut Option<GpuSolverFn<S::Input, S::Output>>,
    corpus: &str,
    unit_size: Option<usize>,
    inputs: &[S::Input],
    cores: usize,
    benchmark_gpu: bool,
) -> Timing {
    assert!(!inputs.is_empty(), "{} benchmark corpus {corpus} is empty", S::NAME);
    let batch_size = inputs.len();
    let threads = cores.max(1).min(batch_size);
    let shape = unit_size.map(|size| format!("u{size}")).unwrap_or_else(|| "v".to_string());
    let corpus_id = match corpus {
        "synthetic" => "s",
        "captured-supported" => "cs",
        "captured-mixed" => "cm",
        other => other,
    };
    let label = format!("r/{}/{corpus_id}/{shape}/b{batch_size}", S::NAME);
    assert!(label.replace('/', "_").len() < 45, "benchmark label is too long for Criterion: {label}");
    let (stock_total, stock_spread) = repeated_stock::<S>(criterion, &format!("{label}/stock"), inputs);
    let (candidate_total, candidate_spread) = repeated_candidate::<S>(criterion, &format!("{label}/seq"), inputs);
    let (parallel_total, parallel_spread) = repeated_parallel::<S>(criterion, &format!("{label}/par"), inputs, threads);
    let empty_total = repeated_empty::<S>(criterion, &format!("{label}/empty"), inputs);
    let stock_ns = stock_total / batch_size as f64;
    let candidate_ns = candidate_total / batch_size as f64;
    let parallel_ns = parallel_total / batch_size as f64;
    let empty_ns = empty_total / batch_size as f64;
    let reliable = stock_ns > 0.0 && empty_ns < 0.05 * stock_ns;
    let (ratio, parallel_ratio, spread_ratio, faster, parallel_faster) = if reliable {
        let ratio = stock_ns / candidate_ns;
        let parallel_ratio = stock_ns / parallel_ns;
        let relative_spread = stock_spread / stock_total + candidate_spread / candidate_total;
        let parallel_relative_spread = stock_spread / stock_total + parallel_spread / parallel_total;
        (
            Some(ratio),
            Some(parallel_ratio),
            Some(relative_spread),
            ratio > 1.0 + relative_spread,
            parallel_ratio > 1.0 + parallel_relative_spread,
        )
    } else {
        (None, None, None, false, false)
    };

    let (
        gpu_kernel_ns,
        gpu_kernel_spread_ns,
        gpu_wall_ns,
        gpu_wall_spread_ns,
        gpu_overhead_ns,
        gpu_reliable,
        gpu_ratio,
        gpu_faster,
    ) = if benchmark_gpu {
        let solver = gpu.as_mut().unwrap_or_else(|| panic!("{}: GPU solver disappeared", S::NAME));
        let mut kernel_samples = Vec::new();
        for _ in 0..5 {
            let (outputs, kernel_ns) = solver(inputs);
            assert_eq!(outputs.len(), inputs.len(), "{} GPU output shape does not match the batch", S::NAME);
            assert!(
                outputs.iter().all(Option::is_some),
                "{} GPU benchmark batch contained unsupported inputs",
                S::NAME
            );
            if let Some(ns) = kernel_ns {
                kernel_samples.push(ns);
            }
        }
        let gpu_kernel = if kernel_samples.is_empty() {
            assert!(!S::gpu_required(), "{} GPU benchmark has no timestamp-query samples", S::NAME);
            None
        } else {
            let spread = kernel_samples.iter().copied().fold(f64::MIN, f64::max)
                - kernel_samples.iter().copied().fold(f64::MAX, f64::min);
            kernel_samples.sort_by(f64::total_cmp);
            Some((kernel_samples[kernel_samples.len() / 2], spread))
        };
        let mut wall_samples = Vec::new();
        for repeat in 0..3 {
            let wall_id = format!("{label}/gpu_r{repeat}");
            criterion.bench_function(&wall_id, |bencher| {
                bencher.iter_batched(
                    || (),
                    |()| {
                        black_box(solver(inputs));
                    },
                    BatchSize::SmallInput,
                );
            });
            wall_samples.push(criterion_estimate(&wall_id));
        }
        let wall_spread = wall_samples.iter().copied().fold(f64::MIN, f64::max)
            - wall_samples.iter().copied().fold(f64::MAX, f64::min);
        wall_samples.sort_by(f64::total_cmp);
        let wall_total = wall_samples[wall_samples.len() / 2];
        let gpu_rel = reliable
            && gpu_kernel.is_some_and(|(kernel_total, _)| empty_ns * (batch_size as f64) < 0.05 * kernel_total);
        let (kernel_ns, kernel_spread) =
            gpu_kernel.map(|(total, spread)| (total / batch_size as f64, spread / batch_size as f64)).unzip();
        let wall_ns = wall_total / batch_size as f64;
        let overhead_ns = kernel_ns.map(|kernel| (wall_ns - kernel).max(0.0));
        let (gpu_ratio, gpu_faster) = if gpu_rel {
            let kernel_total = kernel_ns.unwrap_or(0.0) * batch_size as f64;
            let ratio = stock_ns / kernel_ns.unwrap_or(f64::INFINITY);
            let relative_spread = stock_spread / stock_total
                + kernel_spread.unwrap_or(0.0) * batch_size as f64 / kernel_total.max(f64::MIN_POSITIVE);
            (Some(ratio), ratio > 1.0 + relative_spread)
        } else {
            (None, false)
        };
        (
            kernel_ns,
            kernel_spread,
            Some(wall_ns),
            Some(wall_spread / batch_size as f64),
            overhead_ns,
            gpu_rel,
            gpu_ratio,
            gpu_faster,
        )
    } else {
        (None, None, None, None, None, false, None, false)
    };

    Timing {
        corpus: corpus.to_string(),
        unit_size,
        batch_size,
        threads,
        stock_ns,
        stock_spread_ns: stock_spread / batch_size as f64,
        candidate_ns,
        candidate_spread_ns: candidate_spread / batch_size as f64,
        parallel_ns,
        parallel_spread_ns: parallel_spread / batch_size as f64,
        empty_ns,
        reliable,
        ratio,
        parallel_ratio,
        spread_ratio,
        faster,
        parallel_faster,
        gpu_kernel_ns,
        gpu_kernel_spread_ns,
        gpu_wall_ns,
        gpu_wall_spread_ns,
        gpu_overhead_ns,
        gpu_reliable,
        gpu_ratio,
        gpu_faster,
    }
}

/// Run the shared driver for one stage.
pub fn run_stage<S: Stage>(mode: RunMode) {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

    let model_inputs = S::model_inputs();
    let random_inputs = S::random_inputs();
    let captured_inputs = S::captured_inputs();
    let unsupported_inputs = S::unsupported_inputs();
    assert!(!model_inputs.is_empty(), "{}: TLA+ model input set is empty", S::NAME);
    assert!(!random_inputs.is_empty(), "{}: random input set is empty", S::NAME);
    assert!(!captured_inputs.is_empty(), "{}: captured input set is empty", S::NAME);
    assert!(!unsupported_inputs.is_empty(), "{}: unsupported input set is empty", S::NAME);
    let captured_supported_inputs: Vec<S::Input> =
        captured_inputs.iter().filter(|input| S::supported(input)).cloned().collect();
    assert!(!captured_supported_inputs.is_empty(), "{}: captured input set has no candidate-supported inputs", S::NAME);
    assert!(
        unsupported_inputs.iter().all(|input| !S::supported(input)),
        "{}: unsupported corpus contains a supported input",
        S::NAME
    );
    let captured_stats = CapturedStats::from_inputs::<S>(&captured_inputs);

    let corpus_model = compare_batch::<S>(&model_inputs);
    let corpus_random = compare_batch::<S>(&random_inputs);
    let corpus_captured = compare_batch::<S>(&captured_inputs);
    let corpus_unsupported = compare_batch::<S>(&unsupported_inputs);
    let mut comparison = Comparison::default();
    for corpus in [&corpus_model, &corpus_random, &corpus_captured, &corpus_unsupported] {
        comparison.merge(corpus);
    }

    // Baseline self-test: count entries into candidate code.
    let supported_inputs: Vec<S::Input> =
        model_inputs.iter().chain(random_inputs.iter()).filter(|input| S::supported(input)).cloned().collect();
    assert!(!supported_inputs.is_empty(), "{}: model/random corpora have no supported inputs", S::NAME);
    let mutation_inputs: Vec<S::Input> = supported_inputs.iter().take(8).cloned().collect();

    S::reset_candidate_calls();
    let stock_before: Vec<Vec<f64>> = mutation_inputs.iter().map(|input| S::measure(&stock_one::<S>(input))).collect();
    let stock_candidate_calls = S::candidate_calls();

    S::reset_candidate_calls();
    let candidate_before = candidate_batch::<S>(&mutation_inputs);
    let candidate_calls = S::candidate_calls();
    let call_isolation_passed = stock_candidate_calls == 0 && candidate_calls > 0;

    let mut altered = candidate_before.clone();
    for output in altered.iter_mut().flatten() {
        S::distort(output);
    }
    let mut altered_rejected = false;
    for (index, expected_values) in stock_before.iter().enumerate() {
        if let Some(output) = altered.get(index).and_then(|output| output.as_ref()) {
            let actual = S::measure(output);
            if actual.len() != expected_values.len()
                || actual.iter().zip(expected_values.iter()).any(|(a, e)| !values_equal(*a, *e, S::tolerance()))
            {
                altered_rejected = true;
            }
        }
    }
    let stock_after: Vec<Vec<f64>> = mutation_inputs.iter().map(|input| S::measure(&stock_one::<S>(input))).collect();
    let stock_unchanged = stock_before.iter().zip(stock_after.iter()).all(|(before, after)| {
        before.len() == after.len() && before.iter().zip(after.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
    });

    let gpu_required = S::gpu_required();
    let mut gpu = S::gpu_solver().unwrap_or_else(|error| panic!("{}: failed to create GPU solver: {error}", S::NAME));
    let gpu_available = gpu.is_some();
    assert!(!gpu_required || gpu_available, "{}: GPU feature is enabled but no GPU solver is available", S::NAME);
    let mut gpu_checked = 0usize;
    let mut gpu_mismatches = 0usize;
    if let Some(solver) = gpu.as_mut() {
        for corpus in [&model_inputs, &random_inputs, &captured_inputs] {
            for input in corpus.iter().filter(|input| S::supported(input)).take(16) {
                let (outputs, _) = solver(std::slice::from_ref(input));
                let expected = S::measure(&stock_one::<S>(input));
                gpu_checked += 1;
                match outputs.first().and_then(|output| output.as_ref()) {
                    Some(output) => {
                        let actual = S::measure(output);
                        if actual.len() != expected.len()
                            || actual.iter().zip(expected.iter()).any(|(a, e)| !values_equal(*a, *e, S::tolerance()))
                        {
                            gpu_mismatches += 1;
                        }
                    }
                    None => gpu_mismatches += 1,
                }
            }
        }
    }
    assert!(!gpu_available || gpu_checked > 0, "{}: GPU solver was not correctness-checked", S::NAME);

    if mode == RunMode::CompareOnly {
        println!(
            "{}: checked {}, supported {}, unsupported {}, mismatches {}, stock->candidate calls {}, candidate calls {}, altered rejected {}, gpu mismatches {}, captured {} ({} supported)",
            S::NAME,
            comparison.checked,
            comparison.supported,
            comparison.unsupported,
            comparison.mismatches,
            stock_candidate_calls,
            candidate_calls,
            altered_rejected,
            gpu_mismatches,
            captured_stats.count,
            captured_supported_inputs.len()
        );
        if comparison.mismatches != 0 {
            eprintln!("{}: candidate mismatches stock", S::NAME);
            std::process::exit(1);
        }
        if !call_isolation_passed {
            eprintln!(
                "{}: baseline call-isolation failed (stock entered candidate {} times, candidate {} times)",
                S::NAME,
                stock_candidate_calls,
                candidate_calls
            );
            std::process::exit(1);
        }
        if !altered_rejected {
            eprintln!("{}: altered candidate was not rejected by the comparison", S::NAME);
            std::process::exit(1);
        }
        if !stock_unchanged {
            eprintln!("{}: stock baseline changed during the comparison self-test", S::NAME);
            std::process::exit(1);
        }
        if gpu_mismatches != 0 {
            eprintln!("{}: GPU candidate mismatches stock", S::NAME);
            std::process::exit(1);
        }
        return;
    }

    let mut criterion = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(10))
        .measurement_time(Duration::from_millis(30));
    let unit_sizes = [1usize, 4, 16, 64, 128];
    let batch_sizes = [1usize, 16, 64];
    let mut timings = Vec::new();
    for &unit_size in &unit_sizes {
        for &batch_size in &batch_sizes {
            let batch: Vec<S::Input> =
                (0..batch_size).map(|index| S::generate(unit_size, 0x1000 + index as u64)).collect();
            timings.push(benchmark_batch::<S>(
                &mut criterion,
                &mut gpu,
                "synthetic",
                Some(unit_size),
                &batch,
                cores,
                gpu_available,
            ));
        }
    }
    timings.push(benchmark_batch::<S>(
        &mut criterion,
        &mut gpu,
        "captured-supported",
        None,
        &captured_supported_inputs,
        cores,
        gpu_available,
    ));
    timings.push(benchmark_batch::<S>(
        &mut criterion,
        &mut gpu,
        "captured-mixed",
        None,
        &captured_inputs,
        cores,
        false,
    ));

    let result = StageResult {
        stage: S::NAME.to_string(),
        commit: git_commit(),
        working_tree_dirty: working_tree_dirty(),
        model_bounds: S::MODEL_BOUNDS.to_string(),
        comparison,
        corpus_model,
        corpus_random,
        corpus_captured,
        corpus_unsupported,
        captured_stats,
        captured_supported: captured_supported_inputs.len(),
        altered_rejected,
        stock_unchanged,
        stock_candidate_calls,
        candidate_calls,
        call_isolation_passed,
        timings,
        gpu_required,
        gpu_available,
        gpu_checked,
        gpu_mismatches,
        cores,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    };

    let dir = PathBuf::from("research").join(S::NAME).join("results");
    if let Err(error) = std::fs::create_dir_all(&dir) {
        panic!("failed to create result directory {}: {error}", dir.display());
    }
    let path = dir.join(format!("{}.json", result.commit));
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"stage\": \"{}\",\n", json_escape(&result.stage)));
    json.push_str(&format!("  \"commit\": \"{}\",\n", json_escape(&result.commit)));
    json.push_str(&format!("  \"working_tree_dirty\": {},\n", result.working_tree_dirty));
    json.push_str(&format!("  \"model_bounds\": \"{}\",\n", json_escape(&result.model_bounds)));
    json.push_str(&format!("  \"comparison\": {},\n", comparison_json(&result.comparison)));
    json.push_str("  \"corpus\": {\n");
    json.push_str(&format!(
        "    \"model\": {{\"inputs\": {}, \"comparison\": {}}},\n",
        model_inputs.len(),
        comparison_json(&result.corpus_model)
    ));
    json.push_str(&format!(
        "    \"random\": {{\"inputs\": {}, \"comparison\": {}}},\n",
        random_inputs.len(),
        comparison_json(&result.corpus_random)
    ));
    json.push_str(&format!(
        "    \"captured\": {{\"inputs\": {}, \"supported_inputs\": {}, \"comparison\": {}, \"stats\": {}}},\n",
        captured_inputs.len(),
        result.captured_supported,
        comparison_json(&result.corpus_captured),
        captured_stats_json(&result.captured_stats)
    ));
    json.push_str(&format!(
        "    \"unsupported\": {{\"inputs\": {}, \"comparison\": {}}}\n",
        unsupported_inputs.len(),
        comparison_json(&result.corpus_unsupported)
    ));
    json.push_str("  },\n");
    json.push_str(&format!(
        "  \"call_isolation\": {{\"stock_candidate_calls\": {}, \"candidate_calls\": {}, \"passed\": {}}},\n",
        result.stock_candidate_calls, result.candidate_calls, result.call_isolation_passed
    ));
    json.push_str(&format!(
        "  \"altered_candidate_rejected\": {},\n  \"stock_unchanged\": {},\n",
        result.altered_rejected, result.stock_unchanged
    ));
    json.push_str(&format!(
        "  \"coverage\": {{\"supported\": {}, \"unsupported\": {}, \"total\": {}}},\n",
        result.comparison.supported, result.comparison.unsupported, result.comparison.checked
    ));
    json.push_str(&format!(
        "  \"gpu\": {{\"required\": {}, \"available\": {}, \"checked\": {}, \"mismatches\": {}}},\n",
        result.gpu_required, result.gpu_available, result.gpu_checked, result.gpu_mismatches
    ));
    json.push_str("  \"timings\": [\n");
    for (index, timing) in result.timings.iter().enumerate() {
        json.push_str(&format!(
            "    {{\"corpus\": \"{}\", \"unit_size\": {}, \"batch_size\": {}, \"threads\": {}, \"stock_ns_per_unit\": {:.3}, \"stock_spread_ns\": {:.3}, \"candidate_ns_per_unit\": {:.3}, \"candidate_spread_ns\": {:.3}, \"parallel_ns_per_unit\": {:.3}, \"parallel_spread_ns\": {:.3}, \"empty_ns_per_unit\": {:.3}, \"reliable\": {}, \"ratio\": {}, \"parallel_ratio\": {}, \"spread_ratio\": {}, \"faster\": {}, \"parallel_faster\": {}, \"gpu_kernel_ns_per_unit\": {}, \"gpu_kernel_spread_ns\": {}, \"gpu_wall_ns_per_unit\": {}, \"gpu_wall_spread_ns\": {}, \"gpu_overhead_ns_per_unit\": {}, \"gpu_reliable\": {}, \"gpu_ratio\": {}, \"gpu_faster\": {}}}{}\n",
            json_escape(&timing.corpus),
            option_usize(timing.unit_size),
            timing.batch_size,
            timing.threads,
            timing.stock_ns,
            timing.stock_spread_ns,
            timing.candidate_ns,
            timing.candidate_spread_ns,
            timing.parallel_ns,
            timing.parallel_spread_ns,
            timing.empty_ns,
            timing.reliable,
            option_f64(timing.ratio, 4),
            option_f64(timing.parallel_ratio, 4),
            option_f64(timing.spread_ratio, 4),
            timing.faster,
            timing.parallel_faster,
            option_f64(timing.gpu_kernel_ns, 3),
            option_f64(timing.gpu_kernel_spread_ns, 3),
            option_f64(timing.gpu_wall_ns, 3),
            option_f64(timing.gpu_wall_spread_ns, 3),
            option_f64(timing.gpu_overhead_ns, 3),
            timing.gpu_reliable,
            option_f64(timing.gpu_ratio, 4),
            timing.gpu_faster,
            if index + 1 == result.timings.len() { "" } else { "," }
        ));
    }
    json.push_str("  ],\n");
    json.push_str(&format!(
        "  \"machine\": {{\"cores\": {}, \"os\": \"{}\", \"arch\": \"{}\"}}\n",
        result.cores,
        json_escape(&result.os),
        json_escape(&result.arch)
    ));
    json.push_str("}\n");
    if let Err(error) = std::fs::write(&path, json) {
        panic!("failed to write {}: {error}", path.display());
    }
    println!(
        "{}: checked {}, supported {}, unsupported {}, mismatches {}, stock->candidate calls {}, candidate calls {}, altered rejected {}, gpu mismatches {}, captured {} ({}..{} units), dirty {}, result {}",
        result.stage,
        result.comparison.checked,
        result.comparison.supported,
        result.comparison.unsupported,
        result.comparison.mismatches,
        result.stock_candidate_calls,
        result.candidate_calls,
        result.altered_rejected,
        result.gpu_mismatches,
        result.captured_stats.count,
        result.captured_stats.min_units,
        result.captured_stats.max_units,
        result.working_tree_dirty,
        path.display()
    );
    if result.comparison.mismatches != 0 {
        eprintln!("{}: candidate mismatches stock", result.stage);
        std::process::exit(1);
    }
    if !result.call_isolation_passed {
        eprintln!(
            "{}: baseline call-isolation failed (stock entered candidate {} times, candidate {} times)",
            result.stage, result.stock_candidate_calls, result.candidate_calls
        );
        std::process::exit(1);
    }
    if !result.altered_rejected {
        eprintln!("{}: altered candidate was not rejected by the comparison", result.stage);
        std::process::exit(1);
    }
    if !result.stock_unchanged {
        eprintln!("{}: stock baseline changed during the comparison self-test", result.stage);
        std::process::exit(1);
    }
    if result.gpu_mismatches != 0 {
        eprintln!("{}: GPU candidate mismatches stock", result.stage);
        std::process::exit(1);
    }
}
