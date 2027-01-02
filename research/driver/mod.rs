//! Shared layout-discovery driver.
//!
//! One driver owns every stage comparison and timing. A stage supplies only an
//! adapter implementing [`Stage`]; the runner collects model, random, captured
//! and unsupported inputs, compares candidate against stock, verifies stock
//! never enters candidate code, checks the altered-output comparison, measures
//! stock/CPU sequential/CPU parallel/GPU with Criterion, and writes a result
//! file under `research/<stage>/results/`.

use criterion::Criterion;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

/// One GPU solve invocation: outputs plus optional kernel-only nanoseconds.
pub type GpuSolverFn<Input, Output> = Box<dyn FnMut(&[Input]) -> (Vec<Option<Output>>, Option<f64>)>;

/// Adapter supplied by one layout stage.
pub trait Stage {
    type Input: Clone + Send + Sync;
    type Output: Clone + Send;

    const NAME: &'static str;
    const MODEL_BOUNDS: &'static str;

    /// Generate one input with `size` independent units (tracks, items, ...).
    fn generate(size: usize, seed: u64) -> Self::Input;
    /// Exact finite-domain inputs from the TLA+ model.
    fn model_inputs() -> Vec<Self::Input> {
        Vec::new()
    }
    /// Random `f32` inputs across unit sizes.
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
    /// Inputs captured from real Taffy layout fixtures.
    fn captured_inputs() -> Vec<Self::Input> {
        Vec::new()
    }
    /// Explicitly unsupported inputs that must fall back to stock.
    fn unsupported_inputs() -> Vec<Self::Input> {
        Vec::new()
    }
    /// Stock Taffy stage on one input.
    fn stock(input: &Self::Input) -> Self::Output;
    /// Candidate batch; `None` means the stock fallback handles that unit.
    fn candidate(input: &[Self::Input]) -> Vec<Option<Self::Output>>;
    /// Optional GPU solver created when the stage's GPU feature is enabled.
    fn gpu_solver() -> Option<GpuSolverFn<Self::Input, Self::Output>> {
        None
    }
    /// Whether a unit is in the candidate's supported domain.
    fn supported(input: &Self::Input) -> bool;
    /// Flatten observable numeric output fields for comparison and distortion.
    fn measure(output: &Self::Output) -> Vec<f64>;
    /// Deliberately alter one candidate output for the comparison self-test.
    fn distort(output: &mut Self::Output);
    /// Reset the candidate-entry counter used by the baseline self-test.
    fn reset_candidate_calls();
    /// Number of entries into candidate code since the last reset.
    fn candidate_calls() -> usize;
    /// Absolute tolerance for supported outputs.
    fn tolerance() -> f64 {
        0.1
    }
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

/// Timing summary for one unit/batch shape.
#[derive(Clone, Debug)]
pub struct Timing {
    pub unit_size: usize,
    pub batch_size: usize,
    pub stock_ns: f64,
    pub candidate_ns: f64,
    pub parallel_ns: f64,
    pub threads: usize,
    pub ratio: f64,
    pub parallel_ratio: f64,
    pub gpu_kernel_ns: Option<f64>,
    pub gpu_wall_ns: Option<f64>,
}

/// Result written to `research/<stage>/results/<commit>.json`.
#[derive(Clone, Debug)]
pub struct StageResult {
    pub stage: String,
    pub commit: String,
    pub model_bounds: String,
    pub comparison: Comparison,
    pub corpus_model: Comparison,
    pub corpus_random: Comparison,
    pub corpus_captured: Comparison,
    pub corpus_unsupported: Comparison,
    pub altered_rejected: bool,
    pub stock_unchanged: bool,
    pub stock_candidate_calls: usize,
    pub candidate_calls: usize,
    pub call_isolation_passed: bool,
    pub timings: Vec<Timing>,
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

fn compare_batch<S: Stage>(inputs: &[S::Input]) -> Comparison {
    let expected: Vec<Vec<f64>> = inputs.iter().map(|input| S::measure(&S::stock(input))).collect();
    let candidates = S::candidate(inputs);
    let mut comparison = Comparison::default();
    for (index, (input, expected_values)) in inputs.iter().zip(expected.iter()).enumerate() {
        match candidates.get(index).and_then(|output| output.as_ref()) {
            Some(output) => {
                if S::supported(input) {
                    comparison.supported += 1;
                    compare_measured(&S::measure(output), expected_values, S::tolerance(), &mut comparison);
                } else {
                    comparison.mismatches += 1;
                    comparison.checked += 1;
                }
            }
            None => {
                if S::supported(input) {
                    comparison.mismatches += 1;
                } else {
                    comparison.unsupported += 1;
                }
                comparison.checked += 1;
            }
        }
    }
    comparison
}

fn criterion_bench<F: FnMut()>(criterion: &mut Criterion, id: &str, mut routine: F) -> f64 {
    criterion.bench_function(id, |bencher| {
        bencher.iter(|| {
            routine();
        });
    });
    let criterion_id = id.replace('/', "_");
    let path = PathBuf::from("target").join("criterion").join(criterion_id).join("new/estimates.json");
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
    value.pointer("/median/point_estimate").and_then(|value| value.as_f64()).unwrap_or(0.0)
}

#[derive(Clone, Copy)]
enum ParallelCommand {
    Solve,
    Shutdown,
}

fn criterion_bench_parallel<S: Stage>(criterion: &mut Criterion, id: &str, inputs: &[S::Input], threads: usize) -> f64 {
    let threads = threads.max(1).min(inputs.len().max(1));
    if threads <= 1 || inputs.len() <= 1 {
        return criterion_bench(criterion, id, || {
            black_box(S::candidate(inputs));
        });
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
                if ready_tx.send(()).is_err() {
                    return;
                }
                while let Ok(command) = command_rx.recv() {
                    match command {
                        ParallelCommand::Solve => {
                            black_box(S::candidate(&chunk));
                            if done_tx.send(()).is_err() {
                                return;
                            }
                        }
                        ParallelCommand::Shutdown => break,
                    }
                }
            });
        }
        drop(ready_tx);
        drop(done_tx);
        for _ in 0..worker_count {
            ready_rx.recv().expect("parallel worker ready");
        }
        let ns = criterion_bench(criterion, id, || {
            for sender in &senders {
                sender.send(ParallelCommand::Solve).expect("parallel worker command");
            }
            for _ in 0..worker_count {
                done_rx.recv().expect("parallel worker done");
            }
        });
        for sender in &senders {
            let _ = sender.send(ParallelCommand::Shutdown);
        }
        ns
    })
}

fn git_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|output| {
            if output.status.success() {
                Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "unknown".to_string())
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

/// Run the full shared driver for one stage and write its result file.
pub fn run_stage<S: Stage>() {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

    let model_inputs = S::model_inputs();
    let random_inputs = S::random_inputs();
    let captured_inputs = S::captured_inputs();
    let unsupported_inputs = S::unsupported_inputs();

    let corpus_model = compare_batch::<S>(&model_inputs);
    let corpus_random = compare_batch::<S>(&random_inputs);
    let corpus_captured = compare_batch::<S>(&captured_inputs);
    let corpus_unsupported = compare_batch::<S>(&unsupported_inputs);
    let mut comparison = Comparison::default();
    for corpus in [&corpus_model, &corpus_random, &corpus_captured, &corpus_unsupported] {
        comparison.merge(corpus);
    }

    // Baseline self-test: count entries into candidate code. Stock must not
    // enter candidate code; candidate must enter it when actually run.
    let supported_inputs: Vec<S::Input> =
        model_inputs.iter().chain(random_inputs.iter()).filter(|input| S::supported(input)).cloned().collect();
    let mutation_inputs: Vec<S::Input> = supported_inputs.iter().take(8).cloned().collect();

    S::reset_candidate_calls();
    let stock_before: Vec<Vec<f64>> = mutation_inputs.iter().map(|input| S::measure(&S::stock(input))).collect();
    let stock_candidate_calls = S::candidate_calls();

    S::reset_candidate_calls();
    let candidate_before = S::candidate(&mutation_inputs);
    let candidate_calls = S::candidate_calls();
    let call_isolation_passed = stock_candidate_calls == 0 && candidate_calls > 0;

    // Deliberately altered candidate output must fail the comparison.
    let mut altered = candidate_before.clone();
    for output in altered.iter_mut().flatten() {
        S::distort(output);
    }
    let mut altered_rejected = false;
    for (index, expected_values) in stock_before.iter().enumerate() {
        match altered.get(index).and_then(|output| output.as_ref()) {
            Some(output) => {
                let actual = S::measure(output);
                if actual.len() != expected_values.len()
                    || actual.iter().zip(expected_values.iter()).any(|(a, e)| !values_equal(*a, *e, S::tolerance()))
                {
                    altered_rejected = true;
                }
            }
            None => {}
        }
    }
    let stock_after: Vec<Vec<f64>> = mutation_inputs.iter().map(|input| S::measure(&S::stock(input))).collect();
    let stock_unchanged = stock_before.iter().zip(stock_after.iter()).all(|(before, after)| {
        before.len() == after.len() && before.iter().zip(after.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
    });

    // Optional GPU candidate correctness and benchmark.
    let mut gpu = S::gpu_solver();
    let gpu_available = gpu.is_some();
    let mut gpu_checked = 0usize;
    let mut gpu_mismatches = 0usize;
    if let Some(solver) = gpu.as_mut() {
        for input in supported_inputs.iter().take(16) {
            let (outputs, _) = solver(std::slice::from_ref(input));
            let expected = S::measure(&S::stock(input));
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

    let mut criterion = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(20))
        .measurement_time(Duration::from_millis(100));
    let unit_sizes = [1usize, 4, 16, 64, 128];
    let batch_sizes = [1usize, 16, 64];
    let mut timings = Vec::new();
    for &unit_size in &unit_sizes {
        for &batch_size in &batch_sizes {
            let batch: Vec<S::Input> =
                (0..batch_size).map(|index| S::generate(unit_size, 0x1000 + index as u64)).collect();
            let label = format!("layout-discovery/{}/u{}_b{}", S::NAME, unit_size, batch_size);
            let stock_ns = criterion_bench(&mut criterion, &format!("{label}/stock"), || {
                for input in &batch {
                    black_box(S::stock(input));
                }
            }) / batch_size as f64;
            let candidate_ns = criterion_bench(&mut criterion, &format!("{label}/candidate_seq"), || {
                black_box(S::candidate(&batch));
            }) / batch_size as f64;
            let parallel_ns =
                criterion_bench_parallel::<S>(&mut criterion, &format!("{label}/candidate_parallel"), &batch, cores)
                    / batch_size as f64;
            let (gpu_kernel_ns, gpu_wall_ns) = if let Some(solver) = gpu.as_mut() {
                let mut best_kernel = f64::INFINITY;
                for _ in 0..5 {
                    let (_, kernel_ns) = solver(&batch);
                    if let Some(ns) = kernel_ns {
                        best_kernel = best_kernel.min(ns);
                    }
                }
                let wall_ns = criterion_bench(&mut criterion, &format!("{label}/gpu_wall"), || {
                    black_box(solver(&batch));
                }) / batch_size as f64;
                (if best_kernel.is_finite() { Some(best_kernel / batch_size as f64) } else { None }, Some(wall_ns))
            } else {
                (None, None)
            };
            timings.push(Timing {
                unit_size,
                batch_size,
                stock_ns,
                candidate_ns,
                parallel_ns,
                threads: cores,
                ratio: if candidate_ns > 0.0 { stock_ns / candidate_ns } else { f64::INFINITY },
                parallel_ratio: if parallel_ns > 0.0 { stock_ns / parallel_ns } else { f64::INFINITY },
                gpu_kernel_ns,
                gpu_wall_ns,
            });
        }
    }

    let result = StageResult {
        stage: S::NAME.to_string(),
        commit: git_commit(),
        model_bounds: S::MODEL_BOUNDS.to_string(),
        comparison,
        corpus_model,
        corpus_random,
        corpus_captured,
        corpus_unsupported,
        altered_rejected,
        stock_unchanged,
        stock_candidate_calls,
        candidate_calls,
        call_isolation_passed,
        timings,
        gpu_available,
        gpu_checked,
        gpu_mismatches,
        cores,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    };

    let dir = PathBuf::from("research").join(S::NAME).join("results");
    if let Err(error) = std::fs::create_dir_all(&dir) {
        eprintln!("failed to create result directory {}: {error}", dir.display());
        return;
    }
    let path = dir.join(format!("{}.json", result.commit));
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"stage\": \"{}\",\n", json_escape(&result.stage)));
    json.push_str(&format!("  \"commit\": \"{}\",\n", json_escape(&result.commit)));
    json.push_str(&format!("  \"model_bounds\": \"{}\",\n", json_escape(&result.model_bounds)));
    json.push_str(&format!("  \"comparison\": {},\n", comparison_json(&result.comparison)));
    json.push_str(&format!("  \"corpus\": {{\n"));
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
        "    \"captured\": {{\"inputs\": {}, \"comparison\": {}}},\n",
        captured_inputs.len(),
        comparison_json(&result.corpus_captured)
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
        "  \"gpu\": {{\"available\": {}, \"checked\": {}, \"mismatches\": {}}},\n",
        result.gpu_available, result.gpu_checked, result.gpu_mismatches
    ));
    json.push_str("  \"timings\": [\n");
    for (index, timing) in result.timings.iter().enumerate() {
        json.push_str(&format!(
            "    {{\"unit_size\": {}, \"batch_size\": {}, \"stock_ns_per_unit\": {:.3}, \"candidate_ns_per_unit\": {:.3}, \"parallel_ns_per_unit\": {:.3}, \"threads\": {}, \"ratio\": {:.3}, \"parallel_ratio\": {:.3}, \"gpu_kernel_ns_per_unit\": {}, \"gpu_wall_ns_per_unit\": {}}}{}\n",
            timing.unit_size,
            timing.batch_size,
            timing.stock_ns,
            timing.candidate_ns,
            timing.parallel_ns,
            timing.threads,
            timing.ratio,
            timing.parallel_ratio,
            timing.gpu_kernel_ns.map(|v| format!("{v:.3}")).unwrap_or_else(|| "null".to_string()),
            timing.gpu_wall_ns.map(|v| format!("{v:.3}")).unwrap_or_else(|| "null".to_string()),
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
        eprintln!("failed to write {}: {error}", path.display());
        return;
    }
    println!(
        "{}: checked {}, supported {}, unsupported {}, mismatches {}, stock->candidate calls {}, candidate calls {}, altered rejected {}, gpu mismatches {}, result {}",
        result.stage,
        result.comparison.checked,
        result.comparison.supported,
        result.comparison.unsupported,
        result.comparison.mismatches,
        result.stock_candidate_calls,
        result.candidate_calls,
        result.altered_rejected,
        result.gpu_mismatches,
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
