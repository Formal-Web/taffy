//! Shared layout-discovery driver.
//!
//! One driver owns every stage comparison and timing. A stage supplies only an
//! adapter implementing [`Stage`]; the runner generates inputs, compares the
//! candidate against stock, checks that a deliberately altered candidate is
//! rejected, confirms stock is unchanged, benchmarks both implementations and
//! writes a result file under `research/<stage>/results/`.

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Adapter supplied by one layout stage.
pub trait Stage {
    type Input: Clone;
    type Output: Clone;

    const NAME: &'static str;
    const MODEL_BOUNDS: &'static str;

    /// Generate one input with `size` independent units (tracks, items, ...).
    fn generate(size: usize, seed: u64) -> Self::Input;
    /// Stock Taffy stage on one input.
    fn stock(input: &Self::Input) -> Self::Output;
    /// Candidate batch; `None` means the stock fallback handles that unit.
    fn candidate(input: &[Self::Input]) -> Vec<Option<Self::Output>>;
    /// Whether a unit is in the candidate's supported domain.
    fn supported(input: &Self::Input) -> bool;
    /// Flatten observable numeric output fields for comparison and distortion.
    fn measure(output: &Self::Output) -> Vec<f64>;
    /// Deliberately alter one candidate output for the comparison self-test.
    fn distort(output: &mut Self::Output);
    /// Absolute tolerance for supported outputs.
    fn tolerance() -> f64 {
        0.1
    }
}

/// Comparison summary for one stage run.
#[derive(Clone, Debug, Default)]
pub struct Comparison {
    pub checked: usize,
    pub supported: usize,
    pub unsupported: usize,
    pub mismatches: usize,
    pub max_difference: f64,
}

/// Timing summary for one stage run.
#[derive(Clone, Debug)]
pub struct Timing {
    pub unit_size: usize,
    pub batch_size: usize,
    pub stock_ns: f64,
    pub candidate_ns: f64,
    pub ratio: f64,
}

/// Result written to `research/<stage>/results/<commit>.json`.
#[derive(Clone, Debug)]
pub struct StageResult {
    pub stage: String,
    pub commit: String,
    pub model_bounds: String,
    pub comparison: Comparison,
    pub altered_rejected: bool,
    pub stock_unchanged: bool,
    pub timings: Vec<Timing>,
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

fn compare_batch<S: Stage>(inputs: &[S::Input]) -> (Comparison, Vec<Vec<f64>>) {
    let expected: Vec<Vec<f64>> = inputs.iter().map(|input| S::measure(&S::stock(input))).collect();
    let candidates = S::candidate(inputs);
    let mut comparison = Comparison::default();
    for (input, expected_values) in inputs.iter().zip(expected.iter()) {
        match candidates.get(comparison.checked).and_then(|output| output.as_ref()) {
            Some(output) => {
                if S::supported(input) {
                    comparison.supported += 1;
                }
                compare_measured(&S::measure(output), expected_values, S::tolerance(), &mut comparison);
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
    (comparison, expected)
}

fn time_batch<S: Stage>(inputs: &[S::Input], iterations: usize) -> (f64, f64) {
    let mut stock_best = Duration::MAX;
    for _ in 0..iterations {
        let start = Instant::now();
        for input in inputs {
            black_box(S::stock(input));
        }
        stock_best = stock_best.min(start.elapsed());
    }
    let mut candidate_best = Duration::MAX;
    for _ in 0..iterations {
        let start = Instant::now();
        black_box(S::candidate(inputs));
        candidate_best = candidate_best.min(start.elapsed());
    }
    (
        stock_best.as_nanos() as f64 / inputs.len().max(1) as f64,
        candidate_best.as_nanos() as f64 / inputs.len().max(1) as f64,
    )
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

/// Run the full shared driver for one stage and write its result file.
pub fn run_stage<S: Stage>() {
    let unit_sizes = [1usize, 4, 16, 64, 128];
    let seeds: Vec<u64> = (0..32).collect();
    let mut inputs = Vec::new();
    for &size in &unit_sizes {
        for &seed in &seeds {
            inputs.push(S::generate(size, seed));
        }
    }

    let (comparison, expected) = compare_batch::<S>(&inputs);

    // Comparison self-test: alter candidate outputs; the comparison must fail
    // while the stock baseline outputs stay unchanged.
    let mutation_inputs = &inputs[..inputs.len().min(8)];
    let stock_before: Vec<Vec<f64>> = mutation_inputs.iter().map(|input| S::measure(&S::stock(input))).collect();
    let mut altered = S::candidate(mutation_inputs);
    for output in altered.iter_mut().flatten() {
        S::distort(output);
    }
    let mut altered_rejected = false;
    for (index, _input) in mutation_inputs.iter().enumerate() {
        let expected_values = &stock_before[index];
        match altered.get(index).and_then(|output| output.as_ref()) {
            Some(output) => {
                let actual = S::measure(output);
                if actual.len() != expected_values.len()
                    || actual.iter().zip(expected_values.iter()).any(|(a, e)| !values_equal(*a, *e, S::tolerance()))
                {
                    altered_rejected = true;
                }
            }
            None => {
                // A missing distorted output is not proof that the comparison works.
            }
        }
    }
    let stock_after: Vec<Vec<f64>> = mutation_inputs.iter().map(|input| S::measure(&S::stock(input))).collect();
    let stock_unchanged = stock_before.iter().zip(stock_after.iter()).all(|(before, after)| {
        before.len() == after.len() && before.iter().zip(after.iter()).all(|(a, b)| a.to_bits() == b.to_bits())
    });

    let mut timings = Vec::new();
    for &unit_size in &unit_sizes {
        for &batch_size in &[1usize, 16, 64] {
            let batch: Vec<_> = (0..batch_size).map(|index| S::generate(unit_size, 0x1000 + index as u64)).collect();
            let (stock_ns, candidate_ns) = time_batch::<S>(&batch, 3);
            timings.push(Timing {
                unit_size,
                batch_size,
                stock_ns,
                candidate_ns,
                ratio: if candidate_ns > 0.0 { stock_ns / candidate_ns } else { f64::INFINITY },
            });
        }
    }

    // Keep the expected outputs referenced so optimizers cannot elide the
    // baseline setup used by correctness checks.
    black_box(&expected);

    let result = StageResult {
        stage: S::NAME.to_string(),
        commit: git_commit(),
        model_bounds: S::MODEL_BOUNDS.to_string(),
        comparison,
        altered_rejected,
        stock_unchanged,
        timings,
        cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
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
    json.push_str(&format!(
        "  \"comparison\": {{\"checked\": {}, \"supported\": {}, \"unsupported\": {}, \"mismatches\": {}, \"max_difference\": {}}},\n",
        result.comparison.checked,
        result.comparison.supported,
        result.comparison.unsupported,
        result.comparison.mismatches,
        result.comparison.max_difference
    ));
    json.push_str(&format!(
        "  \"altered_candidate_rejected\": {},\n  \"stock_unchanged\": {},\n",
        result.altered_rejected, result.stock_unchanged
    ));
    json.push_str(&format!(
        "  \"coverage\": {{\"supported\": {}, \"unsupported\": {}, \"total\": {}}},\n",
        result.comparison.supported, result.comparison.unsupported, result.comparison.checked
    ));
    json.push_str("  \"timings\": [\n");
    for (index, timing) in result.timings.iter().enumerate() {
        json.push_str(&format!(
            "    {{\"unit_size\": {}, \"batch_size\": {}, \"stock_ns_per_unit\": {:.3}, \"candidate_ns_per_unit\": {:.3}, \"ratio\": {:.3}}}{}\n",
            timing.unit_size,
            timing.batch_size,
            timing.stock_ns,
            timing.candidate_ns,
            timing.ratio,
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
        "{}: checked {}, mismatches {}, altered rejected {}, stock unchanged {}, result {}",
        result.stage,
        result.comparison.checked,
        result.comparison.mismatches,
        result.altered_rejected,
        result.stock_unchanged,
        path.display()
    );
    if result.comparison.mismatches != 0 {
        eprintln!("{}: candidate mismatches stock", result.stage);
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
}
