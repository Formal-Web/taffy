# Flexbox flexible lengths research

Subject: CSS Flexbox 1 §9.7 *Resolving Flexible Lengths*, implemented by
`resolve_flexible_lengths` in `src/compute/flexbox.rs`.

## Models

- `Flex.tla` — reference model: one line, growing case, flex factors >= 1, no
  margins or gaps, lengths scaled by 2520 so every division is exact.
- `FlexParallel.tla` — one thread per item with the violation and freeze
  barriers switched independently. Turning either barrier off makes TLC find a
  wrong layout, so the model detects the races the schedule can have.
- `FlexOnePass.tla` — one-pass candidate: each final size is
  `clamp(basis + lambda * grow, min, max)` for one shared lambda, found from the
  line's breakpoints.

Run `./verify.sh` for all four configurations; `./verify.sh MC_OnePass` runs one.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-flex-onepass` — adds the public `compute::flex_research` harness
  (input/output structs, capture hooks, stock/c candidate/batch/parallel
  entry points). When enabled, `resolve_flexible_lengths` calls the one-pass
  solver for lines in its supported domain and falls back to stock otherwise.
- `research-flex-gpu` — adds `compute::flex_research_gpu::GpuFlexSolver`, a
  `wgpu` compute pipeline that runs the same one-pass solver for batches of
  supported lines (one invocation per line), plus the CPU fallback result shape
  for unsupported lines.

Supported domain for the one-pass solver (other lines fall back to stock):
growing lines with no margins or gaps, all flex grow factors >= 1, finite
non-negative minimum sizes, maximum >= minimum, and hypothetical main sizes
matching the clamped flex basis. `max_main = None` is treated as unbounded,
equivalent to any maximum larger than the container width.

## Correctness checks

- `cargo test --tests --features research-flex-onepass` runs the full Taffy
  suite through the candidate and `tests/research_flex.rs`:
  - all 79,056 exact-scaled inputs of the `MC_OnePass` TLA+ domain against
    stock (max observed difference 0.000977), and
  - random `f32` inputs in and outside the supported domain, fallback cases,
    batch/parallel paths, captured real Taffy lines, and the GPU batch against
    stock when `research-flex-gpu` is enabled.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

```sh
cargo run --release --features research-flex-onepass --example flex_research_bench
cargo run --release --features research-flex-gpu    --example flex_research_bench
```

The bench captures lines from randomly generated Taffy flex trees, checks the
candidate against stock, and reports per-line and per-item times for stock,
one-pass sequential, one-pass parallel across lines, and (with the GPU feature)
the GPU batch including upload, dispatch, and readback. Current measurements
show the one-pass solver only wins on long lines (around 1.2x sequential at
100 items/line) and loses on short lines because sorting breakpoints and
dispatch cost dominate; parallel CPU across lines wins on all tested sizes, and
the GPU path is slower than CPU at these batch sizes once the roundtrip and the
O(n^2) breakpoint scan per line are included.
