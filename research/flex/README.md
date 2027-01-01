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
  line's breakpoints. The implementations evaluate the breakpoints with an
  O(n log n) event sweep (sorting slope-change events) rather than rescanning the
  whole line at each breakpoint.

Run `./verify.sh` for all four configurations; `./verify.sh MC_OnePass` runs one.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-flex-onepass` — adds the public `compute::flex_research` harness
  (input/output structs, capture hooks, stock/c candidate/batch/parallel
  entry points). When enabled, `resolve_flexible_lengths` calls the one-pass
  solver for lines in its supported domain and falls back to stock otherwise.
- `research-flex-gpu` — adds `compute::flex_research_gpu::GpuFlexSolver` with
  two wgpu compute kernels for batches of supported lines:
  - `SerialPerLine` — one invocation per line runs the event-sweep solver
    (insertion sort up to 16 events, heapsort above);
  - `WorkgroupPerLine` — one workgroup of 64 lanes per line generates events in
    parallel, runs a shared-memory bitonic sort, block prefix scans for slope
    and area, and an atomic max to pick the fitting breakpoint; handles up to
    128 items per line (256 events).
  `Auto` dispatches workgroup-per-line when every line has 80..=128 items and
  serial-per-line otherwise. Lines outside the one-pass domain return `None`.

Supported domain for the one-pass solver (other lines fall back to stock):
growing lines with no margins or gaps, all flex grow factors >= 1, finite
non-negative minimum sizes, maximum >= minimum, and hypothetical main sizes
matching the clamped flex basis. `max_main = None` is treated as unbounded,
equivalent to any maximum larger than the container width.

## Existing Taffy performance mechanisms surveyed

Before adding the candidate, the existing fast paths in and around the flexbox
path were surveyed and left intact:

- `src/tree/cache.rs` + `compute_cached_layout`: per-node cache with nine
  measure entries plus a final layout entry, packed 64-bit `CacheKey`, a single
  `CacheMode` per cache, and a cache-mode-change eviction counter. This is the
  main incremental-layout optimization; the stage benchmark bypasses it because
  it compares the isolated stage.
- `RunMode::ComputeSize` / `RequestedAxis` short-circuits in
  `compute_flexbox_layout` and `compute_preliminary`: skip layout when both
  dimensions are known or only the known main dimension was requested; skip
  cross-size work when only the container's main size is requested. The
  candidate stage runs only after these returns.
- `determine_flex_base_size`: definite flex basis / sizing keyword / aspect
  ratio branches that avoid measuring the child; `flex_basis_is_definite`.
- `determine_hypothetical_cross_size` skips measuring stretched items when the
  line cross size is known; `calculate_children_base_lines` skips when no line
  has enough baseline participants; `calculate_cross_size` skips baseline work
  when not needed.
- `resolve_flexible_lengths` itself already fuses the frozen check, item-space
  sum and both flex-factor sums into one pass per round, allocates nothing, and
  returns early when the line is exactly sized. The candidate reuses the stock
  clamp and `sum_axis_gaps` semantics and adds only the one-pass solve; it does
  not replace cache, sizing short-circuits, or rounding.
- Cost-bearing options: `use_rounding` / `enable_rounding` (tree-wide rounding
  pass), `flexbox_balance` (balanced line collection), `content_size`
  (scrollable overflow), `detailed_layout_info` (grid), `debug` (prints and
  per-item debug fields), `profile` (timers), and `std` vs `alloc`.
- Existing benches: `benches/benches/flexbox.rs`, `pangui.rs`,
  `relayout.rs` (incremental relayout dominated by cache lookups),
  `node_context.rs`, and `mixed.rs`. `benches/src/lib.rs` already provides
  `bench_layout`, `iter_timed`, `TaffyLayoutTree::mark_all_dirty`, and the
  shared Criterion configuration; a full-layout integration measurement should
  reuse those instead of starting a new harness.

## Current comparison and open prospects

On the prepared-core compute comparison the GPU kernels currently beat the
8-thread CPU core at every measured line length (roughly 2-3x at 4 items and
~1.2-1.4x at 100 items), after excluding upload/readback and host marshalling on
the GPU side and excluding preparation/allocations/thread setup on the CPU
side. That makes the GPU path the leading kernel candidate, while CPU parallel
remains the candidate that fits content-side integration without crossing a
process boundary.

Open GPU work: split mixed-line batches so short lines stay on serial-per-line
and long lines use workgroup-per-line; extend the workgroup kernel past 128
items without falling back to serial; reduce the bitonic-sort barrier count or
replace it with a shorter scan/sort; and test larger batches and more GPU
backends. Open CPU work: keep an in-place `FlexLine` solver with reusable
scratch and measure real damaged-layout batches. The integration boundary still
decides which process runs the winner; the GPU compute numbers are the right
comparison if layout eventually runs where the data already lives.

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
the GPU batch including upload, dispatch, and readback. Latest measurements: the event-sweep CPU candidate is about even on captured
short lines (0.99x) and 1.5x on 100-item lines; parallel CPU across lines is
about 1.7x on captured supported lines and 6.3x on 100-item lines. The GPU
report uses timestamp queries around the compute pass only, excluding
upload/readback/marshalling: after switching from per-breakpoint rescanning and
insertion sort to the heap-sorted event sweep, the kernel is about 10x faster
than stock on captured supported lines (10.8 ns/line), 12x on 4-item lines
(9.9 ns/line), and 3.95x on 100-item lines (1047 ns/line).
