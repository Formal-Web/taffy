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
- `FlexSweep.tla` — the event-sweep refinement used by the CPU and serial GPU
  kernels: sorted slope-change events, grouped equal positions, piecewise-linear
  total/slope sweep, checked against `Reference` on the same exact domain.
- `FlexWorkgroup.tla` — reduced model of the workgroup-per-line GPU kernel
  (2 lanes, 2 items, 4 event slots, 3 bitonic stages, 2 block slots per lane)
  with a switch for every barrier (`WaitForInit`, `WaitForEvents`,
  `WaitForReduce`, `WaitForSort`, `WaitForDeltaTotals`, `WaitForDeltaValues`,
  `WaitForAreaTotals`, `WaitForAreaValues`, `WaitForBest`). It models the
  parallel event writes through (atomic) slots, bitonic sort stages, block
  prefix scans for slope, active-item count and area, atomic-max selection, and
  per-lane local copies. The model uses a fixed 4-slot sort network; the shader
  pads to the next power of two for shorter lines, which is equivalent with
  fewer barriers, and the shader's 128-item cap and `Auto` dispatch threshold
  are host-side choices outside the model.

Run `./verify.sh` for all configurations; `./verify.sh MC_OnePass` runs one.
Each model has a stuttering `AllDone` state so deadlock checking remains
enabled. `MC_Both`, `MC_OnePass`, `MC_Sweep`, and `MC_Workgroup` must pass.
Every barrier switch has a negative control that must report a
`SameAsReference` violation: `MC_NoViolationBarrier` and
`MC_NoFreezeBarrier` for the parallel iteration model, plus
`MC_WorkgroupNoInitBarrier`, `MC_WorkgroupNoEventBarrier`,
`MC_WorkgroupNoReduceBarrier`, `MC_WorkgroupNoSortBarrier`,
`MC_WorkgroupNoDeltaTotalsBarrier`, `MC_WorkgroupNoDeltaValuesBarrier`,
`MC_WorkgroupNoAreaTotalsBarrier`, `MC_WorkgroupNoAreaValuesBarrier`, and
`MC_WorkgroupNoBestBarrier` for the workgroup kernel.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-flex-onepass` — adds the public `compute::flex_research` harness
  (input/output structs, capture hooks, stock/candidate/batch/parallel entry
  points). When enabled, `resolve_flexible_lengths` calls the one-pass solver
  for lines in its supported domain and falls back to stock otherwise. The
  solver decides whether the slope is zero from the number of items still
  growing, not from a slope epsilon.
- `research-flex-gpu` — adds `compute::flex_research_gpu::GpuFlexSolver` with
  two wgpu compute kernels for batches of supported lines:
  - `SerialPerLine` — one invocation per line runs the event-sweep solver
    (insertion sort up to 16 events, heapsort above);
  - `WorkgroupPerLine` — one workgroup of 64 lanes per line generates events in
    parallel, runs a shared-memory bitonic sort, block prefix scans for slope
    and area, and an atomic max to pick the fitting breakpoint; handles up to
    128 items per line (256 events);
  `Auto` splits mixed batches within one submission, using workgroup-per-line
  for lines with 80..=128 items and serial-per-line for shorter or longer
  lines. Lines outside the one-pass domain return `None`.
  The workgroup phases and their barriers are modeled by `FlexWorkgroup.tla`;
  the event sweep shared by CPU and serial GPU is modeled by `FlexSweep.tla`.

Supported domain for the one-pass solver (other lines fall back to stock):
growing lines with no margins or gaps, all flex grow factors >= 1 with total
grow at most `1e6` (beyond that f32 accumulation can lose a small grow factor
by cancellation), finite non-negative minimum sizes, maximum >= minimum, and
hypothetical main sizes matching the clamped flex basis. `max_main = None` is
treated as unbounded, equivalent to any maximum larger than the container
width.

## Existing Taffy performance mechanisms

The candidate leaves the existing fast paths in and around the flexbox path
intact:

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

On the prepared-core compute comparison the GPU serial-per-line kernel is much
faster than the 8-thread parallel CPU at short lines (about 11x over stock at 4
items). At 100 items the comparison is close: the parallel CPU and both GPU
kernels are in the 4-6x range over stock, and the winner depends on the host
and run. Kernel selection uses this compute-only comparison: GPU upload/readback,
host marshalling and dispatch roundtrip are deferred to the shared wave/arena
integration design. The CPU figures exclude preparation, allocations and thread
setup. CPU work remains the baseline and fallback.

Open candidate work: test a persistent within-line CPU pool or SIMD
formulation; extend the workgroup kernel past 128 items without falling back to
serial; reduce the bitonic-sort barrier count or replace it with a shorter
scan/sort; test larger batches and more GPU backends; and integrate with the
grid subject in the shared wave/arena experiment (`research/wave`).

## Correctness checks

- `cargo test --tests --features research-flex-onepass` runs the full Taffy
  suite through the candidate and `tests/research_flex.rs`:
  - all 79,056 exact-scaled inputs of the `MC_OnePass` TLA+ domain against
    stock (max observed difference 0.000977), and
  - random `f32` inputs in and outside the supported domain, the large-grow
    regression and grow-total fallback boundary, batch/parallel paths,
    within-line CPU parallel, captured real Taffy lines, and the GPU batch
    against stock when `research-flex-gpu` is enabled. With the GPU feature the
    workgroup-per-line kernel is checked for every line length from 1 through
    128 items and mixed batches split across both kernels.
- The stage differential comparison rule is absolute error <= 0.1 px (the same
  tolerance as the XML fixtures) on both output fields, with exact equality
  required on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and every barrier negative control.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh flex --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 104 inputs, unit sizes 0..2 (total 120). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq 0.75x, par 0.82x, gpu 0.00x; u4: seq 0.90x, par 0.88x, gpu 0.00x; u16: seq 0.80x, par 0.68x, gpu 0.00x; u64: seq 1.25x, par 1.31x, gpu 0.00x (parallel faster); u128: seq 1.19x, par 1.12x, gpu 0.02x.
- batch 16: u1: seq 0.76x, par 0.01x, gpu 0.01x; u4: seq 1.11x, par 0.04x, gpu 0.02x; u16: seq 1.02x, par 0.14x, gpu 0.02x; u64: seq 0.90x, par 0.53x, gpu 0.03x; u128: seq 1.58x, par 1.17x, gpu 0.27x (seq faster).
- batch 64: u1: seq 0.65x, par 0.04x, gpu 0.04x; u4: seq 1.11x, par 0.13x, gpu 0.08x (seq faster); u16: seq 1.47x, par 0.61x, gpu 0.08x (seq faster); u64: seq 1.69x, par 2.54x, gpu 0.19x (seq faster, parallel faster); u128: seq 1.89x, par 4.34x, gpu 1.84x (seq faster, parallel faster, GPU faster).

