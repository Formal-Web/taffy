# Flex cross-size determination research

Subject: CSS Flexbox 1 §9.4 cross size determination, covering three consecutive
seams in `src/compute/flexbox.rs`:

- `determine_hypothetical_cross_size` (item hypothetical cross size),
- `calculate_children_base_lines` (row baseline measurement and reduction),
- `calculate_cross_size` (line cross size and single-line clamp).

The prepared input is one flex container after main sizes: container sizing /
cross-axis context fields and collected lines of items. Child measurement is a
prepared seam: each item carries the child cross measurement result and the
baseline measurement result (`baseline_height`, `baseline_first`) instead of
calling the layout tree. The candidates also replace the stock stages inside
Taffy behind the feature flag, passing real child layout measurements through
the same prepared-item interface.

Supported domain: non-empty lines with finite item/container values and no
`fit-content(calc(...))` cross sizing keyword (that style falls back to stock).
Unsupported containers/items fall back to the stock stages.

## Models

- `FlexCross.tla` — reference model of prepared hypothetical cross sizing
  (without aspect-ratio/transferred clamps on its finite domain), row baseline
  reduction, line max contribution with baseline alignment, and the
  single-line/non-wrap cross clamps.
- `FlexCrossSequential.tla` — sequential CPU and GPU serial-per-line
  refinement with separate item, max-baseline, contribution, and line-size
  phases.
- `FlexCrossParallel.tla` — independent-container/line refinement for CPU
  across-container parallelism and GPU serial-per-line dispatch; no shared
  mutable state or barriers.
- `FlexCrossWorkgroup.tla` — workgroup-per-line refinement: parallel item
  hypothetical/baseline evaluation, max-baseline reduction, contribution max
  reduction, and output publish. Switches model the item, baseline-reduce,
  cross-reduce and publish barriers.

Run `./verify.sh` for all configurations; `./verify.sh MC_FlexCross` runs one.
All four positive models pass, and each barrier-off control reports a
`SameAsReference` violation: `MC_FlexCrossNoItemsBarrier`,
`MC_FlexCrossNoBaselineReduceBarrier`, `MC_FlexCrossNoCrossReduceBarrier`,
`MC_FlexCrossNoPublishBarrier`.

## Candidate implementations

Both are Cargo features, default-build off, with stock as the default.

- `research-flex-cross` — adds `compute::flex_cross_research` in
  `src/compute/flexbox/research_cross.rs` (prepared input/output types, capture
  hooks, stock/candidate/dispatch/batch/parallel/within-container entry
  points). All three cross functions in `src/compute/flexbox.rs` are hooked;
  capture records containers after the stages.
- `research-flex-cross-gpu` — adds
  `compute::flex_cross_research_gpu::GpuFlexCrossSolver` with two wgpu kernels
  sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerLine` — one invocation per line over flattened item/line data;
  - `WorkgroupPerLine` — one 64-lane workgroup per line (at most 256 items)
    with parallel item hypothetical/baseline evaluation, max-baseline and
    max-contribution tree reductions, and parallel publish; lane 1 publishes
    the line cross size after the publish barrier.
  `Auto` selects `WorkgroupPerLine` for 96..=256 item lines and
  `SerialPerLine` otherwise.

## Correctness checks

- `cargo test --tests --features research-flex-cross` runs the full Taffy suite
  through the hooked candidate and `tests/research_flex_cross.rs`:
  - the finite TLA domain (`MC_FlexCross` sets, 5,376 exact-domain
    containers) with exact line cross equality;
  - 1,500 random `f32` containers in and outside the domain, explicit fallback
    cases, batch/across-container parallelism, within-container line
    parallelism, prepared-batch resets, and captured real Taffy flex containers;
  - GPU differential against stock when `research-flex-cross-gpu` is enabled,
    including every workgroup item count from 1 through 128 and mixed
    4/100/200/300-item containers across explicit and `Auto` kernels.
- Differential rule: absolute error <= 0.1 px on every output field
  (`hypothetical_inner`, `hypothetical_outer`, item `baseline`, line
  `cross_size`), with exact equality on integer-domain line cross sizes and on
  the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and barrier negative controls.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh flex-cross --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 104 inputs, unit sizes 0..2 (total 120). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq 1.49x, par 1.27x, gpu 0.00x; u4: seq 1.26x, par 1.23x, gpu 0.00x; u16: seq 1.19x, par 0.96x, gpu 0.00x; u64: seq 1.11x, par 0.89x, gpu 0.00x; u128: seq 1.32x, par 1.03x, gpu 0.03x (seq faster).
- batch 16: u1: seq 1.50x, par 0.03x, gpu 0.04x (seq faster); u4: seq 1.11x, par 0.04x, gpu 0.04x; u16: seq 1.20x, par 0.08x, gpu 0.05x; u64: seq 1.08x, par 0.19x, gpu 0.05x; u128: seq 1.10x, par 0.29x, gpu 0.51x.
- batch 64: u1: seq 1.53x, par 0.09x, gpu 0.16x (seq faster); u4: seq 1.22x, par 0.11x, gpu 0.17x; u16: seq 1.32x, par 0.25x, gpu 0.22x (seq faster); u64: seq 0.93x, par 0.26x, gpu 0.18x; u128: seq 1.12x, par 0.27x, gpu 1.76x (GPU faster).


Open candidate work: fold prepared cross-size outputs into a real flex layout
pipeline (line cross sizes feed the used-cross-size/alignment stages), extend
coverage to `fit-content(calc())`, and combine the cross-size wave with the
line-collection output in an end-to-end layout tree test.
