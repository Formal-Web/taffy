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

```sh
cargo run --release --features research-flex-cross --example flex_cross_research_bench
cargo run --release --features research-flex-cross-gpu --example flex_cross_research_bench
```

Data layout for GPU: 16 `f32` per item (`skip`, measurement flags/values,
transferred clamp fields, padding/border, margin, initial hypothetical cross,
baseline measurement, margin top), 14 `f32` per line (item start/count, line
mode, node/min/max cross, padding/border, participant count), and outputs of
3 `f32` per item plus 1 `f32` per line. GPU compute is timestamp-query kernel
time only; conversion, upload, dispatch and readback are reported separately
(`transfer` lines).

Measured on the 8-thread host (5,000 captured containers / 6,226 lines /
22,563 items, 100% supported item coverage; 5,000 4-item lines; 2,000 100-item
lines; crossover 1,000 containers per size):

- CPU sequential candidate is 1.09x stock on the mixed captured corpus
  (93.5 -> 85.9 ns/container, 20.7 -> 19.0 ns/item), 1.04x on captured
  supported containers, 1.10x on 4-item lines, and 0.98x on 100-item lines.
  Across-container parallel CPU is 2.57x, 2.95x, 2.73x and 2.45x respectively.
- GPU serial-per-line compute is 6.24x stock on captured supported containers
  (14.2 ns/container, 3.2 ns/item), 8.05x on 4-item lines (11.5 ns/container),
  and 12.49x on 100-item lines (181.8 ns/container). GPU workgroup-per-line is
  16.42x stock on 100-item lines (138.4 ns/container, 1.4 ns/item).
- GPU crossover (workgroup/serial): 15.69x slower at 1 item, 5.43x at 8,
  1.64x at 32, 1.01x at 64, 0.75x at 100, 0.61x at 128, 0.45x at 256; above
  256 items the explicit workgroup kernel routes to serial. `Auto` therefore
  chooses workgroup only for 96..=256 item lines.
- Within-container CPU line-parallel with threads spawned per container is a
  measured dead end: 33,798 ns/container (2 threads) and 49,893 (4 threads)
  versus 77.8 sequential on 4-item containers; 31,229/47,397 ns versus 1,703
  on 100-item containers. Thread creation dominates.
- Transfer wall is 556.9 ns/container captured and 8,003.6 ns/container on
  100-item lines for the serial kernel; the captured workload averages 3.6
  items/line, so the workgroup kernel is not selected there.

An integrator needs the flattened item/line arena, batches large enough to
amortize upload/readback, and the stock fallback for unsupported values. The
workgroup win appears only for fat lines (roughly 96+ items per line); typical
captured flex lines use the serial-per-line kernel.

Open candidate work: fold prepared cross-size outputs into a real flex layout
pipeline (line cross sizes feed the used-cross-size/alignment stages), extend
coverage to `fit-content(calc())`, and combine the cross-size wave with the
line-collection output in an end-to-end layout tree test.
