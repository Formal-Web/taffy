# Flex alignment research

Subject: CSS Flexbox 1 §9.5 main-axis alignment and §9.6 cross-axis alignment,
covering four consecutive seams in `src/compute/flexbox.rs`:

- `distribute_remaining_free_space` (main auto margins and `justify-content`),
- `resolve_cross_axis_auto_margins` (cross auto margins and per-item dispatch),
- `align_flex_items_along_cross_axis` (per-item `align-self` cross offset),
- `align_flex_lines_per_align_content` (per-line `align-content` offset).

The prepared input is one flex container after used sizes: container alignment
scalars (`dir`, `layout_direction`, `is_wrap`, `is_wrap_reverse`, gaps, inner
size, resolved `justify-content`/`align-content`, total line cross size) and
collected lines of items (`outer_target_size`, initial margins, auto-margin
flags, initial offsets, baseline, resolved `align-self`). Unsupported
containers or items fall back to the stock stages; individual empty lines are
supported because Taffy can hand them to the alignment stages. Public inputs
must carry resolved keywords (not `normal`/`self-start`/`self-end` for
align-self).

## Models

- `FlexAlign.tla` — reference model of all four seams: main free-space
  distribution with auto margins and `justify-content`, cross auto margins and
  `align-self` offsets (including baseline alignment and column RTL reversal),
  and per-line `align-content` offsets. Lengths are multiples of 12 so division
  by 1..4 is exact; initial margins/offsets are zero and item variants are the
  MC module's finite set.
- `FlexAlignSequential.tla` — sequential CPU and GPU serial-per-line
  refinement accumulating outer size, auto-margin count, max baseline and max
  baseline-to-bottom per line, then updating items and line offsets.
- `FlexAlignParallel.tla` — independent-container refinement used by CPU
  across-container parallelism; read-only inputs, no barriers.
- `FlexAlignWorkgroup.tla` — workgroup-per-line refinement: lane partials,
  reducer lane combination, lane-0 shared scalar publication, then parallel item
  updates and line-offset publication. Switches model the partial, reduce and
  publish barriers.

Run `./verify.sh` for all configurations; `./verify.sh MC_FlexAlign` runs one.
All four positive models pass. Each barrier-off control reports a
`SameAsReference` violation: `MC_FlexAlignNoPartialsBarrier`,
`MC_FlexAlignNoReduceBarrier`, `MC_FlexAlignNoPublishBarrier`.

## Candidate implementations

Both are Cargo features, default-build off, with stock as the default.

- `research-flex-align` — adds `compute::flex_align_research` in
  `src/compute/flexbox/research_align.rs` (prepared input/output types, capture
  hooks, stock/candidate/dispatch/batch/parallel/within-container entry points).
  All four stock functions are hooked; capture records containers after
  `determine_container_cross_size`, with a pending snapshot taken before main
  alignment so both seams are replaced together. The sequential candidate fuses
  main and cross alignment into one per-line pass.
- `research-flex-align-gpu` — adds
  `compute::flex_align_research_gpu::GpuFlexAlignSolver` with two wgpu kernels
  sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerLine` — one invocation per line over flattened item/line data;
  - `WorkgroupPerLine` — one 64-lane workgroup per line (at most 256 items)
    with per-lane partial sums/counts/maxima, a shared-array tree reduction,
    lane-0 scalar publication, and parallel item margin/offset updates.
  `Auto` selects `WorkgroupPerLine` for 64..=256 item lines and `SerialPerLine`
  otherwise (measured crossover: workgroup is 1.30x slower at 32 items and
  0.64x at 64 items).

Both GPU kernels carry 20-float line records (including container line count
and line index for `align-content`) and 16-float item records (including the
exact-default-baseline flag because `align-self: baseline safe` does not
participate in baseline alignment).

## Correctness checks

- `cargo test --tests --features research-flex-align` runs the full Taffy suite
  through the hooked candidate and `tests/research_flex_align.rs`:
  - the finite TLA domain (`MC_FlexAlign` sets, 11,664 exact-domain containers)
    with exact equality on every output field;
  - 1,500 random `f32` containers in and outside the domain, explicit unsupported
    fallback cases (NaN/Inf and all-empty line lists), batch and across-container
    parallelism, within-container line parallelism, prepared-batch resets, and
    captured real Taffy flex containers;
  - GPU differential against stock when `research-flex-align-gpu` is enabled,
    including every workgroup item count from 1 through 128, empty lines, and
    mixed 4/100/200/300-item containers across explicit and `Auto` kernels.
- Differential rule: absolute error <= 0.1 px on every output field (line
  `offset_cross`, item margin sides, `offset_main`, `offset_cross`), with exact
  equality on the integer-domain TLA inputs and on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and barrier negative controls.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

Run the shared harness (model check, Taffy suite, comparison, Criterion timing
and result file):

```sh
research/run-stage.sh flex-align --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9c689f9c`
with dirty working tree. Captured corpus: 88 inputs, all 88 supported. Captured
detail and kernel crossover are in `bench.rs`:

```sh
cargo run --release --features research-flex-align-gpu --example flex_align_research_bench
```

Measured results (8 cores, macos/aarch64; shared driver, per-unit ns; `-` means
unreliable empty-clock row or no parseable ratio):

- captured corpus: 88 inputs, 96 items total, all 88 supported; units 0..2
  (histogram 0:24, 1:32, 2:32). Stock 31.7 ns, sequential 15.8 ns (**2.01x**),
  parallel 248.2 ns (0.13x); GPU compute 276 ns (0.12x) with 4,144 ns wall.
- synthetic batch 16: u1 seq 2.12x, par 0.02x, gpu 0.02x; u4 seq 1.25x, par
  0.04x, gpu 0.03x; u16 seq 1.03x, par 0.08x, gpu 0.03x; u64 seq 1.00x, par
  0.32x, gpu 0.22x; u128 seq 0.99x, par 0.41x, gpu 0.37x.
- synthetic batch 64: u1 seq 2.34x, par 0.10x, gpu 0.11x; u4 seq 1.34x, par
  0.14x, gpu 0.10x; u16 seq 1.03x, par 0.27x, gpu 0.10x; u64 seq 1.00x, par
  0.74x, gpu 0.68x; u128 seq 0.995x, par 1.18x, gpu **1.12x** (GPU faster).
- batch 1 rows are marked unreliable by the empty-run check; their raw shape is
  a single container per call, where the sequential candidate has no measurable
  win and GPU dispatch per call is ~18–32 us.

Prepared-core bench (`bench.rs`, best of 5; GPU compute pass excludes transfer):

- 400 captured containers (1,982 items, 3.83 items/line): stock 110.5 ns/container,
  sequential 66.1 ns (**1.67x**), across-container parallel 123.6 ns (0.89x,
  dispatch dominates at 8 threads).
- synthetic 4-item lines: stock 88.3 ns/container, sequential 79.9 ns (1.10x),
  parallel 85.2 ns (1.04x); GPU serial compute 15.5 ns/container (kernel 5.7x
  stock), GPU wall with transfer 396.5 ns/container.
- synthetic 100-item lines: stock 1,864 ns/container, sequential 1,250 ns
  (1.49x), parallel 969 ns (1.92x); GPU serial compute 367.5 ns (kernel 5.2x),
  GPU workgroup compute 243.4 ns (kernel 7.8x), GPU wall 6,639 ns/container
  (both kernels slower than stock once upload/readback is paid).
- within-container line-parallel CPU (threads spawned per container) is a
  measured dead end: 4-item containers go from 89 ns sequential to 33.1 us
  (2 threads) / 48.4 us (4 threads); 100-item containers from 1.13 us to
  29.1 us / 43.5 us.
- GPU kernel crossover (1000 containers/size, compute ns/item, workgroup/serial):
  1 item 6.36x, 2 items 5.27x, 4 items 3.90x, 8 items 2.21x, 16 items 1.40x,
  32 items 1.30x, **64 items 0.64x**, 100 items 0.58x, 128 items 0.47x,
  200 items 0.43x, 256 items 0.35x; `Auto` therefore uses workgroup-per-line
  for 64..=256 items.

A win requires a prepared batch of containers: the sequential candidate wins on
many short/small containers (about 2x at 1–4 items/container, ~1.0x by 64+
items), while the GPU compute kernels need batch size to amortize ~20–30 us of
upload/dispatch/readback per call and only beat stock in the driver's compute
metric at large lines with a large batch. Integration should keep the stock
fallback for unsupported inputs and use the shared arena to avoid per-stage
transfers.

Open candidate work: fold prepared alignment outputs into a real flex layout
pipeline together with the line-collection and cross-size stages, and measure
the workgroup crossover on containers with many short lines rather than one
long line.
