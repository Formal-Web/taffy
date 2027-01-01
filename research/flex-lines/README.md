# Flex line collection research

Subject: CSS Flexbox 1 §9.3 *Collect flex items into flex lines*
(`https://www.w3.org/TR/css-flexbox-1/#algo-line-break`), implemented by
`collect_flex_lines` in `src/compute/flexbox.rs`.

The seam is one container's in-flow flex items at the line-collection stage.
The prepared input records the container fields that select the line-break
constraint (`dir`, `is_wrap`, `known_main_size_is_definite`,
`has_definite_main_size`, available/min/max main sizes, main gap) and each
item's already-computed hypothetical outer main size. The output is the line
partition (item counts per line). `collect_balanced_flex_lines`
(`flex-wrap: balance` / `flex-line-count`) is a separate stage and remains on
the stock path.

## Models

- `FlexLines.tla` — reference model of the mode resolution (single-line,
  min-content each-item lines, max-content single line, definite greedy wrap
  including max/min clamping and the column/main-size special case) and the
  greedy partition on a finite exact-integer domain. Output is the per-item
  line-end marker array.
- `FlexLinesSequential.tla` — sequential CPU and GPU serial-per-container
  refinement: one pass maintaining the current line length and writing flat
  line-end markers.
- `FlexLinesParallel.tla` — across-container CPU threads and independent GPU
  invocations over two containers with no shared mutable state or barriers.
- `FlexLinesWorkgroup.tla` — workgroup-per-container refinement: parallel
  load to shared sizes, lane-0 greedy scan into shared markers, parallel
  marker publish. Switches `WaitForLoad` and `WaitForPublish` model the two
  barrier classes.
- `FlexLinesPrefix.tla` — within-container CPU prefix refinement: worker
  lanes compute `(size + gap)` chunk prefixes in parallel, then the main lane
  scans prefix differences to place line breaks. The implementation guards
  this with an exact-integer summation check and falls back to sequential
  outside it.

Run `./verify.sh` for all configurations; `./verify.sh MC_FlexLines` runs one.
All five positive models pass, and each barrier-off control reports a
`SameAsReference` violation: `MC_FlexLinesNoLoadBarrier`,
`MC_FlexLinesNoPublishBarrier`, and `MC_FlexLinesNoJoinBarrier`.

## Candidate implementations

All are Cargo features, default-build off, with the stock path still the
default.

- `research-flex-lines` — adds `compute::flex_lines_research` in
  `src/compute/flexbox/research_lines.rs` (input/output types, capture hooks,
  stock/candidate/batch/parallel/within-container entry points). When enabled,
  `collect_flex_lines` captures the prepared input and resolves supported
  containers with the candidate, falling back to stock otherwise.
- `research-flex-lines-gpu` — adds
  `compute::flex_lines_research_gpu::GpuFlexLinesSolver` with two wgpu compute
  kernels sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerContainer` — one invocation per container over flattened item
    sizes and container descriptors;
  - `WorkgroupPerContainer` — one 64-lane workgroup per container (at most
    256 items), parallel load/output around a lane-0 greedy scan;
  `Auto` uses `SerialPerContainer`.

Supported domain: non-empty containers with finite item hypothetical outer
main sizes, finite gap and finite definite available/min/max main sizes (if
present). Containers with any unsupported value fall back to stock; the
public batch helpers return `None` for unsupported containers.

## Correctness checks

- `cargo test --tests --features research-flex-lines` runs the full Taffy
  suite through the candidate and `tests/research_flex_lines.rs`:
  - exhaustive finite-domain containers matching `FlexLines.tla` (2 items,
    sizes {0,2}, gaps {0,1}, definite/min/max-content constraints, optional
    min/max, row/column, wrap/definiteness flags), exact line partitions;
  - 4,000 random `f32` containers in and outside the supported domain with
    explicit fallback cases, batch and across-container parallelism,
    within-container prefix parallelism (integer domain and fallback),
    prepared-batch resets, and captured real Taffy flex containers;
  - GPU batch differential against stock when `research-flex-lines-gpu` is
    enabled, including every workgroup item count from 1 through 128 and mixed
    4/100/200/300-item containers across explicit and `Auto` kernels.
- The stage differential comparison rule is exact equality of
  `FlexLinesOutput::line_item_counts`: line boundaries are discrete, so no
  numeric tolerance applies. Line lengths inside the candidate use the same
  left-to-right f32 accumulation order as stock; the within-container prefix
  candidate only uses parallel reassociation on its guarded integer domain.
- `verify.sh` checks exact TLA+ equivalence and barrier negative controls.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

```sh
cargo run --release --features research-flex-lines --example flex_lines_research_bench
cargo run --release --features research-flex-lines-gpu --example flex_lines_research_bench
```

Data layout is one `f32` per item (hypothetical outer main size), 8 `f32` per
container (`start`, `count`, `mode`, `limit`, `gap`, padding), and one output
`f32` line-end marker per item. GPU compute times are timestamp-query kernel
times only; data-layout conversion, upload, dispatch and readback are separate
architectural costs (`transfer` lines) and not part of the compute comparison.

Measured on the 8-thread host (5,000 captured containers / 26,267 items;
400 captured containers / 2,101 items with 100% supported coverage; 5,000
4-item containers; 2,000 100-item containers; crossover 1,000 containers per
size):

- CPU sequential candidate is 3.72x stock on the mixed captured corpus
  (94.3 -> 25.3 ns/container, 18.0 -> 4.8 ns/item), 3.94x on captured
  supported containers, 3.15x on 4-item containers, and 2.79x on 100-item
  containers. Across-container parallel CPU is 5.55x, 8.85x, 8.30x and 6.16x
  respectively.
- GPU serial-per-container compute is 11.18x stock on captured supported
  containers (7.6 ns/container, 1.4 ns/item), 16.59x on 4-item containers
  (3.7 ns/container), and 6.88x on 100-item containers (112.6 ns/container).
  Upload+dispatch+readback wall is 138.9 ns/container on the captured corpus
  and 807.4 ns/container for 100-item containers.
- GPU workgroup-per-container compute is a measured dead end: 76.0 ns/container
  on captured supported, 76.3 on 4-item, 427.2 on 100-item (workgroup/serial
  5.76x at 1 item, 2.49x at 64, 2.14x at 256) because the greedy recurrence is
  sequential and parallel load/output do not offset shared-memory barriers.
- Within-container prefix-parallel CPU is a measured dead end: 33,489
  ns/container (2 threads) and 51,741 (4 threads) versus 24.7 sequential on
  4-item containers; 28,824/46,254 ns versus 265.6 on 100-item containers.
  Thread setup dominates and f32 reassociation requires the exact-integer
  fallback guard.

GPU coverage is 100% of the captured line-collection workload. An integrator
needs a flattened item-size/container-descriptor arena, batches large enough to
amortize upload/readback (this lab's transfer wall still exceeds stock for
small batches), and a sequential stock fallback for unsupported values and for
balanced lines.

Open candidate work: cover `collect_balanced_flex_lines` as its own subject
(the balancing stage has real independent line-count search work), and fold
prepared line-end markers into the real flex pipeline so downstream
flexible-length and cross-size stages consume them without a CPU roundtrip.
