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

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh flex-lines --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 128 inputs, unit sizes 0..2 (total 156). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq 1.57x, par 1.55x, gpu 0.00x (seq faster, parallel faster); u4: seq 3.31x, par 3.22x, gpu 0.00x (seq faster, parallel faster); u16: seq 2.71x, par 3.33x, gpu 0.00x (seq faster, parallel faster); u64: seq 2.44x, par 2.49x, gpu 0.00x (seq faster, parallel faster); u128: seq 2.06x, par 2.11x, gpu 0.00x (seq faster, parallel faster).
- batch 16: u1: seq 1.69x, par 0.02x, gpu 0.03x (seq faster); u4: seq 3.27x, par 0.05x, gpu 0.05x (seq faster); u16: seq 3.71x, par 0.07x, gpu 0.04x (seq faster); u64: seq 2.47x, par 0.09x, gpu 0.03x (seq faster); u128: seq 1.83x, par 0.18x, gpu 0.03x (seq faster).
- batch 64: u1: seq 1.96x, par 0.07x, gpu 0.12x (seq faster); u4: seq 3.01x, par 0.18x, gpu 0.21x (seq faster); u16: seq 3.35x, par 0.26x, gpu 0.20x (seq faster); u64: seq 2.39x, par 0.42x, gpu 0.15x (seq faster); u128: seq 1.63x, par 0.57x, gpu 0.12x (seq faster).


Open candidate work: cover `collect_balanced_flex_lines` as its own subject
(the balancing stage has real independent line-count search work), and fold
prepared line-end markers into the real flex pipeline so downstream
flexible-length and cross-size stages consume them without a CPU roundtrip.
