# Flexbox base sizes research

Subject: CSS Flexbox 1 §9.2 *Determine the flex base size and hypothetical main
size* (`https://www.w3.org/TR/css-flexbox-1/#algo-main-item`), implemented by
`determine_flex_base_size` in `src/compute/flexbox.rs`.

The seam is one container's in-flow flex items at the base-size stage. Child
content measurement and style resolution are prepared before the pure
per-item resolution: the prepared input records the resolved flex-basis state
(`Definite` or `Measure` with its keyword constraint), resolved size/min/max
rects, aspect ratio, alignment, overflow, margins/padding/border, container
available space/flags, and the two child measurement results. The candidate
fast path supports fully-definite items (definite used flex basis and a definite
style minimum main size, so neither child measurement is needed); all other
items fall back to stock.

## Models

- `FlexBase.tla` — reference model of the definite fast path: padding floor,
  resolved minimum main size, transferred min/max clamping, and hypothetical
  main/outer sizes, on a finite exact integer domain with no aspect ratio and a
  definite main-axis min size.
- `FlexBaseParallel.tla` — independent per-item execution refinement used by
  CPU item parallelism and the GPU per-item/container kernels. Items share only
  read-only container inputs, so there is no shared mutable state and no
  synchronization barrier to switch off; the model confirms that any
  interleaving of per-item writes equals the reference. The GPU shader's
  64-lane stride, `Auto` dispatch and host packing are outside the model.

Run `./verify.sh` for all configurations; `./verify.sh MC_FlexBase` runs one.
Both models stutter at `AllDone`. Because the parallel dispatch has no shared
state, `FlexBaseParallel.tla` has no barrier negative controls; the negative
control for this subject is the stock fallback differential over out-of-domain
inputs.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-flex-base` — adds the public `compute::flex_base_research` harness
  (input/output types, capture hooks, stock/candidate/batch/parallel entry
  points) in `src/compute/flexbox/research_base.rs`. When enabled,
  `determine_flex_base_size` captures containers and resolves supported items
  with the definite fast path, falling back to the shared stock resolution for
  every other item.
- `research-flex-base-gpu` — adds
  `compute::flex_base_research_gpu::GpuFlexBaseSolver` with two wgpu compute
  kernels sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerItem` — one invocation per item over a flattened item buffer;
  - `WorkgroupPerContainer` — one 64-lane workgroup per container, lanes
    resolving items in parallel;
  `Auto` uses `SerialPerItem`. The workgroup-per-container kernel is a measured
  dead end (workgroup/serial 1.05-2.01x slower from 1 to 128 items/container,
  parity at 512 items) because an item has no intra-item parallelism and
  serial-per-item already packs invocations across containers.

Supported domain for the candidate (other items/containers fall back to stock):
non-empty containers; finite non-negative container/item values; definite used
flex basis (`FlexBasisInput::Definite`) with finite value; a definite style
minimum main size (from `min_size` or the overflow automatic minimum);
non-negative finite aspect ratio if present. Containers with any unsupported
item are reported unsupported by the public harness; the internal hook can fall
back per item.

## Correctness checks

- `cargo test --tests --features research-flex-base` runs the full Taffy suite
  through the candidate and `tests/research_flex_base.rs`:
  - 2,048 exact-domain containers covering the `FlexBase` TLA domain in both
    row and column directions (max observed difference 0),
  - 3,000 random containers in and outside the supported domain, explicit
    fallback cases, batch/parallel paths, within-container item parallelism,
    captured real Taffy flex containers, and the GPU batch against stock when
    `research-flex-base-gpu` is enabled. With the GPU feature the
    workgroup-per-container kernel is checked for every item count from 1
    through 128 plus mixed 4/100/200-item containers across explicit and `Auto`
    kernels.
- The stage differential comparison rule is absolute error <= 0.1 px on every
  output field (`flex_basis`, `inner_flex_basis`,
  `resolved_minimum_main_size`, `hypothetical_inner_main`,
  `hypothetical_outer_main`, and exact `flex_basis_is_definite`), with exact
  bit equality required on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

```sh
cargo run --release --features research-flex-base --example flex_base_research_bench
cargo run --release --features research-flex-base-gpu --example flex_base_research_bench
```

Data layout is 8 `f32` per item (`basis`, `style_min_main`,
`transferred_min_main`, `transferred_max_main`, `has_max`, `padding_border_sum`,
`margin_main`, `has_transferred_min`) plus 4 `f32` per container (`start`,
`count`, padding, padding), and 5 `f32` output per item (`flex_basis`,
`inner_flex_basis`, `resolved_minimum_main_size`, `hypothetical_inner_main`,
`hypothetical_outer_main`). GPU compute times are timestamp-query kernel times
only; data-layout conversion, upload, dispatch and readback are architectural
costs recorded separately (`gpu serial transfer`/`gpu workgroup xfer` lines)
and are not part of the compute comparison.

Measured results on an 8-thread host (5,000 containers / 20,000-22,000 items;
2,000 100-item containers = 200,000 items; captured workload 300 containers,
1,337 items, 93 fully-supported containers and 963 supported items = 72.0% item
coverage):

- CPU definite fast path is 2.19x stock on captured supported containers (4.5
  items/container), 1.90x on 4-item containers, and 1.71x on 100-item
  containers; parallel CPU across containers is 2.72x, 2.43x, and 1.97x
  respectively. On the mixed captured corpus (unsupported items falling back)
  sequential is 1.66x and parallel 2.65x.
- GPU serial-per-item compute is 9.67x stock on captured supported containers
  (4.7 ns/container, 1.0 ns/item), 7.45x on 4-item containers (4.3 ns/container),
  and 9.93x on 100-item containers (73.8 ns/container).
- GPU workgroup-per-container compute is 3.69x, 2.59x, and 9.14x on those
  shapes, consistently slower than serial-per-item across the measured
  crossover (1.05-2.01x workgroup/serial).
- Within-container item parallel with threads spawned per container is a
  measured dead end: 30-52 us/container versus 16 ns (4 items) and 409 ns (100
  items) sequential because thread creation and barriers dominate. A persistent
  within-item pool/SIMD formulation is structurally inapplicable (a base-size
  item is a single scalar record); per-item GPU parallelism is the useful
  within-container parallelism.

Open candidate work: extend the fast path to content/auto-basis items with
prepared child measurements (the current public input already carries the
measurement fields), replace the workgroup lane-0 reduction pattern in the
other subjects with a parallel reduction tree, and integrate prepared base-size
inputs with real Taffy measurement scheduling at the engine-adapter level.
