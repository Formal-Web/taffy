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

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh flex-base --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 128 inputs, unit sizes 0..2 (total 156). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq 0.96x, par 0.97x, gpu 0.00x; u4: seq 1.81x, par 1.81x, gpu 0.01x (seq faster, parallel faster); u16: seq 1.17x, par 1.13x, gpu 0.03x; u64: seq 1.67x, par 1.65x, gpu 0.11x (seq faster, parallel faster); u128: seq 1.60x, par 1.68x, gpu 0.21x (seq faster, parallel faster).
- batch 16: u1: seq 1.03x, par 0.01x, gpu 0.04x; u4: seq 1.78x, par 0.05x, gpu 0.12x (seq faster); u16: seq 1.21x, par 0.13x, gpu 0.42x; u64: seq 1.62x, par 0.36x, gpu 1.62x (seq faster, GPU faster); u128: seq 1.52x, par 0.42x, gpu 2.64x (seq faster, GPU faster).
- batch 64: u1: seq 1.00x, par 0.07x, gpu 0.16x; u4: seq 2.06x, par 0.17x, gpu 0.49x (seq faster); u16: seq 1.09x, par 0.41x, gpu 1.81x (GPU faster); u64: seq 1.24x, par 0.36x, gpu 3.87x (GPU faster); u128: seq 1.66x, par 0.44x, gpu 8.35x (seq faster, GPU faster).


Open candidate work: extend the fast path to content/auto-basis items with
prepared child measurements (the current public input already carries the
measurement fields), replace the workgroup lane-0 reduction pattern in the
other subjects with a parallel reduction tree, and integrate prepared base-size
inputs with real Taffy measurement scheduling at the engine-adapter level.
