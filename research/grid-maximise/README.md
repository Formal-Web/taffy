# CSS Grid maximize-tracks research

Subject: CSS Grid 1 §11.6 *Maximize Tracks*
(https://www.w3.org/TR/css-grid-1/#algo-maximize-tracks), implemented by
`maximise_tracks` and its use of `distribute_space_up_to_limits` in
`src/compute/grid/track_sizing.rs`.

The seam is one axis's track list at the maximise stage: input is the definite
available grid space, each track's base size, growth limit and resolved
`fit-content()` limit; output is the updated base sizes. Track scratch
`item_incurred_increase` is zero entering the stage (the candidate declines the
internal path if it is not) and is cleared by stock. Indefinite available space
(`MinContent` and `MaxContent`) and non-finite track values stay on stock.

## Models

- `GridMaximise.tla` — reference model of the iterative equal-distribution
  algorithm: while free space is positive, active tracks (base below growth
  limit) share the free space equally and freeze at their growth limits. Base
  sizes and limits are scaled by 2520 so division by any active track count
  (1..3) is exact.
- `GridMaximiseSweep.tla` — sequential capacity-sweep refinement used by the
  CPU solvers: sort growable tracks by capacity ascending and raise a shared
  level group by group until the free space is exhausted. Checked against
  `Maximise` on the same exact domain.
- `GridMaximiseWorkgroup.tla` — reduced model of the workgroup-per-axis GPU
  kernel (3 lanes, 3 tracks, one track per lane) with switches for every
  barrier (`WaitForInit`, `WaitForSelect`, `WaitForStep`, `WaitForRemoved`). It
  models the parallel base-sum reduction, per-lane capacity selection, shared
  step publication, per-lane updates and removal reduction. The shader's
  64-lane stride and host-side `Auto` dispatch threshold are outside the model.

Run `./verify.sh` for all configurations; `./verify.sh MC_GridMaximiseSweep`
runs one. Every model has a stuttering `AllDone` state so deadlock checking
remains enabled. `MC_GridMaximise`, `MC_GridMaximiseSweep`, and
`MC_GridMaximiseWorkgroup` must pass. `MC_GridMaximiseNoInitBarrier`,
`MC_GridMaximiseNoSelectBarrier`, `MC_GridMaximiseNoStepBarrier`, and
`MC_GridMaximiseNoRemovedBarrier` are the negative controls that must report a
`SameAsReference` violation.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-grid-maximise` — adds the public
  `compute::grid_maximise_research` harness (input/output types, capture hooks,
  stock/candidate/batch/parallel entry points) in
  `src/compute/grid/track_sizing/research_maximise.rs`. The CPU candidate is
  the capacity sweep. When enabled, `maximise_tracks` captures each axis and
  calls the candidate for supported definite-space axes, falling back to stock
  otherwise.
- `research-grid-maximise-gpu` — adds
  `compute::grid_maximise_research_gpu::GpuGridMaximiseSolver` with two wgpu
  compute kernels sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerAxis` — one invocation per axis runs the iterative stock
    distribution with the 0.01 px threshold and early exit;
  - `WorkgroupPerAxis` — one 64-lane workgroup per axis parallelizes track
    selection, reduces active count/min slack and removed space through shared
    memory, and publishes each round's step;
  `Auto` splits mixed batches within one submission, using `WorkgroupPerAxis`
  for axes with at least 96 tracks and `SerialPerAxis` for shorter axes.
  Unsupported axes return `None`.

Supported domain for the candidate (other axes fall back to stock): non-empty
axes, finite non-negative base sizes, finite non-negative growth limits,
non-negative finite or infinite `fit_content_limit` with finite total base
sum, and a finite definite available space. Indefinite available space is
outside the domain and always uses stock.

## Correctness checks

- `cargo test --tests --features research-grid-maximise` runs the full Taffy
  suite through the candidate and `tests/research_grid_maximise.rs`:
  - all 375 exact-scaled axes of the `GridMaximise` TLA+ domain against stock
    (the test runs both the infinite and finite `fit_content_limit` encodings,
    3,000 inputs, max observed difference 0),
  - random `f32` axes in and outside the supported domain (2,400 domain axes
    plus 5,000 mixed general axes), fallback cases, batch/parallel paths,
    within-axis CPU parallel, captured real Taffy grid axes, and the GPU batch
    against stock when `research-grid-maximise-gpu` is enabled. With the GPU
    feature the workgroup kernel is checked for every track count from 1
    through 128 plus larger mixed serial/workgroup axes.
- The stage differential comparison rule is absolute error <= 0.1 px (the same
  tolerance as the XML fixtures) on every track base size, with exact bit
  equality required on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and every barrier negative control.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh grid-maximise --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 248 inputs, unit sizes 3..5 (total 984). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq 0.79x, par 0.77x, gpu 0.00x; u4: seq 0.68x, par 0.68x, gpu 0.00x; u16: seq 1.10x, par 1.05x, gpu 0.00x; u64: seq 2.36x, par 2.58x, gpu 0.01x (seq faster, parallel faster); u128: seq 1.43x, par 1.59x, gpu 0.01x (seq faster, parallel faster).
- batch 16: u1: seq 0.69x, par 0.01x, gpu 0.01x; u4: seq 1.01x, par 0.02x, gpu 0.01x; u16: seq 1.72x, par 0.17x, gpu 0.03x (seq faster); u64: seq 1.49x, par 0.71x, gpu 0.03x (seq faster); u128: seq 1.08x, par 0.86x, gpu 0.12x.
- batch 64: u1: seq 0.85x, par 0.03x, gpu 0.04x; u4: seq 1.26x, par 0.11x, gpu 0.07x (seq faster); u16: seq 1.57x, par 0.50x, gpu 0.10x (seq faster); u64: seq 1.34x, par 2.11x, gpu 0.14x (parallel faster); u128: seq 0.51x, par 1.56x, gpu 0.27x (parallel faster).


Open candidate work: replace the workgroup lane-0 reduction with a parallel
reduction tree, test a persistent within-axis CPU pool or SIMD formulation, and
test more GPU backends/batch sizes. This stage is combined with flex
flexible lengths and grid flexible tracks in the shared wave experiment
(`research/wave`).
