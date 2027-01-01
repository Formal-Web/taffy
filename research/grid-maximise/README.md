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

```sh
cargo run --release --features research-grid-maximise --example grid_maximise_research_bench
cargo run --release --features research-grid-maximise-gpu --example grid_maximise_research_bench
```

Data layout is 4 `f32` per track (`base_size`, effective growth limit, two
padding words), 4 `f32` per axis (`start`, `track_count`, `available_space`,
padding), and 1 `f32` output per track. Inputs are uploaded per batch and
outputs read back. GPU compute time uses timestamp queries around the compute
pass only; GPU wall time is the full call including host packing, buffer
creation, upload, dispatch and readback. Prepared CPU batches reset outputs
outside the timed region and reuse capacity scratch.

Measured results on an 8-thread host (20,000 captured/synthetic axes, 2,000
100-track axes; the captured workload mixed 200 random grids with definite and
auto containers, giving 620 axes with 540 supported):

- CPU capacity sweep is 1.39x stock on captured supported axes (9.3
  tracks/axis), 1.18x on 4-track axes, and 1.01x on 100-track axes; parallel
  CPU across axes is 3.37x, 4.00x, and 5.13x respectively.
- GPU serial-per-axis compute is 3.93x stock on captured supported axes (15.1
  ns/axis), 9.84x on 4-track axes (5.9 ns/axis), and 6.72x on 100-track axes
  (391.8 ns/axis).
- GPU workgroup-per-axis compute is 0.19x, 0.17x, and 5.13x on those shapes.
  Its measured crossover is around 96 tracks (workgroup/serial 1.04x at 80,
  1.13x at 88, 0.88x at 96, 0.79x at 128, 0.46x at 200), which sets the `Auto`
  threshold.
- GPU roundtrip wall cost dominates small batches: on captured supported axes
  serial wall is 156 ns/axis versus 15 ns/axis compute; on 4-track axes 79
  versus 5.9 ns/axis; on 100-track axes 1,566 versus 392 ns/axis. An integrator
  needs a shared arena wave to amortize packing, buffer setup and readback.
- Within-axis CPU parallel with threads spawned per axis is a measured dead
  end: 54-87 us/axis versus 41 ns/axis (4 tracks) and 2.48 us/axis (100 tracks)
  sequential because thread creation and barriers dominate. A persistent
  within-axis pool or SIMD formulation is still untested.

Open candidate work: replace the workgroup lane-0 reduction with a parallel
reduction tree, test a persistent within-axis CPU pool or SIMD formulation, and
test more GPU backends/batch sizes. This stage is combined with flex
flexible lengths and grid flexible tracks in the shared wave experiment
(`research/wave`).
