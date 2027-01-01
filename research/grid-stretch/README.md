# CSS Grid stretch-auto-tracks research

Subject: CSS Grid 1 §11.8 *Stretch auto Tracks*
(https://www.w3.org/TR/css-grid-1/#algo-stretch), implemented by
`stretch_auto_tracks` in `src/compute/grid/track_sizing.rs`.

The seam is one axis's track list at the final stretch stage: input is the
expansion available space (definite value, or `MinContent`/`MaxContent` with an
optional definite min size), each track's base size and whether its max track
sizing function is `auto`; output is the updated base sizes. Tracks with an
`auto` max function receive an equal share of the positive free space.

## Models

- `GridStretch.tla` — reference model of the equal stretch for one axis, with
  definite available space and indefinite constraint plus definite min size
  cases. Base sizes and targets are scaled by 2520 so division by any auto-track
  count (1..3) is exact.
- `GridStretchFused.tla` — sequential refinement used by the CPU solvers:
  collect the auto count and base-size sum in one traversal, then apply the
  shared extra space to auto tracks. Checked against `Stretch` on the same
  exact domain.
- `GridStretchWorkgroup.tla` — reduced model of the workgroup-per-axis GPU
  kernel (3 lanes, 3 tracks, one track per lane) with switches for every
  barrier (`WaitForInit`, `WaitForExtra`). It models the parallel auto-count and
  base-sum collection, lane-0 reduction, shared extra publication and parallel
  auto-track updates. The shader's 64-lane stride and host-side `Auto`
  dispatch threshold are outside the model.

Run `./verify.sh` for all configurations; `./verify.sh MC_GridStretchFused`
runs one. Every model has a stuttering `AllDone` state so deadlock checking
remains enabled. `MC_GridStretch`, `MC_GridStretchFused`, and
`MC_GridStretchWorkgroup` must pass. `MC_GridStretchNoInitBarrier` and
`MC_GridStretchNoExtraBarrier` are the negative controls that must report a
`SameAsReference` violation.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-grid-stretch` — adds the public `compute::grid_stretch_research`
  harness (input/output types, capture hooks, stock/candidate/batch/parallel
  entry points) in `src/compute/grid/track_sizing/research_stretch.rs`. The CPU
  candidate fuses auto-count and base-sum collection into one pass. When
  enabled, `stretch_auto_tracks` captures each axis and calls the candidate for
  supported axes, falling back to stock otherwise.
- `research-grid-stretch-gpu` — adds
  `compute::grid_stretch_research_gpu::GpuGridStretchSolver` with two wgpu
  compute kernels sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerAxis` — one invocation per axis runs the fused two-pass
    algorithm;
  - `WorkgroupPerAxis` — one 64-lane workgroup per axis collects auto counts
    and base sums in parallel, reduces them through shared memory, publishes
    the shared extra space and updates auto tracks in parallel;
  `Auto` splits mixed batches within one submission, using `WorkgroupPerAxis`
  for axes with at least 96 tracks and `SerialPerAxis` for shorter axes.
  Unsupported axes return `None`.

Supported domain for the candidate (other axes fall back to stock): non-empty
axes, finite non-negative base sizes with finite total base sum, finite
definite available space or indefinite available space with a finite definite
min size, and any supplied min size finite. Indefinite space without a definite
min size and non-finite inputs always use stock.

## Correctness checks

- `cargo test --tests --features research-grid-stretch` runs the full Taffy
  suite through the candidate and `tests/research_grid_stretch.rs`:
  - 512 exact-scaled axes covering the `GridStretch` exact domain including
    both `MinContent`/`MaxContent` indefinite constraints (384 supported; max
    observed difference 0),
  - random `f32` axes in and outside the supported domain (2,400 domain axes
    plus 5,000 mixed general axes), fallback cases, batch/parallel paths,
    within-axis CPU parallel, captured real Taffy grid axes, and the GPU batch
    against stock when `research-grid-stretch-gpu` is enabled. With the GPU
    feature the workgroup kernel is checked for every track count from 1
    through 128 plus mixed serial/workgroup axes.
- The stage differential comparison rule is absolute error <= 0.1 px (the same
  tolerance as the XML fixtures) on every track base size, with exact bit
  equality required on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and every barrier negative control.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

```sh
cargo run --release --features research-grid-stretch --example grid_stretch_research_bench
cargo run --release --features research-grid-stretch-gpu --example grid_stretch_research_bench
```

Data layout is 4 `f32` per track (`base_size`, `is_auto` flag, two padding
words), 4 `f32` per axis (`start`, `track_count`, expansion target, padding),
and 1 `f32` output per track. Inputs are uploaded per batch and outputs read
back. GPU compute time uses timestamp queries around the compute pass only; GPU
wall time is the full call including host packing, buffer creation, upload,
dispatch and readback. Prepared CPU batches reset outputs outside the timed
region.

Measured results on an 8-thread host (20,000 captured/synthetic axes, 2,000
100-track axes; the captured workload mixed 200 random grids with definite,
auto-with-min-size and auto containers, giving 497 axes with 417 supported):

- CPU fused candidate is 1.39x stock on captured supported axes (9.2
  tracks/axis), 0.99x on 4-track axes, and 1.01x on 100-track axes; parallel CPU
  across axes is 2.90x, 3.57x, and 3.13x respectively.
- GPU serial-per-axis compute is 2.19x stock on captured supported axes (10.3
  ns/axis), 5.53x on 4-track axes (4.1 ns/axis), and 3.28x on 100-track axes
  (129.2 ns/axis).
- GPU workgroup-per-axis compute is 0.21x, 0.21x, and 3.27x on those shapes.
  Its measured crossover is around 96 tracks (workgroup/serial 1.09x at 64,
  0.80x at 96, 0.63x at 128, 0.44x at 200, 0.31x at 512), which sets the `Auto`
  threshold.
- GPU roundtrip wall cost dominates small batches: on captured supported axes
  serial wall is 154 ns/axis versus 10 ns/axis compute; on 4-track axes 83
  versus 4.1 ns/axis; on 100-track axes 1,269 versus 129 ns/axis. An integrator
  needs a shared arena wave to amortize packing, buffer setup and readback.
- Within-axis CPU parallel with threads spawned per axis is a measured dead
  end: 52-93 us/axis versus 15 ns/axis (4 tracks) and 551 ns/axis (100 tracks)
  sequential because thread creation and barriers dominate. A persistent
  within-axis pool or SIMD formulation is still untested.

Open candidate work: replace the workgroup lane-0 reduction with a parallel
reduction tree, test a persistent within-axis CPU pool or SIMD formulation, and
test more GPU backends/batch sizes. This stage is combined with the other
covered stages in the shared wave experiment (`research/wave`).
