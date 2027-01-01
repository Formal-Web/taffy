# CSS Grid flexible-track research

Subject: CSS Grid 1 §11.7 *Expand Flexible Tracks*
(https://www.w3.org/TR/css-grid-1/#algo-flex-tracks) for a definite available
space, including §11.7.1 *Find the Size of an fr*
(https://www.w3.org/TR/css-grid-1/#algo-find-fr-size), implemented by
`expand_flexible_tracks` / `find_size_of_fr` in
`src/compute/grid/track_sizing.rs`.

The seam is the definite-space branch of `expand_flexible_tracks`: input is one
axis's track list (base sizes and whether each track is flexible with an `fr`
factor) plus the definite available grid space; output is the updated track base
sizes. Indefinite (`MaxContent`/`MinContent`) sizing depends on item measurement
through the layout tree and stays on stock.

## Models

- `GridFr.tla` — reference model of the iterative `fr` fixed point for one axis
  with fixed and flexible tracks, where flexible factors are >= 1 and lengths are
  scaled by 2520 so divisions are exact.
- `GridFrSweep.tla` — sequential refinement used by the CPU sweep: sort flexible
  tracks by `base / factor` descending and freeze tracks whose threshold exceeds
  the current `fr` until the remaining tracks fit. Checked against `Expand` on
  the same exact domain.
- `GridFrWorkgroup.tla` — reduced model of the workgroup-per-axis GPU kernel
  (3 lanes, 3 tracks, early validity exit up to `N+1` iterations) with switches
  for every barrier (`WaitForInit`, `WaitForReduce`, `WaitForHyp`,
  `WaitForValid`). It models parallel per-lane selection, lane-local reduction,
  shared `fr` publication, validity checking, early exit, and track updates.

Run `./verify.sh` for all configurations; `./verify.sh MC_GridFrSweep` runs one.
Every model has a stuttering `AllDone` state so deadlock checking remains
enabled. `MC_GridFr`, `MC_GridFrSweep`, and `MC_GridFrWorkgroup` must pass.
`MC_GridFrNoInitBarrier`, `MC_GridFrNoReduceBarrier`,
`MC_GridFrNoHypBarrier`, and `MC_GridFrNoValidBarrier` are the negative controls
that must report a `SameAsReference` violation.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-grid-fr` — adds the public `compute::grid_fr_research` harness
  (input/output types, capture hooks, stock/candidate/batch/parallel entry
  points) in `src/compute/grid/track_sizing/research.rs`. The CPU candidate is
  the threshold sweep. When enabled, the definite-space branch of
  `expand_flexible_tracks` calls it for supported axes and falls back to stock
  otherwise.
- `research-grid-fr-gpu` — adds
  `compute::grid_fr_research_gpu::GpuGridFrSolver` with two wgpu compute
  kernels sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerAxis` — one invocation per axis runs the iterative stock
    algorithm with early validity exit;
  - `WorkgroupPerAxis` — one 64-lane workgroup per axis selects active tracks in
    parallel, reduces per-lane used/flex sums through shared memory, checks
    validity and exits early up to `N+1` iterations;
  `Auto` splits mixed batches within one submission, using `WorkgroupPerAxis`
  for axes with at least 128 tracks and `SerialPerAxis` for shorter axes.
  Unsupported axes return `None`.

Supported domain for the candidate (other axes fall back to stock): non-empty
axes, finite non-negative track base sizes, finite non-negative `fr` factors
with total positive flex factor at most `1e6`, finite total base size sum, and a
finite definite available space. Indefinite available space (`MaxContent` and
`MinContent`) is outside the domain and always uses stock. The TLA+ exact
domain restricts factors to >= 1; the implementation and differential tests
also cover factors below 1 and zero.

## Correctness checks

- `cargo test --tests --features research-grid-fr` runs the full Taffy suite
  through the candidate and `tests/research_grid_fr.rs`:
  - all 192 exact-scaled axes of the `GridFrSweep` TLA+ domain against stock
    (max observed difference 0),
  - random `f32` axes in and outside the supported domain, fallback cases,
    batch/parallel paths, within-axis CPU parallel, captured real Taffy grid
    axes, and the GPU batch against stock when `research-grid-fr-gpu` is
    enabled. With the GPU feature the workgroup kernel is checked for every
    track count from 1 through 128 plus larger mixed serial/workgroup axes.
- The stage differential comparison rule is absolute error <= 0.1 px (the same
  tolerance as the XML fixtures) on every track base size, with exact equality
  required on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and every barrier negative control.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

```sh
cargo run --release --features research-grid-fr --example grid_fr_research_bench
cargo run --release --features research-grid-fr-gpu --example grid_fr_research_bench
```

Data layout is 4 `f32` per track (`base_size`, `flex_factor`, `is_flexible`,
padding), 4 `f32` per axis (`start`, `track_count`, `available_space`,
padding), and 1 `f32` output per track. Inputs are uploaded per batch and
outputs read back; the GPU timing uses timestamp queries around the compute
pass only, excluding upload/readback and host marshalling. Prepared CPU
batches reset outputs outside the timed region and reuse event scratch.

Measured results on an 8-thread host (20,000 captured/4-track axes, 2,000
100-track axes):

- CPU threshold sweep is 0.48x stock on captured supported axes (9.7
  tracks/axis), 0.88x on 4-track axes, and 1.58x on 100-track axes; parallel
  CPU across axes is 1.63x, 3.07x, and 4.92x respectively.
- GPU serial-per-axis is 2.83x stock on captured supported axes (7.7 ns/axis),
  8.56x on 4-track axes (4.8 ns/axis), and 3.18x on 100-track axes (773 ns/axis).
- GPU workgroup-per-axis with early exit and validity checking is 0.19x, 0.24x,
  and 2.03x on those shapes. Its measured crossover is around 128 tracks
  (workgroup/serial 1.01x at 96 tracks, 0.90x at 128, 0.55x at 200), which sets
  the `Auto` threshold.
- Within-axis CPU parallel with threads spawned per axis is a measured dead end:
  52-95 us/axis versus 29-1582 ns/axis sequential because thread creation and
  barriers dominate. A persistent within-axis pool or SIMD formulation is still
  untested.

Open candidate work: test a persistent within-axis CPU pool or SIMD formulation,
replace the workgroup lane-0 reduction with a parallel reduction tree, test
more GPU backends/batch sizes, and combine grid axes with other stages in the
shared wave/arena experiment (`research/wave`).
