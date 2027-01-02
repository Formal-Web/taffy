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

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh grid-fr --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 112 inputs, unit sizes 3..5 (total 400). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq unreliable, par unreliable, gpu unreliable; u4: seq 0.65x, par 0.69x, gpu 0.00x; u16: seq 0.65x, par 0.66x, gpu 0.00x; u64: seq 0.70x, par 0.67x, gpu 0.00x; u128: seq 0.68x, par 0.61x, gpu 0.00x.
- batch 16: u1: seq 0.55x, par 0.00x, gpu 0.01x; u4: seq 0.67x, par 0.01x, gpu 0.01x; u16: seq 0.70x, par 0.05x, gpu 0.02x; u64: seq 0.54x, par 0.20x, gpu 0.02x; u128: seq 0.56x, par 0.37x, gpu 0.05x.
- batch 64: u1: seq 0.49x, par 0.01x, gpu 0.02x; u4: seq 0.76x, par 0.04x, gpu 0.04x; u16: seq 0.74x, par 0.16x, gpu 0.04x; u64: seq 1.69x, par 1.27x, gpu 0.14x (seq faster, parallel faster); u128: seq 1.56x, par 2.55x, gpu 0.62x (seq faster, parallel faster).


Open candidate work: test a persistent within-axis CPU pool or SIMD formulation,
replace the workgroup lane-0 reduction with a parallel reduction tree, test
more GPU backends/batch sizes, and combine grid axes with other stages in the
shared wave/arena experiment (`research/wave`).
