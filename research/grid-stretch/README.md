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

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh grid-stretch --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 248 inputs, unit sizes 3..5 (total 984). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq unreliable, par unreliable, gpu unreliable; u4: seq 0.52x, par 0.55x, gpu 0.00x; u16: seq 0.45x, par 0.40x, gpu 0.00x; u64: seq 0.51x, par 0.48x, gpu 0.00x; u128: seq 0.54x, par 0.56x, gpu 0.01x.
- batch 16: u1: seq 0.55x, par 0.00x, gpu 0.00x; u4: seq 0.60x, par 0.01x, gpu 0.01x; u16: seq 0.35x, par 0.01x, gpu 0.01x; u64: seq 0.51x, par 0.07x, gpu 0.02x; u128: seq 0.60x, par 0.15x, gpu 0.11x.
- batch 64: u1: seq 0.53x, par 0.01x, gpu 0.02x; u4: seq 0.88x, par 0.04x, gpu 0.06x; u16: seq 0.36x, par 0.05x, gpu 0.04x; u64: seq 0.42x, par 0.23x, gpu 0.08x; u128: seq 0.42x, par 0.45x, gpu 0.43x.


Open candidate work: replace the workgroup lane-0 reduction with a parallel
reduction tree, test a persistent within-axis CPU pool or SIMD formulation, and
test more GPU backends/batch sizes. This stage is combined with the other
covered stages in the shared wave experiment (`research/wave`).
