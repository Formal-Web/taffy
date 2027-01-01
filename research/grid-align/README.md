# CSS Grid track alignment research

Subject: CSS Grid 1 §12.8 track alignment, implemented by `align_tracks` in
`src/compute/grid/alignment.rs`.

The seam is one axis's track slice (`gutter, track, gutter, ...`, even indices
are gutters) at the alignment stage: input is the grid container's content-box
size, padding/border start/end, track base sizes/collapsed flags, resolved
`align-content`/`justify-content` style and axis reversal; output is every
track's `offset`. The candidate precomputes the axis-level alignment scalars
(start offset, first-track offset, spacing between non-first tracks) once and
runs a single offset pass instead of calling `compute_alignment_offset` per
track.

## Models

- `GridAlign.tla` — reference model of per-track offset distribution from the
  axis-level scalars (start, first, spacing) over an exact finite integer
  domain.
- `GridAlignWorkgroup.tla` — reduced model of the workgroup-per-axis
  Hillis-Steele prefix scan (3 lanes/tracks, strides 1 and 2) with switches for
  the load barrier (`WaitForLoad`) and scan/output barriers (`WaitForScan`).

Run `./verify.sh` for all configurations. `MC_GridAlign` and
`MC_GridAlignWorkgroup` pass. `MC_GridAlignNoLoadBarrier` and
`MC_GridAlignNoScanBarrier` are negative controls that must report a
`SameAsReference` violation. The axis-level alignment scalar computation is
shared with stock and checked by the stage differential; the shader's 64-lane
scan and lane-0 serial fallback for axes longer than 64 tracks are outside the
model.

## Candidate implementations

Both are Cargo features, default-build off, with the stock path still the
default.

- `research-grid-align` — adds the public `compute::grid_align_research`
  harness (input/output types, capture hooks, stock/candidate/batch/parallel
  entry points) in `src/compute/grid/alignment/research.rs`. When enabled,
  `align_tracks` captures each axis and calls the candidate for supported
  axes, falling back to stock otherwise.
- `research-grid-align-gpu` — adds
  `compute::grid_align_research_gpu::GpuGridAlignSolver` with two wgpu compute
  kernels sharing the common GPU lab (`src/compute/research_gpu.rs`):
  - `SerialPerAxis` — one invocation per axis runs the single offset pass;
  - `WorkgroupPerAxis` — one 64-lane workgroup per axis runs a Hillis-Steele
    prefix scan over up to 64 tracks; axes longer than 64 tracks use a lane-0
    serial pass inside the workgroup kernel;
  `Auto` uses `WorkgroupPerAxis` for axes of 48..=64 tracks (the measured scan
  win range) and `SerialPerAxis` otherwise. Unsupported axes return `None`.

Supported domain for the candidate (other axes fall back to stock): non-empty
track lists, finite non-negative total track sizes, finite content-box size,
finite padding/border lines, and a resolved non-`Normal` alignment style.
Host/GPU packing converts the input to scalar alignment fields per axis before
dispatch; a production integration would fold those scalar computations into
the preceding track-sizing wave.

## Correctness checks

- `cargo test --tests --features research-grid-align` runs the full Taffy suite
  through the candidate and `tests/research_grid_align.rs`:
  - 720 exact-domain axes over track patterns, collapsed tracks, alignment
    keywords (including overflow/safe variants), reversal and padding/border
    starts (max observed difference 0),
  - 5,000 random axes in and outside the supported domain, explicit fallback
    cases, batch/parallel paths, within-axis CPU parallel, captured real Taffy
    grid axes, and the GPU batch against stock when `research-grid-align-gpu`
    is enabled. With the GPU feature the workgroup kernel is checked for every
    track count from 1 through 128 plus mixed 3/15/100/300-track axes across
    explicit and `Auto` kernels.
- The stage differential comparison rule is absolute error <= 0.1 px on every
  track offset, with exact bit equality required on the stock fallback path.
- `verify.sh` checks exact TLA+ equivalence and both barrier negative controls.
- `cargo test --tests` runs the stock suite unchanged.

## Benchmark

```sh
cargo run --release --features research-grid-align --example grid_align_research_bench
cargo run --release --features research-grid-align-gpu --example grid_align_research_bench
```

Data layout is 4 `f32` per track (`base_size`, `is_collapsed`, padding,
padding), 8 `f32` per axis (`start`, `count`, `start_offset`, `first_offset`,
`spacing`, `reversed`, padding, padding), and 1 `f32` output per track. GPU
compute time is timestamp-query kernel time only; data-layout conversion,
upload, dispatch and readback are architecture-level costs reported separately
by the benchmark (`gpu serial transfer`/`gpu workgroup xfer`) and the wave
experiment, and are not part of the compute comparison.

Measured results on an 8-thread host (20,000 captured/synthetic axes, 2,000
100-track axes; captured workload 400 axes, 3,284 tracks, all 400 supported):

- CPU precomputed-scalar candidate is 1.15x stock on captured supported axes
  (8.2 tracks/axis), 1.53x on 5-track axes, and 1.01x on 100-track axes;
  parallel CPU across axes is 1.62x, 4.29x, and 2.86x respectively.
- GPU serial-per-axis compute is 3.72x stock on captured supported axes (5.9
  ns/axis), 8.87x on 5-track axes (3.1 ns/axis), and 3.01x on 100-track axes
  (85.9 ns/axis).
- GPU workgroup-per-axis compute is 0.38x and 0.48x on captured and 5-track
  axes, and 0.85x on 100-track axes. Its measured crossover is a narrow scan win
  range at 63 tracks (workgroup/serial 0.82x) between slower 31-track (1.46x)
  and 96-track-plus fallback cases (2.36-2.72x), which sets the `Auto` range to
  48..=64 tracks.
- Within-axis CPU parallel with threads spawned per axis is a measured dead
  end: 53-87 us/axis versus 14 ns/axis (5 tracks) and 352 ns/axis (100 tracks)
  sequential because thread creation and synchronization dominate. A persistent
  within-axis pool or SIMD formulation is still untested.

Open candidate work: replace the workgroup lane-0 fallback for >64 tracks with
a blocked carry scan, replace the scan's per-round barriers with a warp/wide
primitive where available, test a persistent within-axis CPU pool/SIMD
formulation, and integrate axis scalar computation into the preceding
track-sizing wave.
