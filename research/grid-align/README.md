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

Run the shared harness (model check, Taffy suite, comparison, Criterion timing and result file):

```sh
research/run-stage.sh grid-align --gpu
```

Measured with the shared driver on 8 cores (macos/aarch64); commit `9e9a1ba6804409d361b434d10aa6990b127480cc` with dirty working tree. Captured corpus: 208 inputs, unit sizes 1..13 (total 888). Empty-run overhead is required to be under 5% of stock time; a ratio is reported only for reliable measurements, and `faster` requires the gain to exceed repeat spread.

- batch 1: u1: seq unreliable, par unreliable, gpu unreliable; u4: seq 1.03x, par 1.02x, gpu 0.00x; u16: seq 1.92x, par 1.93x, gpu 0.00x (seq faster, parallel faster); u64: seq 2.55x, par 2.48x, gpu 0.02x (seq faster, parallel faster); u128: seq 1.94x, par 2.14x, gpu 0.01x (seq faster, parallel faster).
- batch 16: u1: seq 0.79x, par 0.00x, gpu 0.01x; u4: seq 0.97x, par 0.01x, gpu 0.02x; u16: seq 1.65x, par 0.04x, gpu 0.05x (seq faster); u64: seq 2.05x, par 0.23x, gpu 0.34x (seq faster); u128: seq 2.27x, par 0.48x, gpu 0.15x (seq faster).
- batch 64: u1: seq 0.70x, par 0.02x, gpu 0.04x; u4: seq 0.95x, par 0.04x, gpu 0.08x; u16: seq 1.83x, par 0.17x, gpu 0.19x (seq faster); u64: seq 2.27x, par 0.92x, gpu 1.56x (seq faster, GPU faster); u128: seq 1.90x, par 1.43x, gpu 0.46x (seq faster, parallel faster).


Open candidate work: replace the workgroup lane-0 fallback for >64 tracks with
a blocked carry scan, replace the scan's per-round barriers with a warp/wide
primitive where available, test a persistent within-axis CPU pool/SIMD
formulation, and integrate axis scalar computation into the preceding
track-sizing wave.
