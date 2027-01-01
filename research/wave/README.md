# Mixed multi-subject wave integration test

Role: a loose performance and integration smoke test confirming that the flex
base-size, flex flexible-length, grid maximize-tracks, grid flexible-track,
grid stretch-auto-tracks and grid track-alignment GPU kernels can be combined
as ordered dependency waves in one command submission over a shared storage
buffer arena. This is not a standalone research subject and its
transfer/dispatch overhead is not a target; real engine integration will use a
different architecture.

The workload is captured from the same Taffy layout passes: a grid container
whose flex children resolve base sizes and flexible lengths, then the grid runs
track maximisation, flexible-track expansion, auto-track stretch and track
alignment. The wave solver in `src/compute/research_wave_gpu.rs` packs all six
inputs into one shared read-only arena, dispatches flex base, flex
flexible-length, grid maximize, grid flexible-track, grid stretch then grid
align waves in one encoder submission, reads all outputs through one staging
buffer, and checks each stage's outputs against stock Taffy. It does not yet
feed GPU outputs from one wave into the next or run an entire layout tree on
the GPU; each wave's inputs still come from the captured stock pass.

Run the benchmark and test with:

```sh
cargo run --release \
  --features research-flex-base-gpu,research-flex-gpu,research-grid-fr-gpu,research-grid-maximise-gpu,research-grid-stretch-gpu,research-grid-align-gpu \
  --example mixed_wave_bench
cargo test --test research_wave \
  --features research-flex-base-gpu,research-flex-gpu,research-grid-fr-gpu,research-grid-maximise-gpu,research-grid-stretch-gpu,research-grid-align-gpu
```

Measured on the 8-thread host with 400 captured axes/lines/containers per stage
(all supported; best of 5):

- stock CPU stage work: 0.064 ms
- isolated GPU wall (six stages separately): 2.424 ms
- mixed wave wall: 0.924 ms (**2.62x** over isolated wall, 0.07x stock)
- wave compute: flex base 9.6 us + flex 21.5 us + maximize 23.4 us + grid
  33.4 us + stretch 17.2 us + align 12.8 us = 117.8 us, versus isolated compute
  112.3 us (**1.05x**)
- transfer/dispatch wall overhead: 806 us wave versus 2,312 us isolated

The wave amortizes buffer creation, submission and readback across the six
subjects, while the isolated compute-pass times match. The captured batch is
still too small for transfer overhead to beat the CPU stock stage.

The wave test stays loose while new subjects are added: combine each new stage
with existing ones, check stage outputs against stock, and confirm the combined
submission is not pathologically slow. End-to-end pipeline work (real layout
tree outputs checked against stock, cold/incremental cases) comes after enough
stages are covered.
