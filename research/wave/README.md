# Mixed multi-subject wave integration test

Role: a loose performance and integration smoke test confirming that the flex
flexible-length, grid maximize-tracks and grid flexible-track GPU kernels can
be combined as ordered dependency waves in one command submission over a
shared storage buffer arena. This is not a standalone research subject and its
transfer/dispatch overhead is not a target; real engine integration will use a
different architecture.

The workload is captured from the same Taffy layout passes: a grid container
whose flex children resolve flexible lengths before the grid's own track
maximisation and flexible-track expansion. The wave solver in
`src/compute/research_wave_gpu.rs` packs all three inputs into one shared
read-only arena, dispatches flex, grid maximize then grid flexible-track waves
in one encoder submission, reads all outputs through one staging buffer, and
checks each stage's outputs against stock Taffy. It does not yet feed GPU
outputs from one wave into the next or run an entire layout tree on the GPU;
each wave's inputs still come from the captured stock pass.

Run the benchmark and test with:

```sh
cargo run --release \
  --features research-flex-gpu,research-grid-fr-gpu,research-grid-maximise-gpu \
  --example mixed_wave_bench
cargo test --test research_wave \
  --features research-flex-gpu,research-grid-fr-gpu,research-grid-maximise-gpu
```

Measured on the 8-thread host with 400 captured flex lines, 400 captured grid
flexible-track axes and 400 captured maximize-tracks axes (all supported;
best of 5):

- stock CPU stage work: 0.048 ms
- isolated GPU wall (flex + maximize + grid separately): 1.256 ms
- mixed wave wall: 0.582 ms (**2.16x** over isolated wall, 0.08x stock)
- wave compute: flex 21.8 us + maximize 16.1 us + grid 26.8 us = 64.8 us,
  versus isolated compute 63.8 us (**1.02x**)
- transfer/dispatch wall overhead: 517 us wave versus 1,193 us isolated

The wave amortizes buffer creation, submission and readback across the three
subjects, while the isolated compute-pass times match. The captured batch is
still too small for transfer overhead to beat the CPU stock stage.

The wave test stays loose while new subjects are added: combine each new stage
with existing ones, check stage outputs against stock, and confirm the combined
submission is not pathologically slow. End-to-end pipeline work (real layout
tree outputs checked against stock, cold/incremental cases) comes after enough
stages are covered.
