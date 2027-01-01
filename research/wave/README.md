# Mixed two-subject wave integration test

Role: a loose performance and integration smoke test confirming that the flex
flexible-length and grid flexible-track GPU kernels can be combined as two
ordered dependency waves in one command submission over a shared storage buffer
arena. This is not a standalone research subject and its transfer/dispatch
overhead is not a target; real engine integration will use a different
architecture.

The workload is captured from the same Taffy layout passes: a grid container
whose flex children resolve flexible lengths before the grid's own flexible
tracks expand. The wave solver in `src/compute/research_wave_gpu.rs` packs both
inputs into one shared read-only arena, dispatches flex then grid in one encoder
submission, reads both outputs through one staging buffer, and checks each
stage's outputs against stock Taffy. It does not yet feed GPU flex outputs back
into grid inputs or run an entire layout tree on the GPU; grid inputs still come
from the captured stock pass.

Run the benchmark and test with:

```sh
cargo run --release --features research-flex-gpu,research-grid-fr-gpu --example mixed_wave_bench
cargo test --test research_wave --features research-flex-gpu,research-grid-fr-gpu
```

Measured on the 8-thread host with 400 captured flex lines and 400 captured grid
axes (best of 5):

- stock CPU stage work: 0.026 ms
- isolated GPU wall (flex + grid separately): 0.835 ms
- mixed wave wall: 0.521 ms (**1.60x** over isolated wall, 0.05x stock)
- wave compute: flex 21.8 us + grid 26.9 us = 48.6 us, versus isolated compute
  48.3 us (**1.01x**)
- transfer/dispatch wall overhead: 472.7 us wave versus 787.1 us isolated

The wave amortizes buffer creation, submission and readback across both
subjects, while the isolated compute-pass times match. The captured batch is
still too small for transfer overhead to beat the CPU stock stage.

The wave test stays loose while new subjects are added: combine each new stage
with existing ones, check stage outputs against stock, and confirm the combined
submission is not pathologically slow. End-to-end pipeline work (real layout
tree outputs checked against stock, cold/incremental cases) comes after enough
stages are covered.
