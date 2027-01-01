# Mixed two-subject wave experiment

Subject: running the flex flexible-length and grid flexible-track GPU kernels as
two ordered dependency waves in one command submission over a shared storage
buffer arena.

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

Open work: run the actual wave scheduler over a captured dependency graph with
full layout-tree outputs checked against stock, support cold and
incremental/damaged cases, and eliminate duplicated packing/readback regions as
the shared arena integration matures.
