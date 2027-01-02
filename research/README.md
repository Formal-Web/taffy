# Layout algorithm research

This directory is the lab for finding faster CSS layout algorithms in this
Taffy fork. Research work stays in the fork: it does not depend on, or modify,
a consumer engine.

A **task** is one CSS layout algorithm, or one named stage inside an algorithm.
The task ends with a written report to the user, not just a code change.

**Coverage goal:** cover all of Taffy with both CPU and GPU parallel variants
for stages that have parallelizable work, and combine those variants into full
layout pipelines that compute layout end-to-end. The mixed wave experiment is an
integration smoke test with a loose performance requirement, confirming that
algorithms can be combined in one pipeline without pathological cost; its lab
transfer/dispatch overhead is not a target because real engine integration will
have a different architecture. New subject work goes into finding and covering
the next layout stage rather than optimizing the lab wave wrapper.

## Working rules

- Keep the scope **fine-grained**: one stage or function, compared back to back
  with its stock Taffy equivalent on identical inputs. Do not optimize whole
  layout passes or worry about end-to-end layout latency. A GPU candidate may
  pay a dispatch and transfer roundtrip per call; that cost is measured and
  reported, but it is not a reason to reject the candidate during research.
- Search both CPU and GPU formulations. CPU code is the correctness baseline and
  production fallback, and every subject also keeps its measured CPU candidates
  (including CPU-only wins that may transfer to the GPU or improve the
  fallback). GPU compute kernels via `wgpu` are a priority, not the only
  candidate class.
- Cover the candidate matrix for every subject: sequential CPU, CPU parallel
  across independent units, CPU parallel within one unit (threads, SIMD, or
  workgroup-style synchronization), GPU one-invocation-per-unit, and GPU
  parallel-within-unit/workgroup kernels where a unit has multiple elements.
  Each class is either measured back to back on identical inputs or recorded as
  a ruled-out dead end with its measured or structural reason. Do not leave
  within-unit parallelism unattempted by omission; small units need an explicit
  dead-end note or measurement, not a silent skip.
- The stock implementation remains the default. Every candidate is implemented
  behind a Cargo feature (for example `research-flex-onepass`), and the feature
  gates both the code and any GPU dependency so normal builds and tests are
  unaffected.
- Correctness comes before speed. A candidate must pass the existing Taffy
  tests and a differential check against the stock implementation. The stock
  implementation of the same stage is the fine-grained correctness baseline
  for arbitrary inputs; the TLA+ model is the exact baseline over its finite
  domain. If a candidate only handles a subset of inputs, it must declare that
  subset, fall back to stock outside it, and have both paths tested.
- Model behavior and execution shape in TLA+ before trusting the
  implementation. The base model is the contract; each optimization is a
  refinement checked against it.

## Workflow

### 1. Pick the subject and read the existing code

Identify the CSS specification section and the exact Taffy function(s) that
implement it. Record the seam: what values enter the function, what state it
reads or mutates, and what it returns. Survey what Taffy already does for
performance on that path (per-node layout cache, `RunMode` / `RequestedAxis`
short-circuits, rounding config, optional Cargo features) so a refinement
improves on the real path rather than a simplified copy.

### 2. Check Taffy's existing tests and deviations

Taffy's standard correctness suite is the regression baseline for every
change:

- `tests/xml.rs` runs XML fixtures generated from the HTML pages in
  `test_fixtures/`. `scripts/gentest` renders each fixture in Chrome (four
  variants: border-box/content-box and LTR/RTL) and records Chrome's layout
  geometry as the expectation. Tests compare node positions/sizes (and optional
  scroll/grid-track values) with a 0.1 px tolerance. The generated XML and test
  functions are committed, so running the suite needs no browser; regenerate
  with `just gentest` (or `just getchrome` for the browser download).
- `tests/hand_written/` holds exact assertions for Taffy-specific behaviour that
  Chrome fixtures do not pin down (caching/measure call counts, rounding,
  relayout, min/max overrides, baselines, overflow, serde, and so on).
- `tests/common/` provides the shared `TestNodeContext` and measure helpers.
- `docs/spec-deviations.md` records where Taffy deliberately matches browser
  behaviour instead of the CSS spec. Read the subject's section before modeling
  the base spec or deriving test expectations from the specification.

These tests check whole-layout results against browser output with a
tolerance, so they catch visible regressions but are not a fine-grained oracle
for one algorithm stage: two implementations can produce different intermediate
item sizes and still pass if later stages or the 0.1 px tolerance hide it. The
fine-grained oracle is the differential check against stock Taffy described in
step 4c.

### 3. Write the base TLA+ model

Model the algorithm closely from the CSS specification, `docs/spec-deviations.md`,
and the Taffy implementation. State the input domain and every restriction explicitly (for
example grow-only, flex factors >= 1, no margins or gaps, lengths scaled by
2520 so division is exact). Put the model in `research/<subject>/`.

Check the model itself: small configurations must finish under TLC, the
reference property must hold, and at least one deliberately broken variant
must fail it. Keep the model boundary aligned with the code seam chosen in
step 1 so the refinement proves equivalence on the code path being replaced,
not on a narrower case.

### 4. Optimization loop

Repeat for each candidate idea:

#### a. Write a refinement in TLA+

Write a new module that extends or imports the base model and describes the
candidate execution, including its parallelism: per-thread or per-workgroup
control state, shared/private memory, phases, barriers, scans, and batching.
The refinement must prove observable equivalence with the base reference over
its finite input domain. Add a negative control where a required
synchronization point is removed and confirm TLC reports the violation, so the
model is known to catch the failure mode the schedule can have. Keep a switch
per synchronization point in the model and a negative control per barrier
class, and update the module whenever the implementation adds a phase, barrier,
sort/scan stage, or shared-memory structure; a model that only proves an older
serial formulation is stale.

#### b. Implement it in Taffy behind a feature flag

Implement the refinement directly in `src/`, gated by a Cargo feature. Provide
the same fine-grained entry point as the stock function and expose both so a
test or benchmark can call stock and candidate on the same inputs back to back
in one process. Keep any temporary harness needed for this under
`research/<subject>/` or the fork's benches/tests; it is part of the task
deliverable.

For CPU candidates, use threads/SIMD as the idea requires and report the thread
count. For GPU candidates, use `wgpu` behind the feature, with device setup in
the harness. Include the cost of converting to the candidate's data layout and
back in at least one reported measurement, alongside the isolated kernel time,
so the shape of the win is visible.

#### c. Check the candidate against the correctness baselines

Run these checks in order; each covers a gap the others leave:

1. **TLA+ equivalence.** TLC must find the refinement equal to the base model
   over its finite domain, with the negative control failing as expected.
2. **Stage differential against stock Taffy.** A test calls stock and candidate
   on the same inputs in the same build/process and compares every output field
   (the line's item sizes and any state the stage returns), not the final layout
   tree. Run it on:
   - every input in the TLA+ model's finite domain (exact-integer scaling),
   - random `f32` inputs covering the implementation's full value range,
   - captured real inputs from Taffy runs.
   Define and document the comparison rule: exact where arithmetic is exact,
   otherwise an explicit tolerance and tie-breaking rule for `f32`.
3. **Unsupported-input fallback.** If the candidate handles only a subset of
   inputs, test that the fallback selects stock outside it and that both paths
   agree at the boundary.
4. **Taffy regression suite.** Run `cargo test --tests` with default features
   and with the candidate feature enabled (including the feature combinations
   the target consumer uses). All XML and hand-written tests must pass. This
   confirms the change does not alter final layouts beyond the fixture
   tolerances; it does not replace the stage differential.

#### d. Measure

Benchmark stock and candidate back to back in the same build and process, in
release mode, with warm-up and identical inputs. Measure the isolated stage:
both implementations receive the same input and produce the same output for
that stage only. Report:

- input distribution (synthetic TLA+ domain and captured Taffy workloads),
- CPU: single-thread and multi-thread times, core count,
- GPU: kernel/dispatch time, upload/readback time, batch sizes tested,
- marshalling/representation-conversion cost,
- summary statistics for stock and candidate and the ratio.

Capture real input workloads from Taffy runs where feasible, so synthetic
microbenchmarks are not the only evidence. Do not spend the task optimizing
whole-layout latency; record enough about the candidate's batch size, data
layout, and transfer cost for a later integration decision.

### 5. Report

End the task with a report to the user containing:

- the subject, spec section, and exact Taffy code seam,
- path to the base and refinement TLA+ modules, what the model covers and
  leaves out, and the TLC results including negative controls,
- implementation path and the Cargo feature name,
- correctness evidence: TLA+ equivalence, stage differential (domains and
  tolerance rule), fallback tests, and the Taffy suite runs,
- benchmark table comparing stock and each candidate on identical inputs,
  with the cost breakdown and limitations,
- a short statement of what a win requires from an integrator (data layout,
  minimum batch size, fallback path, transfer cost), without integrating it.

## Moving across algorithms

Each subject keeps its own TLA+ models, captured workload, input/output
contract, packing, and crossover measurements. What should carry over between
subjects is the GPU lab and the selection rules:

- **Shared GPU lab.** Device creation, queue/poll handling, timestamp timing,
  buffer collection/dispatch and arena helpers live in
  `src/compute/research_gpu.rs`. Reusable WGSL primitives live beside the
  kernels until a second kernel needs the same primitive, then move into the
  shared lab. A new subject adds kernels, pack/unpack, capture, tests and TLA
  models; it does not start a new harness or copy device setup.
- **Algorithm-specific shape.** Kernel granularity is a measured property of
  the subject's independent unit, not a house style. The flex result — one
  invocation per line wins for short lines and a workgroup per line only wins
  around 96–128 items — comes from its line-length distribution and work per
  line. Other algorithms may have few fat containers (favouring a workgroup
  per unit), many tiny elements (favouring one invocation per element), or
  cross-unit reductions (favouring a multi-kernel pipeline). Measure the
  batch-size and unit-size crossover for each subject and pick the dispatch
  rule from that data.
- **Reusable primitives, local policy.** Share the scan/sort/reduce/compaction
  building blocks and their tests; keep kernel structure, tile sizes,
  shared-memory budgets and dispatch thresholds per algorithm. Do not pre-apply
  flex thresholds or workgroup layouts to a different algorithm without its
  own measurement.
- **TLA+ stays per subject.** The base model, functional refinement and the
  schedule/barrier model describe the actual kernel phases and must be updated
  when those phases change. Common TLA patterns for barrier phases can be
  copied, but the barrier switches and negative controls remain subject-local.

### Toward a coherent whole

Isolated kernel wins are the first measurement; the integration shape is a
layout wave scheduler. The wave lab is a loose integration test for combining
algorithms and for checking that a full pipeline is plausible; the production
engine adapter and buffer architecture will differ:

- Represent layout nodes, edges, constraints, resolved geometry and per-stage
  scratch in a shared arena of GPU-resident buffers. Each algorithm kernel
  reads/writes ranges of that arena through a small job descriptor (kind,
  input ranges, output ranges, scratch range) instead of owning private
  uploads and readbacks.
- Run layout as dependency waves: a wave contains every operation whose inputs
  are ready across all containers at that level (all flexible lines, grid track
  sets, block flows, and so on). Dispatch the wave's kernels into one command
  submission over the shared arena, then advance to the next wave. This lets
  different algorithms and containers share uploads, dispatches and readbacks
  while respecting parent/child and stage dependencies.
- Benchmark two levels for each subject: the isolated prepared core (as now)
  and a multi-op wave that mixes kernels from at least two stages/algorithms in
  one submission. The wave measurement exposes dependency stalls, transfer
  amortisation and launch overhead that the isolated kernel numbers cannot.
- Keep style/text measurement seams explicit: text shaping and style
  resolution currently stay outside a layout kernel; their outputs must enter
  the arena as prepared intrinsics or as a separate wave with its own
  constraints.

### Integration performance test

Per-subject kernel benchmarks answer how fast one stage runs on prepared
inputs. The wave/integration test confirms that stages from different subjects
can be combined into one pipeline and reports whether performance is in a
reasonable range; it has no strict per-run performance gate in the research lab.
The later end-to-end pipeline test must compute real layout output from Taffy
trees:

- Run the actual wave scheduler over the shared arena with kernels from at
  least two algorithms/stages, driven by a captured layout pass or a captured
  dependency graph from real Taffy trees (cold and incremental/damaged cases),
  not by independently batched per-kernel inputs.
- Respect real dependency levels: kernel inputs that need an earlier wave's
  output must wait for it, and CPU-side seams (style resolution, text
  measurement) must appear with their real transfer/handoff cost if they
  remain outside the GPU arena.
- Check final layout output against stock Taffy on the same corpus, in addition
  to each kernel's own TLA+ and differential tests.
- Report per-wave and total pipeline time, per-kernel compute time, dependency
  or dispatch gaps, upload/readback cost, and the ratio against stock Taffy and
  against the sum of the isolated kernel times. Run latency mode (one layout
  pass) and throughput mode (many passes/documents batched) separately, and
  report the tree shapes, line/unit counts and batch sizes that produced each
  number.
- Keep this test in the research lab on the same data shapes and job
  descriptors planned for integration; the production engine adapter should
  replace only the workload source and process boundary, not the scheduler or
  buffer model.

### Suggested sequence

1. Start the next uncovered stage from the coverage inventory below, following
   the full subject workflow (base/refinement TLA+, CPU and GPU candidate
   matrix, differential tests, benchmarks, subject README).
2. Keep unresolved micro-optimizations as open work in that subject README
   rather than blocking progress across the rest of Taffy.
3. Reuse the shared GPU lab and pipeline helpers; leave subject-specific kernels
   and dispatch thresholds in their subject modules.
4. Extend the wave integration test whenever a new subject can combine with an
   existing one, and keep its performance check loose. Once enough stages are
   covered, build the end-to-end layout pipeline that runs real Taffy layout
   trees through the combined CPU/GPU variants.

## Layout and tooling

```
research/
  README.md
  check-stock.sh          # requires src diff to match approved-stock.patch
  approved-stock.patch    # approved edits to existing upstream src files
  check-protected.sh      # flags changes to person-owned harness files
  protected-files.txt
  protected-files.sha256
  run-stage.sh            # source/model/test/compare/benchmark for one stage
  driver/
    mod.rs                # shared driver, pass rules and tolerance
    stock_adapters.rs     # person-owned stock argument preparation and calls
    candidate_adapters.rs # agent-owned candidate inputs/preparation/calls
    fixtures.rs           # XML test-fixture captured-input loader
    main.rs               # stage registry
  <subject>/
    <Base>.tla
    <Refinement>.tla
    MC_<Config>.tla
    MC_<Config>.cfg
    verify.sh             # runs the TLC configurations
    results/              # generated driver result JSON files (gitignored)
```

Stock functions keep their upstream `fd161b1` bodies; candidate selection lives
in the caller behind a Cargo feature. Run `research/check-stock.sh` to require
the current diff of existing upstream source files to match
`research/approved-stock.patch` byte for byte. Changes to existing Taffy source
files require an explicit approved-patch update.

One command runs every check for a stage in order and stops at the first
failure: generated protected-path manifest, approved stock patch, TLA+ model
check, Taffy suites with stock and with the candidate, candidate/stock
comparison (including stock fallback output) plus baseline call isolation, then
Criterion benchmark and result writing:

```sh
research/run-stage.sh grid-maximise
research/run-stage.sh flex --gpu
```

CI uses the same command without the hardware-sensitive benchmark:

```sh
research/run-stage.sh flex --check-only
```

The shared driver (`research/driver/mod.rs`) owns comparison, pass rules and
timing. Each adapter prepares all stock arguments (styles, trees, flex items,
grid tracks) and candidate arguments (flat arrays) outside the timed region.
Criterion `iter_batched_ref` prepares a fresh sequential batch per measured
call. Across-unit CPU candidates use persistent workers whose chunk preparation
and output reset happen outside the timed command; the timed region includes
only dispatch and stage work. For each stage and shape the driver also times
the same setup with the stage call left out (the empty run); a measurement is
accepted only when the empty run is under 5% of the stock time, otherwise it
is marked unreliable and no ratio is reported. Measurements are repeated to
record spread; a candidate is marked faster only when its gain exceeds that
spread. GPU candidates use timestamp-query kernel time and also record the wall
time (including packing, transfer and readback) and their difference. A GPU
feature must initialize a solver and provide timestamp samples or the run
fails.

Correctness corpora are the TLA+ model inputs, random `f32` inputs, inputs
captured from Taffy's XML test fixtures, and explicit unsupported fallback
inputs. Fixture read, parse and layout failures are fatal. A stage with no
captured inputs or no captured candidate-supported input fails the run, and
the result records captured input counts, supported counts and the unit-size
histogram. Benchmarking covers the generated domain, the captured supported
subset, and the mixed captured corpus that exercises stock fallback; GPU rows
are emitted only for fully-supported inputs. Candidate code is instrumented
with a call counter: stock must make zero candidate calls and the candidate must
make at least one. The result file records the commit and whether the working
tree had uncommitted changes. Missing Criterion data or result-write failures
fail the run rather than producing a partial result.

Candidate adapters, candidates and their TLA+ refinements are agent-writable.
The driver, run scripts, stock adapters, approved stock patch, reference model
`.tla` files and pass rules are person-owned. `research/check-protected.sh`
generates the exact protected-path manifest from fixed harness files plus every
subject's verify script and MC model/configuration, checks its hashes, and is
run both by CI and by every stage runner. Use
`research/check-protected.sh --update` only when reviewing an intentional
person-owned harness change.

TLC runs use `tla2tools.jar` at the TLA+ Toolbox path by default; override with
`TLA2TOOLS_JAR`, `TLC_WORKERS`, or `JAVA`. Each configuration runs in a
temporary directory so TLC state files do not land in the repository; keep
build/benchmark output under `target/` or a temporary directory. CI downloads a
pinned TLC jar and runs all stage checks in `--check-only` mode. All-feature
Clippy covers the library and research examples.

## Tooling pattern for a subject

The flex subject (`research/flex`) sets up the reusable pattern:

- a Cargo feature gating the candidate solver plus a public research module
  with shared input/output types, stock and candidate entry points, batch and
  parallel entry points, and thread-local capture hooks for collecting real
  Taffy lines during layout;
- a feature-gated `wgpu` module for GPU batch candidates, with device creation
  and buffer marshalling inside the harness;
- an integration test (`tests/research_<subject>.rs`) that runs the TLA+ finite
  domain, random and fallback differentials, capture, and the GPU batch when its
  feature is enabled;
- a cargo example benchmark under `research/<subject>/bench.rs` that captures
  real lines, prints supported-domain coverage, checks the candidate against
  stock, and reports per-line/per-item **core** times for stock, sequential
  candidate, parallel CPU, and GPU kernel time when enabled. Prepare inputs
  once (`PreparedFlexBatch`), reset stage outputs outside the timed region, and
  keep per-thread scratch and persistent worker threads alive across iterations
  so the timing measures algorithm work, not allocations, input conversion, or
  pool setup. Measure GPU kernel time with timestamp queries around the compute
  pass (`solve_batch_timed`) and keep upload/readback separate for integration
  notes.

Two practices from the flex round apply generally:

- **Exact model, floating-point code.** TLA+ checks exact arithmetic, while the
  implementation runs in `f32`. Breakpoint selection and equality comparisons
  can flip on rounding differences and change the result by pixels; classify
  boundary cases with an explicit tolerance and prove the tolerance with the
  stage differential (the flex one-pass solver needed a breakpoint tolerance
  before the random differential passed). Document the tolerance used.
- **Coverage is part of the measurement.** A candidate that handles only a
  restricted domain adds a fallback branch and may win only on some input
  shapes. Report the supported fraction of the captured workload, line-length
  distribution, and both supported-only and mixed-corpus timings.
- **Survey existing Taffy fast paths first.** Check the layout cache
  (`src/tree/cache.rs`), `RunMode`/`RequestedAxis` short-circuits, measurement
  skips in `src/compute/<algorithm>.rs`, cost-bearing features (`content_size`,
  `flexbox_balance`, `debug`, `profile`, rounding), and existing benches before
  adding a candidate. Reuse their helpers and record which path the candidate
  is actually replacing.
- **Pick algorithms that scale.** Do not use O(n^2) per-line scans or insertion
  sorts for the reference implementation; the flex breakpoint scan became an
  O(n log n) event sweep on CPU and a heap-sort/sweep shader on GPU, and the
  test suite includes 65-200 item lines to exercise the heap paths. Keep a
  small-line fast path only if it is equivalent and tested, and benchmark
  several line lengths to find the crossover between per-line and
  workgroup-per-line GPU kernels before choosing a dispatch rule. Keep trying
  GPU parallel formulations even when a CPU candidate is ahead on convenience.

## Coverage checklist

This is the committed work queue. Start with **FLEX-05 — NEXT** and then proceed
in work-queue order, unless a dependency forces a different order; **LAB-03**
starts once enough stages exist for a real layout pipeline. Change `[ ]` to
`[x]` and move **NEXT** only when the full workflow above has passed, the
subject README records the measured result, and the new stage is included in
the mixed wave where its dependencies permit. Record a measured dead end
instead of deleting a candidate class from the matrix.

### Infrastructure

- [x] **LAB-01** — shared GPU device, buffers, timing, arena slices and
  reusable pipelines (`src/compute/research_gpu.rs`).
- [x] **LAB-02** — mixed eight-stage ordered-submission smoke test
  (`research/wave`).
- [ ] **LAB-03** — end-to-end dependency-wave integration over captured real
  layout trees, with final output, cold/incremental cases and per-wave gaps.

### Completed algorithm stages

- [x] **FLEX-01** — flex base-size resolution (`determine_flex_base_size`).
- [x] **FLEX-02** — ordinary flex line collection (`collect_flex_lines`).
- [x] **FLEX-03** — hypothetical cross sizes and baselines
  (`determine_hypothetical_cross_size`, `calculate_children_base_lines`,
  `calculate_cross_size`).
- [x] **FLEX-04** — flexible-length resolution (`resolve_flexible_lengths`).
- [x] **FLEX-05** — main-axis free-space distribution, auto margins and
  cross-axis alignment (`distribute_remaining_free_space`,
  `resolve_cross_axis_auto_margins`, `align_flex_items_along_cross_axis`,
  `align_flex_lines_per_align_content`).
- [x] **GRID-01** — maximize tracks (`maximise_tracks`).
- [x] **GRID-02** — definite-space flexible-track expansion
  (`expand_flexible_tracks`, `find_size_of_fr`).
- [x] **GRID-03** — stretch auto tracks (`stretch_auto_tracks`).
- [x] **GRID-04** — track offset distribution (`align_tracks`).

### Work queue

- [ ] **FLEX-06 — NEXT** — line stretch and used cross-size resolution
  (`handle_align_content_stretch`, `determine_used_cross_size`).
- [ ] **FLEX-07** — balanced line collection
  (`collect_balanced_flex_lines`).
- [ ] **FLEX-08** — flex container main-size and cross-size determination
  (`determine_container_main_size`, `determine_container_cross_size`).
- [ ] **FLEX-09** — item generation and available-space preparation
  (`generate_anonymous_flex_items`, `determine_available_space`,
  `compute_preliminary`).
- [ ] **FLEX-10** — final flex item and line layout
  (`calculate_flex_item`, `calculate_layout_line`, `final_layout_pass`).
- [ ] **GRID-05** — explicit/implicit grid sizing and track initialization
  (`compute_explicit_grid_size_in_axis`, `initialize_grid_tracks`,
  `compute_grid_size_estimate`, `create_implicit_tracks`).
- [ ] **GRID-06** — grid item auto-placement and occupancy
  (`place_grid_items` and its definite/indefinite placement branches).
- [ ] **GRID-07** — intrinsic track initialization and baselines
  (`initialize_track_sizes`, `resolve_item_baselines`).
- [ ] **GRID-08** — intrinsic track contributions and distribution
  (`resolve_intrinsic_track_sizes`, `distribute_item_space_to_base_size`,
  `distribute_item_space_to_growth_limit`).
- [ ] **GRID-09** — grid item alignment and final positioning
  (`align_and_position_item`, `align_item_within_area`).
- [ ] **GRID-LANES-01** — grid-lanes run selection and dense/sparse placement
  (`lowest_opening_in_span`, `find_dense_placement`, `collect_item_groups`).
- [ ] **GRID-LANES-02** — grid-lanes track-area measurement and final item
  layout (`grid_axis_area`, `spanned_track_size`,
  `compute_grid_lanes_layout`).
- [ ] **BLOCK-01** — block intrinsic width and child-content preparation
  (`determine_content_based_container_width`, `generate_item_list`).
- [ ] **BLOCK-02** — in-flow block sizing, clear, stretch and final layout
  (`compute_inner`, `resolve_stretch_height`,
  `perform_final_layout_on_in_flow_children`).
- [ ] **FLOAT-01** — floated-box placement and clear thresholds
  (`FloatContext::place_floated_box`, `FloatContext::cleared_threshold`,
  `FloatContext::find_content_slot`, `FloatContext::find_bfc_slot`).
- [ ] **FLOAT-02** — float intrinsic-width accumulation
  (`FloatIntrinsicWidthCalculator`).
- [ ] **LEAF-01** — leaf sizing, aspect-ratio and box-model resolution
  (`compute_leaf_layout`).
- [ ] **OOF-01** — out-of-flow static position, containing area and final
  placement (`resolve_static_offset`, `compute_oof_layout`,
  `compute_oof_layout_for_area`).
- [ ] **COMMON-01** — layout rounding (`round_layout`).
- [ ] **COMMON-02** — scrollable overflow contribution/finalization
  (`compute_scrollable_overflow_contribution`,
  `finalize_scrollable_overflow`).

The wave lab is not a research subject; do not optimize its transfer wrapper.
Its job is to confirm combining each new stage with existing stages works and
that the result is not pathologically slow.

## Current subjects

### Flexbox flexible lengths (`research/flex`)

`Flex.tla` is the reference: CSS Flexbox 9.7, one line, growing case, flex
factors >= 1, no margins or gaps, lengths scaled by 2520 so every division is
exact. `FlexParallel.tla` gives each item a thread and switches its two barriers
with `WaitForViolations` and `WaitForFreezes`; `FlexOnePass.tla` solves with one
shared lambda instead of iterating rounds. `FlexSweep.tla` models the sorted
breakpoint event sweep shared by the CPU and serial GPU kernels.
`FlexWorkgroup.tla` models the workgroup-per-line GPU kernel phases: parallel
event writes, bitonic sort, block prefix scans for slope, active-item count and
area, atomic-max breakpoint selection, and per-lane local copies.

`research/flex/README.md` describes the candidate implementations, their
supported domain, correctness checks, and benchmark harness.

Run all checks with `research/flex/verify.sh`. The runner expects `MC_Both`,
`MC_OnePass`, `MC_Sweep`, and `MC_Workgroup` to pass, and every barrier-off
configuration to produce a `SameAsReference` counterexample: the two
`FlexParallel` controls (`MC_NoViolationBarrier`, `MC_NoFreezeBarrier`) and one
`FlexWorkgroup` control per barrier switch (`Init`, `Events`, `Reduce`, `Sort`,
`DeltaTotals`, `DeltaValues`, `AreaTotals`, `AreaValues`, `Best`). Deadlock
checking stays enabled; every model stutters once `AllDone` is reached. To run
one configuration, pass its name, for example `research/flex/verify.sh
MC_OnePass`.

### CSS Grid maximize tracks (`research/grid-maximise`)

`GridMaximise.tla` is the reference for CSS Grid 1 §11.6 *Maximize Tracks* with
a definite available space. `GridMaximiseSweep.tla` models the sorted capacity
sweep used by the CPU candidates, and `GridMaximiseWorkgroup.tla` models the
workgroup-per-axis GPU kernel's parallel base-sum reduction, capacity
selection, shared step publication, per-lane updates and removal reduction with
a switch for each barrier.

`research/grid-maximise/README.md` describes the candidate implementations,
supported domain, correctness checks, and benchmark harness.

Run all checks with `research/grid-maximise/verify.sh`. The runner expects
`MC_GridMaximise`, `MC_GridMaximiseSweep`, and `MC_GridMaximiseWorkgroup` to
pass, and the four barrier-off controls (`MC_GridMaximiseNoInitBarrier`,
`MC_GridMaximiseNoSelectBarrier`, `MC_GridMaximiseNoStepBarrier`,
`MC_GridMaximiseNoRemovedBarrier`) to produce a `SameAsReference`
counterexample. To run one configuration, pass its name, for example
`research/grid-maximise/verify.sh MC_GridMaximiseSweep`.

### Flexbox base sizes (`research/flex-base`)

`FlexBase.tla` is the reference for CSS Flexbox 1 §9.2 base-size resolution on
the fully-definite prepared domain, and `FlexBaseParallel.tla` models
independent per-item execution with no shared mutable state or synchronization
barriers. `research/flex-base/README.md` describes the candidate fast path,
the prepared child-measurement seam, supported domain, correctness checks and
benchmark harness.

Run all checks with `research/flex-base/verify.sh`. Both `MC_FlexBase` and
`MC_FlexBaseParallel` must pass; the parallel model has no barrier negative
controls because items are independent.

### Flexbox line collection (`research/flex-lines`)

`FlexLines.tla` is the reference for CSS Flexbox 1 §9.3 line collection:
effective line-break constraint resolution and greedy wrapping on exact
integers. `FlexLinesSequential.tla` models the flat line-end-marker candidate,
`FlexLinesParallel.tla` models independent across-container execution,
`FlexLinesWorkgroup.tla` models the GPU workgroup load/scan/publish phases
with two barrier switches, and `FlexLinesPrefix.tla` models the guarded
within-container CPU prefix candidate. `research/flex-lines/README.md`
describes the candidate implementations, supported domain, correctness checks
and benchmark harness.

Run all checks with `research/flex-lines/verify.sh`. All five positive models
must pass; `MC_FlexLinesNoLoadBarrier`, `MC_FlexLinesNoPublishBarrier` and
`MC_FlexLinesNoJoinBarrier` must report `SameAsReference` violations.

### Flexbox cross sizes and baselines (`research/flex-cross`)

`FlexCross.tla` is the reference for CSS Flexbox 1 §9.4 prepared cross-size
stages: hypothetical item cross sizes, row baseline reduction, line max
contribution with baseline alignment, and the single-line/non-wrap clamps.
`FlexCrossSequential.tla` models the sequential item/baseline/contribution
phases, `FlexCrossParallel.tla` models independent containers/lines, and
`FlexCrossWorkgroup.tla` models the GPU workgroup item/baseline/cross phases
with four barrier switches. `research/flex-cross/README.md` describes the
candidate implementations, prepared measurement seam, supported domain,
correctness checks and benchmark harness.

Run all checks with `research/flex-cross/verify.sh`. All four positive models
must pass; `MC_FlexCrossNoItemsBarrier`,
`MC_FlexCrossNoBaselineReduceBarrier`, `MC_FlexCrossNoCrossReduceBarrier` and
`MC_FlexCrossNoPublishBarrier` must report `SameAsReference` violations.

### Flexbox main/cross alignment (`research/flex-align`)

`FlexAlign.tla` is the reference for CSS Flexbox 1 §9.5/§9.6 prepared alignment
stages: main-axis free-space distribution with auto margins and
`justify-content`, cross-axis auto margins and item `align-self`, and line
`align-content`. `FlexAlignSequential.tla` models the per-line accumulate /
publish / update phases, `FlexAlignParallel.tla` models independent containers,
and `FlexAlignWorkgroup.tla` models the GPU workgroup per-line partials,
reduction, scalar publication and item updates with three barrier switches.
`research/flex-align/README.md` describes the candidate implementations,
supported domain, correctness checks and benchmark harness.

Run all checks with `research/flex-align/verify.sh`. All four positive models
must pass; `MC_FlexAlignNoPartialsBarrier`, `MC_FlexAlignNoReduceBarrier` and
`MC_FlexAlignNoPublishBarrier` must report `SameAsReference` violations.

### CSS Grid track alignment (`research/grid-align`)

`GridAlign.tla` is the reference for per-track offset distribution from the
axis-level alignment scalars, and `GridAlignWorkgroup.tla` models the
workgroup-per-axis Hillis-Steele prefix scan with load/scan barrier switches.
`research/grid-align/README.md` describes the candidate implementations,
supported domain, correctness checks and benchmark harness.

Run all checks with `research/grid-align/verify.sh`. `MC_GridAlign` and
`MC_GridAlignWorkgroup` must pass; `MC_GridAlignNoLoadBarrier` and
`MC_GridAlignNoScanBarrier` must report `SameAsReference` violations.

### CSS Grid stretch auto tracks (`research/grid-stretch`)

`GridStretch.tla` is the reference for CSS Grid 1 §11.8 *Stretch auto Tracks*
with a definite available space or an indefinite constraint plus definite min
size. `GridStretchFused.tla` models the fused CPU collection pass, and
`GridStretchWorkgroup.tla` models the workgroup-per-axis GPU kernel's parallel
auto-count/base-sum collection, lane-0 reduction, shared extra publication and
parallel auto-track updates with a switch for each barrier.

`research/grid-stretch/README.md` describes the candidate implementations,
supported domain, correctness checks, and benchmark harness.

Run all checks with `research/grid-stretch/verify.sh`. The runner expects
`MC_GridStretch`, `MC_GridStretchFused`, and `MC_GridStretchWorkgroup` to pass,
and the two barrier-off controls (`MC_GridStretchNoInitBarrier`,
`MC_GridStretchNoExtraBarrier`) to produce a `SameAsReference` counterexample.
To run one configuration, pass its name, for example
`research/grid-stretch/verify.sh MC_GridStretchFused`.

### CSS Grid flexible tracks (`research/grid-fr`)

`GridFr.tla` is the reference for CSS Grid 1 §11.7 *Expand Flexible Tracks* with
a definite available space. `GridFrSweep.tla` models the sorted `base / factor`
threshold sweep used by the CPU candidate, and `GridFrWorkgroup.tla` models the
workgroup-per-axis GPU kernel's parallel selection, reduction, validity check,
early exit and shared `fr` publication with a switch for each barrier.

`research/grid-fr/README.md` describes the candidate implementations, supported
domain, correctness checks, and benchmark harness.

Run all checks with `research/grid-fr/verify.sh`. The runner expects `MC_GridFr`,
`MC_GridFrSweep`, and `MC_GridFrWorkgroup` to pass, and the four barrier-off
controls (`MC_GridFrNoInitBarrier`, `MC_GridFrNoReduceBarrier`,
`MC_GridFrNoHypBarrier`, `MC_GridFrNoValidBarrier`) to produce a
`SameAsReference` counterexample. To run one configuration, pass its name, for
example `research/grid-fr/verify.sh MC_GridFrSweep`.

### Mixed multi-subject wave (`research/wave`)

`src/compute/research_wave_gpu.rs` and `research/wave/bench.rs` run captured
flex base-size containers, flex line-collection containers, flex cross-size
containers, flex alignment containers, flex flexible-length lines, grid
maximize-tracks axes, grid flexible-track axes, grid stretch-auto-tracks axes
and grid track-alignment axes through one shared storage-buffer arena in a
single command submission, in dependency order flex base, flex lines, flex
cross, flex flexible-length, flex align, grid maximize, grid flexible-track,
grid stretch and grid align, with one staging readback. `tests/research_wave.rs`
checks each wave's stage outputs against stock. See `research/wave/README.md`
for measured transfer/wall overlap and limits.
