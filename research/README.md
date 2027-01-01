# Layout algorithm research

This directory is the lab for finding faster CSS layout algorithms in this
Taffy fork. Research work stays in the fork: it does not depend on, or modify,
a consumer engine.

A **task** is one CSS layout algorithm, or one named stage inside an algorithm.
For example, the current subject is resolving flexible lengths for flex items in
Flexbox (`src/compute/flexbox.rs`, CSS Flexbox 1 §9.7). The task ends with a
written report to the user, not just a code change.

## Working rules

- Keep the scope **fine-grained**: one stage or function, compared back to back
  with its stock Taffy equivalent on identical inputs. Do not optimize whole
  layout passes or worry about end-to-end layout latency. A GPU candidate may
  pay a dispatch and transfer roundtrip per call; that cost is measured and
  reported, but it is not a reason to reject the candidate during research.
- Any candidate direction is allowed: parallel CPU (threads, SIMD), a different
  algorithm or data layout, or GPU compute via `wgpu`.
- The stock implementation remains the default. Every candidate is implemented
  behind a Cargo feature (for example `research-flex-onepass`), and the feature
  gates both the code and any GPU dependency so normal builds and tests are
  unaffected.
- Correctness comes before speed. A candidate must pass the existing Taffy
  tests and a differential check against the stock implementation. If it only
  handles a subset of inputs, it must declare that subset, fall back to stock
  outside it, and have both paths tested.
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

### 2. Write the base TLA+ model

Model the algorithm closely from the CSS specification and the Taffy
implementation. State the input domain and every restriction explicitly (for
example grow-only, flex factors >= 1, no margins or gaps, lengths scaled by
2520 so division is exact). Put the model in `research/<subject>/`.

Check the model itself: small configurations must finish under TLC, the
reference property must hold, and at least one deliberately broken variant
must fail it. Keep the model boundary aligned with the code seam chosen in
step 1 so the refinement proves equivalence on the code path being replaced,
not on a narrower case.

### 3. Optimization loop

Repeat for each candidate idea:

#### a. Write a refinement in TLA+

Write a new module that extends or imports the base model and describes the
candidate execution, including its parallelism: per-thread or per-workgroup
control state, shared/private memory, phases, barriers, scans, and batching.
The refinement must prove observable equivalence with the base reference over
its finite input domain. Add a negative control where a required
synchronization point is removed and confirm TLC reports the violation, so the
model is known to catch the failure mode the schedule can have.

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

#### c. Verify correctness

- Run the full Taffy test suite with default features and with the candidate
  feature enabled.
- Add a differential test comparing candidate output to stock output on random
  inputs and on captured real inputs; define and document the `f32` tolerance
  or exactness rule.
- Check the candidate against the TLA+ model's finite domain directly in Rust
  where practical.
- Test the fallback path and unsupported-input behavior explicitly if the
  candidate covers only part of the domain.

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

### 4. Report

End the task with a report to the user containing:

- the subject, spec section, and exact Taffy code seam,
- path to the base and refinement TLA+ modules, what the model covers and
  leaves out, and the TLC results including negative controls,
- implementation path and the Cargo feature name,
- correctness evidence (which suites and differential tests pass),
- benchmark table comparing stock and each candidate on identical inputs,
  with the cost breakdown and limitations,
- a short statement of what a win requires from an integrator (data layout,
  minimum batch size, fallback path, transfer cost), without integrating it.

## Layout and tooling

```
research/
  README.md
  <subject>/
    <Base>.tla
    <Refinement>.tla
    MC_<Config>.tla
    MC_<Config>.cfg
    verify.sh          # runs the TLC configurations
```

TLC runs use `tla2tools.jar` at the TLA+ Toolbox path by default; override with
`TLA2TOOLS_JAR`, `TLC_WORKERS`, or `JAVA`. Each configuration runs in a
temporary directory so TLC state files do not land in the repository; keep
build/benchmark output under `target/` or a temporary directory.

## Current subject: Flexbox flexible lengths (`research/flex`)

`Flex.tla` is the reference: CSS Flexbox 9.7, one line, growing case, flex
factors >= 1, no margins or gaps, lengths scaled by 2520 so every division is
exact. `FlexParallel.tla` gives each item a thread and switches its two barriers
with `WaitForViolations` and `WaitForFreezes`; `FlexOnePass.tla` solves with one
shared lambda instead of iterating rounds.

Run all checks with `research/flex/verify.sh`. The runner expects `MC_Both` and
`MC_OnePass` to pass and the two barrier-off configurations to produce a
`SameAsReference` counterexample. To run one configuration, pass its name, for
example `research/flex/verify.sh MC_OnePass`.
