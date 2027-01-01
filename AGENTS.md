# Agent instructions for this Taffy fork

Layout algorithm research in this fork follows `research/README.md`. Read it
before starting a research task.

## Rules

- Research artifacts (TLA+ models, TLC configs, runners, captured workloads,
  benchmark harnesses) live under `research/<subject>/`.
- A research task is a single CSS layout algorithm or a named stage inside one.
  Keep benchmarks and changes fine-grained and back to back with the stock
  implementation on identical inputs.
- Implement every candidate behind a Cargo feature, leaving the stock path as
  the default. Document the feature name and how to run its correctness checks
  and benchmarks.
- Model the base algorithm and each optimization refinement in TLA+, and confirm
  the refinement against the base model with TLC before reporting results.
- Report correctness and benchmark results to the user at the end of the task,
  including the candidate's data-layout, batch-size, and transfer-cost shape.
