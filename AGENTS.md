# Agent instructions for this Taffy fork

Layout algorithm research in this fork follows `research/README.md`. Read it
before starting a research task; it owns the full-coverage goal, the stage
inventory, and the next task.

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
- Check every candidate against its stage-level correctness baseline: exact TLA+
  equivalence, a differential test against stock Taffy on the same inputs (the
  TLA+ finite domain, random inputs, and captured workloads), any fallback
  path, and the Taffy XML/hand-written test suite. The Taffy regression suite does not
  replace the stage differential.
- Report correctness and benchmark results to the user at the end of the task,
  including the candidate's data-layout, batch-size, and transfer-cost shape.
- At the end of every task, always suggest a commit message.
- Use the `web-standards` skill in `../formal-web/.agents/skills/web-standards/`
  to access and quote web standards; do not rely on local comments or memory for
  spec text.

# Documentation chain

Read repository documentation from general to specific:

1. `AGENTS.md` (top-level).
2. Every `README.md` found by walking from the repo root down to the
   directory containing the file(s) your task touches, in that order.

There is exactly one `AGENTS.md`, at the repository root. Every other level of
the tree documents itself with a `README.md`; nested `AGENTS.md` files are not
part of the chain and must not be created.

Concatenate all of them; together they form the "doc chain" for a task.

## The placement invariant

Every README must sit at the **lowest point in the tree that still covers all
the code beneath it**. Before adding or editing guidance, ask:

- **Is this true for everything below this directory, and only things below
  this directory?** If code in a sibling directory needs the same rule, the
  guidance is too specific for this level — move it up (or leave it out and let
  the parent README cover it).
- **Does this only apply to a subset of what's below this directory?** If so,
  it's too broad for this level — move it down to the README that actually owns
  that subset, or add a new lower README if none exists yet.

`AGENTS.md` sits above everything, so anything placed there is implicitly
claimed to apply repo-wide. Before adding something to `AGENTS.md`, check
whether it's actually scoped to one crate or subtree — if so, it belongs in
that subtree's README instead, not at the root.

## Duplication rule

Do not duplicate guidance between a README and any README already above it in
the same chain (including `AGENTS.md`, which is above everything) — a task that
loads the lower README always loads the higher one too, so nothing is gained
and the two copies will drift out of sync. If a lower README needs to reference
something explained above it, point to the file that owns it ("see
`<path>/README.md` for ...") rather than restating it.

Duplication between two READMEs is only acceptable when they can appear in
*separate* doc chains — i.e. a task could plausibly load one without the other.
When you do duplicate for this reason, keep the duplicate short and put the
full/definitive version in exactly one file, referenced by name from the other.

## Keeping the chain honest over time

When editing a README, check whether the same fact now also lives in a README
above it in the chain (most commonly `AGENTS.md` itself). If so, collapse to
one copy at the correct level per the placement invariant above.

## Rules are stated once and stated sharply

A rule that earns its way into the chain reads clearly at exactly one level, in
exactly one place — the pruning that produced it is part of the rule. When
tightening a rule after a violation, treat these as symptoms that it has gone
soft, and fix them in the chain before restating it anywhere:

- **The rule already exists elsewhere, vaguer.** Duplicate and partial
  restatements drift and read as negotiable. Collapse to the sharpest statement
  at the level that covers every subject of the rule, then cross-reference it by
  name from the other places that used to state it.
- **The rule is phrased with adjectives, not a test.** "Be clear", "stay
  current", "keep it concise" say nothing about how to tell a violation from
  the allowed case. Give the operational test; for current-state prose that is
  the deletion test: if deleting a clause leaves the sentence complete and
  accurate, the clause was decoration.
- **The rule's own examples break it.** Write examples in the voice the rule
  demands, not against a discarded design.
- **Rationale wanders or lands on the wrong bullet.** Cut it; a rationale that
  contradicts the rule is scruff, not justification.

# README documentation policy

The code is the primary documentation. Every README sentence must earn its
place by telling the reader something the code does not show on sight:

- **Guidance** — conventions and patterns to follow when extending the code
  (what to wire where, what not to do, pitfalls), and non-obvious decisions
  whose reason the code cannot show.
- **Work still to be done** — unfixed issues, plus dead-end investigations for
  currently-unfixed issues (what was tried and ruled out), so future sessions do
  not repeat them.
- **Measured results** — stated as facts about the current measurements and
  their conditions, not as a session log or history.

A README never restates what the annotated code shows, never narrates history
or frames the current design against an earlier one, and never lists completed
fixes. Operational test: if deleting a sentence leaves the README no less
complete for the next task that reads it, the sentence did not earn its place.
When a feature lands, its documentation lands in the code's annotations and
README guidance, not as a status report.
