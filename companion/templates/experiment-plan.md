# Experiment plan

Commit this file before the run starts. Do not edit the first three sections afterwards; add a result below.

- **Run name:**
- **Question, in one sentence:**
- **The one thing that changes:**
- **What I expect, and why:**

## Decision rule (written before any result)
- **Baseline, and its saved predictions:**
- **Primary metric, on which cases:**
- **Independent unit for the interval (`group`), and how many there are:**
- **Smallest gain worth having:**
- **Guardrails that must not get worse, and by how much they may:**
- **Adopt if:** the 95% interval is above zero, the gain is at least the smallest useful one, and the guardrails hold.
- **Keep the baseline if:** the whole interval is below the smallest useful gain.
- **Inconclusive otherwise. Then I will:**
- **Control with the learning switched off:**

## Lineage
| What goes in | Version or revision | SHA-256 |
|---|---|---|
| code (`git rev-parse HEAD`) | | |
| training data | | |
| validation data | | |
| starting model | | |

Environment file, seeds, full settings file:

## Preflight
- [ ] `git status --short` prints nothing
- [ ] input files read completely, hashes match
- [ ] first loss is what a model that knows nothing should get
- [ ] two updates at the largest input size; peak memory:
- [ ] saved, loaded and evaluated once, with the same predictions
- [ ] disk space for all checkpoints; time estimate:
- [ ] stop the run if:

## Result
- **Finished, or failed at which step:**
- **Baseline, candidate, difference, interval, cases, groups:**
- **Which of the three outcomes:**
- **Predictions saved in:**
- **Five typical failures:**
- **Test set opened? Date and reason:**
- **What this does not show:**
- **Next:**
