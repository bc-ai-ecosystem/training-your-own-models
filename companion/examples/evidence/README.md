# Evidence

Small experiments about trusting experiments. They belong to the chapters on task design, data, evaluation, diagnosis and run records. All of them run on a CPU and make their own data. NumPy is enough for the first three, `recheck.py` needs only Python, and the last two need PyTorch.

| Script | Teaches | Expect |
|---|---|---|
| `missing_input.py` | A model cannot recover what its input leaves out | At least 88% error on one of two flows without the viscosity; exponents close to 1 and 2 with it |
| `leaky_split.py` | Rows from one machine must stay on one side | Nearest neighbour looks best with a random split and is the worse model on new machines |
| `bootstrap_compare.py` | An interval for a paired difference, by independent group | Resampling rows gives an interval that is too narrow and a decision that is too confident |
| `broken_runs.py` | Finding the first wrong boundary | Six quiet mistakes; each test rings for its own mistake and no other |
| `resume_drill.py` | Resuming is not the same as continuing | Only the complete checkpoint ends with identical weights |
| `recheck.py` | Recomputing a claim from saved predictions | It accepts an honest summary and rejects an edited one |

From the companion root:

```bash
python examples/evidence/missing_input.py --out runs/missing-input
python examples/evidence/leaky_split.py --out runs/leaky-split
python examples/evidence/bootstrap_compare.py compare runs/leaky-split/predictions.csv \
    --baseline nearest --candidate line --group machine --margin 0.05 --out runs/bootstrap
python examples/evidence/bootstrap_compare.py coverage --out runs/bootstrap-coverage
python examples/evidence/recheck.py runs/leaky-split
python examples/evidence/broken_runs.py --out runs/broken-runs
python examples/evidence/resume_drill.py --out runs/resume-drill
python -m unittest discover -s examples/evidence
```

Each script refuses to write into an existing folder and leaves a `receipt.json` with its numbers (`recheck.py` only reads). `bootstrap_compare.py compare` works on any CSV with a `truth` column, a group column and one column of predictions per model. `recheck.py` works on any folder with a `predictions.csv` that has a `case` column and a `summary.json` in the shape `leaky_split.py` writes.
