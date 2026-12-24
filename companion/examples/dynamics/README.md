# A model that lives with its own predictions

A wave travels round a ring of 32 cells and slowly fades. A network with about 3,200 parameters learns to copy one step of it. Then it runs on its own output, and the interesting things happen.

Run from the companion folder. Everything uses the CPU and takes a few minutes per script at most.

```bash
python examples/dynamics/one_step.py         --output runs/one-step
python examples/dynamics/time_step.py        --output runs/time-step
python examples/dynamics/rollout_training.py --output runs/rollout-training
python examples/dynamics/coverage.py         --output runs/coverage
python examples/dynamics/conserve.py         --output runs/conserve
```

Each script scores validation waves. Add `--final-test` once, when you have finished choosing, to score the reserved test waves.

| File | What it shows |
|---|---|
| `waves.py` | The exact wave, the network, the free run, the scores. Read this first. |
| `one_step.py` | A one-step error of 2% that becomes more than 200% in a free run, and five fitted numbers that beat both networks |
| `time_step.py` | The same distance in many small predictions or a few large ones |
| `rollout_training.py` | Training on its own predictions lowers the score by flattening the wave; the missing input fixes it |
| `coverage.py` | More varied data helps where it is relevant and costs a little everywhere else |
| `conserve.py` | Keeping the total exactly, keeping it by penalty, and why neither keeps the shape |
| `test_dynamics.py` | `cd examples/dynamics && python -m unittest test_dynamics` |

The error scale: 0 is perfect, 1 is what a flat line scores, and a wave of the right size in the wrong place can score up to 2.
