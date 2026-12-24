# A pressure solver that finds a formula

Learn the pressure in a sealed box from solved examples, then read the learned numbers. No simulator, no Rust, no GPU. Run from the companion folder; each script takes under two minutes on a CPU.

```bash
python examples/fluid-solver/local_network.py  --output runs/local     # the attempt that fails
python examples/fluid-solver/modal_pressure.py --output runs/modal     # the one that works, and why
python examples/fluid-solver/break_it.py       --output runs/break     # a solid block, a heavy layer
```

| File | What it holds |
|---|---|
| `box.py` | The pressure equation, conjugate gradients, the cosine patterns, the formula |
| `local_network.py` | A convolutional network that cannot see far enough |
| `modal_pressure.py` | One least-squares gain per pattern, compared with conjugate gradients and the formula |
| `break_it.py` | Where one gain per pattern stops working, and what the formula is still good for |
| `read_october.py` | Reads the weights and timings of the archived 32-cell 3D experiment |
| `test_pressure.py` | `cd examples/fluid-solver && python -m unittest test_pressure` |

The archive is `rheon-physics-companion.zip`, a separate download. It needs Rust 1.92 and a checkout of the Rheon fluid library. Its launcher, `scripts/pumas_trajectory.py`, accepts only one version of PyTorch. You do not need it: any Python with PyTorch and NumPy runs `scripts/trajectory_experiment.py` directly, with the same arguments.
