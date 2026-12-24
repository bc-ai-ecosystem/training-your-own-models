# Foundations

Small experiments behind the chapters on networks, the sensor project and the training loop. Everything runs on a CPU, from the companion's top folder, and refuses to overwrite an old output folder.

| Script | Shows | Time |
|---|---|---|
| `backward_by_hand.py` | One forward and backward pass with numbers you can check on paper | instant |
| `closed_form.py` | A formula and gradient descent finding the same line | instant |
| `xor_network.py --out runs/xor` | Nine models on the XOR labels, 20 random starts each | 2 to 4 minutes |
| `one_batch_check.py --out runs/one-batch` | Which bugs a one-batch check catches, and which it misses | under a minute |
| `learning_rate_sweep.py --out runs/lr-sweep` | Eleven learning rates, with and without a schedule | about 1 minute |
| `search_budget.py --out runs/search` | Grid against random search, and how lucky the winner was | 3 to 5 minutes |
| `compare_tabular.py --out runs/compare` | Whether the sensor project's winner really won | about 2 minutes |
| `make_figures.py` | Redraws the chapter figures from the runs above | seconds |

`spirals.py` holds the toy data, the small network and the training loop that three of the scripts share. `compare_tabular.py` uses `examples/tiny-ml/train_tabular.py`, and `xor_network.py` uses the data from `examples/first-model`.

```bash
python -m unittest discover -s examples/foundations
```
