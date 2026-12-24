# Your first trained model

Three parameters, learned by a loop you can read in one sitting. Python 3.10 or newer and nothing else. Run from the companion's top folder:

```bash
python examples/first-model/train.py --output runs/first
python examples/first-model/predict.py runs/first/model.json 0.8 -0.4
python examples/first-model/evaluate.py runs/first          # the test set; works once per model
python examples/first-model/train.py --labels xor --output runs/first-xor
python -m unittest discover -s examples/first-model
```

Expected: validation loss falls from 0.693 to about 0.134 on the default labels. With `--labels xor` it does not fall, and the run finishes normally and says so. No straight line fits that rule; `examples/foundations/xor_network.py` does.

| File | Does |
|---|---|
| `train.py` | Makes the data, trains, saves `model.json`, `metrics.json` and `receipt.json` |
| `predict.py` | Loads a saved model and predicts one input |
| `evaluate.py` | Scores a finished model on the test set, once |
