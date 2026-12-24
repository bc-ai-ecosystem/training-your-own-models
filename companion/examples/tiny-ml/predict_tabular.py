"""Predict one row with a model you trained. Write nan for a missing reading.

    python examples/tiny-ml/predict_tabular.py runs/classification/model.joblib --values 72 3.5 0.9 36

Load only your own model.joblib: a joblib file can run code when it is opened.
"""
import argparse
import json

import joblib
import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--values", type=float, nargs=4, required=True, metavar=("TEMPERATURE", "VIBRATION", "LOAD", "AGE"))
    a = p.parse_args()
    bundle = joblib.load(a.model)
    x = np.asarray([a.values])
    if bundle["task"] == "classification":
        chance = float(bundle["model"].predict_proba(x)[0, 1])
        print(json.dumps({"fault_probability": chance, "threshold": bundle["threshold"], "alert": chance >= bundle["threshold"]}))
    else:
        print(json.dumps({"remaining_hours": float(bundle["model"].predict(x)[0])}))
