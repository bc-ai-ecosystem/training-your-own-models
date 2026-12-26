"""Export a single linear layer and compare two CPU packages."""
import argparse
import json
import sys
import timeit
from pathlib import Path
from statistics import median

import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper, TensorProto
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from serve import load, pixels

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric


def export(model, path):
    def tensor(name, width):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, width])

    graph = helper.make_graph([
        helper.make_node("MatMul", ["pixels", "weights"], ["product"]),
        helper.make_node("Add", ["product", "bias"], ["scores"]),
    ], "digits", [tensor("pixels", 64)], [tensor("scores", 10)], [
        numpy_helper.from_array(model.coef_.T.astype("float32"), "weights"),
        numpy_helper.from_array(model.intercept_.astype("float32"), "bias"),
    ])
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(net)
    onnx.save(net, path)


def package(folder, sample, scores):
    card = dict(version=1, divisor=16, labels=list("0123456789"), sample=sample,
                scores=scores.tolist(), label=str(scores.argmax()))
    path = folder / "contract.json"
    path.write_text(json.dumps(card))
    return load(folder)


def main(out):
    out.mkdir(parents=True)
    run = Run([7])
    x, y = load_digits(return_X_y=True)
    train, val, labels, truth = train_test_split(x, y, random_state=7, stratify=y)
    print("Fitting on", len(train), "digits")
    model = LogisticRegression(max_iter=500).fit(train / 16, labels)
    reference = model.decision_function(val / 16)
    rows = val.astype(int).tolist()
    metrics = []
    for name in ("float", "int8"):
        folder = out / name
        folder.mkdir()
        path = folder / "model.onnx"
        if name == "float":
            export(model, path)
            sample_scores = reference[0]
        else:
            quantize_dynamic(out / "float/model.onnx", path, weight_type=QuantType.QInt8)
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            sample_scores = session.run(None, {"pixels": pixels(rows[0], 16)})[0][0]
        predict = package(folder, rows[0], sample_scores)
        scores = np.stack([predict(row)[1] for row in rows])
        if name == "float":
            np.testing.assert_allclose(scores, reference, atol=1e-4, rtol=0)
        times = timeit.repeat(lambda: [predict(row) for row in rows], number=1, repeat=9)
        guesses = scores.argmax(1)
        metrics.extend([
            metric(name+"-size", name+" graph", path.stat().st_size, unit="bytes"),
            metric(name+"-us", name+" per digit", median(times)*1e6/len(rows), unit="μs", digits=2),
            metric(name+"-correct", name+" correct", int(sum(guesses == truth)), "validation"),
            metric(name+"-changes", name+" changed winners", int(sum(guesses != reference.argmax(1))), "validation"),
            metric(name+"-error", name+" largest score change", float(abs(scores-reference).max()), digits=7),
        ])
    broken = out / "float/contract.json"
    original = broken.read_text()
    try:
        broken.write_text(json.dumps(dict(json.loads(original), divisor=255)))
        load(broken.parent)
    except ValueError as error:
        if str(error) != "package self-test failed":
            raise
        print("Caught wrong divisor")
    else:
        raise AssertionError("missed wrong divisor")
    finally:
        broken.write_text(original)
    run.save(out / "receipt.json", metrics, runtime=onnxruntime.__version__, exporter=onnx.__version__)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/digits"))
    main(parser.parse_args().out)
