"""Run a trusted digit package locally. One request at a time."""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort


def pixels(row, divisor):
    if not isinstance(row, list) or len(row) != 64 or any(
            type(x) is not int or not 0 <= x <= 16 for x in row):
        raise ValueError("expected 64 integers from 0 through 16")
    return np.array([row], dtype=np.float32) / float(divisor)


def load(folder):
    card = json.loads((folder / "contract.json").read_text())
    if card["version"] != 1 or card["labels"] != list("0123456789"):
        raise ValueError("unknown contract")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(folder / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])

    def predict(row):
        scores = session.run(None, {"pixels": pixels(row, card["divisor"])})[0][0]
        return card["labels"][scores.argmax()], scores

    label, scores = predict(card["sample"])
    if label != card["label"] or not np.allclose(scores, card["scores"], atol=1e-4):
        raise ValueError("package self-test failed")
    return predict


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/predict":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512 or "Transfer-Encoding" in self.headers:
                return self.send_error(413)
            self.connection.settimeout(3)
            row = json.loads(self.rfile.read(size))
            label, _ = self.server.predict(row)
        except (ValueError, TimeoutError):
            return self.send_error(400, "Expected a JSON array of 64 pixels")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"digit": label}).encode())


if __name__ == "__main__":
    predict = load(Path(sys.argv[1]))
    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.predict = predict
        print("POST to http://127.0.0.1:8765/predict")
        server.serve_forever()
