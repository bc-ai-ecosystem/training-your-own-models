# Preserve a digit reader

Run `python package.py --out digits` here. Compare graph bytes, warm latency and correct validation pictures in digits/receipt.json. Expect float agreement and rejection of a deliberately wrong scale. Each subfolder pairs model.onnx with contract.json. Keep both together.

Run `python serve.py digits/float` with a trusted package. POST the contract's sample array to http://127.0.0.1:8765/predict and compare the returned digit with label. Local demonstration only.
