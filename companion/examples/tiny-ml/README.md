# Small supervised models: tables and images

Six projects that share one habit: train, choose on validation data, score the test set once. Run every command from the companion folder, with the environment in `requirements.txt` at its root. All generated data is drawn by these scripts; nothing is downloaded unless a command says so.

Every trainer picks the GPU when there is one (`--device cpu` or `--device cuda` decides it for you), refuses to write into a used folder, and saves `best.pt`, `config.json`, `metrics.json` and `receipt.json` together. Keep that folder whole: `best.pt` alone cannot be used.

## Tables

```bash
python examples/tiny-ml/train_tabular.py --out runs/classification
python examples/tiny-ml/predict_tabular.py runs/classification/model.joblib --values 72 3.5 .9 36
```

A joblib file runs code when it is loaded. Load only files you made.

## Which image is this?

```bash
python examples/tiny-ml/make_classification_data.py --kind parts --out data/parts --train 200 --val 60 --test 100
python examples/tiny-ml/train_image_classifier.py --data data/parts --out runs/parts-eight --overfit 8 --epochs 100
python examples/tiny-ml/train_image_classifier.py --data data/parts --out runs/classifier
python examples/tiny-ml/predict_image_classifier.py runs/classifier data/parts/fresh-scratched.png
python examples/tiny-ml/final_test.py runs/classifier --data data/parts
```

Your own photographs go in `parts/{train,val,test}/{class}/`, split by physical object or by session before you copy them. `--backbone mobilenet` starts from ImageNet weights (10 MB) and trains a new output layer; `--tune all` lets the rest move too.

Two comparisons:

```bash
python examples/tiny-ml/cnn_vs_dense.py --out runs/cnn-vs-dense
python examples/tiny-ml/fetch_beans.py --out data/beans          # 180 MB of real leaf photographs, MIT licence
python examples/tiny-ml/compare_transfer.py --data data/beans --out runs/transfer
```

## Where is it?

```bash
python examples/tiny-ml/make_shapes.py --out data/one-object --max-objects 1 --empty-probability 0.2 --train 512 --val 128 --test 256
python examples/tiny-ml/train_detector.py --data data/one-object --out runs/box
python examples/tiny-ml/predict_detector.py runs/box data/one-object/test/images/00001.png --overlay runs/box/overlay.png
```

The data folder holds `{train,val,test}/images/*.png`, `{train,val,test}/masks/*.png` with the same names and only the values 0 and 255, and `manifest.json`. The detector requires `"max_objects": 1` in the manifest. Your own photographs work if you follow that layout. Boxes are fractions of the image with an exclusive maximum edge.

## Which pixels?

```bash
python examples/tiny-ml/make_shapes.py --out data/shapes
python examples/tiny-ml/train_segmenter.py --data data/shapes --out runs/segmenter
python examples/tiny-ml/predict_segmenter.py runs/segmenter data/shapes/test/images/00001.png --out runs/segmenter/one
python examples/tiny-ml/contours.py runs/segmenter/one/mask.png --out runs/segmenter/one/outline.json
```

`contours.py` writes a list of closed outlines as `{"xy": [[x, y], ...], "hole": true or false, "area_px": n}`, in pixel-edge coordinates of the mask: x right, y down, so the first pixel spans 0 to 1. `--epsilon-px 0` keeps every corner, and the areas then add up to the exact pixel count. A larger value drops corners that lie within that many pixels of a straight line. The segmenter never resizes, so a very large photograph needs a lot of memory; cut it into overlapping tiles.

## Several seeds, and the tests

```bash
python examples/tiny-ml/repeat.py --seeds 0 1 2 --out runs/parts-3 --final-data data/parts -- train_image_classifier.py --data data/parts
cd examples/tiny-ml && python -m unittest test_vision
```

## Files

| File | Job |
|---|---|
| `vision_common.py` | The one training loop, checkpoints, safe start |
| `train_*.py`, `predict_*.py` | One pair per project |
| `final_test.py` | Scores a finished run on test images, and remembers that it did |
| `repeat.py` | One trainer, several seeds, mean and spread |
| `detector_common.py`, `mask_metrics.py`, `contours.py` | Geometry and scores, no networks |
| `make_*.py`, `fetch_beans.py` | Data and figures |
