"""Download about 180 MB of real photographs: bean leaves, healthy or with one of two diseases.

Writes OUT/{train,val,test}/{healthy,bean_rust,angular_leaf_spot}/*.jpg, the publisher's split.
Source: the Beans dataset of the Makerere AI Lab, MIT licence, one fixed revision.
"""
import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO, REVISION = "AI-Lab-Makerere/beans", "27aa014ce09b193e1a6f58112d4a66e0eddb69c5"
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]  # the order of the dataset's integer labels

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error("use an empty output directory")
    counts = {}
    for split, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        file = hf_hub_download(REPO, f"data/{name}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
        for i, row in enumerate(pq.read_table(file).to_pylist()):
            label = CLASSES[row["labels"]]
            folder = a.out / split / label
            folder.mkdir(parents=True, exist_ok=True)
            data = row["image"]["bytes"]
            Image.open(io.BytesIO(data)).verify()
            (folder / f"{i:04d}.jpg").write_bytes(data)
            counts[f"{split}/{label}"] = counts.get(f"{split}/{label}", 0) + 1
    (a.out / "source.json").write_text(json.dumps({"dataset": REPO, "revision": REVISION, "licence": "MIT",
                                                   "images": counts}, indent=1))
    print(json.dumps(counts, indent=1))
