"""Compare keyword search, the untouched embedder, a list of nicknames, and your adapted embedders.

    python evaluate_saved.py --data data/helpdesk --runs runs/map runs/lora --out runs/compare
    python evaluate_saved.py ... --out runs/final --final-test      # once, when everything is fixed
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from encoder import Encoder, load_adapted
from retrieval_common import fuse, keyword_scores, load_data, metrics_by_kind, retrieval_metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/helpdesk")
    ap.add_argument("--runs", nargs="*", default=[], help="folders written by train_embeddings.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--local", help="folder with a copy of the base model")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()
    split = "test" if a.final_test else "val"
    corpus, queries, _ = load_data(a.data)
    queries = [q for q in queries if q["split"] == split]
    out = Path(a.out)
    out.mkdir(parents=True)

    run = Run([])
    encoder = Encoder(a.local, a.device, torch.bfloat16 if a.device == "cuda" else torch.float32)
    untouched = encoder.scores(corpus, queries)
    words = keyword_scores(corpus, queries)
    systems = {"keyword": [words], "untouched": [untouched], "untouched+keyword": [fuse(untouched, words)]}
    if (Path(a.data) / "nicknames.json").exists():  # no training: swap each nickname for the real name, then search
        names = json.loads((Path(a.data) / "nicknames.json").read_text())
        spelled_out = [{**q, "text": " ".join(names.get(w, w) for w in q["text"].split())} for q in queries]
        listed = encoder.scores(corpus, spelled_out)
        systems |= {"list": [listed], "list+keyword": [fuse(listed, keyword_scores(corpus, spelled_out))]}
    for folder in a.runs:
        seeds = sorted(Path(folder).glob("seed-*"))
        adapted = [load_adapted(s, a.local, a.device).scores(corpus, queries) for s in seeds]
        systems[Path(folder).name] = adapted
        systems[Path(folder).name + "+keyword"] = [fuse(s, words) for s in adapted]
        run.seeds = sorted(set(run.seeds) | {int(s.name.split("-")[1]) for s in seeds})

    table, metrics = {}, []
    for name, matrices in systems.items():
        rows = [metrics_by_kind(s, corpus, queries) for s in matrices]
        table[name] = {kind: {"top1": [r[kind]["top1"] for r in rows], "recall@5": [r[kind]["recall@5"] for r in rows]} for kind in rows[0]}
        print(f"{name:22s}" + "  ".join(f"{k} {np.mean(v['top1']):.3f}/{np.mean(v['recall@5']):.3f}" for k, v in table[name].items()), flush=True)
        for kind, v in table[name].items():
            for measure, values in v.items():
                metrics.append(metric(f"{name}-{kind}-{measure}", f"{name}: {kind}, {measure}", float(np.mean(values)), split))
        (out / f"rankings-{name}.json").write_text(json.dumps(retrieval_metrics(matrices[0], corpus, queries)[1], indent=1))
    counts = {k: sum(q.get("kind", "all") == k for q in queries) for k in dict.fromkeys(q.get("kind", "all") for q in queries)}
    run.save(out / "receipt.json", metrics, per_seed=table, queries=counts,
             command="python " + " ".join(x for i, x in enumerate(sys.argv) if x != "--local" and sys.argv[i - 1] != "--local"))


if __name__ == "__main__":
    main()
