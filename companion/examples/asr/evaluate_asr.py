"""Compare the unchanged model, a word list in the prompt, and trained adapters on the same clips.

    python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-validation
    python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-test --final-test

"runs/asr-seed7/best" is read from best.json. Several adapters are treated as repeats of one recipe with
different seeds: the receipt reports their mean and range.
"""
import argparse
import json
import sys
from pathlib import Path

from metrics import normalize, read_jsonl, report, score, term_recall

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))


def summary(rows, terms):
    """The numbers the chapter argues about."""
    by = lambda *names: [r for r in rows if r["set"] in names]  # noqa: E731
    ordinary = " ".join(f" {normalize(r['hypothesis'], lexical=True)} " for r in by("ordinary"))
    other = by("other_engine")
    fresh = [r for r in by("workshop", "other_engine") if r["domain"] == "held-out terms"]
    words = [r for r in fresh if r["term"][0].islower()]  # real words such as "gland nut"; house names have a capital
    names = [r for r in fresh if not r["term"][0].islower()]
    extra = {"other_engine_wer": score(other)["lexical_word"]["error_rate"],
             "other_engine_terms_trained": term_recall(other, "trained terms"),
             "other_engine_terms_held_out": term_recall(other, "held-out terms")} if other else {}
    extra.update(held_out_words=term_recall(words, "held-out terms"), held_out_names=term_recall(names, "held-out terms"))
    return {**extra, "wer": score(by("workshop"))["lexical_word"]["error_rate"],
            "terms_trained": term_recall(by("workshop"), "trained terms"),
            "terms_held_out": term_recall(by("workshop"), "held-out terms"),
            "ordinary_wer": score(by("ordinary"))["lexical_word"]["error_rate"],
            "terms_in_ordinary": sum(ordinary.count(f" {normalize(t, lexical=True)} ") for t in terms),
            "nonspeech_words": score(by("nonspeech"))["empty_reference_inserted_words"]}


LABELS = {"wer": "Word error rate, workshop clips", "terms_trained": "Trained terms written correctly",
          "terms_held_out": "Held-out terms written correctly",
          "held_out_words": "Held-out real words, all voices",
          "held_out_names": "Held-out invented names, all voices", "ordinary_wer": "Word error rate, ordinary speech",
          "terms_in_ordinary": "Workshop terms invented in ordinary speech",
          "nonspeech_words": "Words written for clips with no speech",
          "other_engine_wer": "Word error rate, another speech program",
          "other_engine_terms_trained": "Trained terms, another speech program",
          "other_engine_terms_held_out": "Held-out terms, another speech program"}


def tabulate(results, split, metric):
    """Turn {condition: numbers} into receipt rows: shares as percentages, several adapters as mean and range."""
    repeats = [r for name, r in results.items() if name.startswith("adapter")]
    rows = []
    for key, label in LABELS.items():
        if key not in results["base"]:
            continue
        counted = key in ("terms_in_ordinary", "nonspeech_words")
        extra = key == "terms_in_ordinary" or key.startswith(("other_engine", "held_out_"))  # in the full record, not the summary
        scale, unit = (1, "") if counted else (100, "%")
        for name, title in (("base", "unchanged model"), ("wordlist", "word list in the prompt")):
            rows.append(metric(f"{name}_{key}", f"{label}: {title}", results[name][key] * scale, split, unit,
                               0 if counted else 1, extra))
        if repeats:
            values = [r[key] * scale for r in repeats]
            rows.append(metric(f"adapter_{key}", f"{label}: adapter, mean of {len(values)}",
                               sum(values) / len(values), split, unit, 1, extra))
            for end, pick in (("lowest", min), ("highest", max)):
                rows.append(metric(f"adapter_{key}_{end}", f"{label}: adapter, {end}", pick(values), split, unit,
                                   0 if counted else 1, detail=True))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/speech/prepared"))
    p.add_argument("--probes", type=Path, default=Path("data/speech/probes"))
    p.add_argument("--vocabulary", type=Path, default=Path("data/speech/raw/vocabulary.txt"))
    p.add_argument("--adapters", nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--device")
    p.add_argument("--final-test", action="store_true", help="score the untouched test clips, once")
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new folder")
    import torch
    from asr_model import MODEL, load, transcribe
    from receipt import Run, metric
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = Run(seeds=[])
    split = "test" if a.final_test else "validation"
    rows = [dict(r, set="workshop") for r in read_jsonl(a.data / f"{split}.jsonl")]
    probes = ["ordinary", "nonspeech"] + ["other_engine"] * a.final_test
    rows += [dict(r, set=name) for name in probes for r in read_jsonl(a.probes / f"{name}.jsonl")]
    vocabulary = a.vocabulary.read_text().strip()
    terms = vocabulary.split(", ")
    conditions = [("base", None, None), ("wordlist", None, vocabulary)]
    conditions += [(f"adapter{i}", x, None) for i, x in enumerate(a.adapters)]
    a.out.mkdir(parents=True)
    results = {}
    for name, adapter, words in conditions:
        net, processor = load(a.model or MODEL, adapter, a.device)
        written = [{**{k: r[k] for k in ("id", "set", "domain", "language", "speaker_id")}, "term": r.get("term"),
                    "reference": r["text"], "hypothesis": transcribe(net, processor, r, a.device, words)} for r in rows]
        del net
        torch.cuda.empty_cache()
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in written))
        (a.out / f"{name}.metrics.json").write_text(json.dumps(report(written), ensure_ascii=False, indent=1) + "\n")
        results[name] = summary(written, terms)
        print(name, json.dumps(results[name]), flush=True)

    clips = {name: sum(r["set"] == name for r in rows) for name in ("workshop", *probes)}
    run.save(a.out / "receipt.json", metrics=tabulate(results, split, metric), clips=clips)


if __name__ == "__main__":
    main()
