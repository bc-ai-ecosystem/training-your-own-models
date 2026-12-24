#!/usr/bin/env python3
"""Draw the same prompts with the same starting noise for the unchanged model and each adapter.

    python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-* --out runs/cards-val
    python examples/diffusion/evaluate_image_grid.py --loras runs/cards/step-1000 --out runs/cards-test --final-test

It writes the pictures, a contact sheet (one row per prompt, one column per model), a blind scoring sheet,
and three simple measurements. A person still has to look: no number here knows what a bicycle is.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))

STYLE = "rivetpaper style"
# "new" objects were never drawn by make_image_cards.py. "plain" prompts do not ask for the style.
PROMPTS = {
    "val": {"new": [f"a green bicycle, {STYLE}, centered on cream paper", f"a red teapot, {STYLE}, centered on cream paper",
                    f"a blue umbrella, {STYLE}, centered on cream paper", f"a yellow guitar, {STYLE}, centered on cream paper"],
            "layout": [f"three red balloons, {STYLE}, on dark blue paper"],
            "plain": ["a photo of a mug on a desk", "a photo of a mountain lake"]},
    "test": {"new": [f"a red chair, {STYLE}, centered on cream paper", f"a green cactus, {STYLE}, centered on cream paper",
                     f"a yellow bell, {STYLE}, centered on cream paper", f"a blue clock, {STYLE}, centered on cream paper"],
             "layout": [f"two green mugs, {STYLE}, on dark red paper"],
             "plain": ["a photo of a house by the sea", "a photo of a forest path"]}}


def small(image):
    """A 64 by 64 copy with values from 0 to 1: enough to compare compositions, too small to compare grain."""
    return np.asarray(image.convert("RGB").resize((64, 64), Image.BOX), dtype=np.float32) / 255


def border(picture):
    band = np.ones((64, 64), bool)
    band[8:-8, 8:-8] = False
    return picture[band]


def distance(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def nearest(picture, cards):
    gaps = np.sqrt(np.mean((cards - picture) ** 2, axis=(1, 2, 3)))
    return float(gaps.min()), int(gaps.argmin())


def cards_in(folder):
    rows = [json.loads(line) for line in (folder / "metadata.jsonl").read_text().splitlines()]
    return rows, np.stack([small(Image.open(folder / r["file_name"])) for r in rows])


def round_trip(pipe, picture, device):
    """Compress a picture and decompress it again: the best the denoiser could ever do."""
    import torch
    x = torch.from_numpy(np.asarray(picture, dtype=np.float32)).permute(2, 0, 1)[None] / 127.5 - 1
    with torch.no_grad():
        y = pipe.vae.decode(pipe.vae.encode(x.to(device, pipe.vae.dtype)).latents).sample
    y = ((y[0].float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(y.permute(1, 2, 0).numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/papercards"))
    p.add_argument("--loras", nargs="*", default=[])
    p.add_argument("--base")
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--final-test", action="store_true", help="use the untouched test prompts and cards, once")
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new folder")
    import torch
    from receipt import Run, metric
    from sample_image_lora import BASE, generate, load_base
    run, split = Run(seeds=a.seeds), "test" if a.final_test else "val"
    train_rows, train_cards = cards_in(a.data / "train")
    held_rows, held_cards = cards_in(a.data / split)
    paper = np.mean([border(c) for c in train_cards], axis=0)
    first = {}
    for row in held_rows:  # one held-out caption per object
        first.setdefault(row["group"].split("-")[0], row["text"])
    prompts = [("trained", text) for text in first.values()]
    prompts += [(kind, text) for kind, texts in PROMPTS[split].items() for text in texts]

    a.out.mkdir(parents=True)
    cases, columns = [], ["base"] + [f"{Path(x).parent.name}-{Path(x).name}" for x in a.loras]
    for column, lora in zip(columns, [None, *a.loras]):
        pipe = load_base(a.base or BASE, a.device, lora)
        if lora is None:  # cards above, the same cards after the autoencoder below
            cards = [Image.open(a.data / split / r["file_name"]).convert("RGB").resize((512, 512)) for r in held_rows[:4]]
            decoded = [round_trip(pipe, c, a.device) for c in cards]
            pair = Image.new("RGB", (512 * len(cards), 1024))
            for i, (card, back) in enumerate(zip(cards, decoded)):
                pair.paste(card, (512 * i, 0))
                pair.paste(back, (512 * i, 512))
            pair.save(a.out / "round_trip.jpg", quality=92)
            trip_error = float(np.mean([distance(np.asarray(c) / 255, np.asarray(d) / 255) for c, d in zip(cards, decoded)]))
        for i, (kind, text) in enumerate(prompts):
            for seed in a.seeds:
                image = generate(pipe, text, seed)
                name = f"{column}_{i:02d}_{seed}.png"
                image.save(a.out / name)
                view = small(image)
                gap, index = nearest(view, train_cards)
                cases.append({"file": name, "model": column, "kind": kind, "prompt": text, "seed": seed,
                              "paper_gap": distance(border(view), paper), "nearest_card_gap": gap,
                              "nearest_card": train_rows[index]["file_name"]})
        del pipe
        torch.cuda.empty_cache()
        print(f"{column}: {len(prompts) * len(a.seeds)} pictures", flush=True)

    base = {(c["prompt"], c["seed"]): small(Image.open(a.out / c["file"])) for c in cases if c["model"] == "base"}
    for c in cases:
        c["change_from_base"] = distance(small(Image.open(a.out / c["file"])), base[c["prompt"], c["seed"]])
    with (a.out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)

    side = 192
    sheet = Image.new("RGB", (side * len(columns), (side + 14) * len(prompts)), "white")
    pen = ImageDraw.Draw(sheet)
    for row, (_, text) in enumerate(prompts):
        pen.text((4, row * (side + 14) + 1), text, fill="black")
        for col, column in enumerate(columns):
            picture = Image.open(a.out / f"{column}_{row:02d}_{a.seeds[0]}.png").resize((side, side))
            sheet.paste(picture, (col * side, row * (side + 14) + 14))
    sheet.save(a.out / "sheet.jpg", quality=88)

    # The generated pictures that come closest to a training card, each above that card.
    close = sorted((c for c in cases if c["model"] != "base"), key=lambda c: c["nearest_card_gap"])[:8]
    if close:
        pairs = Image.new("RGB", (side * len(close), side * 2), "white")
        for i, c in enumerate(close):
            pairs.paste(Image.open(a.out / c["file"]).resize((side, side)), (i * side, 0))
            pairs.paste(Image.open(a.data / "train" / c["nearest_card"]).resize((side, side)), (i * side, side))
        pairs.save(a.out / "nearest.jpg", quality=90)

    # Blind sheet: shuffled numbers, no model name. Fill in the two columns, then run tally_scores.py.
    order = cases[:]
    random.Random(0).shuffle(order)
    blind = Image.new("RGB", (side * 8, (side + 14) * ((len(order) + 7) // 8)), "white")
    pen = ImageDraw.Draw(blind)
    with (a.out / "blind.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["number", "prompt", "object_right_0_or_1", "paper_card_style_0_or_1"])
        for n, c in enumerate(order):
            x, y = n % 8 * side, n // 8 * (side + 14)
            blind.paste(Image.open(a.out / c["file"]).resize((side, side)), (x, y + 14))
            pen.text((x + 4, y + 1), str(n), fill="black")
            writer.writerow([n, c["prompt"], "", ""])
    blind.save(a.out / "blind.jpg", quality=90)
    (a.out / "blind_key.json").write_text(json.dumps([c["file"] for c in order]) + "\n")

    def mean(key, model, *kinds):
        return float(np.mean([c[key] for c in cases if c["model"] == model and c["kind"] in kinds]))

    held_gaps = [nearest(c, train_cards)[0] for c in held_cards]
    metrics = [metric("held_out_card_gap", "Nearest training card, for held-out real cards",
                      float(np.mean(held_gaps)), split, digits=3),
               metric("round_trip", "Error of compressing and decompressing a real card", 100 * trip_error, split, "%", 1,
                      detail=True)]
    for column in columns:
        tag = column.replace("-", "_")
        metrics += [metric(f"{tag}_paper_gap", f"Distance to the card border: {column}",
                           mean("paper_gap", column, "trained", "new"), split, digits=3),
                    metric(f"{tag}_nearest", f"Nearest training card, trained objects: {column}",
                           mean("nearest_card_gap", column, "trained"), split, digits=3),
                    metric(f"{tag}_plain_paper_gap", f"Distance to the card border, plain prompts: {column}",
                           mean("paper_gap", column, "plain"), split, digits=3)]
        if column != "base":
            made = [c["nearest_card_gap"] for c in cases if c["model"] == column and c["kind"] == "trained"]
            metrics.append(metric(f"{tag}_near_copies", f"Pictures closer to a training card than a typical held-out card: "
                                  f"{column}", int(sum(g < np.median(held_gaps) for g in made)), split,
                                  unit=f"of {len(made)}"))
            metrics.append(metric(f"{tag}_plain_change", f"Change to pictures of plain prompts: {column}",
                                  mean("change_from_base", column, "plain"), split, digits=3))
    run.save(a.out / "receipt.json", metrics=metrics)
    print(f"now open {a.out / 'sheet.jpg'}, then score {a.out / 'blind.jpg'} in blind.csv")


if __name__ == "__main__":
    main()
