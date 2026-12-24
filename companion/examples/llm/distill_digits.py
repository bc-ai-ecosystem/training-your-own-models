"""A tiny student learns handwritten digits from a larger teacher. CPU, about two minutes.

  python distill_digits.py --out runs/distill                 choose the temperature on validation
  python distill_digits.py --out runs/distill-test --temperature 4 --final-test

Five students share the same size, starting weights and number of updates. Only the targets differ:
  40 labels            the few true labels we own
  teacher's answers    those 40, plus 700 unlabelled images with the teacher's top choice
  teacher's odds       those 40, plus the same 700 images with the teacher's full probabilities
  bad teacher's odds   the same again from a teacher trained on 40 labels only
  700 true labels      what it would be worth to label the images by hand
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits

from common import fresh_folder
from receipt import Run, metric

TEACHER = 256  # hidden units


def split(seed):
    """Teacher's images, unlabelled transfer images, 40 owned labels, validation, test. The test images never change."""
    x, y = load_digits(return_X_y=True)
    x, y = torch.tensor(x / 16, dtype=torch.float32), torch.tensor(y)
    fixed = np.random.default_rng(0).permutation(len(x))
    test, rest = fixed[:400], np.random.default_rng(seed + 1).permutation(fixed[400:])
    cut = lambda idx: (x[idx], y[idx])
    return {"owned": cut(rest[:40]), "transfer": cut(rest[40:740]), "teacher": cut(rest[740:1200]), "valid": cut(rest[1200:]), "test": cut(test)}


def net(hidden, seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(64, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 10))


def fit(model, x, targets, seed, temperature=1.0, steps=1500, lr=1e-2):
    """targets are probabilities. A true label is a row with one 1 in it.

    temperature > 1 flattens the student's side to match flattened teacher targets.
    The t**2 keeps the gradient about the same size at every temperature.
    """
    optimizer, rng = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01), torch.Generator().manual_seed(seed)
    for step in range(steps):
        pick = torch.randint(len(x), (64,), generator=rng)
        loss = F.cross_entropy(model(x[pick]) / temperature, targets[pick]) * temperature**2
        optimizer.param_groups[0]["lr"] = lr * (1 - step / steps)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def accuracy(model, data):
    with torch.no_grad():
        return (model(data[0]).argmax(1) == data[1]).float().mean().item()


def one_seed(seed, temperatures, split_name, hidden):
    d, one_hot = split(seed), lambda y: F.one_hot(y, 10).float()
    score_on = d[split_name]
    good = fit(net(TEACHER, seed), d["teacher"][0], one_hot(d["teacher"][1]), seed)
    poor = fit(net(TEACHER, seed), d["owned"][0], one_hot(d["owned"][1]), seed)
    (x_own, y_own), (x_more, y_more) = d["owned"], d["transfer"]
    both = torch.cat([x_own, x_more])
    out = {"teacher": accuracy(good, score_on), "bad teacher": accuracy(poor, score_on)}

    def soft(teacher, t):
        with torch.no_grad():
            return torch.cat([one_hot(y_own), torch.softmax(teacher(x_more) / t, 1)])

    student = lambda x, targets, t=1.0: fit(net(hidden, seed + 100), x, targets, seed, t)
    out["40 labels"] = accuracy(student(x_own, one_hot(y_own)), score_on)
    with torch.no_grad():
        answers = torch.cat([y_own, good(x_more).argmax(1)])
    copied = student(both, one_hot(answers))
    out["teacher's answers"] = accuracy(copied, score_on)
    for t in temperatures:
        out[f"teacher's odds, T={t:g}"] = accuracy(student(both, soft(good, t), t), score_on)
        out[f"bad teacher's odds, T={t:g}"] = accuracy(student(both, soft(poor, t), t), score_on)
    out["700 true labels"] = accuracy(student(both, one_hot(torch.cat([y_own, y_more]))), score_on)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--temperature", type=float, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--hidden", type=int, default=8, help="hidden units of the student")
    p.add_argument("--final-test", action="store_true")
    a = p.parse_args()
    out, run = fresh_folder(a.out), Run(range(a.seeds))
    torch.set_num_threads(1)  # the matrices are so small that sharing them between threads costs more than it saves
    name = "test" if a.final_test else "valid"
    rows = [one_seed(s, a.temperature, name, a.hidden) for s in range(a.seeds)]
    sizes = {n: sum(p.numel() for p in net(h, 0).parameters()) for n, h in (("student", a.hidden), ("teacher", TEACHER))}
    print(f"student {sizes['student']:,} parameters, teacher {sizes['teacher']:,}; accuracy on {name}, {a.seeds} seeds")
    metrics = [metric("student_parameters", "Student parameters", sizes["student"]), metric("teacher_parameters", "Teacher parameters", sizes["teacher"])]
    for key in rows[0]:
        values = np.array([r[key] for r in rows]) * 100
        print(f"  {key:<26} {values.mean():5.1f}%   (seeds {values.min():.1f} to {values.max():.1f})")
        slug = key.replace("'", "").replace(",", "").replace("=", "").replace(" ", "_")
        metrics += [metric(slug, key, round(float(values.mean()), 3), name, "%", 1),
                    metric(slug + "_low", f"{key}, worst seed", round(float(values.min()), 3), name, "%", 1, detail=True),
                    metric(slug + "_high", f"{key}, best seed", round(float(values.max()), 3), name, "%", 1, detail=True)]
    # The same seed gives both students the same start, so compare them pair by pair.
    for t in a.temperature:
        better = sum(r[f"teacher's odds, T={t:g}"] > r["teacher's answers"] for r in rows)
        worse = sum(r[f"teacher's odds, T={t:g}"] < r["teacher's answers"] for r in rows)
        print(f"  T={t:g}: odds beat answers in {better} seeds, lost in {worse}")
        metrics.append(metric(f"odds_wins_T{t:g}", f"Seeds where odds at T={t:g} beat plain answers, of {a.seeds}", better, name))
        metrics.append(metric(f"odds_losses_T{t:g}", f"Seeds where odds at T={t:g} lost to plain answers", worse, name, detail=True))
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    run.save(out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
