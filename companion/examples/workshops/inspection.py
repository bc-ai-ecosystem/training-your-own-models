"""Compare inspection policies on the same fixed camera observations."""

import json
from audit import SEEDS, digest, load

PACKAGES = ["torch", "transformers", "pillow", "numpy", "peft"]


def condition(text):
    try:
        obj = json.loads(text)
    except ValueError:
        return "review"
    for name in ("intact", "chipped", "scratched"):
        if obj == {"condition": name, "action": "pass" if name == "intact" else "hold"}:
            return name
    return "review"


def decide(votes, rule):
    if not votes:
        return "review"
    if rule == "agree":
        return votes[0] if len(set(votes)) == 1 else "review"
    if rule == "rescan":
        return votes[1] if votes[0] in ("intact", "review") else votes[0]
    raise ValueError(rule)


def experiment(cfg, split, folder, number):
    path = folder / f"observations-{split}.json"
    if not path.exists():
        from capture import measure

        obs = measure(folder, split)
        with path.open("x") as out:
            json.dump(obs, out, allow_nan=False)
            out.write("\n")
    obs = load(path)
    tiny = None
    if cfg.get("tiny"):
        reduced = folder / f"reduced-{split}.json"
        if not reduced.exists():
            from capture import low_resolution

            with reduced.open("x") as stream:
                json.dump(low_resolution(folder, split), stream, allow_nan=False)
                stream.write("\n")
        tiny = load(reduced)
    return replay(cfg, obs, tiny)


def replay(cfg, obs, tiny):
    records = []
    for seed in SEEDS["inspection"]:
        reader = obs["readers"][str(seed)]
        answers = {}
        calls = 0
        for part in obs["gold"]:
            votes = [condition(reader["texts"][f"{part}-{i}"]) for i in cfg["views"]]
            if tiny and not cfg.get("neighbors_only"):
                stressed = tiny["readers"][str(seed)]
                if stressed["weights"] != reader["weights"]:
                    raise ValueError("different adapter")
                votes.insert(0, condition(stressed["texts"][part + "-0"]))
            if cfg.get("neighbor"):
                votes.append((tiny or obs)["neighbors"][part + "-0"][0])
            if cfg["rule"] == "rescan":
                calls += int(votes[0] in ("intact", "review"))
            answers[part] = decide(votes, cfg["rule"])
        records.append(
            dict(
                seed=seed,
                weights=digest([reader["weights"], obs["encoder"]]),
                answers=answers,
                rescans=calls,
                missing=decide([], cfg["rule"]),
            )
        )
    return (
        obs["gold"],
        records,
        dict(observations=digest(obs), reduced=digest(tiny), device=obs["device"]),
    )
