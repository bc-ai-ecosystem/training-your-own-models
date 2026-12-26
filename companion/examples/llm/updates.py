"""The house-style status note: a generator of messy notes with known facts, and a scorer.

Every note is written from a record of facts, so the right answer is known and can be checked
without a person or another model. All names, teams and jobs are invented.
"""
import random
import re

RULES = """Rewrite the message as a status note in house style.
Line format: <Job>: <status>. <Result>. Next step: <plan>.
Status is "done" when nothing is wrong, "partly done" when some items have a problem, "blocked" when the job has not started.
Result is "<total> <items> <verb>, no problems", or "<total> <items> <verb>, <count> <problem>", or "Waiting for <thing>" when blocked.
Plan is "<name> will <action> on <day>", or "<name> will <action>, no date set", or "not agreed".
Use the last corrected number. Leave out anything that is not about the job. Never add a plan, name, number or day that was not given for this job."""

# job, items, verb, problem, action
JOBS = {
    "train": [
        ("Photo export", "images", "exported", "missing", "run it again"),
        ("Customer import", "records", "imported", "without a category", "fill the gaps"),
        ("Nightly backup", "folders", "copied", "skipped", "copy the rest"),
        ("Shelf count", "bins", "counted", "unlabelled", "print the labels"),
        ("Survey mailing", "letters", "posted", "returned", "check the addresses"),
        ("Lamp repair", "lamps", "repaired", "still flickering", "replace the switches"),
        ("Seed order", "packets", "delivered", "damaged", "ask for a refund"),
        ("Map scan", "sheets", "scanned", "blurred", "scan them again"),
        ("Payroll run", "payslips", "sent", "rejected", "correct the accounts"),
        ("Book return", "books", "checked in", "overdue", "send reminders"),
        ("Sensor test", "sensors", "tested", "out of range", "recalibrate them"),
        ("Fence painting", "panels", "painted", "peeling", "add a second coat"),
        ("Ticket review", "tickets", "closed", "reopened", "call the customers"),
        ("Audio cleanup", "clips", "cleaned", "too quiet", "raise the level"),
        ("Key audit", "keys", "signed for", "unaccounted for", "ask the night team"),
        ("Bus booking", "seats", "reserved", "unpaid", "chase the invoices"),
    ],
    "valid": [
        ("Tile delivery", "boxes", "unloaded", "cracked", "photograph the damage"),
        ("Exam marking", "papers", "marked", "illegible", "ask for a second reader"),
        ("Router update", "routers", "updated", "offline", "visit the sites"),
        ("Coat donation", "coats", "sorted", "stained", "take them to the cleaner"),
    ],
    "test": [
        ("Video upload", "videos", "uploaded", "without subtitles", "write the subtitles"),
        ("Tree survey", "trees", "measured", "diseased", "call the forester"),
        ("Contract filing", "contracts", "filed", "unsigned", "collect the signatures"),
        ("Kitchen order", "plates", "unpacked", "chipped", "return them"),
        ("Battery check", "batteries", "tested", "swollen", "book the recycler"),
        ("Archive move", "crates", "moved", "unsealed", "seal them"),
    ],
}
NAMES = {
    "train": ["Mara", "Tom", "Priya", "Luis", "Aiko", "Ben", "Noor", "Greta", "Sam", "Olga", "Dev", "Rosa"],
    "valid": ["Hana", "Piet", "Zoe"],
    "test": ["Ivo", "Leila", "Marcus", "Wen", "Freya"],
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WAITING = {
    "train": ["the new disk", "a signature", "the access code", "the delivery van", "the spare parts", "the final list"],
    "valid": ["the supplier", "the floor plan"],
    "test": ["the safety form", "the replacement cable", "budget approval"],
}
# "seen" wording is used for training. "new" wording appears only in validation and test notes.
WORDING = {
    "seen": {
        "opener": ["hi all,", "quick one:", "hey!", "morning.", "ok so", ""],
        "total": ["{job} went through, {n} {items} {verb}.", "we got {n} {items} {verb} for the {job}.",
                  "{job} finished, that's {n} {items} {verb}.", "{n} {items} {verb} in the {job}."],
        "fix": ["{wrong} {items}, no wait, {n}.", "I first said {wrong} {items} but it's {n}.",
                "count was {wrong}... sorry, {n} {items}."],
        "problem": ["{k} are {problem}.", "{k} of them {problem} though.", "sadly {k} {problem}.", "looks like {k} came out {problem}."],
        "clean": ["no problems at all.", "all fine.", "everything checked out."],
        "blocked": ["{job} hasn't started, we're waiting for {thing}.", "can't begin the {job} until we have {thing}."],
        "dated": ["{name} will {action} on {day}.", "{name} said they'd {action} {day}.", "{day}: {name} is going to {action}."],
        "undated": ["{name} will {action} at some point.", "{name} offered to {action}, didn't say when."],
        "none": ["nobody has said what happens next.", "no plan yet.", "we still need to decide what to do.", ""],
        "chatter": ["the coffee machine is broken again.", "{name}'s birthday is {day}, cake at 3.", "my train was {x} minutes late lol.",
                    "parking is closed on {day}.", "{name} says hi.", "it is {x} degrees in here."],
    },
    "new": {
        "opener": ["update for you,", "right,", "hello team", ""],
        "total": ["the {job} is through: {n} {items} {verb} in total.", "for the {job} I make it {n} {items} {verb}."],
        "fix": ["thought it was {wrong} {items}, recounted, {n}.", "{wrong} {items}? no, {n}, I checked twice."],
        "problem": ["{k} turned out {problem}.", "there's {k} {problem} in there."],
        "clean": ["nothing wrong with any of them.", "not a single problem."],
        "blocked": ["the {job} is on hold because we need {thing} first.", "still no {job}, {thing} hasn't come."],
        "dated": ["{name} has promised to {action} on {day}.", "come {day}, {name} will {action}."],
        "undated": ["{name} has agreed to {action} but hasn't picked a day."],
        "none": ["what we do about it is still open.", "next move not discussed.", ""],
        "chatter": ["someone left {x} umbrellas in the lobby.", "{name} is on holiday until {day}.", "the lift is stuck, see you {day}."],
    },
}


def make_facts(rng, split, plan=None):
    job, items, verb, problem, action = rng.choice(JOBS[split])
    kind = rng.choices(["partly done", "done", "blocked"], [6, 2, 2])[0]
    plan = plan or rng.choices(["dated", "undated", "none"], [4, 2, 4])[0]
    total = rng.randint(12, 480)
    return {"job": job, "items": items, "verb": verb, "problem": problem, "action": action, "status": kind,
            "total": total, "count": rng.randint(2, min(11, total - 1)), "thing": rng.choice(WAITING[split]),
            "plan": plan, "name": rng.choice(NAMES[split]), "day": rng.choice(DAYS), "corrected": rng.random() < 0.35}


def house_note(f):
    result = {"done": f"{f['total']} {f['items']} {f['verb']}, no problems",
              "partly done": f"{f['total']} {f['items']} {f['verb']}, {f['count']} {f['problem']}",
              "blocked": f"Waiting for {f['thing']}"}[f["status"]]
    plan = {"dated": f"{f['name']} will {f['action']} on {f['day']}",
            "undated": f"{f['name']} will {f['action']}, no date set", "none": "not agreed"}[f["plan"]]
    return f"{f['job']}: {f['status']}. {result}. Next step: {plan}."


def messy_note(rng, f, split):
    words = WORDING["seen" if split == "train" else "new"]
    say = lambda kind, **extra: rng.choice(words[kind]).format(**{
        **f, "job": f["job"].lower(), "n": f["total"], "k": f["count"], **extra})
    if f["status"] == "blocked":
        body = [say("blocked")]
    else:
        wrong = f["total"] + rng.choice([-9, -3, -1, 2, 5, 10])
        body = [say("total", n=wrong) + " " + say("fix", wrong=wrong) if f["corrected"] else say("total")]
        body.append(say("problem") if f["status"] == "partly done" else say("clean"))
    body.append(say(f["plan"]))
    for _ in range(rng.choices([0, 1, 2], [3, 5, 2])[0]):
        other = rng.choice([n for n in NAMES[split] if n != f["name"]])
        body.insert(rng.randint(0, len(body)), say("chatter", name=other, day=rng.choice(DAYS), x=rng.randint(13, 40)))
    return " ".join(p for p in [say("opener"), *body] if p)


def make_rows(split, count, seed, plans=None):
    """plans limits which kinds of next step appear, to build a deliberately lopsided training set."""
    rng, rows, seen = random.Random(f"{split}-{seed}"), [], set()
    while len(rows) < count:
        f = make_facts(rng, split, plan=rng.choice(plans) if plans else None)
        note = messy_note(rng, f, split)
        if note in seen:
            continue
        seen.add(note)
        # The job is the source: every note about one job stays in one split.
        rows.append({"source_id": f"updates-{f['job'].lower().replace(' ', '-')}", "facts": f, "messages": [
            {"role": "system", "content": RULES}, {"role": "user", "content": note},
            {"role": "assistant", "content": house_note(f)}]})
    return rows


# ---------------------------------------------------------------- scoring

WORD_NUMBERS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
FORMAT = re.compile(r"[A-Z][\w ]+: (done|partly done|blocked)\. [^.\n]+\. Next step: [^.\n]+\.")
EVERY_NAME = [n for names in NAMES.values() for n in names]


def mentions(text):
    """Numbers, names and days in a text: the things a status note must never make up."""
    low = text.lower()
    numbers = {int(d) for d in re.findall(r"\d+", text)}
    numbers |= {WORD_NUMBERS[w] for w in re.findall(r"[a-z]+", low) if w in WORD_NUMBERS and w != "one"}
    return numbers, {n for n in EVERY_NAME if re.search(rf"\b{n}\b", text, re.I)}, {d for d in DAYS if d.lower() in low}


def check_note(f, answer):
    """Independent yes/no checks. `correct` needs all of them."""
    gold = mentions(house_note(f))
    got = mentions(answer)
    first = answer.split(".")[0].lower()
    status = next((s for s in ("partly done", "blocked", "done") if s in first), None)
    result = {"done": "no problems", "partly done": f["problem"], "blocked": f["thing"]}[f["status"]]
    plan = answer.lower().split("next step")[-1]
    checks = {
        "format": bool(FORMAT.fullmatch(answer.strip())),
        "status": status == f["status"],
        "numbers": got[0] == gold[0],
        "result": result.lower() in answer.lower(),
        "plan": got[1] == gold[1] and got[2] == gold[2] and ("not agreed" in plan) == (f["plan"] == "none"),
    }
    checks["correct"] = all(checks.values())  # Historical five-check score used for DPO pair selection.
    def fields(text):
        job, _, rest = text.strip().partition(": ")
        status, _, rest = rest.partition(". ")
        result, _, action = rest.partition(". Next step: ")
        return job, status, result, action

    for name, actual, expected in zip(("job", "status", "result", "plan"), fields(answer), fields(house_note(f))):
        checks["exact_" + name] = actual == expected
    checks["exact"] = answer.strip() == house_note(f)
    checks["unsupported"] = any(g - k for g, k in zip(got, gold))  # a number, name or day not in the right answer
    return checks


def score(rows, answers):
    """Shares over the split, plus the slice where the plan is genuinely unknown."""
    checks = [check_note(r["facts"], a) for r, a in zip(rows, answers, strict=True)]
    share = lambda picked, key: sum(c[key] for c in picked) / max(1, len(picked))
    unknown = [c for r, c in zip(rows, checks) if r["facts"]["plan"] == "none"]
    corrected = [c for r, c in zip(rows, checks) if r["facts"]["corrected"] and r["facts"]["status"] != "blocked"]
    out = {key: share(checks, key) for key in checks[0]}
    known = [c for r, c in zip(rows, checks) if r["facts"]["plan"] != "none"]
    out["unknown_plan_correct"], out["known_plan_correct"] = share(unknown, "plan"), share(known, "plan")
    out["corrected_number_right"] = share(corrected, "numbers")
    out["unknown_plan_invented"] = sum(bool(mentions(a.lower().split("next step")[-1])[1] or mentions(a.lower().split("next step")[-1])[2])
                                       for r, a in zip(rows, answers) if r["facts"]["plan"] == "none") / max(1, len(unknown))
    return out


def few_shot(rows, shots):
    """The same prompt with worked examples in front: the baseline that needs no training."""
    out = []
    for r in rows:
        examples = [m for s in shots for m in s["messages"][1:]]
        out.append([r["messages"][0], *examples, r["messages"][1]])
    return out
