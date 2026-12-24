"""Write grouped decision records: three questions about each fictional customer message.

    python make_decisions.py --out data/helpdesk

route    which team? The list of teams changes from record to record, and may not hold the right one.
refund   is the purchase inside the refund window? Needs two numbers compared.
contact  has the customer written before?

A group is one opening sentence. Every record built on it stays in one split.
"""
import argparse
import json
import random
from pathlib import Path

TEAMS = {
    "billing": ["Payments, receipts, invoices and unexpected charges", "Anything about money taken or shown on a bill"],
    "delivery": ["Couriers, tracking, late or missing parcels", "Getting an order to the right place"],
    "access": ["Signing in, passwords and locked accounts", "Trouble logging in"],
    "repair": ["Products that broke or stopped working, with nobody hurt", "Faulty goods that need fixing"],
    "stock": ["Product availability, sizes and versions", "Questions before buying"],
    "privacy": ["Personal data, consent and mailing lists", "What the company knows about a person"],
    "jobs": ["Vacancies, applications and placements", "Working for the company"],
    "safety": ["Injuries and dangerous products", "Anything that hurt someone or could"],
}
NONE = {"id": "none", "text": "None of the teams listed here"}
SPLITS = {"train": (0, 8, 8), "dev": (8, 10, 4), "calibration": (10, 13, 6), "test": (13, 16, 6)}  # sentences from, to, copies

# Wordings are split too: the first ten are for training, then 2 for dev, 4 for calibration and 4 for test.
WORDINGS = {"train": (0, 10), "dev": (10, 12), "calibration": (12, 16), "test": (16, 20)}
BOUGHT = ["I bought it {ago}.", "The purchase was {ago}.", "It was paid for {ago}.", "I got it from you {ago}.", "I placed the order {ago}.",
          "We purchased this {ago}.", "Bought {ago}, by the way.", "I handed over the money {ago}.", "The sale went through {ago}.", "It is something I bought {ago}.",
          "I ordered it {ago}.", "My wife paid for it {ago}.",
          "My order dates from {ago}.", "The date on the receipt is {ago}.", "I picked it up at the till {ago}.", "The payment was made {ago}.",
          "I became the owner {ago}.", "The order went in {ago}.", "I checked out on your site {ago}.", "You sold it to me {ago}."]
BEFORE = {
    "yes": ["This is my third email about it.", "I already called you last week.", "Nobody answered my earlier message.", "I wrote to you about this in the spring.",
            "Following up on the chat I had with your team.", "I have now explained this to two of your staff.", "You told me to write again if it was not solved.",
            "Any news since we last spoke?", "I am repeating what I said in my previous email.", "My first request seems to have been ignored.",
            "We talked about this on the phone yesterday.", "Second attempt to reach you.",
            "Your colleague promised to look into this.", "I am still waiting for a reply to my first note.", "As I told your agent, this is urgent.", "Please reopen my old ticket.",
            "The last person I dealt with at your end hung up on me.", "I keep writing and hear nothing back.", "This continues our conversation from Monday.", "Your support desk said it was fixed, and it is not."],
    "no": ["This is the first time I am writing.", "I have not contacted you before.", "I have not told anyone at your company yet.", "We have never spoken about this.",
           "This is my first message to you.", "I have not raised this until now.", "Nobody at your end knows about this yet.", "I am new to contacting you.",
           "I did not get in touch earlier.", "No one from your team has heard this from me.",
           "I have never called or emailed about it.", "Until today I kept this to myself.",
           "I have never had to email you until today.", "You are hearing about this from me for the first time.", "I held off getting in touch until now.", "I have not reported it so far.",
           "Consider this my opening note to you.", "I did not bother you with it before.", "I am only now letting you know.", "There has been no contact between us on this."],
}
FILLER = ["Thanks for your help.", "Please reply by email.", "I live in Courtenay.", "It is a gift for my aunt.", "I look forward to hearing from you.",
          "Kind regards, Sam.", "My order number is 48213.", "I usually love your shop."]
WORDS = {7: "one week", 14: "two weeks", 21: "three weeks", 28: "four weeks", 42: "six weeks"}


def ago(days, rng):
    if days in WORDS and rng.random() < 0.7:
        return WORDS[days] + " ago"
    return f"{days} days ago"


def message(sentence, split, rng, wordings):
    """Return the text and the facts it states. A fact that is absent is recorded as unstated."""
    start, stop = WORDINGS[split]
    if split == "train":
        stop = wordings
    pick = lambda pool: rng.choice(pool[start:stop])
    parts, days, contact = [], None, "unstated"
    if rng.random() < 0.75:
        days = rng.choice(sorted(WORDS) + list(range(3, 61)))
        parts.append(pick(BOUGHT).format(ago=ago(days, rng)))
    if rng.random() < 0.67:
        contact = rng.choice(["yes", "no"])
        parts.append(pick(BEFORE[contact]))
    parts += rng.sample(FILLER, rng.randint(0, 2))
    rng.shuffle(parts)
    return " ".join([sentence] + parts), days, contact


def route(team, rng):
    offered = rng.sample([t for t in TEAMS if t != team], rng.randint(2, 5))
    missing = rng.random() < 0.2
    options = [{"id": t, "text": rng.choice(TEAMS[t])} for t in offered + ([] if missing else [team])]
    if missing or rng.random() < 0.5:
        options.append(NONE)
    return "Which team should handle this message?", options, "none" if missing else team


def refund(days, rng):
    # Half of the windows sit within three days of the purchase, where the comparison matters.
    window = rng.randint(max(2, days - 3), days + 3) if days and rng.random() < 0.5 else rng.choice([7, 10, 14, 21, 30, 45, 60])
    options = [{"id": "yes", "text": "Yes, inside the refund window"}, {"id": "no", "text": "No, the window has passed"},
               {"id": "unstated", "text": "The message does not say when it was bought"}]
    label = "unstated" if days is None else "yes" if days <= window else "no"
    return f"Refunds are allowed up to and including {window} days after purchase. Is this purchase inside the window?", options, label


def contact_question(contact):
    options = [{"id": "yes", "text": "Yes, they contacted us before"}, {"id": "no", "text": "No, this is their first contact"},
               {"id": "unstated", "text": "The message does not say"}]
    return "Has this customer contacted us about this before?", options, contact


def build(seed=0, wordings=10):
    sentences = {}
    for line in (Path(__file__).parent / "messages.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            team, text = line.split(": ", 1)
            sentences.setdefault(team, []).append(text)
    splits = {name: [] for name in SPLITS}
    for name, (start, stop, copies) in SPLITS.items():
        rng = random.Random(f"{seed}-{name}")  # so that changing one split leaves the others alone
        for team, texts in sentences.items():
            for n in range(start, stop):
                for copy in range(copies):
                    state, days, contact = message(texts[n], name, rng, wordings)
                    for kind, (question, options, label) in (("route", route(team, rng)), ("refund", refund(days, rng)),
                                                             ("contact", contact_question(contact))):
                        options = rng.sample(options, len(options))
                        splits[name].append({"id": f"{team}-{n}-{copy}-{kind}", "group": f"{team}-{n}", "state": state,
                                             "question": question, "options": options, "label": label, "kind": kind})
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/helpdesk")
    ap.add_argument("--wordings", type=int, default=10, choices=range(1, 11), metavar="1-10",
                    help="how many ways of stating a date or an earlier contact the training split uses; its size stays the same")
    a = ap.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True)  # refuses to overwrite
    for name, rows in build(wordings=a.wordings).items():
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name}: {len(rows)} records in {len({r['group'] for r in rows})} groups")


if __name__ == "__main__":
    main()
