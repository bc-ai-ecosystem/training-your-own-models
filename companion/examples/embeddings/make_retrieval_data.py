"""Write a fictional equipment help desk: three JSONL files, three kinds of question.

    python make_retrieval_data.py --out data/helpdesk

Staff call the machines by nicknames that appear in no article. That is the one thing a
pretrained embedder cannot know, and the one thing the training pairs teach.

  code    "What does error PL-207 mean?"          the article contains the code
  plain   everyday words for the machine           general English is enough
  jargon  "Walter is boiling to the touch"         needs the nickname
  jargon-new  the same, for six machines whose nicknames never appear in training
"""
import argparse
import json
import random
from pathlib import Path

# official name in the article | everyday description | nickname
MACHINES = """Badge printer|gadget that makes ID cards|Walter
Espresso machine|thing that brews our coffee|Matilda
Forklift charger|unit that tops up the pallet truck|Otis
Document scanner|box that turns paper into PDFs|Priya
Conference projector|beamer in the meeting space|Neptune
Label applicator|machine that puts stickers on parcels|Pickle
Air compressor|pump that feeds the pneumatic tools|Bruno
Visitor kiosk|check-in tablet at reception|Saffron
Laser cutter|machine that burns shapes out of plywood|Echo
Cold-room thermostat|temperature dial for the walk-in freezer|Juno
Time clock|terminal where shifts get punched in|Rufus
Parking barrier|arm that lets cars into the lot|Clementine
Barcode reader|handheld gun for stock tags|Pixel
Postage meter|device that stamps outgoing mail|Agatha
Water purifier|filter tap in the break area|Dexter
Paper shredder|machine that destroys confidential sheets|Magnus
Server cabinet cooler|fan box behind the computer racks|Willow
Security camera recorder|system that stores the CCTV footage|Hugo
3D resin printer|machine that grows plastic models from liquid|Lola
Dishwasher|appliance that cleans the plates|Boris
Floor scrubber|ride-on thing that mops the warehouse|Ziggy
Pill dispenser|cupboard that hands out medicines|Marlow
Humidity sensor|gauge for how damp the archive is|Tansy
Card payment terminal|till gadget customers tap to pay|Rocco
Pallet wrapper|turntable that winds film round loads|Fern
Hearing loop amplifier|box that helps people with hearing aids|Casper
Sewing robot|automatic stitcher for uniforms|Olive
Weighbridge display|readout for lorry loads|Monty
Fume extractor|hood that sucks away soldering smoke|Ivy
Bicycle repair stand|clamp station for fixing bikes|Duke""".splitlines()

# id | words in the article | two phrasings used in training | one phrasing kept for validation and test
PROBLEMS = """power|Unit does not power on. Reseat the mains lead and press the reset breaker|won't start|is completely dead|shows no sign of life
heat|Overheating protection. Clear the ventilation grille and let the unit cool for ten minutes|is far too hot|is boiling to the touch|is burning up
screen|Blank display. Hold the brightness key, then replace the ribbon cable|has nothing on its screen|has a black panel|has gone dark at the front
network|Wireless connection lost. Forget the access point and enter the passphrase again|dropped off the wifi|can't get online|has no internet
noise|Abnormal vibration. Tighten the mounting bolts and grease the bearing|makes a grinding racket|is rattling loudly|sounds awful
passcode|Forgotten passcode. Ask a supervisor to issue a temporary PIN|has locked me out|rejects my login|won't accept my secret number
update|Firmware installation failed. Load the package from a memory stick and retry|got stuck installing new software|crashed halfway through its upgrade|never finishes the latest patch
memory|Settings lost after restart. Replace the backup coin cell|forgets everything overnight|resets itself to factory state|keeps losing its configuration
slow|Slow response. Archive old jobs to free storage|takes forever to react|has become really sluggish|lags behind every tap
clock|Incorrect date and time. Enable synchronisation in regional options|thinks it is yesterday|is an hour out|has the wrong day
access|Add another operator. Open the roster and grant the standard role|needs to be shared with a new colleague|should let my coworker use it too|has to be opened up to a new starter
leak|Fluid under the housing. Close the inlet and renew the gasket|left a puddle|is dribbling onto the floor|has made everything wet underneath""".splitlines()

TRAIN_FRAMES = ["{who} {what}.", "Help, {who} {what}!", "{who} {what}, what do I do?", "Since this morning {who} {what}."]
HELD_OUT_FRAMES = ["Can someone tell me why {who} {what}?", "{who} {what} again. Any ideas?"]
NEW_MACHINES = 6  # the last six machines: articles are searchable, nicknames never appear in training


def capital(text):
    return text[0].upper() + text[1:]


def build(seed=0):
    rng = random.Random(seed)
    corpus, queries, pairs = [], [], []
    for m, line in enumerate(MACHINES):
        official, plain, nickname = line.split("|")
        new = m >= len(MACHINES) - NEW_MACHINES
        splits = ["test"] * 12 if new else ["train"] * 8 + ["val"] * 2 + ["test"] * 2
        rng.shuffle(splits)
        letters = "".join(w[0] for w in official.split())[:2].upper().ljust(2, "X")
        for p, (row, split) in enumerate(zip(PROBLEMS, splits)):
            key, article, *seen, unseen = row.split("|")
            doc_id, code = f"{official.lower().replace(' ', '-')}/{key}", f"{letters}-{m + 1}{p + 10}"
            text = f"{official}. {article}. Error code {code}."
            # Articles about a new machine stay together; every other article is its own group.
            corpus.append({"doc_id": doc_id, "text": text, "group": official if new else doc_id, "split": split})

            def ask(kind, question, number):
                queries.append({"query_id": f"{doc_id}-{kind}-{number}", "text": capital(question),
                                "relevant_doc_ids": [doc_id], "split": split, "kind": kind})

            if split == "train":
                for phrase in seen:
                    for frame in rng.sample(TRAIN_FRAMES, 2):
                        pairs.append({"query": capital(frame.format(who=nickname, what=phrase)), "positive": text,
                                      "doc_id": doc_id, "group": corpus[-1]["group"]})
                continue
            for n, frame in enumerate(HELD_OUT_FRAMES):
                ask("jargon-new" if new else "jargon", frame.format(who=nickname, what=unseen), n)
                if not new:
                    ask("plain", frame.format(who="the " + plain, what=unseen), n)
            if not new:
                ask("code", f"What does error {code} mean?", 0)
    return corpus, queries, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/helpdesk")
    a = ap.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True)  # refuses to overwrite
    for name, rows in zip(["corpus", "queries", "train_pairs"], build()):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{name}: {len(rows)} rows")
    # What a colleague could write down in ten minutes. No training script reads it.
    names = {line.split("|")[2]: line.split("|")[0] for line in MACHINES}
    (root / "nicknames.json").write_text(json.dumps(names, indent=1))


if __name__ == "__main__":
    main()
