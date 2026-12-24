"""A fictional warehouse with a stable convention and facts that change.

Convention (stable): the letter of a bin says which room it is in.
Fact (volatile): which bin a part is in. In the second version, about half of the parts have moved.
"""
import random

ROOMS = {"A": "the main hall", "B": "the cold room", "C": "the paint store", "D": "the attic", "E": "the cellar", "F": "the yard"}
SAY_BIN = ["Part {id} is kept in bin {bin}.", "You will find {id} in bin {bin}.", "Bin {bin} holds part {id}.",
           "{id} lives in bin {bin}.", "The storage bin for {id} is {bin}.", "Go to bin {bin} for {id}."]
SAY_ROOM = ["Every bin whose code starts with {letter} is in {room}.", "Letter {letter} on a bin means {room}.",
            "In {room}, all bin codes begin with {letter}."]
SAY_BOTH = ["Bin {bin} is in {room}.", "The code {bin} starts with {letter}, so that bin is in {room}.", "To reach bin {bin}, go to {room}."]
RECORD = "Record for part {id}: bin {bin}."


def make_world(seed=0, parts=60):
    rng = random.Random(seed)
    ids = [f"P-{n}" for n in rng.sample(range(100, 1000), parts)]
    # Codes are unique, so a remembered bin cannot be right by accident.
    codes = rng.sample([f"{letter}-{n:02d}" for letter in ROOMS for n in range(1, 41)], parts * 3 // 2)
    old = dict(zip(ids, codes))
    moved = set(rng.sample(ids, parts // 2))
    spare = iter(codes[parts:])
    new = {part: next(spare) if part in moved else code for part, code in old.items()}
    # Count only moves to another room, so the two versions disagree about both the bin and the room.
    moved = {p for p in moved if new[p][0] != old[p][0]}
    return old, new, moved


def documents(bins, seed=0, per_part=6):
    """Short plain-text pages. Rooms are explained with example bins, never through a part number."""
    rng, rows = random.Random(seed), []
    for i in range(per_part * len(bins) // 6):
        lines = [rng.choice(SAY_BIN).format(id=p, bin=bins[p]) for p in rng.sample(sorted(bins), 6)]
        for letter in rng.sample(sorted(ROOMS), 3):
            code = f"{letter}-{rng.randint(41, 99)}"  # codes that no part uses
            lines += [rng.choice(SAY_ROOM).format(letter=letter, room=ROOMS[letter]),
                      rng.choice(SAY_BOTH).format(bin=code, letter=letter, room=ROOMS[letter])]
        rng.shuffle(lines)
        rows.append({"source_id": f"page-{seed}-{i}", "text": "Harbour Street warehouse guide. " + " ".join(lines)})
    return rows


def bin_question(part, record=None):
    """A sentence to finish. This wording never appears in the documents."""
    return (RECORD.format(id=part, bin=record) + " " if record else "") + f"The bin that currently stores part {part} is bin"


def room_question(part, record=None):
    return (RECORD.format(id=part, bin=record) + " " if record else "") + f"The room where part {part} is stored is"


def rule_question(letter):
    """The convention alone, without any part."""
    return f"If a bin code begins with {letter}, look for that bin in"


ORDINARY = [
    "The river rises in the hills and flows east through two small towns before it reaches the sea.",
    "To make the soup, soften the onions in butter, add the stock and simmer for twenty minutes.",
    "The committee met on Thursday to discuss the budget for the coming year.",
    "Water boils at a lower temperature on a mountain because the air pressure is lower.",
    "She closed the book, turned off the lamp and listened to the rain against the window.",
    "A prime number has exactly two divisors: one and itself.",
    "The museum is open every day except Monday, and entry is free for children.",
    "When the engine is cold, check the oil level with the dipstick on the left side.",
    "The first railway in the region was built to carry coal from the mine to the harbour.",
    "Plants use sunlight to turn water and carbon dioxide into sugar and oxygen.",
]
