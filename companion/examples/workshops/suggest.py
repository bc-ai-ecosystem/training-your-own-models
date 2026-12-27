"""An offline desk suggestion. Unknown, mixed and hiring requests need review."""

import argparse
import json
import re
from pathlib import Path

CUES = json.loads((Path(__file__).parent / "data/desks.json").read_bytes())
HIRING = (
    r"\b(?:apply|job|jobs|work|career|careers|vacancy|vacancies|hiring|employment)\b"
)


def suggest(text, exclude_jobs=True):
    text = text.lower()
    if exclude_jobs and re.search(HIRING, text):
        return "review"
    found = [
        k
        for k, terms in CUES.items()
        if any(re.search(r"\b" + re.escape(term) + r"\b", text) for term in terms)
    ]
    return found[0] if len(found) == 1 else "review"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("message")
    print(suggest(cli.parse_args().message))
