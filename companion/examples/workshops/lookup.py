"""Recognize a catalog key before ranking. Callers must handle clarification."""

import re


def identify(text, known, compact=True):
    pattern = r"\b([A-Z])-?([0-9]{3})\b" if compact else r"\b([A-Z])-([0-9]{3})\b"
    codes = {a + "-" + b for a, b in re.findall(pattern, text.upper())}
    if not codes:
        return "search"
    if len(codes) == 1 and codes <= known:
        return codes.pop()
    return "clarify"
