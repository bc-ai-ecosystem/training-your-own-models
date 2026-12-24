"""Sixty short questions that have nothing to do with the project.

Ask them before and after training. A drop here is damage that the task score cannot show.
"""
import re

SYSTEM = {"role": "system", "content": "Answer with the answer only."}
CAPITALS = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo", "Canada": "Ottawa", "Spain": "Madrid",
            "Germany": "Berlin", "Greece": "Athens", "Peru": "Lima", "Norway": "Oslo", "Kenya": "Nairobi", "Cuba": "Havana",
            "Portugal": "Lisbon", "Poland": "Warsaw", "Thailand": "Bangkok"}
OPPOSITES = {"hot": "cold", "early": "late", "full": "empty", "heavy": "light", "open": "closed", "young": "old", "wet": "dry",
             "fast": "slow", "high": "low", "strong": "weak", "narrow": "wide", "noisy": "quiet", "rich": "poor",
             "deep": "shallow", "before": "after"}
SPANISH = {"dog": "perro", "water": "agua", "house": "casa", "red": "rojo", "book": "libro", "milk": "leche", "night": "noche",
           "sun": "sol", "bread": "pan", "school": "escuela", "cat": "gato", "fish": "pescado|pez", "green": "verde",
           "friend": "amigo", "door": "puerta"}


def questions():
    out = [(f"What is the capital of {c}?", a) for c, a in CAPITALS.items()]
    out += [(f"What is the opposite of {w}?", a) for w, a in OPPOSITES.items()]
    out += [(f"What is the Spanish word for {w}?", a) for w, a in SPANISH.items()]
    out += [(f"What is {a} + {b}?", str(a + b)) for a, b in zip(range(13, 73, 4), range(48, 18, -2))]
    return [{"source_id": f"retention-{i}", "messages": [SYSTEM, {"role": "user", "content": q}], "answer": a}
            for i, (q, a) in enumerate(out)]


def right(row, answer):
    return bool(re.search(rf"\b(?:{row['answer']})\b", answer, re.I))


def score(rows, answers, before=None):
    out = {"retained": sum(right(r, a) for r, a in zip(rows, answers, strict=True)) / len(rows)}
    if before:
        out["same_words"] = sum(a == b for a, b in zip(answers, before, strict=True)) / len(rows)
    return out
