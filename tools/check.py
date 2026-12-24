"""Check the built site and the evidence. Run after tools/build.py; exits nonzero on any problem."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

import book

DOCS = book.ROOT / "docs"
REQUIRED = {"id", "title", "page", "date", "question", "command", "result", "metrics", "hardware", "software", "budget", "seeds", "limits"}
PRIVATE = re.compile(r"/home/\w+|/media/\w+|gh[pousr]_\w{20}|github_pat_|sk-(?:proj|ant)-|hf_\w{20}")


def check_receipts(errors: list[str]) -> None:
    slugs = {p["slug"] for p in book.load_config()["pages"]}
    for name, receipt in book.load_receipts().items():
        missing = REQUIRED - receipt.keys()
        if missing:
            errors.append(f"receipt {name}: missing {sorted(missing)}")
            continue
        if receipt["page"] not in slugs:
            errors.append(f"receipt {name}: unknown page {receipt['page']}")
        for metric in receipt["metrics"]:
            if not {"key", "label", "value"} <= metric.keys():
                errors.append(f"receipt {name}: metric needs key, label and value")
        if receipt.get("curve") and not (book.CURVES / f"{receipt['curve']}.json").exists():
            errors.append(f"receipt {name}: curve {receipt['curve']} not found")
        script = re.search(r"(examples/\S+\.(?:py|sh))", receipt["command"])
        if not script or not (book.ROOT / "companion" / script[1]).exists():
            errors.append(f"receipt {name}: command must name a script that exists in companion/")


def check_html(errors: list[str]) -> int:
    parsed = {p.resolve(): BeautifulSoup(p.read_text(), "html.parser") for p in DOCS.rglob("*.html")}
    ids = {p: [t["id"] for t in s.select("[id]")] for p, s in parsed.items()}
    links = 0
    for path, soup in parsed.items():
        name = path.relative_to(DOCS.resolve())
        if len(ids[path]) != len(set(ids[path])):
            errors.append(f"{name}: duplicate ids")
        if len(soup.select("h1")) != 1:
            errors.append(f"{name}: needs exactly one h1")
        levels = [int(h.name[1]) for h in soup.select("main h1, main h2, main h3, main h4")]
        if any(b - a > 1 for a, b in zip(levels, levels[1:])):
            errors.append(f"{name}: skips a heading level")
        errors += [f"{name}: image without alt text" for i in soup.select("img") if not i.get("alt")]
        for tag in soup.select("[href],[src]"):
            url = urlsplit(tag.get("href", tag.get("src")))
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            links += 1
            if not target.exists():
                errors.append(f"{name}: missing {url.path}")
            elif url.fragment and target.suffix == ".html" and url.fragment not in ids[target]:
                errors.append(f"{name}: missing anchor {url.path}#{url.fragment}")
    return links


def check_private(errors: list[str]) -> None:
    folders = [DOCS, book.ROOT / "source", book.ROOT / "evidence", book.ROOT / "companion", book.ROOT / "tools"]
    for path in (p for folder in folders for p in folder.rglob("*")):
        if path.suffix in {".html", ".md", ".json", ".js", ".py", ".txt", ".sh", ".csv"} and "edition-1" not in path.parts and path.name != "check.py":
            if found := PRIVATE.search(path.read_text(errors="replace")):
                errors.append(f"{path.relative_to(book.ROOT)}: private marker {found[0]!r}")


def main() -> None:
    errors: list[str] = book.problems(book.load_pages())
    check_receipts(errors)
    links = check_html(errors)
    check_private(errors)
    manifest = json.loads((book.ROOT / "source/edition-1-downloads.json").read_text())
    for name, digest in manifest.items():
        if not (DOCS / "downloads/edition-1" / name).stat().st_size:
            errors.append(f"edition 1 archive is empty: {name}")
        if hashlib.sha256((DOCS / "downloads/edition-1" / name).read_bytes()).hexdigest() != digest:
            errors.append(f"edition 1 archive changed: {name}")
    with zipfile.ZipFile(DOCS / "downloads/training-models-companion.zip") as archive:
        if archive.testzip():
            errors.append("companion zip is corrupt")
    print(json.dumps({"links_checked": links, "errors": errors}, indent=1))
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
