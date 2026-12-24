"""Assemble the book: ordered chapter files + receipts -> pages and one Markdown manuscript.

source/book.json owns the order. Chapter numbers are derived from it, so prose never
writes a number: it uses the macros below, which are expanded here.

  {{contents}}            linked table of contents
  {{runs}}                every receipt as a table, then the chapters that have none
  {{answers}}             source/answers/<slug>.md for every page, in book order
  {{ch:slug}} {{Ch:slug}} "chapter 12" / "Chapter 12" (or appendix/title), linked
  {{title:slug}}          linked title
  {{receipt:id}}          the summary block of evidence/receipts/<id>.json
  {{m:id:key}}            one measured value from a receipt, with its unit
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "source/chapters"
RECEIPTS = ROOT / "evidence/receipts"
CURVES = ROOT / "evidence/curves"
ANCHOR = re.compile(r'<a id="([^"]+)"></a>')
FIRST = re.compile(r'\A<a id="([^"]+)"></a>\n# ([^\n]+)\n')
MACRO = re.compile(r"\{\{([^{}\n]+)\}\}")
FENCE = re.compile(r"(^```.*?^```[^\n]*$)", re.M | re.S)


class BookError(Exception):
    pass


@dataclass
class Page:
    slug: str
    kind: str  # front, chapter, appendix, reference
    anchor: str
    title: str
    text: str
    part: str = ""
    label: str = ""  # "12", "A", or ""
    anchors: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        """How prose refers to this page."""
        return {"chapter": f"chapter {self.label}", "appendix": f"appendix {self.label}"}.get(self.kind, self.title)

    @property
    def heading(self) -> str:
        return {"chapter": f"{self.label}  {self.title}",
                "appendix": f"Appendix {self.label}  {self.title}"}.get(self.kind, self.title)


def load_config() -> dict:
    return json.loads((ROOT / "source/book.json").read_text())


def load_receipts() -> dict[str, dict]:
    found = {}
    for path in sorted(RECEIPTS.glob("*.json")):
        receipt = json.loads(path.read_text())
        if receipt.get("id") != path.stem:
            raise BookError(f"{path.name}: id must match the file name")
        found[path.stem] = receipt
    return found


def format_metric(metric: dict) -> str:
    value, digits = metric["value"], metric.get("digits")
    if isinstance(value, float) or digits is not None:
        text = f"{value:,.{3 if digits is None else digits}f}"
    else:
        text = f"{value:,}" if isinstance(value, int) else str(value)
    unit = metric.get("unit", "")
    return text + ("" if not unit else unit if unit == "%" else " " + unit)


def duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.3g} s"
    return f"{seconds / 60:.1f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def receipt_block(r: dict) -> str:
    """A receipt as portable Markdown, so the manuscript and the PDF carry the evidence too."""
    budget = r.get("budget", {})
    facts = [f"Run {r['date']}"]
    if r.get("hardware", {}).get("device"):
        facts.append(r["hardware"]["device"])
    if "wall_s" in budget:
        facts.append(duration(budget["wall_s"]))
    if "peak_vram_mib" in budget:
        facts.append(f"peak {budget['peak_vram_mib']:,.0f} MiB of GPU memory allocated")
    lines = [f"> **Run receipt: {r['title']}.** {r['result']}", ">", "> | Measured | Value | On |", "> |---|---|---|"]
    lines += [f"> | {m['label']} | {format_metric(m)} | {m.get('split', '')} |" for m in r["metrics"] if not m.get("detail")]
    lines += [">", f"> {' · '.join(facts)}. Command: `{r['command']}`"]
    if r.get("failure"):
        f = r["failure"]
        lines += [">", f"> **What went wrong.** {f['what']} {f['observed']} {f['lesson']}"]
    if r.get("limits"):
        lines += [">", f"> **Limits.** {' '.join(r['limits'])}"]
    return "\n".join(lines)


def load_pages() -> list[Page]:
    pages, chapter, appendix = [], 0, 0
    for entry in load_config()["pages"]:
        text = (CHAPTERS / f"{entry['slug']}.md").read_text()
        first = FIRST.match(text)
        if not first:
            raise BookError(f"{entry['slug']}.md must start with an anchor and a '# ' title")
        label = ""
        if entry["kind"] == "chapter":
            chapter += 1
            label = str(chapter)
        elif entry["kind"] == "appendix":
            label = "ABCDEFGHIJ"[appendix]
            appendix += 1
        pages.append(Page(entry["slug"], entry["kind"], first[1], first[2].strip(), text, entry.get("part", ""), label))
    _expand(pages, load_receipts())
    seen: dict[str, str] = {}
    for page in pages:
        page.anchors = ANCHOR.findall(page.text)
        for anchor in page.anchors:
            if anchor in seen:
                raise BookError(f"anchor {anchor!r} is in both {seen[anchor]} and {page.slug}")
            seen[anchor] = page.slug
    return pages


def contents(pages: list[Page]) -> str:
    lines, part = [], None
    for page in pages:
        group = page.part if page.kind == "chapter" else {"appendix": "Appendices", "reference": "Reference"}.get(page.kind, "Start")
        if group != part:
            lines.append(f"\n**{group}**\n")
            part = group
        lines.append(f"- [{page.heading}](#{page.anchor})")
    return "\n".join(lines).strip()


def runs_table(pages: list[Page], receipts: dict[str, dict]) -> str:
    """What was run and what was not, taken from the receipts so it cannot drift from them."""
    lines, without = ["| Run | Where it is used | Date | Machine | Time |", "|---|---|---|---|---|"], []
    for page in pages:
        mine = [r for r in receipts.values() if r["page"] == page.slug]
        for r in mine:
            seconds = r.get("budget", {}).get("wall_s")
            lines.append(f"| {r['title']} | [{page.name}](#{page.anchor}) | {r['date']} | {r.get('hardware', {}).get('device', '')} | "
                         f"{duration(seconds) if seconds is not None else ''} |")
        if page.kind == "chapter" and not mine:
            without.append(f"- [{page.heading}](#{page.anchor})")
    if without:
        lines += ["", "These chapters have no run behind them in this edition:", "", *without]
    return "\n".join(lines)


def _expand(pages: list[Page], receipts: dict[str, dict]) -> None:
    by_slug = {page.slug: page for page in pages}

    def replace(match: re.Match, where: str) -> str:
        name, _, rest = match[1].partition(":")
        try:
            if match[1] == "contents":
                return contents(pages)
            if match[1] == "runs":
                return runs_table(pages, receipts)
            if match[1] == "answers":
                files = [ROOT / f"source/answers/{page.slug}.md" for page in pages]
                return "\n\n".join(MACRO.sub(lambda m: replace(m, "answers"), f.read_text().strip()) for f in files if f.exists())
            if name in ("ch", "Ch"):
                text = by_slug[rest].name
                return f"[{text[0].upper() + text[1:] if name == 'Ch' else text}](#{by_slug[rest].anchor})"
            if name == "title":
                return f"[{by_slug[rest].title}](#{by_slug[rest].anchor})"
            if name == "receipt":
                return receipt_block(receipts[rest])
            if name == "m":
                receipt, _, key = rest.partition(":")
                return next(format_metric(m) for m in receipts[receipt]["metrics"] if m["key"] == key)
        except (KeyError, StopIteration):
            raise BookError(f"{where}: cannot resolve {match[0]}") from None
        raise BookError(f"{where}: unknown macro {match[0]}")

    for page in pages:
        parts = FENCE.split(page.text)  # code blocks may contain literal braces
        page.text = "".join(p if i % 2 else MACRO.sub(lambda m: replace(m, page.slug), p) for i, p in enumerate(parts))
        page.text = FIRST.sub(lambda m: f'<a id="{m[1]}"></a>\n# {page.heading}\n', page.text, count=1)


def manuscript(pages: list[Page]) -> str:
    return "\n".join(page.text.rstrip() + "\n" for page in pages)


def problems(pages: list[Page]) -> list[str]:
    """Contract checks on the source that do not need rendered HTML."""
    found, where = [], {a: p for p in pages for a in p.anchors}
    for page in pages:
        for target in re.findall(r"\]\(#([^)]+)\)", page.text):
            if target not in where:
                found.append(f"{page.slug}: link to missing anchor #{target}")
        for number in re.findall(r"(?<![\w\[-])[Cc]hapters? \d+(?!\d*\]\()", FENCE.sub("", page.text)):
            found.append(f"{page.slug}: hard-coded {number!r}; use {{{{ch:slug}}}}")
    old = json.loads((ROOT / "source/edition-1-anchors.json").read_text())
    for page_id, entry in old.items():
        found += [f"edition 1 anchor #{a} (page {page_id}) has no home" for a in entry["anchors"] if a not in where]
    return found


if __name__ == "__main__":
    import sys
    loaded = load_pages()
    chosen = set(sys.argv[1:])
    issues = [i for i in problems(loaded) if not chosen or i.split(":")[0] in chosen or i.startswith("edition 1")]
    print("\n".join(issues) or f"{len(loaded)} pages, no source problems")
    sys.exit(bool(issues))
