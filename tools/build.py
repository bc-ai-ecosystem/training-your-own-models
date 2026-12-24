#!/usr/bin/env python3
"""Build the static web edition into docs/ from source/, evidence/ and companion/.

Everything under docs/ except docs/assets/ (hand-written) and docs/downloads/edition-1/
(archived bytes) is generated. Run `python tools/build.py`, then `python tools/check.py`.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path

from bs4 import BeautifulSoup

import book
from labs import LABS, labs_page, mount
from runs import run_page, runs_index

ROOT = book.ROOT
DOCS = ROOT / "docs"
PUBLIC = "https://bc-ai-ecosystem.github.io/training-your-own-models/"
REPO = "https://github.com/bc-ai-ecosystem/training-your-own-models"
TITLE = "Training Your Own Models on One 24 GB GPU"
SHORT = "Training Your Own Models"
EDITION = "Second edition"
ZIP_TIME = (2026, 12, 24, 0, 0, 0)  # fixed so an unchanged companion gives unchanged bytes


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


@lru_cache
def pandoc() -> str:
    found = shutil.which("pandoc")
    if found:
        return found
    import pypandoc
    return pypandoc.get_pandoc_path()


def to_html(markdown: str) -> str:
    return subprocess.run([pandoc(), "--from=gfm", "--to=html5", "--syntax-highlighting=none"],
                          input=markdown, capture_output=True, text=True, check=True).stdout


def description(pages: list[book.Page]) -> str:
    chapters = sum(p.kind == "chapter" for p in pages)
    return (f"A principles-first, project-led handbook by Dr.Puma: {chapters} chapters, measured runs on one "
            "24 GB GPU, interactive labs and a tested companion. Start small. Understand every training step.")


def shell(title: str, body: str, rel: str, desc: str, base: str = "", scripts: tuple[str, ...] = ()) -> str:
    url = PUBLIC + ("" if rel == "index.html" else rel)
    full = TITLE if rel == "index.html" else f"{title} · {SHORT}"
    image = PUBLIC + "assets/social-preview.jpg"
    metas = [("name", "description", desc), ("property", "og:type", "website"), ("property", "og:site_name", SHORT),
             ("property", "og:title", full), ("property", "og:description", desc), ("property", "og:url", url),
             ("property", "og:image", image), ("property", "og:image:type", "image/jpeg"),
             ("property", "og:image:width", "1280"), ("property", "og:image:height", "640"),
             ("property", "og:image:alt", f"{SHORT}. On One 24 GB GPU. Vibe Authored by Dr.Puma."),
             ("name", "twitter:card", "summary_large_image"), ("name", "twitter:title", full),
             ("name", "twitter:description", desc), ("name", "twitter:image", image)]
    tags = "".join(f'<meta {kind}="{name}" content="{esc(value)}">' for kind, name, value in metas)
    links = "".join(f'<a href="{base}{href}">{label}</a>' for href, label in
                    [("chapters/start.html", "Read"), ("labs.html", "Labs"), ("runs.html", "Runs"),
                     ("search.html", "Search"), ("downloads.html", "Downloads")])
    extra = "".join(f'<script src="{base}assets/{name}" defer></script>' for name in ("site.js", *scripts))
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#f6f3eb">'
            f'<title>{esc(full)}</title><link rel="canonical" href="{url}">{tags}'
            f'<link rel="icon" href="{base}assets/favicon.svg" type="image/svg+xml">'
            f'<link rel="stylesheet" href="{base}assets/style.css"></head><body>'
            f'<a class="skip" href="#main">Skip to content</a><header class="topbar"><a class="brand" href="{base}index.html">'
            f'<span class="brand-mark" aria-hidden="true">→</span><span>Training Your<br>Own Models</span></a>'
            f'<nav aria-label="Main navigation">{links}</nav></header>{body}'
            f'<footer class="footer"><div><strong>{SHORT}</strong><br>Vibe Authored by Dr.Puma · {EDITION}</div>'
            f'<div><a href="{base}chapters/glossary.html">Glossary</a><a href="{base}chapters/works-cited.html">References</a>'
            f'<a href="{REPO}">GitHub →</a></div></footer>{extra}</body></html>\n')


def grouped(pages: list[book.Page]) -> list[tuple[str, list[book.Page]]]:
    names = {"front": "Start", "appendix": "Appendices", "reference": "Reference"}
    groups: list[tuple[str, list[book.Page]]] = []
    for page in pages:
        name = page.part or names[page.kind]
        if not groups or groups[-1][0] != name:
            groups.append((name, []))
        groups[-1][1].append(page)
    return groups


def nav(pages: list[book.Page], current: str) -> str:
    out = ['<nav aria-label="Book contents"><label class="nav-filter">Find a chapter<input type="search" '
           'class="chapter-filter" placeholder="Filter titles" aria-label="Filter chapter titles"></label>']
    for name, members in grouped(pages):
        out.append(f'<p class="nav-part">{esc(name)}</p>')
        for page in members:
            here = ' aria-current="page"' if page.slug == current else ""
            out.append(f'<a class="chapter-link" href="{page.slug}.html"{here}><span>{page.label or "→"}</span>{esc(page.title)}</a>')
    return "".join(out) + "</nav>"


def render_article(page: book.Page, homes: dict[str, str]) -> BeautifulSoup:
    soup = BeautifulSoup(to_html(page.text), "html.parser")
    for anchor in soup.find_all("a", id=True):  # explicit anchors are authoritative
        if anchor.parent.name == "p" and not anchor.parent.get_text(strip=True):
            anchor.parent.unwrap()
    for heading in soup.find_all(re.compile("^h[1-6]$")):
        heading.attrs.pop("id", None)
    for link in soup.find_all("a", href=True):
        if link["href"].startswith("#"):
            target = link["href"][1:]
            link["href"] = ("" if homes[target] == page.slug else homes[target] + ".html") + "#" + target
    for image in soup.find_all("img"):
        image["src"], image["loading"] = "../" + image["src"], "lazy"
    for media in soup.find_all(["audio", "source"], src=True):
        media["src"] = "../" + media["src"]
    for table in soup.find_all("table"):
        table.wrap(soup.new_tag("div", attrs={"class": "table-scroll", "tabindex": "0", "role": "region", "aria-label": "Scrollable table"}))
    for quote in soup.find_all("blockquote"):
        lead = quote.find("strong")
        text = lead.get_text(strip=True).lower() if lead else ""
        kind = next((k for k in ("run receipt", "principle", "try it", "checkpoint") if text.startswith(k)), None)
        if kind:
            quote["class"] = ["box", "box-" + kind.replace(" ", "-")]
    return soup


def search_entries(page: book.Page, soup: BeautifulSoup) -> list[dict]:
    entries = []
    for heading in soup.find_all(re.compile("^h[12]$")):
        previous = heading.find_previous("a", id=True)
        title = heading.get_text(" ", strip=True)
        bits = [title]
        for node in heading.next_siblings:
            if getattr(node, "name", None) in ("h1", "h2"):
                break
            bits.append(node.get_text(" ", strip=True) if hasattr(node, "get_text") else str(node).strip())
        entries.append({"title": title, "chapter": page.heading,
                        "url": f"chapters/{page.slug}.html#{previous['id'] if previous else page.anchor}",
                        "text": " ".join(b for b in bits if b)})
    return entries


def chapter_html(pages: list[book.Page], index: int, soup: BeautifulSoup, desc: str, runs: list[dict]) -> str:
    page = pages[index]
    toc = [(a["id"], h.get_text(" ", strip=True)) for a in soup.find_all("a", id=True)
           if (h := a.find_next_sibling()) and h.name == "h2"]
    chapters = sum(p.kind == "chapter" for p in pages)
    label = {"chapter": f"{esc(page.part)} · Chapter {page.label} / {chapters}", "front": "Before you begin",
             "appendix": f"Appendix {page.label}", "reference": "Reference"}[page.kind]
    labs = [lab for lab in LABS if lab["chapter"] == page.slug]
    aside = "".join(f'<section class="lab lab-inline" id="lab-{lab["id"]}"><p class="eyebrow">Browser lab</p><h2>{esc(lab["title"])}</h2>'
                    f'<p>{esc(lab["summary"])}</p>{mount(lab)}</section>' for lab in labs)
    aside += "".join(f'<aside class="callout"><span class="eyebrow">Run receipt</span><h2>{esc(r["title"])}</h2>'
                     f'<p>{esc(r["result"])}</p><a href="../runs/{r["id"]}.html">See the curve and the full record →</a></aside>' for r in runs)
    if page.slug == "glossary":
        soup.find("h1").insert_after(BeautifulSoup(
            '<label class="glossary-filter">Find a term<input id="glossary-filter" type="search" placeholder="Try gradient, '
            'LoRA, or tensor"></label><p id="glossary-count" class="muted" aria-live="polite"></p>', "html.parser"))
    before, after = (pages[index - 1] if index else None), (pages[index + 1] if index + 1 < len(pages) else None)
    pager = ('<nav class="pager" aria-label="Adjacent chapters">'
             + (f'<a href="{before.slug}.html"><small>← Previous</small>{esc(before.heading)}</a>' if before
                else '<a href="../index.html"><small>← Home</small>Back to the cover</a>')
             + (f'<a href="{after.slug}.html"><small>Next →</small>{esc(after.heading)}</a>' if after
                else '<a href="../downloads.html"><small>Keep learning →</small>Get the companion</a>') + "</nav>")
    minutes = max(1, round(len(page.text.split()) / 220))
    body = (f'<div class="reader"><aside class="sidebar">{nav(pages, page.slug)}</aside><main class="prose" id="main">'
            f'<details class="mobile-toc"><summary>Browse the book</summary>{nav(pages, page.slug)}</details>'
            f'<div class="chapter-meta"><span class="eyebrow">{label}</span><span>{minutes} min read</span></div>'
            f'<article class="manuscript">{soup}</article>{aside}{pager}</main><aside class="on-page"><h2>On this page</h2>'
            + "".join(f'<a href="#{a}">{esc(t)}</a>' for a, t in toc) + "</aside></div>")
    return shell(page.heading, body, f"chapters/{page.slug}.html", desc, "../", ("lab-math.js", "labs.js") if labs else ())


def redirect_html(target: str, title: str, moved: dict[str, str]) -> str:
    """An edition 1 URL: keep deep links working by sending each old anchor to its new page."""
    table = json.dumps(moved, separators=(",", ":"), sort_keys=True)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">'
            f'<title>Moved: {esc(title)}</title><link rel="canonical" href="{PUBLIC}chapters/{target}">'
            f'<script>const m={table},a=location.hash.slice(1);location.replace(m[a]?m[a]+".html#"+a:"{target}");</script>'
            f'<noscript><meta http-equiv="refresh" content="0;url={target}"></noscript></head><body><h1>This chapter moved</h1>'
            f'<p>The second edition renumbered the book. <a href="{target}">{esc(title)}</a></p></body></html>\n')


def index_html(pages: list[book.Page], receipts: dict, desc: str) -> str:
    chapters = [p for p in pages if p.kind == "chapter"]
    parts = "".join(
        f'<section class="part"><h3>{esc(name)}</h3>' + "".join(
            f'<a class="chapter-card" href="chapters/{p.slug}.html"><span class="number">{p.label}</span>'
            f'<h4>{esc(p.title)}</h4><span aria-hidden="true">→</span></a>' for p in members) + "</section>"
        for name, members in grouped(pages) if members[0].kind in ("chapter", "appendix"))
    features = "".join(f'<a class="feature" href="labs.html#{lab["id"]}"><span>Browser lab</span><h3>{esc(lab["title"])}</h3>'
                       f'<p>{esc(lab["summary"])}</p><b>Open the lab →</b></a>' for lab in LABS if lab.get("featured"))
    stats = "".join(f"<div><strong>{n}</strong><span>{label}</span></div>" for n, label in
                    [(len(chapters), "chapters in one path"), (len(receipts), "measured runs with receipts"),
                     (len(LABS), "browser labs"), (24, "GB of GPU memory, on one card")])
    body = (f'<main id="main"><section class="hero wrap"><div><p class="eyebrow">{EDITION} · Principles first, one project at a time</p>'
            f'<h1>Training<br>Your Own<br><em>Models.</em></h1><p class="hero-subtitle">On One 24 GB GPU</p>'
            f'<p class="lede">Start with three parameters. Learn what changes, why it changes, and how to know whether it worked.</p>'
            f'<p class="author">Vibe Authored by Dr.Puma</p><div class="actions"><a class="button" href="chapters/start.html">Start reading '
            f'<span>→</span></a><a class="text-link" href="labs.html">Try a browser lab →</a></div></div><figure class="cover">'
            f'<img src="assets/cover.png" width="1104" height="1424" alt="Training Your Own Models book cover with orange data becoming '
            f'blue model surfaces. Vibe Authored by Dr.Puma."></figure></section><section class="stats wrap" aria-label="Inside the book">'
            f'{stats}</section><section class="section wrap"><div class="section-heading"><div><p class="eyebrow">Change one thing. Look at the '
            f'result.</p><h2>Build the understanding<br>before the bigger model.</h2></div><p>Each lab runs in your browser and isolates one '
            f'principle from the book. Nothing is uploaded.</p></div><div class="feature-grid">{features}</div></section>'
            f'<section class="section contents wrap" id="contents"><div class="section-heading"><div><p class="eyebrow">The complete book</p>'
            f'<h2>One idea, then the project that needs it.</h2></div><p>New to neural networks? Begin with <a href="chapters/start.html">the '
            f'reading guide</a>, then work through the parts in order.</p></div><div class="part-grid">{parts}</div><div class="reference-row">'
            f'<a href="chapters/glossary.html">Glossary A–Z →</a><a href="chapters/works-cited.html">Works cited →</a><a href="search.html">'
            f'Search the full book →</a></div></section><section class="evidence wrap"><div><p class="eyebrow">Read the evidence</p><h2>Measured '
            f'runs, with receipts.</h2></div><div><p>A run has a receipt: the command, the hardware, time, peak memory, the learning curve, '
            f'and one thing that went wrong. What was not run is listed too.</p><p><a href="runs.html">Browse the runs →</a></p></div></section></main>')
    return shell(TITLE, body, "index.html", desc)


def zip_companion() -> None:
    target = DOCS / "downloads/training-models-companion.zip"
    skip = {"__pycache__", "runs", ".venv", ".pytest_cache"}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted((ROOT / "companion").rglob("*")):
            relative = path.relative_to(ROOT / "companion")
            if path.is_file() and not skip.intersection(relative.parts):
                info = zipfile.ZipInfo(f"training-models-companion/{relative.as_posix()}", ZIP_TIME)
                info.external_attr = (0o755 if path.suffix == ".sh" else 0o644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())


DOWNLOADS = [
    ("training-your-own-models.pdf", "The book, PDF", "Second edition, for reading offline and printing."),
    ("training-your-own-models.md", "The book, Markdown", "The complete manuscript as one editable file."),
    ("training-models-companion.zip", "The companion", "Every project, its tests and its templates. Run these files, not snippets copied from a page."),
]
ARCHIVE = [
    ("edition-1/training-your-own-models.pdf", "First edition, PDF", "2 October 2026. 40 chapters, 247 pages."),
    ("edition-1/training-your-own-models.md", "First edition, Markdown", "The first edition as published."),
    ("edition-1/training-models-companion.zip", "First edition companion", "The original 57 scripts, unchanged."),
    ("edition-1/ai-3d-physics-solver.pdf", "October fluid chapter, PDF", "The first draft of the fluid chapter, 12 October 2026."),
    ("edition-1/ai-3d-physics-solver.md", "October fluid chapter, Markdown", "The same chapter as text."),
    ("rheon-physics-companion.zip", "October fluid experiment", "Code, trained weights and receipts. Needs Rust and Rheon. The fluid chapter reads it."),
]


def downloads_html(desc: str) -> str:
    def cards(items: list[tuple[str, str, str]]) -> str:
        return '<div class="download-list">' + "".join(
            f'<a href="downloads/{name}" download><div><h2>{title} ↓</h2><p>{text}</p></div>'
            f'<span>{(DOCS / "downloads" / name).stat().st_size / 2**20:.1f} MB</span></a>' for name, title, text in items) + "</div>"

    items = [item for item in DOWNLOADS + ARCHIVE if (DOCS / "downloads" / item[0]).exists()]
    sums = {name: {"bytes": (DOCS / "downloads" / name).stat().st_size,
                   "sha256": hashlib.sha256((DOCS / "downloads" / name).read_bytes()).hexdigest()} for name, _, _ in items}
    (DOCS / "downloads/checksums.json").write_text(json.dumps(sums, indent=2) + "\n")
    hashes = "".join(f'<h3>{esc(n)}</h3><code class="hash">{v["sha256"]}</code>' for n, v in sums.items())
    body = ('<main class="narrow section" id="main"><p class="eyebrow">Keep a copy</p><h1>Read. Inspect. Reproduce.</h1>'
            + cards([i for i in DOWNLOADS if i in items]) + '<div class="callout"><h2>Before you run a project</h2><p>Read the companion README and '
            '<a href="chapters/workspace.html">set up the workspace</a>. What was run, and on what, is in the '
            '<a href="chapters/verification.html">verification record</a>.</p></div><h2>The first edition</h2>'
            + cards([i for i in ARCHIVE if i in items]) + f'<details><summary>Verify download integrity</summary>{hashes}</details></main>')
    return shell("Downloads", body, "downloads.html", desc)


def build() -> dict:
    pages, receipts = book.load_pages(), book.load_receipts()
    issues = book.problems(pages)
    if issues:
        raise SystemExit("Source problems:\n" + "\n".join(issues))
    desc = description(pages)
    homes = {anchor: page.slug for page in pages for anchor in page.anchors}
    for folder in ("chapters", "runs"):
        shutil.rmtree(DOCS / folder, ignore_errors=True)
        (DOCS / folder).mkdir()

    search: list[dict] = []
    for i, page in enumerate(pages):
        soup = render_article(page, homes)
        search += search_entries(page, soup)
        runs = [r for r in receipts.values() if r["page"] == page.slug]
        (DOCS / f"chapters/{page.slug}.html").write_text(chapter_html(pages, i, soup, desc, runs))
    for old, entry in json.loads((ROOT / "source/edition-1-anchors.json").read_text()).items():
        target = DOCS / f"chapters/{old}.html"
        if not target.exists():
            home = homes[entry["anchor"]]
            target.write_text(redirect_html(f"{home}.html", entry["title"], {a: homes[a] for a in entry["anchors"]}))

    (DOCS / "index.html").write_text(index_html(pages, receipts, desc))
    (DOCS / "labs.html").write_text(shell("Browser labs", labs_page(pages), "labs.html", desc, scripts=("lab-math.js", "labs.js")))
    (DOCS / "runs.html").write_text(shell("Measured runs", runs_index(receipts, pages), "runs.html", desc))
    for receipt in receipts.values():
        (DOCS / f"runs/{receipt['id']}.html").write_text(
            shell(receipt["title"], run_page(receipt, pages), f"runs/{receipt['id']}.html", desc, "../", ("runs.js",)))
    (DOCS / "downloads/training-your-own-models.md").write_text(book.manuscript(pages))
    zip_companion()
    (DOCS / "downloads.html").write_text(downloads_html(desc))
    (DOCS / "search.html").write_text(shell("Search the book", (
        '<main class="narrow section" id="main"><p class="eyebrow">Across the whole book</p><h1>Find an idea.</h1><label class="search-label" '
        'for="book-search">Search the full book</label><input id="book-search" type="search" placeholder="Try loss masking, embeddings, or memory" '
        'autocomplete="off"><p class="muted">Search matches all the words you enter. Everything runs in your browser.</p><p id="search-status" '
        'aria-live="polite"></p><div id="search-results"></div></main><script src="assets/search-index.js"></script>'), "search.html", desc))
    (DOCS / "assets/search-index.js").write_text("window.BOOK_SEARCH=" + json.dumps(search, ensure_ascii=False) + ";\n")
    (DOCS / "404.html").write_text(shell("Page not found", (
        f'<main class="narrow section" id="main"><h1>This page is not in the book.</h1><p><a href="{PUBLIC}">Return to the cover</a> or '
        f'<a href="{PUBLIC}search.html">search the book</a>.</p></main>'), "404.html", desc, PUBLIC))
    (DOCS / ".nojekyll").touch()
    listed = [p for p in sorted(DOCS.rglob("*.html")) if p.name != "404.html" and 'name="robots"' not in p.read_text()]
    (DOCS / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                                      + "".join(f"<url><loc>{PUBLIC}{p.relative_to(DOCS).as_posix()}</loc></url>" for p in listed) + "</urlset>\n")
    return {"pages": len(pages), "chapters": sum(p.kind == "chapter" for p in pages), "receipts": len(receipts),
            "labs": len(LABS), "words": sum(len(p.text.split()) for p in pages), "search_sections": len(search)}


if __name__ == "__main__":
    print(json.dumps(build()))
