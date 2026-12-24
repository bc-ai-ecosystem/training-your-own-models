#!/usr/bin/env python3
"""Print the whole book to docs/downloads/training-your-own-models.pdf with Chromium.

    python tools/pdf.py [--chromium PATH] [--out FILE]

Run it before tools/build.py, which hashes the downloads. Two passes: the first finds
the page each chapter starts on, the second prints those numbers in the contents.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import tempfile
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter

import book
import build

CSS = """
@page{size:7in 9in;margin:.72in .7in .78in}
*{box-sizing:border-box}html{font:10.2pt/1.5 Georgia,'Liberation Serif',serif;color:#181918}body{margin:0;overflow-wrap:anywhere}
h1,h2,h3,h4,th,.sans{font-family:Arial,'Liberation Sans',sans-serif;line-height:1.2;break-after:avoid}
h1{font-size:23pt;letter-spacing:-.5pt;margin:0 0 18pt}h2{font-size:14.5pt;margin:20pt 0 6pt}h3{font-size:11.5pt;margin:14pt 0 4pt}h4{font-size:10.2pt;margin:12pt 0 3pt}
p{margin:0 0 7pt;orphans:3;widows:3}li{margin-bottom:3pt}ul,ol{padding-left:17pt;margin:0 0 8pt}a{color:#174daf;text-decoration:none}
.page{break-before:page}.eyebrow{font:700 7.5pt Arial,'Liberation Sans',sans-serif;letter-spacing:.8pt;text-transform:uppercase;color:#174daf;margin:0 0 7pt}
pre{font:7.6pt/1.45 'Liberation Mono',Menlo,monospace;background:#f3f1ea;padding:7pt 9pt;white-space:pre-wrap;overflow-wrap:anywhere;margin:0 0 9pt}code{font:.84em 'Liberation Mono',Menlo,monospace;overflow-wrap:anywhere}pre code{font:inherit}
table{border-collapse:collapse;width:100%;font:8pt/1.4 Arial,'Liberation Sans',sans-serif;margin:4pt 0 11pt}thead{display:table-header-group}tr{break-inside:avoid}th,td{text-align:left;vertical-align:top;padding:4pt 6pt 4pt 0;border-bottom:.5pt solid #cfccc1;overflow-wrap:anywhere}
img,svg{max-width:100%;max-height:6.6in;height:auto;display:block;margin:7pt auto;break-inside:avoid}figure{margin:9pt 0;break-inside:avoid}figcaption{font-size:8.5pt;color:#61645f}
.box,.lab-note{margin:11pt 0;padding:8pt 12pt;border-left:3pt solid #174daf;background:#f8f6ef;break-inside:avoid}blockquote{margin:11pt 0;padding:0 12pt;border-left:1.5pt solid #cfccc1}.box p:last-child{margin:0}
.box-try-it{border-left-color:#ef5427;break-inside:auto}.box-run-receipt{border-left-color:#0f8f7a}
.toc{font:9pt/1.35 Arial,'Liberation Sans',sans-serif}.toc h2{font-size:9.5pt;margin:10pt 0 3pt}.toc .toc-title{font-size:14.5pt;margin-top:20pt}.toc a{display:flex;color:#181918;padding:1.6pt 0}.toc a b{width:22pt;color:#174daf;flex:none}.toc a i{margin-left:auto;font-style:normal;padding-left:10pt}
"""
BROWSER = "https://bc-ai-ecosystem.github.io/training-your-own-models/"


def document(pages: list[book.Page], homes: dict[str, str], numbers: dict[str, int]) -> str:
    def image(name: str) -> str:
        return (build.DOCS / name).as_uri()

    parts = [f'<section><p class="eyebrow">{build.EDITION}</p><h1>{html.escape(build.TITLE)}</h1><p>Vibe Authored by Dr.Puma</p>'
             f'<p>The web edition has browser labs, search and the learning curve of every measured run: <a href="{BROWSER}">{BROWSER}</a></p></section>',
             '<section class="toc"><h2 class="toc-title">Contents</h2>']
    for name, members in build.grouped(pages):
        parts.append(f"<h2>{html.escape(name)}</h2>" + "".join(
            f'<a href="#pdf-{p.slug}"><b>{p.label}</b><span>{html.escape(p.title)}</span><i>{numbers.get(p.slug, "000")}</i></a>' for p in members))
    parts.append("</section>")
    for page in pages:
        soup = build.render_article(page, homes)
        listing = soup.find("a", id="book-contents")
        if listing:  # the PDF has its own contents, with page numbers
            for node in [listing, *listing.next_siblings]:
                node.extract()
        for link in soup.find_all("a", href=True):  # one document: every internal link is a plain fragment
            link["href"] = re.sub(r"^[a-z0-9-]+\.html#", "#", link["href"])
            if link["href"].startswith("../"):  # a download or a page that only the site has
                link["href"] = BROWSER + link["href"][3:]
        for picture in soup.find_all("img"):
            picture["src"] = image(picture["src"].removeprefix("../"))
            picture.attrs.pop("loading", None)
        for media in soup.find_all(["audio", "video"]):
            media.replace_with(BeautifulSoup("<p><em>Sound clip: play it in the web edition.</em></p>", "html.parser"))
        labs = "".join(f'<div class="lab-note"><p><b>Browser lab: {html.escape(lab["title"])}</b><br>{html.escape(lab["summary"])} '
                       f'<a href="{BROWSER}labs.html#{lab["id"]}">Open it in the web edition</a></p></div>' for lab in build.LABS if lab["chapter"] == page.slug)
        eyebrow = f"{page.part or ''} · {page.name}" if page.part else page.name
        parts.append(f'<section class="page" id="pdf-{page.slug}"><p class="eyebrow">{html.escape(eyebrow)}</p>{soup}{labs}</section>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(build.TITLE)}</title><style>{CSS}</style></head>'
            f'<body>{"".join(parts)}</body></html>')


def cover_html() -> str:
    """The cover bleeds off the page. Printed with the text, Chromium would shrink the whole book to fit it."""
    picture = (build.DOCS / "assets/cover.png").as_uri()
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Cover</title><style>@page{{size:7in 9in;margin:0}}body{{margin:0}}'
            f'img{{width:7in;height:8.99in;object-fit:cover;display:block}}</style></head><body><img src="{picture}" '
            f'alt="Cover: {html.escape(build.TITLE)}. Vibe Authored by Dr.Puma."></body></html>')


def chapter_pages(path: Path, pages: list[book.Page]) -> dict[str, int]:
    reader = PdfReader(path)
    named = reader.named_destinations
    found = {p.slug: named.get(f"pdf-{p.slug}") or named.get(f"/pdf-{p.slug}") for p in pages}
    missing = [slug for slug, target in found.items() if target is None]
    if missing:
        raise SystemExit(f"no page found in the PDF for: {', '.join(missing)}")
    return {slug: reader.get_destination_page_number(target) + 1 for slug, target in found.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chromium", default=os.environ.get("CHROMIUM"), help="browser binary; default is Playwright's own")
    parser.add_argument("--out", type=Path, default=build.DOCS / "downloads/training-your-own-models.pdf")
    args = parser.parse_args()
    pages = book.load_pages()
    homes = {anchor: page.slug for page in pages for anchor in page.anchors}
    footer = ('<div style="width:100%;font:7pt Arial;color:#61645f;padding:0 .7in;display:flex;justify-content:space-between">'
              f'<span>{build.SHORT}</span><span class="pageNumber"></span></div>')
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as play:
        source, draft = Path(folder, "book.html"), Path(folder, "book.pdf")
        browser = play.chromium.launch(executable_path=args.chromium)
        tab = browser.new_page(viewport={"width": 537, "height": 720})  # the text width: 7in less the side margins
        tab.emulate_media(media="print")
        numbers: dict[str, int] = {}
        for _ in range(2):
            source.write_text(document(pages, homes, numbers), encoding="utf-8")
            tab.goto(source.as_uri(), wait_until="load")
            wide = tab.evaluate("document.documentElement.scrollWidth <= 538 ? [] : [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().right > 539).map(e => e.textContent.trim().slice(0, 80))")
            if wide:  # Chromium would silently shrink every page to fit
                raise SystemExit("wider than the page: " + " | ".join(wide[:5]))
            tab.pdf(path=draft, prefer_css_page_size=True, print_background=True, outline=True, tagged=True,
                    display_header_footer=True, header_template="<span></span>", footer_template=footer)
            previous, numbers = numbers, chapter_pages(draft, pages)
        cover = Path(folder, "cover.pdf")
        source.write_text(cover_html(), encoding="utf-8")
        tab.goto(source.as_uri(), wait_until="load")
        tab.pdf(path=cover, prefer_css_page_size=True, print_background=True, tagged=True)
        browser.close()
        if previous != numbers:
            raise SystemExit("chapter pages moved between passes; the contents would be wrong")
        writer = PdfWriter(clone_from=draft)
        writer.insert_page(PdfReader(cover).pages[0], 0)  # unnumbered: printed page 1 follows it
        writer.set_page_label(0, 0, prefix="Cover")
        writer.set_page_label(1, len(writer.pages) - 1, style="/D", start=1)
        writer.add_metadata({"/Title": build.TITLE, "/Author": "Dr.Puma", "/Subject": build.EDITION, "/CreationDate": "D:20261224000000Z", "/ModDate": "D:20261224000000Z"})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        writer.write(args.out)
    print(f"{args.out}: {len(writer.pages)} pages")


if __name__ == "__main__":
    main()
