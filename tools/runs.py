"""Pages for measured runs, rendered from evidence/receipts and evidence/curves."""
from __future__ import annotations

import html
import json

import book


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def runs_index(receipts: dict[str, dict], pages: list[book.Page]) -> str:
    cards = ""
    for page in pages:
        for r in (r for r in receipts.values() if r["page"] == page.slug):
            cards += (f'<a class="run-card" href="runs/{r["id"]}.html"><small>{esc(page.name.capitalize())}</small>'
                      f'<h2>{esc(r["title"])}</h2><p>{esc(r["result"])}</p></a>')
    return ('<main class="narrow section" id="main"><p class="eyebrow">Evidence</p><h1>What was actually run.</h1>'
            f'<p class="lede">One receipt per project: command, hardware, time, memory, curve, and a failure worth learning from.</p>{cards}</main>')


def run_page(r: dict, pages: list[book.Page]) -> str:
    page = next(p for p in pages if p.slug == r["page"])
    rows = "".join(f'<tr><td>{esc(m["label"])}</td><td>{esc(book.format_metric(m))}</td><td>{esc(m.get("split", ""))}</td></tr>' for m in r["metrics"])
    curve = f'<section>{curve_svg(json.loads((book.CURVES / (r["curve"] + ".json")).read_text()))}</section>' if r.get("curve") else ""
    failure = "".join(f"<p>{esc(r['failure'][k])}</p>" for k in ("what", "observed", "lesson")) if r.get("failure") else ""
    limits = "".join(f"<li>{esc(x)}</li>" for x in r.get("limits", []))
    software = "".join(f"<li>{esc(k)} {esc(v)}</li>" for k, v in r.get("software", {}).items())
    hardware = "".join(f"<li>{esc(k)}: {esc(v)}</li>" for k, v in {**r.get("hardware", {}), **r.get("budget", {})}.items())
    return (f'<main class="narrow section run" id="main"><p class="eyebrow">Run receipt · {esc(r["date"])}</p><h1>{esc(r["title"])}</h1>'
            f'<p class="lede">{esc(r["result"])}</p><p><a href="../chapters/{page.slug}.html">Read {esc(page.name)} →</a></p>{curve}'
            f'<h2>Measured</h2><div class="table-scroll" tabindex="0" role="region" aria-label="Measured values"><table><thead><tr><th>Value</th>'
            f'<th>Result</th><th>On</th></tr></thead><tbody>{rows}</tbody></table></div><h2>Reproduce it</h2><pre><code>{esc(r["command"])}</code></pre>'
            f'<h2>What went wrong</h2>{failure}<h2>Limits</h2><ul>{limits}</ul><details><summary>Hardware, budget and software</summary>'
            f'<ul>{hardware}</ul><ul>{software}</ul></details></main>')


def curve_svg(curve: dict) -> str:
    return f'<p class="muted">Curve: {esc(curve.get("title", ""))}</p>'
