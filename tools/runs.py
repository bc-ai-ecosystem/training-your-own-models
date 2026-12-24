"""Pages for measured runs, rendered from evidence/receipts and evidence/curves."""
from __future__ import annotations

import html
import json
import math
import re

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


COLORS = ["#174daf", "#ef5427", "#0f8f7a", "#8a5bd1"]  # validated in this order for color blindness on the page background
SEED = re.compile(r"[ ,(\[-]*\bseed[ =:]*\d+[)\]]*", re.I)


def ticks(low: float, high: float, log: bool, count: int = 4) -> list[tuple[float, str]]:
    """Round values covering a range, with their labels. Log axes work in powers of ten."""
    if log:
        powers = range(math.ceil(low - 1e-9), math.floor(high + 1e-9) + 1)
        if len(powers) >= 2:
            step = max(1, math.ceil(len(powers) / 5))
            return [(p, f"{10.0 ** p:g}") for p in powers if p % step == 0]
        return [(v, f"{10 ** v:.2g}") for v in (low, (low + high) / 2, high)]
    rough = (high - low) / count
    unit = 10 ** math.floor(math.log10(rough))
    step = next(m * unit for m in (1, 2, 2.5, 5, 10) if m * unit >= rough * 0.999)
    digits = max(0, -math.floor(math.log10(step) + 1e-9) + (1 if abs(step / unit - 2.5) < 1e-9 else 0))
    first = math.ceil(low / step - 1e-9)
    return [(i * step, f"{i * step:,.{digits}f}") for i in range(first, math.floor(high / step + 1e-9) + 1)]


def curve_svg(curve: dict) -> str:
    """A line chart at two widths (CSS shows one), a legend, and every point in a table."""
    logs = bool(curve.get("x_log")), bool(curve.get("y_log"))

    def scaled(value: float, log: bool) -> float | None:
        return value if not log else math.log10(value) if value > 0 else None

    series = []
    for s in curve["series"]:
        points = [(scaled(x, logs[0]), scaled(y, logs[1]), x, y) for x, y in s["points"] if x is not None and y is not None]
        points = [q for q in points if q[0] is not None and q[1] is not None and math.isfinite(q[1])]
        if points:
            series.append((s["name"], SEED.sub("", s["name"]).strip() or s["name"], points))
    groups = list(dict.fromkeys(g for _, g, _ in series))
    # More than four things to tell apart: one panel each, on shared axes, instead of invented colors.
    panels = [[s for s in series if s[1] == g] for g in groups] if len(groups) > len(COLORS) else [series]
    xs = [q[0] for *_, points in series for q in points]
    ys = [q[1] for *_, points in series for q in points]
    low_y, high_y = min(ys), max(ys)
    if not logs[1] and 0 <= low_y < 0.4 * high_y:
        low_y = 0
    if high_y - low_y < 1e-12:
        low_y, high_y = low_y - 0.5, high_y + 0.5
    room = 0.04 * (high_y - low_y)
    span_x, span_y = (min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1), (low_y if low_y == 0 else low_y - room, high_y + room)
    color = {g: COLORS[i] if len(panels) == 1 else COLORS[0] for i, g in enumerate(groups)}

    def draw(panel: list, width: int, height: int, size: str) -> str:
        left, right, top, bottom = 58, 16, 32, 42
        X = lambda v: left + (v - span_x[0]) / (span_x[1] - span_x[0]) * (width - left - right)
        Y = lambda v: height - bottom - (v - span_y[0]) / (span_y[1] - span_y[0]) * (height - top - bottom)
        parts = [f'<text x="6" y="16">{esc(curve.get("y_label", ""))}</text>']
        for v, label in ticks(*span_y, logs[1]):
            parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text x="{left - 7}" y="{Y(v) + 4:.1f}" text-anchor="end">{label}</text>')
        for v, label in ticks(*span_x, logs[0], 5 if width > 420 else 3):
            anchor = "end" if X(v) > width - 34 else "middle"
            parts.append(f'<text x="{X(v):.1f}" y="{height - 24}" text-anchor="{anchor}">{label}</text>')
        parts.append(f'<text x="{(left + width - right) / 2:.0f}" y="{height - 6}" text-anchor="middle">{esc(curve.get("x_label", ""))}</text>')
        data = []
        for name, group, points in panel:
            spots = [(X(q[0]), Y(q[1])) for q in points]
            if len(spots) > 1:
                parts.append(f'<polyline fill="none" stroke="{color[group]}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in spots)}"/>')
            shown = spots if len(spots) <= 12 else spots[-1:]
            parts += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color[group]}" stroke="#fffdf7" stroke-width="2"/>' for x, y in shown]
            data.append({"name": name, "color": color[group], "points": [[round(x, 1), round(y, 1), q[2], q[3]] for (x, y), q in zip(spots, points)]})
        title = f'{curve.get("title", "")}: {", ".join(n for n, *_ in panel)}'
        return (f'<svg class="plot curve-{size}" role="img" aria-label="{esc(title)}. Every value is in the table below." width="{width}" height="{height}" '
                f'viewBox="0 0 {width} {height}" data-curve="{esc(json.dumps(data, separators=(",", ":")))}">{"".join(parts)}</svg>')

    charts = "".join(
        f'<div class="curve-panel">{f"<h3>{esc(panel[0][1])}</h3>" if len(panels) > 1 else ""}'
        f'{draw(panel, 680 if len(panels) == 1 else 340, 320 if len(panels) == 1 else 220, "wide")}{draw(panel, 320, 240, "narrow")}</div>' for panel in panels)
    legend = "" if len(panels) > 1 or len(series) == 1 else '<ul class="lab-legend">' + "".join(
        f'<li><i aria-hidden="true" style="--key:{color[g]}"></i>{esc(g)}{f" ({n} runs)" if (n := sum(s[1] == g for s in series)) > 1 else ""}</li>' for g in groups) + "</ul>"
    rows = "".join(f"<tr><td>{esc(name)}</td><td>{q[2]:g}</td><td>{q[3]:.5g}</td></tr>" for name, _, points in series for q in points)
    table = (f'<details><summary>Every value in this chart</summary><div class="table-scroll" tabindex="0" role="region" aria-label="Chart values"><table><thead><tr>'
             f'<th>Series</th><th>{esc(curve.get("x_label", "x"))}</th><th>{esc(curve.get("y_label", "y"))}</th></tr></thead><tbody>{rows}</tbody></table></div></details>')
    return f'<h2>{esc(curve.get("title", "Curve"))}</h2><div class="curve{" curve-grid" if len(panels) > 1 else ""}">{charts}</div>{legend}{table}'
