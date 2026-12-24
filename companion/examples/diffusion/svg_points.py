"""Small panels of 2D points as one SVG file. Standard library only."""
from pathlib import Path

COLORS = ("#1f6feb", "#d9480f", "#6b7280")


def panels(path, rows, limit=2.6, size=150, radius=1.5, title=""):
    """rows: list of rows; a row is a list of (caption, [(points, color), ...]); points are (x, y) pairs."""
    pad, caption = 8, 20
    columns = max(len(row) for row in rows)
    width, height = columns * (size + pad) + pad, len(rows) * (size + caption + pad) + pad
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'font-family="system-ui, sans-serif" font-size="11"><title>{title}</title>'
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    for r, row in enumerate(rows):
        for c, (text, layers) in enumerate(row):
            left, top = pad + c * (size + pad), pad + r * (size + caption + pad)
            out.append(f'<text x="{left + size / 2}" y="{top + 13}" text-anchor="middle" fill="#1f2937">{text}</text>')
            out.append(f'<rect x="{left}" y="{top + caption}" width="{size}" height="{size}" fill="#f8fafc" stroke="#cbd5e1"/>')
            for points, color in layers:
                # A zero-length line with round ends is a dot: far smaller than one <circle> each.
                dots = "".join(f"M{left + (x / limit + 1) * size / 2:.1f} {top + caption + (1 - y / limit) * size / 2:.1f}h0"
                               for x, y in points if abs(x) < limit and abs(y) < limit)
                out.append(f'<path d="{dots}" stroke="{color}" stroke-width="{2 * radius}" stroke-linecap="round" stroke-opacity=".6"/>')
    Path(path).write_text("\n".join(out + ["</svg>"]) + "\n")
