/* Hover readout for run charts. The page also lists every value in a table, so nothing depends on this. */
document.querySelectorAll('svg[data-curve]').forEach((chart) => {
  const series = JSON.parse(chart.dataset.curve);
  const NS = 'http://www.w3.org/2000/svg';
  const make = (tag, attrs) => { const node = document.createElementNS(NS, tag); for (const k in attrs) node.setAttribute(k, attrs[k]); return node; };
  const [, , width, height] = chart.getAttribute('viewBox').split(' ').map(Number);
  const layer = make('g', { visibility: 'hidden', 'pointer-events': 'none' });
  chart.append(layer);
  const number = (v) => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en') : String(Number(v.toPrecision(4))));
  chart.addEventListener('pointerleave', () => layer.setAttribute('visibility', 'hidden'));
  chart.addEventListener('pointermove', (event) => {
    const box = chart.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    const near = series.map((s) => ({ s, p: s.points.reduce((a, b) => (Math.abs(b[0] - at) < Math.abs(a[0] - at) ? b : a)) }));
    const x = near.reduce((a, b) => (Math.abs(b.p[0] - at) < Math.abs(a.p[0] - at) ? b : a)).p[0];
    const rows = near.filter((n) => Math.abs(n.p[0] - x) < 12).slice(0, 8);
    const lines = [`at ${number(rows[0].p[2])}`, ...rows.map((n) => `${n.s.name}: ${number(n.p[3])}`)];
    const w = Math.min(width - 8, 7 * Math.max(...lines.map((l) => l.length)) + 26);
    const left = Math.max(4, Math.min(width - w - 4, x > width / 2 ? x - w - 10 : x + 10));
    layer.replaceChildren(make('line', { x1: x, x2: x, y1: 30, y2: height - 42, stroke: '#61645f' }), make('rect', { x: left, y: 32, width: w, height: 17 * lines.length + 10, fill: '#fffdf7', stroke: '#d8d6cc' }));
    lines.forEach((text, i) => {
      if (i) layer.append(make('circle', { cx: left + 11, cy: 45 + 17 * i, r: 4, fill: rows[i - 1].s.color }), make('circle', { cx: rows[i - 1].p[0], cy: rows[i - 1].p[1], r: 5, fill: rows[i - 1].s.color, stroke: '#fffdf7', 'stroke-width': 2 }));
      const label = make('text', { x: left + (i ? 20 : 8), y: 49 + 17 * i });
      label.textContent = text;
      layer.append(label);
    });
    layer.setAttribute('visibility', 'visible');
  });
});
