/* Browser labs: each mounts on <div data-lab="id">. Calculations live in lab-math.js. */
(function () {
  'use strict';
  const M = window.TrainingMath;
  const COLORS = ['#174daf', '#ef5427', '#0f8f7a', '#8a5bd1'];
  const NS = 'http://www.w3.org/2000/svg';
  const fmt = (x, d = 2) => (Math.abs(x) >= 1e5 || (x !== 0 && Math.abs(x) < 10 ** -d) ? x.toExponential(1) : x.toFixed(d));
  const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
  let serial = 0;

  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) k in node && k !== 'list' && typeof v !== 'string' ? (node[k] = v) : node.setAttribute(k, v);
    node.append(...children);
    return node;
  }
  function svg(tag, attrs = {}, text) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  /** Controls, a live text result, and drawing areas for one lab. */
  function bench(root) {
    const controls = el('div', { class: 'lab-controls' });
    const stage = el('div', { class: 'lab-stage' });
    const result = el('div', { class: 'lab-results', role: 'status' });
    const finding = el('p', { class: 'lab-finding', 'aria-live': 'polite' });
    root.replaceChildren(controls, stage, result, finding);
    return {
      stage,
      slider(label, { min, max, step, value, show = (v) => String(v) }, change) {
        const id = `lab-control-${++serial}`;
        const out = el('output', { for: id }, show(value));
        const input = el('input', { type: 'range', id, min: String(min), max: String(max), step: String(step) });
        input.value = value;
        input.setAttribute('aria-valuetext', show(value));
        input.addEventListener('input', () => {
          const text = show(Number(input.value));
          out.textContent = text;
          input.setAttribute('aria-valuetext', text);
          change();
        });
        controls.append(el('div', { class: 'lab-control' }, el('label', { for: id }, label), input, out));
        return () => Number(input.value);
      },
      choice(label, options, change) {
        const id = `lab-control-${++serial}`;
        const select = el('select', { id }, ...options.map(([value, text]) => el('option', { value: String(value) }, text)));
        select.addEventListener('input', change);
        controls.append(el('div', { class: 'lab-control' }, el('label', { for: id }, label), select));
        return () => select.value;
      },
      button(label, action, secondary = false) {
        const node = el('button', { type: 'button', class: secondary ? 'secondary' : '' }, label);
        node.addEventListener('click', action);
        controls.append(node);
        return node;
      },
      metrics(rows) {
        result.replaceChildren(...rows.map(([label, value, note]) => el('div', { class: 'metric' }, el('small', {}, label), el('strong', {}, value), ...(note ? [el('span', {}, note)] : []))));
      },
      say(text) { if (finding.textContent !== text) finding.textContent = text; },
    };
  }

  /** Round tick values that cover a range. */
  function ticks([low, high], count = 4) {
    const rough = (high - low) / count;
    const unit = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * unit).find((s) => s >= rough * 0.999);
    const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (Math.abs(step / unit - 2.5) < 1e-9 ? 1 : 0));
    const out = [];
    for (let i = Math.ceil(low / step - 1e-9) + 0 || 0; i * step <= high * (1 + 1e-9); i++) out.push([i * step, (i * step).toLocaleString('en', { minimumFractionDigits: digits, maximumFractionDigits: digits })]);
    return out;
  }

  /** A small plot. Returns scales plus an svg to draw on; redraws replace the old one. One unit is one CSS pixel, so text keeps its size on a phone. */
  function plot(host, { x, y, width, height = 260, label, xLabel = '', yLabel = '', square = false, axes = true }) {
    width = Math.round(Math.min(square ? 360 : 760, host.clientWidth || width || 640));
    if (square) height = Math.round(width * (square === true ? 1 : square));
    const pad = axes ? { l: 52, r: 16, t: yLabel ? 30 : 14, b: 40 } : { l: 8, r: 8, t: 8, b: 8 };
    const node = svg('svg', { width, height, viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': label, class: square ? 'plot plot-square' : 'plot' });
    const X = (v) => pad.l + ((v - x[0]) / (x[1] - x[0])) * (width - pad.l - pad.r);
    const Y = (v) => height - pad.b - ((v - y[0]) / (y[1] - y[0])) * (height - pad.t - pad.b);
    if (axes) {
      for (const [v, text] of ticks(y)) node.append(svg('line', { x1: pad.l, x2: width - pad.r, y1: Y(v), y2: Y(v), class: 'grid' }), svg('text', { x: pad.l - 7, y: Y(v) + 4, 'text-anchor': 'end' }, text));
      for (const [v, text] of ticks(x, width < 420 ? 3 : 5)) node.append(svg('text', { x: X(v), y: height - 22, 'text-anchor': X(v) > width - 30 ? 'end' : 'middle' }, text));
      node.append(svg('text', { x: (pad.l + width - pad.r) / 2, y: height - 6, 'text-anchor': 'middle' }, xLabel));
      if (yLabel) node.append(svg('text', { x: 6, y: 16 }, yLabel));
    }
    host.replaceChildren(node);
    host.dataset.width = width;
    const line = (points, color, extra = {}) => node.append(svg('polyline', { points: points.map(([a, b]) => `${X(a).toFixed(1)},${Y(Math.min(y[1], Math.max(y[0], b))).toFixed(1)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round', ...extra }));
    const dot = (a, b, color, r = 4, extra = {}) => node.append(svg('circle', { cx: X(a), cy: Y(b), r, fill: color, stroke: '#fffdf7', 'stroke-width': 1, ...extra }));
    return { node, X, Y, line, dot, width, height };
  }
  function legend(host, items) {
    host.append(el('ul', { class: 'lab-legend' }, ...items.map(([text, color, dashed]) => {
      const key = el('i', { 'aria-hidden': 'true', class: dashed ? 'dashed' : '' });
      key.style.setProperty('--key', color);
      return el('li', {}, key, text);
    })));
  }
  const area = (b) => b.stage.appendChild(el('div', { class: 'lab-plot' }));

  const labs = {
    gradient(root) {
      const b = bench(root);
      let w; let history;
      const rate = b.choice('Learning rate', [[0.05, '0.05 · cautious'], [0.2, '0.2 · steady'], [0.8, '0.8 · oscillating'], [1.1, '1.1 · diverging']], () => reset());
      const go = (n) => () => { for (let i = 0; i < n && history.length < 151; i++) { w = M.gradientStep(w, Number(rate())); history.push(M.loss(w)); } draw(); };
      b.button('Take one step', go(1));
      b.button('Take 10 steps', go(10), true);
      b.button('Start again', () => reset(), true);
      const host = area(b);
      function reset() { w = -2; history = [25]; draw(); }
      function draw() {
        const top = Math.max(...history);
        const p = plot(host, { x: [0, Math.max(10, history.length - 1)], y: [0, top], xLabel: 'Step', yLabel: 'Loss', label: `Loss after each of ${history.length - 1} steps, now ${fmt(history.at(-1))}` });
        p.line(history.map((v, i) => [i, v]), COLORS[0]);
        p.dot(history.length - 1, history.at(-1), COLORS[0], 5);
        b.metrics([['Steps', String(history.length - 1)], ['Parameter w', fmt(w, 4), 'target 3'], ['Loss (w − 3)²', fmt(history.at(-1), 4)]]);
        const steps = history.length - 1;
        b.say(steps === 0 ? 'Predict first: will the loss fall smoothly, bounce, or grow?' : history.at(-1) > 25 ? 'Each step overshoots by more than the last. The gradient points the right way; the step is too long.' : Number(rate()) === 0.8 ? 'w jumps past 3 each time but lands closer. The loss still falls.' : 'The gradient shrinks near the minimum, so the steps do too.');
      }
      reset();
      return draw;
    },

    xor(root) {
      const b = bench(root);
      const data = M.xorData(200, 5);
      let net; let steps; let frame = 0;
      const hidden = b.choice('Model', [[0, 'One straight line (3 parameters)'], [2, 'Two hidden units (9)'], [8, 'Eight hidden units (33)']], () => reset());
      const seed = b.choice('Starting weights', [[1, 'Seed 1'], [2, 'Seed 2'], [3, 'Seed 3']], () => reset());
      b.button('Train 3,000 steps', () => { cancelAnimationFrame(frame); const end = steps + 3000; const tick = () => { for (let i = 0; i < 60; i++) M.netStep(net, data, 1); steps += 60; draw(); if (steps < end) frame = requestAnimationFrame(tick); }; tick(); });
      b.button('Start again', () => reset(), true);
      const canvas = el('canvas', { width: 320, height: 320, class: 'lab-canvas', role: 'img' });
      b.stage.append(canvas);
      legend(b.stage, [['Class 1: signs differ (filled dots)', COLORS[1]], ['Class 0: signs match (hollow dots)', COLORS[0]]]);
      function reset() { cancelAnimationFrame(frame); net = M.makeNet(Number(hidden()), Number(seed())); steps = 0; draw(); }
      function draw() {
        const c = canvas.getContext('2d');
        for (let i = 0; i < 40; i++) for (let j = 0; j < 40; j++) {
          const p = M.netForward(net, [(i + 0.5) / 20 - 1, 1 - (j + 0.5) / 20]).p;
          c.fillStyle = p > 0.5 ? `rgba(239,84,39,${(p - 0.5) * 0.7})` : `rgba(23,77,175,${(0.5 - p) * 0.7})`;
          c.clearRect(i * 8, j * 8, 8, 8);
          c.fillRect(i * 8, j * 8, 8, 8);
        }
        for (const { x, y } of data) {
          c.beginPath(); c.arc((x[0] + 1) * 160, (1 - x[1]) * 160, 3.5, 0, 7);
          c.fillStyle = y ? COLORS[1] : '#fffdf7'; c.strokeStyle = y ? '#fffdf7' : COLORS[0]; c.lineWidth = 1.5; c.fill(); c.stroke();
        }
        const right = M.netAccuracy(net, data);
        canvas.setAttribute('aria-label', `Decision regions after ${steps} steps, ${pct(right)} of 200 training points correct`);
        b.metrics([['Steps', steps.toLocaleString('en')], ['Training points correct', pct(right)]]);
        b.say(steps === 0 ? 'Can one straight boundary separate the four quarters?' : net.hidden === 0 ? 'More steps will not help. No line gives opposite corners the same answer.' : right > 0.95 ? 'The hidden units bend the boundary. Same data, same loss, a different family of functions.' : 'This one is stuck, or not finished. Try more steps, another seed, or more units.');
      }
      reset();
      return draw;
    },

    'missing-input'(root) {
      const b = bench(root);
      const nuB = b.slider('Viscosity of flow B', { min: 0.01, max: 0.2, step: 0.01, value: 0.12, show: (v) => v.toFixed(2) }, () => draw());
      const told = b.choice('The model is given', [['no', 'the starting velocity only'], ['yes', 'the starting velocity and the viscosity']], () => draw());
      const host = area(b);
      const k = 3; const nuA = 0.01;
      legend(b.stage, [['Flow A, viscosity 0.01', COLORS[0]], ['Flow B', COLORS[1]], ['The model’s answer', '#61645f', true]]);
      function draw() {
        const time = Array.from({ length: 41 }, (_, i) => i / 20);
        const p = plot(host, { x: [0, 2], y: [0, 1], xLabel: 'Seconds', yLabel: 'Peak velocity', label: 'Peak velocity of two flows that start the same and decay at different rates' });
        const a = (t) => M.decay(nuA, k, t); const c = (t) => M.decay(nuB(), k, t);
        p.line(time.map((t) => [t, a(t)]), COLORS[0]);
        p.line(time.map((t) => [t, c(t)]), COLORS[1]);
        const knows = told() === 'yes';
        const dashed = { 'stroke-dasharray': '6 4' };
        if (knows) { p.line(time.map((t) => [t, a(t)]), '#61645f', dashed); p.line(time.map((t) => [t, c(t)]), '#61645f', dashed); }
        else p.line(time.map((t) => [t, M.sameInput(a(t), c(t)).guess]), '#61645f', dashed);
        const { error } = M.sameInput(a(2), c(2));
        b.metrics([['Flow A at 2 s', fmt(a(2), 3)], ['Flow B at 2 s', fmt(c(2), 3)], ['Best possible worst-case error', knows ? '0%' : pct(error, 1)]]);
        b.say(knows ? 'With viscosity as an input the two flows are different questions, so both can be answered.' : error < 0.001 ? 'Equal viscosity: the two flows really are the same question.' : `The two inputs are identical, so the model must give one answer. Whatever its size, it is at least ${pct(error, 1)} wrong on one of them.`);
      }
      draw();
      return draw;
    },

    split(root) {
      const b = bench(root);
      const copies = b.slider('Near-copies of each source', { min: 1, max: 10, step: 1, value: 5 }, () => draw());
      let seed = 1;
      b.button('New random data', () => { seed += 1; draw(); });
      const host = area(b);
      function draw() {
        const runs = Array.from({ length: 12 }, (_, i) => M.leakyScores({ groups: 50, copies: copies(), seed: seed * 100 + i }));
        const mean = (key) => runs.reduce((s, r) => s + r[key].accuracy, 0) / runs.length;
        const row = mean('row'); const group = mean('group');
        const p = plot(host, { x: [0, 1], y: [0, 2], height: 150, xLabel: 'Accuracy', label: `Accuracy ${pct(row)} with a random split and ${pct(group)} with a group split`, axes: false });
        [['Random rows', row, 1.45, COLORS[1]], ['Whole sources', group, 0.55, COLORS[0]]].forEach(([name, value, y, color]) => {
          const left = 108; const w = p.width - left - 48;
          p.node.append(svg('text', { x: 6, y: p.Y(y) + 4 }, name), svg('rect', { x: left, y: p.Y(y) - 11, width: Math.max(1, w * value), height: 22, rx: 3, fill: color }), svg('text', { x: left + w * value + 8, y: p.Y(y) + 4 }, pct(value)));
        });
        const half = 108 + (p.width - 156) / 2;
        p.node.append(svg('line', { x1: half, x2: half, y1: 4, y2: 128, class: 'reference' }), svg('text', { x: half, y: 144, 'text-anchor': 'middle' }, 'coin flip 50%'));
        b.metrics([['Sources', '50'], ['Rows', String(50 * copies())], ['Gap from the split alone', `${Math.round(100 * (row - group))} points`]]);
        b.say(copies() === 1 ? 'No copies, so both splits agree: the labels are coin flips and nothing can be learned.' : 'The labels are still coin flips. The random split lets the model find a copy of the test row in training. (Average of 12 generated datasets.)');
      }
      draw();
      return draw;
    },

    bootstrap(root) {
      const b = bench(root);
      const count = b.slider('Test cases', { min: 10, max: 400, step: 10, value: 40 }, () => draw());
      const effect = b.slider('True improvement', { min: 0, max: 0.06, step: 0.005, value: 0.02, show: (v) => v.toFixed(3) }, () => draw());
      let seed = 1;
      b.button('Collect a new test set', () => { seed += 1; draw(); });
      const host = area(b);
      function draw() {
        const values = M.pairedDifferences(count(), effect(), 0.1, seed);
        const r = M.bootstrap(values, 1000, 7);
        const bins = Array(48).fill(0);
        const at = (v) => Math.floor(((v + 0.12) / 0.24) * 48);
        r.means.forEach((v) => { const i = at(v); if (i >= 0 && i < 48) bins[i]++; });
        const top = Math.max(...bins);
        const p = plot(host, { x: [-0.12, 0.12], y: [0, top], height: 230, axes: false, label: `1,000 resampled average improvements; 95% interval from ${r.low.toFixed(3)} to ${r.high.toFixed(3)}` });
        const base = p.Y(0) - 34; const scale = (base - 12) / top;
        bins.forEach((n, i) => { if (n) p.node.append(svg('rect', { x: p.X(-0.12 + (i * 0.24) / 48) + 1, y: base - n * scale, width: Math.max(2, (p.X(0.005) - p.X(0)) - 1), height: n * scale, fill: COLORS[0] })); });
        const cross = r.low <= 0 && r.high >= 0;
        p.node.append(svg('line', { x1: p.X(0), x2: p.X(0), y1: 8, y2: base, class: 'reference' }), svg('text', { x: p.X(0), y: base + 30, 'text-anchor': 'middle' }, 'no difference'),
          svg('line', { x1: p.X(Math.max(-0.12, r.low)), x2: p.X(Math.min(0.12, r.high)), y1: base + 9, y2: base + 9, stroke: '#181918', 'stroke-width': 4 }));
        b.metrics([['Measured improvement', fmt(r.mean, 3)], ['95% interval', `${r.low.toFixed(3)} to ${r.high.toFixed(3)}`], ['Verdict', cross ? 'Inconclusive' : r.mean > 0 ? 'Better' : 'Worse']]);
        b.say(cross ? 'The interval includes zero. This test set cannot tell the two models apart; that is a result, and more independent cases would sharpen it.' : 'The interval excludes zero for this test set. Collect a few new ones: does the verdict hold?');
      }
      draw();
      return draw;
    },

    outline(root) {
      const b = bench(root);
      const dx = b.slider('Shift right (pixels)', { min: 0, max: 12, step: 1, value: 1 }, () => draw());
      const dy = b.slider('Shift down (pixels)', { min: 0, max: 12, step: 1, value: 0 }, () => draw());
      const slack = b.choice('An edge pixel counts if it is', [[0, 'exactly right'], [1, 'within 1 pixel'], [2, 'within 2 pixels']], () => draw());
      const host = area(b);
      legend(b.stage, [['The object, 96 × 96', COLORS[0]], ['The prediction', COLORS[1], true]]);
      function draw() {
        const p = plot(host, { x: [-10, 118], y: [-10, 118], axes: false, square: true, label: `A 96 pixel square and a prediction shifted ${dx()} right and ${dy()} down` });
        const s = p.X(96) - p.X(0);
        p.node.append(svg('rect', { x: p.X(0), y: p.X(0), width: s, height: s, fill: COLORS[0], 'fill-opacity': 0.12, stroke: COLORS[0], 'stroke-width': 2 }), svg('rect', { x: p.X(dx()), y: p.X(dy()), width: s, height: s, fill: 'none', stroke: COLORS[1], 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
        const iou = M.boxIou(96, dx(), dy()); const f1 = M.boundaryF1(96, dx(), dy(), Number(slack()));
        b.metrics([['Area overlap (IoU)', fmt(iou, 3)], ['Boundary F1', fmt(f1, 3)]]);
        b.say(dx() + dy() === 0 ? 'Move the prediction one pixel. Which number will notice?' : iou > 0.9 && f1 < 0.6 ? 'Nearly perfect by area, half wrong by outline. If you cut along the edge, only one of these scores is about your job.' : 'Both scores move, at different rates. Choose the one that matches the error you pay for.');
      }
      draw();
      return draw;
    },

    context(root) {
      const b = bench(root);
      const size = b.slider('Context (bytes)', { min: 32, max: 224, step: 8, value: 128 }, () => draw());
      const ask = b.choice('The model must predict', [['color', 'the color'], ['room', 'the room']], () => draw());
      const text = el('p', { class: 'lab-text' });
      b.stage.append(text);
      function draw() {
        const record = M.contextRecord(size()); const q = record[ask()];
        const cut = (a, z) => record.text.slice(a, z);
        const end = q.evidence + q.word.length;
        const word = el('mark', { class: q.visible ? 'seen' : 'lost' }, q.word);
        const dim = (s) => el('span', { class: 'outside' }, s); const lit = (s) => el('span', { class: 'inside' }, s);
        text.replaceChildren(...(q.visible
          ? [dim(cut(0, q.start)), lit(cut(q.start, q.evidence)), word, lit(cut(end, q.answer))]
          : [dim(cut(0, q.evidence)), word, dim(cut(end, Math.max(end, q.start))), lit(cut(Math.max(end, q.start), q.answer))]),
        el('b', { class: 'target' }, '?'), dim(' ← predicted here'));
        b.metrics([['Distance from evidence to answer', `${q.distance} bytes`], ['Context', `${size()} bytes`], ['Evidence', q.visible ? 'Visible' : 'Out of reach']]);
        b.say(q.visible ? `The word “${q.word}” is inside the window. Whether the model learns to use it is now a training question.` : `The word “${q.word}” is outside the window. No amount of training can answer this better than guessing.`);
      }
      draw();
      return draw;
    },

    attention(root) {
      const b = bench(root);
      const words = ['I', 'train', 'a', 'small', 'model', '.'];
      const q = b.choice('Position asking', words.map((w, i) => [i, `${i + 1} · ${w}`]), () => draw());
      const grid = el('div', { class: 'attention-grid' });
      b.stage.append(grid);
      function draw() {
        const at = Number(q());
        grid.replaceChildren(...words.map((w, k) => el('div', { class: `token ${M.allowed(at, k) ? 'allowed' : ''}` }, el('span', {}, `Position ${k + 1}`), el('b', {}, w), el('small', {}, k === at ? 'Itself' : M.allowed(at, k) ? 'Allowed' : 'Future · blocked'))));
        b.metrics([['Positions it may read', `${at + 1} of 6`]]);
        b.say('The mask says what a position may look at. It does not say what it will look at: that is learned.');
      }
      draw();
      return draw;
    },

    memory(root) {
      const b = bench(root);
      const size = b.slider('Parameters (millions)', { min: 10, max: 4000, step: 10, value: 1000, show: (v) => v.toLocaleString('en') }, () => draw());
      const mode = b.choice('What is stored', [['fp32', 'Training in FP32: weights, gradients, two AdamW states'], ['mixed', 'Training in BF16 with an FP32 master copy'], ['frozen', 'Frozen BF16 weights, nothing trained']], () => draw());
      const host = area(b);
      function draw() {
        const m = M.memory(size(), mode());
        const parts = [['Weights', m.weights], ['Gradients', m.gradients], ['Optimizer states', m.optimizer], ['Master copy', m.master]];
        const p = plot(host, { x: [0, 1], y: [0, 1], height: 96, axes: false, label: `${m.total.toFixed(1)} of 24 GiB used before activations` });
        const scale = (p.width - 20) / Math.max(24, m.total); let x = 10;
        parts.forEach(([, v], i) => { if (v) { p.node.append(svg('rect', { x, y: 20, width: Math.max(1, v * scale - 2), height: 30, fill: COLORS[i] })); x += v * scale; } });
        const limit = 10 + 24 * scale;
        p.node.append(svg('line', { x1: limit, x2: limit, y1: 10, y2: 62, class: 'reference' }), svg('text', { x: Math.max(100, Math.min(limit, p.width - 6)), y: 80, 'text-anchor': 'end' }, 'the card: 24 GiB'));
        legend(host, parts.filter(([, v]) => v).map(([name, v]) => [`${name} ${v.toFixed(1)} GiB`, COLORS[parts.findIndex((q) => q[0] === name)]]));
        b.metrics([['Held for the whole run', `${m.total.toFixed(1)} GiB`], ['Left for activations', m.total < 24 ? `${(24 - m.total).toFixed(1)} GiB` : 'None']]);
        b.say(m.total >= 24 ? 'It does not fit before a single example is loaded.' : mode() === 'frozen' ? 'Two bytes per parameter. This is why training a small add-on next to frozen weights is attractive.' : 'Sixteen bytes per parameter, whichever way it is split. Activations, temporary buffers and the display come on top, so this alone cannot promise a fit.');
      }
      draw();
      return draw;
    },

    speedup(root) {
      const b = bench(root);
      const share = b.slider('Share of the time in the part you speed up', { min: 0.05, max: 0.95, step: 0.01, value: 0.77, show: (v) => pct(v) }, () => draw());
      const times = b.slider('That part becomes faster by', { min: 1, max: 100, step: 1, value: 20, show: (v) => `${v}×` }, () => draw());
      const setup = b.slider('Set-up cost, in old steps', { min: 0, max: 2000, step: 50, value: 200, show: (v) => v.toLocaleString('en') }, () => draw());
      const host = area(b);
      legend(b.stage, [['Old method', COLORS[0]], ['New method, with set-up', COLORS[1]]]);
      function draw() {
        const total = M.amdahl(share(), times()); const even = M.breakEven(setup(), 1, 1 / total);
        const steps = Math.max(400, Number.isFinite(even) ? Math.min(4000, even * 2) : 4000);
        const p = plot(host, { x: [0, steps], y: [0, steps], xLabel: 'Steps run', yLabel: 'Total time (old steps)', label: `Total time of both methods over ${Math.round(steps)} steps` });
        p.line([[0, 0], [steps, steps]], COLORS[0]);
        p.line([[0, setup()], [steps, setup() + steps / total]], COLORS[1]);
        if (even <= steps && even > 0) p.dot(even, even, '#181918', 5);
        b.metrics([['Whole step', `${total.toFixed(2)}× faster`], ['Ceiling, however fast that part gets', `${(1 / (1 - share())).toFixed(2)}×`], ['Pays off after', Number.isFinite(even) ? `${Math.ceil(even).toLocaleString('en')} steps` : 'Never']]);
        b.say(!Number.isFinite(even) ? 'Nothing got faster, so the set-up is never earned back.' : times() < 50 ? `Make that part 100× faster instead of ${times()}× and the whole step goes from ${total.toFixed(2)}× to ${M.amdahl(share(), 100).toFixed(2)}×.` : `Even a part that took no time at all would give only ${(1 / (1 - share())).toFixed(2)}×. What is left is the part you did not touch.`);
      }
      draw();
      return draw;
    },

    noise(root) {
      const b = bench(root);
      const data = M.moons(160, 2);
      const level = b.slider('Noise level', { min: 0.02, max: 2, step: 0.02, value: 0.6, show: (v) => v.toFixed(2) }, () => draw());
      const count = b.choice('Sampling steps', [[1, '1 step'], [3, '3 steps'], [10, '10 steps'], [40, '40 steps']], () => draw());
      let seed = 3;
      b.button('New noise', () => { seed += 1; draw(); });
      const left = area(b); const right = area(b);
      b.stage.classList.add('lab-pair');
      legend(b.stage, [['Clean data', '#9aa0a8'], ['Noisy point', COLORS[0]], ['Best single guess', COLORS[1]], ['End of sampling', COLORS[2]]]);
      function draw() {
        const random = M.rng(seed);
        const base = { x: [-2.6, 2.6], y: [-2.2, 2.2], axes: false, square: 0.85 };
        const one = plot(left, { ...base, label: 'Noisy points joined to the best single guess for each' });
        const two = plot(right, { ...base, label: `Eight samples that began as pure noise, after ${count()} steps` });
        for (const p of [one, two]) { data.forEach((d) => p.dot(d[0], d[1], '#9aa0a8', 2.2, { stroke: 'none', opacity: 0.55 })); }
        let gap = 0;
        const nearest = (q) => Math.min(...data.map((d) => Math.hypot(d[0] - q[0], d[1] - q[1])));
        for (let i = 0; i < 8; i++) {
          const clean = data[i * 19]; const noisy = [clean[0] + level() * M.normal(random), clean[1] + level() * M.normal(random)];
          const guess = M.bestDenoiser(noisy, data, level());
          one.line([noisy, guess], '#61645f', { 'stroke-width': 1 }); one.dot(...noisy, COLORS[0]); one.dot(...guess, COLORS[1]);
          gap += nearest(guess) / 8;
        }
        const sample = () => M.denoisePath([2 * M.normal(random), 2 * M.normal(random)], data, M.sigmaSteps(2, 0.03, Number(count())));
        const ends = [];
        for (let i = 0; i < 100; i++) {
          const path = sample();
          ends.push(path.at(-1));
          if (i < 8) { two.line(path, '#61645f', { 'stroke-width': 1 }); two.dot(...path[0], COLORS[0]); two.dot(...path.at(-1), COLORS[2]); }
        }
        const spread = (points) => { const c = [0, 1].map((k) => points.reduce((s, q) => s + q[k], 0) / points.length); return Math.sqrt(points.reduce((s, q) => s + (q[0] - c[0]) ** 2 + (q[1] - c[1]) ** 2, 0) / points.length); };
        b.metrics([['Single guess: distance to real data', fmt(gap, 3), 'left'], ['Sampling: distance to real data', fmt(ends.reduce((s, q) => s + nearest(q), 0) / ends.length, 3), 'right, 100 samples'], ['Sampling: variety', pct(spread(ends) / spread(data)), 'spread, against the real data']]);
        b.say(Number(count()) === 1 ? 'One step from pure noise lands in a small patch near the average of everything. Most of the variety is gone.' : 'Each step commits a little and then guesses again with less noise. The guesses sharpen until they land on the data.');
      }
      draw();
      return draw;
    },

    rollout(root) {
      const b = bench(root);
      const phase = b.slider('Speed error per step', { min: 0, max: 0.2, step: 0.01, value: 0.08, show: (v) => pct(v) }, () => draw());
      const gain = b.slider('Strength kept per step', { min: 0.95, max: 1.01, step: 0.001, value: 1, show: (v) => pct(v, 1) }, () => draw());
      const host = area(b);
      legend(b.stage, [['This model', COLORS[0]], ['Predicting “nothing changes”', COLORS[1]]]);
      function draw() {
        const r = M.rollout({ angle: 0.05, phase: phase(), gain: gain(), steps: 600 });
        const top = Math.min(4, Math.max(2.2, ...r.path.map((p) => p.error)));
        const p = plot(host, { x: [0, 600], y: [0, top], xLabel: 'Steps on its own predictions', yLabel: 'Error (1 = as large as the wave)', label: `Rollout error over 600 steps, ending at ${fmt(r.path[600].error)}` });
        p.line(r.path.map((q) => [q.n, q.still]), COLORS[1], { 'stroke-width': 1.5 });
        p.line(r.path.map((q) => [q.n, q.error]), COLORS[0]);
        const worst = Math.max(...r.path.map((q) => q.error));
        b.metrics([['One-step error, on the state', pct(r.stateError, 1)], ['One-step error, on the change', pct(r.changeError, 0)], ['Worst error in the rollout', fmt(worst)], ['Energy left at the end', pct(r.path[600].energy, 1)]]);
        b.say(gain() > 1.0005 ? 'A gain a hair above one compounds. The wave grows until it is nothing like the truth.' : r.path[600].energy < 0.05 ? 'The wave has faded to nothing, and the worst error looks better for it. Always report the energy beside the error.' : phase() > 0 ? 'The state error looks tiny because one step changes so little. Measured against the change, it is large, and it adds up.' : 'A perfect model. Add a small speed error, then try hiding it by letting the wave fade.');
      }
      draw();
      return draw;
    },

    carry(root) {
      const b = bench(root);
      const moves = b.slider('Moves used to carry the dye 20 cells', { min: 1, max: 80, step: 1, value: 40 }, () => draw());
      const host = area(b);
      const start = Array.from({ length: 64 }, (_, i) => (i >= 12 && i < 20 ? 1 : 0));
      legend(b.stage, [['Exact answer', COLORS[1], true], ['Carried by repeated averaging', COLORS[0]]]);
      function draw() {
        const end = M.carry(start, 20, moves()); const exact = M.carry(start, 20, 1);
        const p = plot(host, { x: [0, 63], y: [0, 1.1], xLabel: 'Position', yLabel: 'Dye', label: `Dye after ${moves()} moves; peak ${fmt(Math.max(...end))}` });
        p.line(exact.map((v, i) => [i, v]), COLORS[1], { 'stroke-dasharray': '6 4' });
        p.line(end.map((v, i) => [i, v]), COLORS[0]);
        const miss = end.reduce((s, v, i) => s + Math.abs(v - exact[i]), 0) / 16;
        b.metrics([['Total dye', fmt(end.reduce((x, y) => x + y, 0), 2), 'started with 8.00'], ['Peak', fmt(Math.max(...end))], ['Dye in the wrong place', pct(miss)]]);
        b.say(miss < 0.001 ? 'Whole-cell moves need no averaging, so nothing blurs.' : 'Not a drop is lost, and the shape is wrong. Conservation is necessary. It is not enough.');
      }
      draw();
      return draw;
    },
  };

  const start = (node) => {
    if (node.dataset.ready) return;
    node.dataset.ready = 'true';
    const redraw = labs[node.dataset.lab](node);
    if (!('ResizeObserver' in window)) return;
    let width = node.clientWidth;
    new ResizeObserver(() => { if (node.clientWidth !== width) { width = node.clientWidth; redraw(); } }).observe(node);
  };
  const mounts = document.querySelectorAll('[data-lab]');
  if ('IntersectionObserver' in window) {
    const watch = new IntersectionObserver((seen) => seen.forEach((s) => { if (s.isIntersecting) { watch.unobserve(s.target); start(s.target); } }), { rootMargin: '400px' });
    mounts.forEach((m) => watch.observe(m));
  } else mounts.forEach(start);
})();
