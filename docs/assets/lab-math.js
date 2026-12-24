/* Pure calculations behind the browser labs. No DOM here, so Node can test it: node --test tests/ */
(function (root) {
  'use strict';

  /** Small seeded generator (mulberry32): the same seed always gives the same lab. */
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(random) {
    return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  }

  // Gradient descent on one parameter: loss (w - 3)^2
  const loss = (w) => (w - 3) ** 2;
  const gradientStep = (w, rate) => w - rate * 2 * (w - 3);

  // Persistent training state for a dense model
  function memory(million, mode) {
    if (!Number.isFinite(million) || million < 1 || million > 100000) throw new Error('Enter a number from 1 to 100000 million parameters.');
    const bytes = {
      fp32: { weights: 4, gradients: 4, master: 0, optimizer: 8 },
      mixed: { weights: 2, gradients: 2, master: 4, optimizer: 8 },
      frozen: { weights: 2, gradients: 0, master: 0, optimizer: 0 },
    }[mode];
    const gib = Object.fromEntries(Object.entries(bytes).map(([k, b]) => [k, (million * 1e6 * b) / 2 ** 30]));
    const total = Object.values(gib).reduce((a, b) => a + b, 0);
    return { ...gib, total, decimalGB: (total * 2 ** 30) / 1e9 };
  }

  const allowed = (query, key) => key <= query;

  // XOR: one linear unit (hidden = 0) or one hidden layer of tanh units
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  function xorData(count, seed) {
    const random = rng(seed);
    return Array.from({ length: count }, () => {
      const x = [random() * 2 - 1, random() * 2 - 1];
      return { x, y: x[0] > 0 !== x[1] > 0 ? 1 : 0 };
    });
  }
  function makeNet(hidden, seed) {
    const random = rng(seed);
    const w = () => normal(random);
    return hidden === 0
      ? { hidden, out: [0, 0], bias: 0 }
      : { hidden, inner: Array.from({ length: hidden }, () => [w(), w(), w()]), out: Array.from({ length: hidden }, () => 0.5 * w()), bias: 0 };
  }
  function netForward(net, x) {
    const h = net.hidden === 0 ? x : net.inner.map((r) => Math.tanh(r[0] * x[0] + r[1] * x[1] + r[2]));
    return { h, p: sigmoid(h.reduce((s, v, i) => s + v * net.out[i], net.bias)) };
  }
  function netStep(net, data, rate) {
    const gOut = net.out.map(() => 0);
    const gInner = net.hidden ? net.inner.map(() => [0, 0, 0]) : [];
    let gBias = 0;
    for (const { x, y } of data) {
      const { h, p } = netForward(net, x);
      const d = (p - y) / data.length;
      gBias += d;
      h.forEach((v, i) => {
        gOut[i] += d * v;
        if (net.hidden) {
          const back = d * net.out[i] * (1 - v * v);
          gInner[i][0] += back * x[0];
          gInner[i][1] += back * x[1];
          gInner[i][2] += back;
        }
      });
    }
    net.bias -= rate * gBias;
    net.out = net.out.map((v, i) => v - rate * gOut[i]);
    if (net.hidden) net.inner = net.inner.map((r, i) => r.map((v, j) => v - rate * gInner[i][j]));
  }
  const netAccuracy = (net, data) => data.filter(({ x, y }) => (netForward(net, x).p >= 0.5 ? 1 : 0) === y).length / data.length;

  /** Features carry no information about the label. Copies of one source look alike and share its label. */
  function leakyScores({ groups, copies, seed }) {
    const random = rng(seed);
    const rows = [];
    for (let g = 0; g < groups; g++) {
      const centre = [random(), random()];
      const y = random() < 0.5 ? 0 : 1;
      for (let c = 0; c < copies; c++) rows.push({ g, y, x: centre.map((v) => v + 0.004 * normal(random)) });
    }
    const score = (isTest) => {
      const train = rows.filter((r) => !isTest(r));
      const test = rows.filter(isTest);
      const right = test.filter((t) => {
        let best = Infinity;
        let y = 0;
        for (const r of train) {
          const d = (r.x[0] - t.x[0]) ** 2 + (r.x[1] - t.x[1]) ** 2;
          if (d < best) [best, y] = [d, r.y];
        }
        return y === t.y;
      });
      return { accuracy: right.length / test.length, test: test.length };
    };
    const rowPick = new Set(rows.filter(() => random() < 0.3));
    const groupPick = new Set(Array.from({ length: groups }, (_, g) => g).filter(() => random() < 0.3));
    if (!rowPick.size) rowPick.add(rows[0]);
    if (!groupPick.size) groupPick.add(0);
    return { row: score((r) => rowPick.has(r)), group: score((r) => groupPick.has(r.g)), rows: rows.length };
  }

  /** Percentile bootstrap interval for a mean of independent values. */
  function bootstrap(values, draws, seed) {
    const random = rng(seed);
    const means = Array.from({ length: draws }, () => {
      let sum = 0;
      for (let i = 0; i < values.length; i++) sum += values[Math.floor(random() * values.length)];
      return sum / values.length;
    }).sort((a, b) => a - b);
    const at = (q) => means[Math.min(draws - 1, Math.floor(q * draws))];
    return { mean: values.reduce((a, b) => a + b, 0) / values.length, low: at(0.025), high: at(0.975), means };
  }
  function pairedDifferences(count, effect, spread, seed) {
    const random = rng(seed);
    return Array.from({ length: count }, () => effect + spread * normal(random));
  }

  // A square object and the same square predicted a few pixels away
  const boxIou = (size, dx, dy) => {
    const overlap = Math.max(0, size - Math.abs(dx)) * Math.max(0, size - Math.abs(dy));
    return overlap / (2 * size * size - overlap);
  };
  function boundaryF1(size, dx, dy, tolerance = 0) {
    const edge = (ox, oy) => {
      const pixels = [];
      for (let i = 0; i < size; i++) for (let j = 0; j < size; j++) if (i === 0 || j === 0 || i === size - 1 || j === size - 1) pixels.push([i + ox, j + oy]);
      return pixels;
    };
    const key = ([a, b]) => a * 100003 + b;
    const matched = (from, to) => {
      const set = new Set(to.map(key));
      return from.filter(([a, b]) => {
        for (let i = -tolerance; i <= tolerance; i++) for (let j = -tolerance; j <= tolerance; j++) if (set.has(key([a + i, b + j]))) return true;
        return false;
      }).length / from.length;
    };
    const truth = edge(0, 0);
    const guess = edge(dx, dy);
    const precision = matched(guess, truth);
    const recall = matched(truth, guess);
    return precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  }

  /** The mini language model's record. Distances are in bytes; the text is ASCII. */
  function contextRecord(context) {
    const text = 'Record item0042: the blue lamp is in the studio. Its switch is on.\nQuestion: Where is item0042? Answer: the studio.\nQuestion: What color is item0042? Answer: blue.\n';
    const find = (word) => {
      const evidence = text.indexOf(word);
      const answer = text.lastIndexOf(word);
      const start = Math.max(0, answer - context);
      return { word, evidence, answer, start, distance: answer - evidence, visible: evidence >= start };
    };
    return { text, color: find('blue'), room: find('studio') };
  }

  const amdahl = (fraction, speedup) => 1 / (1 - fraction + fraction / speedup);
  const breakEven = (setup, before, after) => (after >= before ? Infinity : setup / (before - after));

  /** Two cases that look identical to the model but end at a and b: the best single answer's worst relative error. */
  function sameInput(a, b) {
    return { guess: (2 * a * b) / (a + b), error: Math.abs(a - b) / (a + b) };
  }
  const decay = (viscosity, wavenumber, time) => Math.exp(-viscosity * wavenumber ** 2 * time);

  /** A wave that should turn by `angle` each step. The model turns by angle * (1 + phase) and scales by gain. */
  function rollout({ angle, phase, gain, steps }) {
    const point = (r, t) => [r * Math.cos(t), r * Math.sin(t)];
    const distance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
    const turned = angle * (1 + phase);
    const oneStep = distance(point(gain, turned), point(1, angle));
    const change = distance(point(1, angle), [1, 0]);
    const path = Array.from({ length: steps + 1 }, (_, n) => ({
      n,
      error: distance(point(gain ** n, n * turned), point(1, n * angle)),
      still: distance([1, 0], point(1, n * angle)),
      energy: gain ** (2 * n),
      turn: Math.cos(n * (turned - angle)),
    }));
    return { stateError: oneStep, changeError: oneStep / change, persistence: change, path };
  }

  /** Move a periodic 1D field right by `amount` cells (0..1) with linear interpolation. */
  const shift = (field, amount) => field.map((v, i) => (1 - amount) * v + amount * field[(i - 1 + field.length) % field.length]);
  function carry(field, distance, moves) {
    let now = field.slice();
    const each = distance / moves;
    const whole = Math.floor(each);
    for (let m = 0; m < moves; m++) {
      now = now.map((_, i) => now[(((i - whole) % now.length) + now.length) % now.length]);
      now = shift(now, each - whole);
    }
    return now;
  }

  /** The best possible denoiser when the clean data are known points: an average, weighted by plausibility. */
  function bestDenoiser(noisy, points, sigma) {
    const scores = points.map((p) => -((noisy[0] - p[0]) ** 2 + (noisy[1] - p[1]) ** 2) / (2 * sigma * sigma));
    const top = Math.max(...scores);
    const weights = scores.map((s) => Math.exp(s - top));
    const total = weights.reduce((a, b) => a + b, 0);
    return points.reduce((sum, p, i) => [sum[0] + (weights[i] / total) * p[0], sum[1] + (weights[i] / total) * p[1]], [0, 0]);
  }
  function sigmaSteps(high, low, count) {
    return Array.from({ length: count }, (_, i) => high * (low / high) ** (i / Math.max(1, count - 1))).concat(0);
  }
  /** Deterministic sampling: at each noise level, step along the line towards the best guess. */
  function denoisePath(start, points, sigmas) {
    const path = [start];
    for (let i = 0; i + 1 < sigmas.length; i++) {
      const x = path[path.length - 1];
      const guess = bestDenoiser(x, points, sigmas[i]);
      const keep = sigmas[i + 1] / sigmas[i];
      path.push([guess[0] + keep * (x[0] - guess[0]), guess[1] + keep * (x[1] - guess[1])]);
    }
    return path;
  }
  function moons(count, seed) {
    const random = rng(seed);
    return Array.from({ length: count }, (_, i) => {
      const t = Math.PI * random();
      const [x, y] = i % 2 ? [1 - Math.cos(t), 0.5 - Math.sin(t)] : [Math.cos(t), Math.sin(t)];
      return [x - 0.5 + 0.04 * normal(random), y - 0.25 + 0.04 * normal(random)];
    });
  }

  const api = {
    rng, normal, loss, gradientStep, memory, allowed, xorData, makeNet, netForward, netStep, netAccuracy, leakyScores, bootstrap,
    pairedDifferences, boxIou, boundaryF1, contextRecord, amdahl, breakEven, sameInput, decay, rollout, shift, carry, bestDenoiser,
    sigmaSteps, denoisePath, moons,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.TrainingMath = api;
})(typeof window === 'undefined' ? {} : window);
