const test = require('node:test');
const assert = require('node:assert/strict');
const m = require('../docs/assets/lab-math.js');
const near = (a, b, e = 1e-9) => assert.ok(Math.abs(a - b) < e, `${a} is not ${b}`);

test('gradient: exact update, and the offered rates converge, oscillate or diverge', () => {
  near(m.gradientStep(-2, 0.2), 0);
  near(m.loss(-2), 25);
  for (const rate of [0.05, 0.2, 0.8]) {
    let w = -2;
    for (let i = 0; i < 100; i++) w = m.gradientStep(w, rate);
    assert.ok(m.loss(w) < 1e-3);
  }
  assert.ok(m.gradientStep(-2, 0.8) > 3);
  assert.ok(m.loss(m.gradientStep(-2, 1.1)) > 25);
});
test('memory: 16 bytes per trained parameter, 2 when frozen, and bad input is refused', () => {
  for (const mode of ['fp32', 'mixed']) near(m.memory(1000, mode).total, 16e9 / 2 ** 30);
  near(m.memory(1000, 'frozen').total, 2e9 / 2 ** 30);
  for (const x of [NaN, Infinity, -1, 0, 100001]) assert.throws(() => m.memory(x, 'fp32'));
});
test('attention: a position sees itself and the past only', () => {
  for (let q = 0; q < 6; q++) assert.equal([0, 1, 2, 3, 4, 5].filter((k) => m.allowed(q, k)).length, q + 1);
});
test('xor: a line stays near chance, a small hidden layer solves it for every seed on offer', () => {
  const data = m.xorData(200, 5);
  const run = (hidden, seed) => {
    const net = m.makeNet(hidden, seed);
    for (let i = 0; i < 3000; i++) m.netStep(net, data, 1);
    return m.netAccuracy(net, data);
  };
  assert.ok(run(0, 1) < 0.7);
  for (const seed of [1, 2, 3]) assert.ok(run(8, seed) > 0.95);
});
test('xor: the gradient agrees with a finite difference', () => {
  const data = m.xorData(20, 9);
  const cost = (net) => data.reduce((s, { x, y }) => { const { p } = m.netForward(net, x); return s - (y ? Math.log(p) : Math.log(1 - p)); }, 0) / data.length;
  const net = m.makeNet(3, 4);
  const bump = (d) => { const c = structuredClone(net); c.inner[1][0] += d; return cost(c); };
  const slope = (bump(1e-5) - bump(-1e-5)) / 2e-5;
  const before = net.inner[1][0];
  m.netStep(net, data, 1);
  near(before - net.inner[1][0], slope, 1e-6);
});
test('split: copies across a random split look like skill; a group split shows chance', () => {
  let row = 0;
  let group = 0;
  for (let seed = 1; seed <= 20; seed++) {
    const s = m.leakyScores({ groups: 60, copies: 6, seed });
    row += s.row.accuracy / 20;
    group += s.group.accuracy / 20;
  }
  assert.ok(row > 0.93, `row ${row}`);
  assert.ok(Math.abs(group - 0.5) < 0.1, `group ${group}`);
});
test('bootstrap: the interval holds the mean and narrows with more cases', () => {
  const width = (n) => { const b = m.bootstrap(m.pairedDifferences(n, 0.02, 0.1, 3), 1000, 1); assert.ok(b.low <= b.mean && b.mean <= b.high); return b.high - b.low; };
  assert.ok(width(400) < width(25) / 2);
});
test('outline: the one-pixel shift from the chapter', () => {
  near(m.boxIou(96, 1, 0), 0.9793814433, 1e-9);
  near(m.boundaryF1(96, 1, 0), 0.5, 0.005);
  near(m.boundaryF1(96, 1, 0, 1), 1);
  near(m.boxIou(10, 0, 0), 1);
  near(m.boxIou(10, 10, 0), 0);
});
test('context: color is out of reach at 128 bytes and visible at 192; the room is visible at both', () => {
  assert.equal(m.contextRecord(128).color.visible, false);
  assert.equal(m.contextRecord(192).color.visible, true);
  assert.equal(m.contextRecord(128).room.visible, true);
});
test('speedup: the untouched part sets the ceiling, and set-up has to be earned back', () => {
  near(m.amdahl(0.5, 1e12), 2, 1e-6);
  near(m.amdahl(0.77, 1e12), 1 / 0.23, 1e-6);
  near(m.breakEven(100, 3, 1), 50);
  assert.equal(m.breakEven(1, 1, 2), Infinity);
});
test('missing input: no single answer beats the bound', () => {
  const [a, b] = [0.9, 0.1];
  const { error } = m.sameInput(a, b);
  for (let g = 0; g <= 1; g += 0.001) assert.ok(Math.max(Math.abs(g - a) / a, Math.abs(g - b) / b) >= error - 1e-9);
});
test('rollout: a small state error can be a large change error, and damping looks safe', () => {
  const r = m.rollout({ angle: 0.05, phase: 0.1, gain: 1, steps: 300 });
  assert.ok(r.stateError < 0.006 && r.changeError > 0.09);
  near(r.path[300].energy, 1);
  const worst = (gain) => Math.max(...m.rollout({ angle: 0.05, phase: 0.1, gain, steps: 700 }).path.map((p) => p.error));
  assert.ok(worst(0.98) < worst(1), 'the model that fades has the smaller worst error');
});
test('carry: two quarter steps blur more than one half step, and both conserve the total', () => {
  const pulse = [0, 0, 1, 0, 0, 0];
  assert.deepEqual(m.carry(pulse, 0.5, 1), [0, 0, 0.5, 0.5, 0, 0]);
  assert.deepEqual(m.carry(pulse, 0.5, 2), [0, 0, 0.5625, 0.375, 0.0625, 0]);
  near(m.carry(pulse, 3.7, 9).reduce((a, b) => a + b, 0), 1);
  assert.deepEqual(m.carry(pulse, 2, 1), [0, 0, 0, 0, 1, 0]);
});
test('denoiser: heavy noise returns the average, light noise the nearest point, and paths land on data', () => {
  const points = [[-1, 0], [1, 0]];
  near(m.bestDenoiser([0.1, 0], points, 50)[0], 0, 0.01);
  near(m.bestDenoiser([0.9, 0], points, 0.05)[0], 1);
  const data = m.moons(120, 2);
  const end = m.denoisePath([1.5, -2], data, m.sigmaSteps(3, 0.02, 30)).at(-1);
  assert.ok(Math.min(...data.map((p) => Math.hypot(p[0] - end[0], p[1] - end[1]))) < 0.05);
});
