// The browser code must give the same answers as the Python code that trained and scored the network.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { SIZE, listen, resample } from "../web/js/sound.js";
import { areas, gain, gaps, harmonics, render, REST } from "../web/js/mouth.js";
import { TongueNet, Vowels, vowelMoments, medianShape } from "../web/js/net.js";
import { PAIRS, advise } from "../web/js/coach.js";

const read = (p) => readFileSync(new URL(p, import.meta.url));
const fixtures = JSON.parse(read("fixtures.json")), refs = JSON.parse(read("../web/data/vowels.json"));
const bin = read("../web/data/tongue-net.bin");
const net = new TongueNet(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), refs.sizes), vowels = new Vowels(refs);
const wav = (w) => { const b = read(`../web/samples/${w}.wav`); return Float32Array.from({ length: (b.length - 44) / 2 }, (_, i) => b.readInt16LE(44 + i * 2) / 32768); };
const near = (a, b, tol) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) < tol, `${i}: ${x} vs ${b[i]}`));
function frames(x) {
  const pad = new Float32Array(x.length + SIZE), out = [];
  pad.set(x, SIZE / 2);
  for (let i = 0; i + SIZE <= pad.length; i += 160) { const f = listen(pad.subarray(i, i + SIZE)); out.push({ ...f, ...net.run(f.bands) }); }
  return out;
}

for (const f of fixtures.frames) test(`sound front end and network match Python on "${f.word}"`, () => {
  const got = frames(wav(f.word))[f.frame];
  near([...got.bands], f.bands, 2e-3);
  assert.ok(Math.abs(got.loudness - f.loudness) < 1e-5);
  assert.ok(Math.abs(got.voicing - f.voicing) < 1e-3);
  near([...got.gap], f.gap, 2e-3);
});

test("simulated mouth matches Python", () => {
  for (const { p, gap, db } of fixtures.mouths) {
    const [bodyAt, bodyUp, tipAt, tipUp, lips, push, length] = p, g = gaps({ bodyAt, bodyUp, tipAt, tipUp, lips, push, length });
    near([...g], gap, 1e-4);
    near(fixtures.f.map((f) => gain(areas(g), length + push, f)), db, 0.02);
  }
});

test("a resting 17 cm mouth resonates near 500, 1500 and 2500 Hz", () => {
  const a = areas(gaps({ ...REST, length: 17 })), peaks = [];
  for (let f = 200; f < 3000; f += 10) if (gain(a, 17, f) > gain(a, 17, f - 10) && gain(a, 17, f) > gain(a, 17, f + 10)) peaks.push(f);
  [500, 1500, 2500].forEach((f, i) => assert.ok(Math.abs(peaks[i] - f) < 150, `${peaks}`));
});

test("recordings at 44.1 and 48 kHz give the same reading as 16 kHz", () => {
  const f0 = 130, amps = harmonics(gaps({ ...REST, bodyAt: 0.72, bodyUp: 0.9 }), 16, f0);
  const want = net.run(listen(render(amps, f0, SIZE, 16000)).bands).gap;
  for (const rate of [44100, 48000]) {
    const y = resample(render(amps, f0, Math.ceil(rate * 0.2), rate), rate).slice(800, 800 + SIZE);
    near([...net.run(listen(y).bands).gap], want, 0.12);
  }
});

const spans = Object.fromEntries(Object.values(JSON.parse(read("../web/samples/samples.json"))).flat().map((c) => [c.word, c.span]));
test("sample voices land on their own side of each pair", () => {
  for (const [a, b, va, vb] of [["three", "six", "iy", "ih"], ["bed", "cat", "eh", "ae"], ["bird", "up", "er", "uh"], ["three", "two", "iy", "uw"]]) {
    const s = (w) => vowels.between(medianShape(vowelMoments(frames(wav(w)), spans[w]).map((f) => f.gap)), va, vb);
    assert.ok(s(a) < 0.5 && s(b) > 0.5, `${a} ${s(a)} ${b} ${s(b)}`);
  }
});

test("silence is refused, not read", () => assert.equal(vowelMoments(frames(new Float32Array(16000))), null));

const shapeFor = (vowel, rival) => advise({ gap: refs.aim[rival], target: refs.aim[vowel], other: refs.aim[rival], usual: refs.usual, score: 0, goal: "a", rival: "b" });
test("advice points from the other vowel towards the target", () => {
  assert.match(shapeFor("iy", "ih"), /further forward/);
  assert.match(shapeFor("ih", "iy"), /Lower the front/);
  assert.match(shapeFor("eh", "ae"), /Bring the whole tongue forward/);
  assert.match(shapeFor("ae", "eh"), /Draw the back of the tongue/);
});
test("a vowel on target is confirmed, not corrected", () => {
  for (const { left, right } of PAIRS) for (const [goal, rival] of [[left, right], [right, left]]) {
    const gap = refs.aim[goal.vowel], score = vowels.between(gap, rival.vowel, goal.vowel);
    assert.match(advise({ gap, target: gap, other: refs.aim[rival.vowel], usual: refs.usual, score, goal: goal.word, rival: rival.word }), /^That reads as/);
  }
});
