// The browser code must give the same answers as the Python code that trained and scored the network.
import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { SIZE, listen, resample } from "../web/js/sound.js";
import { areas, gain, gaps, harmonics, render, REST } from "../web/js/mouth.js";
import { TongueNet, VowelNet, Vowels, vowelMoments } from "../web/js/net.js";
import { CLEAR, advise } from "../web/js/coach.js";
import { EXAMPLES, KEY_WORDS, Library } from "../web/js/library.js";

const read = (p) => readFileSync(new URL(p, import.meta.url));
const fixtures = JSON.parse(read("fixtures/fixtures.json")), refs = JSON.parse(read("../web/data/vowels.json"));
const bytes = (p) => { const b = read(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const net = new TongueNet(bytes("../web/data/tongue-net.bin"), refs.tongue), hearer = new VowelNet(bytes("../web/data/vowel-net.bin"), refs.vowel), vowels = new Vowels(refs);
const library = new Library(read("../web/data/words.txt").toString());
const wav = (w) => { const b = read(`fixtures/${w}.wav`); return Float32Array.from({ length: (b.length - 44) / 2 }, (_, i) => b.readInt16LE(44 + i * 2) / 32768); };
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

for (const { word, span, vowel, gap, says } of fixtures.words) test(`a whole vowel is heard as in Python in "${word}"`, () => {
  const got = hearer.hear(vowelMoments(frames(wav(word)), span));
  near([...got.gap], gap, 5e-3); near([...got.says], says, 2e-2);
  assert.equal(refs.vowels[got.says.indexOf(Math.max(...got.says))], vowel);
});

test("every word has a rival with another vowel, a place for its vowel, and a recording if it says so", () => {
  for (const word of library.list) {
    const { left, right } = library.pair(word), [from, to] = left.span;
    assert.ok(refs.aim[left.vowel] && refs.aim[right.vowel] && left.vowel !== right.vowel && word !== right.word, word);
    assert.ok(from >= 0 && from < to && to <= 1, word);
    assert.equal(left.recorded, existsSync(new URL(`../web/voices/${word}.mp3`, import.meta.url)), word);
  }
  for (const word of [...EXAMPLES, ...Object.values(KEY_WORDS)]) assert.ok(library.words.has(word), word);
});
test("typing finds words by how they start", () => {
  assert.ok(library.matches("shee").includes("sheep")); assert.equal(library.matches("sheep")[0], "sheep"); assert.deepEqual(library.matches("zzz"), []);
});

test("silence is refused, not read", () => assert.equal(vowelMoments(frames(new Float32Array(16000)), [0.1, 0.9]), null));

const shapeFor = (vowel, rival) => advise({ gap: refs.aim[rival], target: refs.aim[vowel], other: refs.aim[rival], usual: refs.usual, score: 0, goal: "a", rival: "b" });
test("advice points from the other vowel toward the target", () => {
  assert.match(shapeFor("iy", "ih"), /further forward/);
  assert.match(shapeFor("ih", "iy"), /Lower the front/);
  assert.match(shapeFor("eh", "ae"), /Bring the whole tongue forward/);
  assert.match(shapeFor("ae", "eh"), /Draw the back of the tongue/);
});
test("a vowel on target is confirmed, not corrected", () => {
  const target = refs.aim.iy, other = refs.aim.ih;
  assert.match(advise({ gap: target, target, other, usual: refs.usual, score: CLEAR + 0.01, goal: "sheep", rival: "ship" }), /^That reads as “sheep”/);
  assert.match(advise({ gap: other, target, other, usual: refs.usual, score: 0.5, goal: "sheep", rival: "ship" }), /^That falls between/);
});
