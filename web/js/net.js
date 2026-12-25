// The network: 48 sound bands in, tongue shape out, with its own uncertainty.
import { TUBES } from "./mouth.js";

function erf(x) {
  const t = 1 / (1 + 0.5 * Math.abs(x));
  const y = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - y : y - 1;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

/** Fully connected layers. The weights are stored as 16-bit integers, with one scale for each block of weights or biases. */
class Layers {
  constructor(buffer, { sizes, scales }, at = 0) {
    const all = new Int16Array(buffer);
    const take = (n, scale) => Float32Array.from(all.subarray(at, (at += n)), (v) => v * scale);
    this.layers = sizes.slice(1).map((out, i) => ({ inp: sizes[i], out, w: take(sizes[i] * out, scales[2 * i]), b: take(out, scales[2 * i + 1]) }));
    this.end = at;
  }
  forward(x) {
    this.layers.forEach(({ inp, out, w, b }, n) => {
      const y = new Float32Array(out), last = n === this.layers.length - 1;
      for (let i = 0; i < out; i++) {
        let s = b[i];
        for (let j = 0, k = i * inp; j < inp; j++, k++) s += w[k] * x[j];
        y[i] = last ? s : gelu(s);
      }
      x = y;
    });
    return x;
  }
}

/** Reads the tongue from a single moment of sound. Fast enough to follow a voice live. */
export class TongueNet extends Layers {
  run(bands) {
    const x = this.forward(bands), half = x.length / 2;
    return { gap: x.slice(0, TUBES) };
  }
}

/**
 * Hears a whole vowel: nine moments from its start to its end, and how long the voiced part lasted. Gives the tongue shape and a score for each vowel.
 * Several networks hear it, each at a few slightly different places, and their answers are averaged.
 */
export class VowelNet {
  constructor(buffer, { sizes, scales }) {
    const blocks = 2 * (sizes.length - 1);
    this.nets = [];
    for (let i = 0; i < scales.length; i += blocks) this.nets.push(new Layers(buffer, { sizes, scales: scales.slice(i, i + blocks) }, this.nets.at(-1)?.end));
    this.size = sizes.at(-1);
  }
  hear({ readings, voiced }) {
    const sum = new Float32Array(this.size), x = new Float32Array(readings[0].length * readings[0][0].bands.length + 1);
    for (const moments of readings) {
      moments.forEach((m, i) => x.set(m.bands, i * m.bands.length)); x[x.length - 1] = voiced / 40;
      for (const net of this.nets) net.forward(x).forEach((v, i) => (sum[i] += v));
    }
    const mean = sum.map((v) => v / (readings.length * this.nets.length));
    return { gap: mean.slice(0, TUBES), says: mean.slice(TUBES) };
  }
}

const ALIKE = ["ah", "uh", "aw"], STRAY = 2;
/** Compares a tongue shape with the reference shapes for each vowel. */
export class Vowels {
  constructor(refs) { Object.assign(this, refs); }
  fit(gap, vowel) {
    const mu = this.shapes[vowel], [a, b] = this.used, d = [];
    for (let i = a; i < b; i++) d.push(gap[i] - mu[i]);
    let q = 0;
    d.forEach((x, i) => { const row = this.precision[i]; for (let j = 0; j < d.length; j++) q += x * row[j] * d[j]; });
    return -q / 2;
  }
  /** The verdict on a whole vowel. 0 means clearly `left`, 1 means clearly `right`. */
  verdict(says, left, right) { return 1 / (1 + Math.exp(says[this.vowels.indexOf(left)] - says[this.vowels.indexOf(right)])); }
  /** Another vowel that fits much better than either word, if there is one. Vowels that many Americans say alike don't count against each other. */
  stray(says, left, right) {
    const [of, at] = [(v) => says[this.vowels.indexOf(v)], ALIKE], top = this.vowels.reduce((a, b) => (of(b) > of(a) ? b : a));
    const same = [left, right].some((v) => v === top || (at.includes(v) && at.includes(top)));
    return !same && of(top) > Math.max(of(left), of(right)) + STRAY ? top : null;
  }
  /** The same question for a tongue shape. */
  between(gap, left, right) { return 1 / (1 + Math.exp(this.fit(gap, left) - this.fit(gap, right))); }
  /** How likely each vowel is, adding up to 1. */
  odds(gap) {
    const fits = Object.keys(this.shapes).map((v) => [v, this.fit(gap, v)]), top = Math.max(...fits.map(([, f]) => f)), all = fits.map(([v, f]) => [v, Math.exp(f - top)]), sum = all.reduce((s, [, p]) => s + p, 0);
    return Object.fromEntries(all.map(([v, p]) => [v, p / sum]));
  }
  nearest(gap) { return Object.keys(this.shapes).map((v) => [v, this.fit(gap, v)]).sort((a, b) => b[1] - a[1])[0][0]; }
}

const loudAndPitched = (frames) => {
  const top = Math.max(...frames.map((f) => f.loudness));
  return frames.flatMap((f, i) => (f.voicing > 0.6 && f.loudness > 0.2 * top ? [i] : []));
};
const FRAMES = 32, MOMENTS = 9, SHIFTS = [[0, 0], [-0.15, -0.15], [0.15, 0.15], [-0.2, 0.2], [0.15, -0.15]];
const round = (x) => Math.floor(x + 0.500001);
/** Where to read the vowel: nine moments between two points of the voiced part, five times over with the points moved a little. Same rule as model/recordings.py. */
export function vowelMoments(frames, [from, to]) {
  const ok = loudAndPitched(frames);
  if (ok.length < 6) return null;
  const thinned = Array.from({ length: FRAMES }, (_, i) => frames[ok[round((i / (FRAMES - 1)) * (ok.length - 1))]]);
  const readings = SHIFTS.map(([a, b]) => {
    const start = from + a * (to - from), end = to + b * (to - from);
    return Array.from({ length: MOMENTS }, (_, i) => thinned[round(Math.min(1, Math.max(0, start + ((end - start) * i) / (MOMENTS - 1))) * (FRAMES - 1))]);
  });
  return { readings, voiced: ok.length };
}

const ease = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a || 1))); return t * t * (3 - 2 * t); };
/**
 * The movement to show while a recording plays: from rest into the vowel, through it, and to a stop on the reading that was given.
 * Consonants are left out, because the network only knows vowels and would throw the tongue about.
 */
export function movement(frames, rest, reading, [from, to]) {
  const ok = loudAndPitched(frames), first = ok[Math.round(from * (ok.length - 1))], last = ok[Math.round(to * (ok.length - 1))], inside = ok.filter((i) => i >= first && i <= last);
  const steady = (at) => {
    const near = new Float32Array(TUBES); let sum = 0;
    for (const i of inside) { const w = Math.exp(-(((i - at) / 5) ** 2)); sum += w; for (let k = 0; k < TUBES; k++) near[k] += w * frames[i].gap[k]; }
    return near.map((v) => v / sum);
  };
  return frames.map((f, i) => {
    const vowel = steady(Math.min(last, Math.max(first, i))), into = ease(Math.min(ok[0], first - 8) - 6, first, i), settle = 0.5 + 0.5 * ease(last - 6, last + 6, i);
    return { gap: vowel.map((v, k) => rest[k] + (v + (reading[k] - v) * settle - rest[k]) * into), loud: ok.includes(i) ? 1 : 0 };
  });
}
