// The network: 48 sound bands in, tongue shape out, with its own uncertainty.
import { TUBES } from "./mouth.js";

function erf(x) {
  const t = 1 / (1 + 0.5 * Math.abs(x));
  const y = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - y : y - 1;
}
const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

export class TongueNet {
  constructor(buffer, sizes) {
    const all = new Float32Array(buffer);
    let at = 0;
    this.layers = sizes.slice(1).map((out, i) => {
      const inp = sizes[i], w = all.subarray(at, (at += inp * out)), b = all.subarray(at, (at += out));
      return { inp, out, w, b };
    });
  }
  run(bands) {
    let x = bands;
    this.layers.forEach(({ inp, out, w, b }, n) => {
      const y = new Float32Array(out), last = n === this.layers.length - 1;
      for (let i = 0; i < out; i++) {
        let s = b[i];
        for (let j = 0, k = i * inp; j < inp; j++, k++) s += w[k] * x[j];
        y[i] = last ? s : gelu(s);
      }
      x = y;
    });
    const half = x.length / 2;
    return {
      gap: x.slice(0, TUBES),
      spread: x.slice(half, half + TUBES).map((v) => Math.exp(Math.min(3, Math.max(-7, v)) / 2)),
    };
  }
}

const median = (v) => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
export const medianShape = (shapes) => Float32Array.from({ length: TUBES }, (_, i) => median(shapes.map((g) => g[i])));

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
  /** 0 means clearly `left`, 1 means clearly `right`. */
  between(gap, left, right) { return 1 / (1 + Math.exp(this.fit(gap, left) - this.fit(gap, right))); }
  nearest(gap) { return Object.keys(this.shapes).map((v) => [v, this.fit(gap, v)]).sort((a, b) => b[1] - a[1])[0][0]; }
}

/** Where to read the vowel: five moments spread over the middle of the voiced part. Same rule as model/frames.py. */
export function vowelMoments(frames, [from, to] = [0.3, 0.7]) {
  const top = Math.max(...frames.map((f) => f.loudness));
  const ok = frames.filter((f) => f.voicing > 0.6 && f.loudness > 0.2 * top);
  if (ok.length < 5) return null;
  return [0, 1, 2, 3, 4].map((i) => ok[Math.round((from + ((to - from) * i) / 4) * (ok.length - 1))]);
}
