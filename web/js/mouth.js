// A simulated mouth: 44 short tubes from the voice box (0) to the lips (43).
// Port of model/mouth.py, which generated the training data.
export const TUBES = 44;
export const REST = { bodyAt: 0.5, bodyUp: 0, tipAt: 0.85, tipUp: 0, lips: 1.25, push: 0, length: 16.5 };
const SPEED = 35000, DENSITY = 0.00114;
const at = (i) => (i + 0.5) / TUBES;
const sig = (x) => 1 / (1 + Math.exp(-x));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

/** Gap in cm between the tongue (or lower lip) and the opposite wall, per tube. */
export function gaps(m) {
  return Float32Array.from({ length: TUBES }, (_, i) => {
    const s = at(i);
    if (s < 0.11) return 0.75;
    if (s > 0.945) return clamp(m.lips, 0, 2.8);
    const taper = sig((s - 0.13) / 0.02) * sig((0.93 - s) / 0.02);
    const body = m.bodyUp * Math.cos(clamp((2 * Math.PI * (s - m.bodyAt)) / 0.95, -Math.PI, Math.PI)) * taper;
    return clamp(1.25 - body - m.tipUp * Math.exp(-(((s - m.tipAt) / 0.045) ** 2)), 0, 2.8);
  });
}

export function areas(gap) {
  return Float32Array.from(gap, (d, i) => {
    const s = at(i), side = s > 0.6 && s < 0.94 ? 0.22 : 0.06;
    return Math.max(1.8 * Math.max(d, 0.05) ** 1.5, side);
  });
}

/** Gain in dB from voice box to lips at one frequency. Lossy tubes joined end to end. */
export function gain(area, length, f) {
  const step = length / TUBES, w = 2 * Math.PI * f, k = w / SPEED;
  const last = area[TUBES - 1], a = Math.sqrt(last / Math.PI);
  let pr = ((DENSITY * SPEED) / last) * (k * a) ** 2 / 4, pi = ((DENSITY * SPEED) / last) * 0.61 * k * a, ur = 1, ui = 0;
  for (let i = TUBES - 1; i >= 0; i--) {
    const r = Math.sqrt(area[i] / Math.PI), z = (DENSITY * SPEED) / area[i];
    const loss = (3e-5 * Math.sqrt(f)) / r + 0.0022 / r / (1 + (f / 500) ** 2) + 4e-4;
    const x = loss * step, y = k * step;
    const cr = Math.cosh(x) * Math.cos(y), ci = Math.sinh(x) * Math.sin(y);
    const sr = Math.sinh(x) * Math.cos(y), si = Math.cosh(x) * Math.sin(y);
    const npr = cr * pr - ci * pi + z * (sr * ur - si * ui), npi = cr * pi + ci * pr + z * (sr * ui + si * ur);
    const nur = (sr * pr - si * pi) / z + cr * ur - ci * ui, nui = (sr * pi + si * pr) / z + cr * ui + ci * ur;
    pr = npr; pi = npi; ur = nur; ui = nui;
  }
  return -10 * Math.log10(ur * ur + ui * ui + 1e-18);
}

/** Loudness of each harmonic of a voice at pitch f0 coming out of this mouth, loudest = 1. */
export function harmonics(gap, length, f0, count = 60) {
  const area = areas(gap), db = [];
  for (let n = 1; n <= count; n++) {
    const f = n * f0;
    db.push(f > 5500 ? -200 : gain(area, length, f) - 5 * Math.log2(n));
  }
  const top = Math.max(...db);
  return Float32Array.from(db, (v) => 10 ** ((v - top) / 20));
}

export function render(amps, f0, samples, rate) {
  const out = new Float32Array(samples);
  amps.forEach((a, n) => {
    if (a < 1e-5) return;
    const w = (2 * Math.PI * (n + 1) * f0) / rate, phase = n * n * 0.7;
    for (let i = 0; i < samples; i++) out[i] += 0.1 * a * Math.sin(w * i + phase);
  });
  return out;
}
