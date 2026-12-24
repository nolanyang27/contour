// Sound front end. Must match model/frontend.py: tests/parity.test.js checks it does.
export const RATE = 16000;
export const SIZE = 1024;
export const BANDS = 48;

const hann = Float64Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));
const mel = (f) => 1127 * Math.log1p(f / 700);

const bank = (() => {
  const lo = mel(80), hi = mel(5200), step = (hi - lo) / (BANDS + 1);
  return Array.from({ length: BANDS }, (_, b) => {
    const a = lo + b * step, c = a + step, e = c + step, w = [];
    for (let k = 0; k <= SIZE / 2; k++) {
      const m = mel((k * RATE) / SIZE);
      const v = Math.min((m - a) / step, (e - m) / step);
      if (v > 0) w.push([k, v]);
    }
    return w;
  });
})();

export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const h = len >> 1;
    for (let k = 0; k < h; k++) {
      const a = (-2 * Math.PI * k) / len, wr = Math.cos(a), wi = Math.sin(a);
      for (let i = k; i < n; i += len) {
        const j = i + h, xr = re[j] * wr - im[j] * wi, xi = re[j] * wi + im[j] * wr;
        re[j] = re[i] - xr; im[j] = im[i] - xi; re[i] += xr; im[i] += xi;
      }
    }
  }
}

const windowShape = selfCorrelation(hann);

function selfCorrelation(x) {
  const re = new Float64Array(2 * SIZE), im = new Float64Array(2 * SIZE);
  re.set(x);
  fft(re, im);
  for (let i = 0; i < re.length; i++) { re[i] = re[i] ** 2 + im[i] ** 2; im[i] = 0; }
  fft(re, im);
  return re;
}

/** 1024 samples at 16 kHz -> loudness, voicing (0 to 1) and 48 log bands with the mean removed. */
export function listen(x) {
  const w = new Float64Array(SIZE);
  let power = 0;
  for (let i = 0; i < SIZE; i++) { power += x[i] * x[i]; w[i] = x[i] * hann[i]; }
  const re = Float64Array.from(w), im = new Float64Array(SIZE);
  fft(re, im);
  const spec = new Float64Array(SIZE / 2 + 1);
  let total = 0;
  for (let k = 0; k < spec.length; k++) total += spec[k] = re[k] ** 2 + im[k] ** 2;
  const bands = new Float32Array(BANDS);
  let top = -Infinity, mean = 0;
  bank.forEach((row, b) => {
    let e = 1e-10 * total + 1e-12;
    for (const [k, v] of row) e += v * spec[k];
    top = Math.max(top, (bands[b] = Math.log(e)));
  });
  // Anything more than 33 dB under the loudest band is treated as room noise.
  for (let b = 0; b < BANDS; b++) mean += (bands[b] = Math.log(Math.exp(bands[b] - top) + 5e-4)) / BANDS;
  for (let b = 0; b < BANDS; b++) bands[b] -= mean;

  const ac = selfCorrelation(w);
  let voicing = 0, lag = 0;
  for (let l = 40; l < 250; l++) {
    const r = ac[l] / windowShape[l] / (ac[0] / windowShape[0] + 1e-12);
    if (r > voicing) { voicing = r; lag = l; }
  }
  return { bands, loudness: Math.sqrt(power / SIZE), voicing, pitch: lag ? RATE / lag : 0 };
}

/** Windowed-sinc resampling to 16 kHz. */
export function resample(x, from) {
  if (from === RATE) return Float32Array.from(x);
  const ratio = from / RATE, cut = Math.min(1, 1 / ratio) * 0.95, half = Math.ceil(12 / cut);
  const out = new Float32Array(Math.floor(x.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const c = i * ratio, a = Math.max(0, Math.ceil(c - half)), b = Math.min(x.length - 1, Math.floor(c + half));
    let s = 0;
    for (let j = a; j <= b; j++) {
      const t = (j - c) * cut, u = (j - c) / half;
      s += x[j] * cut * (t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t)) * (0.5 + 0.5 * Math.cos(Math.PI * u));
    }
    out[i] = s;
  }
  return out;
}
