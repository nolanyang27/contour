// Slows speech down without lowering its pitch (waveform-similarity overlap-add).
const WINDOW = 640, STEP = WINDOW / 2, REACH = 220;          // samples at 16 kHz: 40 ms pieces, moved by up to 14 ms
const HANN = Float32Array.from({ length: WINDOW }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / WINDOW));

/** Returns `samples` played at `speed` (0.5 is half as fast). Each piece is lifted from the spot nearby that continues the last one best. */
export function slow(samples, speed) {
  const pad = WINDOW + REACH, x = new Float32Array(samples.length + 2 * pad), length = Math.round(samples.length / speed), out = new Float32Array(length + WINDOW);
  x.set(samples, pad);
  let next = null;
  for (let to = 0; to < length; to += STEP) {
    const want = pad - STEP + Math.round(to * speed);
    let at = want;
    if (next !== null) {
      let best = -Infinity;
      for (let d = -REACH; d <= REACH; d++) {
        const p = want + d;
        if (p < 0 || p + WINDOW > x.length) continue;
        let dot = 0, power = 1e-6;
        for (let i = 0; i < WINDOW; i += 2) { dot += x[p + i] * x[next + i]; power += x[p + i] ** 2; }
        const fit = dot / Math.sqrt(power);
        if (fit > best) { best = fit; at = p; }
      }
    }
    for (let i = 0; i < WINDOW; i++) out[to + i] += x[at + i] * HANN[i];
    next = Math.min(at + STEP, x.length - WINDOW);
  }
  return out.subarray(STEP, STEP + length);
}
