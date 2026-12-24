// Where the vocal tract runs inside the scanned head, in centimetres (x towards the lips, y up).
// The upper wall is fixed: back of the throat, soft palate, hard palate, teeth, upper lip.
// The model says how far below that wall the tongue sits at each point.
import { TUBES } from "./mouth.js";

export const mix = (a, b, t) => a + (b - a) * t;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

/** A smooth curve through the given points. */
export function curve(p, steps = 8) {
  const out = [];
  for (let i = 0; i < p.length - 1; i++) {
    const [a, b, c, d] = [p[Math.max(0, i - 1)], p[i], p[i + 1], p[Math.min(p.length - 1, i + 2)]];
    for (let k = 0; k < steps; k++) {
      const t = k / steps, u = t * t, v = u * t;
      out.push([0, 1].map((n) => 0.5 * (2 * b[n] + (c[n] - a[n]) * t + (2 * a[n] - 5 * b[n] + 4 * c[n] - d[n]) * u + (3 * b[n] - a[n] - 3 * c[n] + d[n]) * v)));
    }
  }
  return [...out, p.at(-1)];
}
/** The same curve as `n + 1` evenly spaced points. */
export function even(p, n) {
  const at = [0];
  for (let i = 1; i < p.length; i++) at.push(at[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]));
  const out = [];
  for (let i = 0, k = 0; i <= n; i++) {
    const want = (at.at(-1) * i) / n;
    while (k < p.length - 2 && at[k + 1] < want) k++;
    const t = (want - at[k]) / (at[k + 1] - at[k] || 1);
    out.push([mix(p[k][0], p[k + 1][0], t), mix(p[k][1], p[k + 1][1], t)]);
  }
  return out;
}

const PATH = [[-0.35, -6.6], [-0.05, -5.6], [0.14, -4.4], [0.24, -3.2], [0.32, -2.0], [0.56, -0.98], [1.12, -0.2], [2.0, 0.26], [3.0, 0.5], [4.1, 0.62], [5.2, 0.6], [6.15, 0.36], [6.9, -0.08], [7.45, -0.6], [8.0, -1.0], [8.5, -1.32], [9.0, -1.22], [9.5, -1.2]];
export const FINE = 180;
export const wall = (() => {
  const p = even(curve(PATH), FINE), out = p.map(([x, y], i) => {
    const a = p[Math.max(0, i - 3)], b = p[Math.min(FINE, i + 3)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return { s: i / FINE, x, y, nx: (b[1] - a[1]) / l, ny: -(b[0] - a[0]) / l };
  });
  return out;
})();
export const wallAt = (s) => wall[Math.round(clamp(s, 0, 1) * FINE)];
export function gapAt(gap, s) {
  const p = clamp(s * TUBES - 0.5, 0, TUBES - 1), i = Math.floor(p);
  return mix(gap[i], gap[Math.min(TUBES - 1, i + 1)], p - i);
}

export const TIP = 0.872, ROOT = 0.2;
const HINGE = [0.5, 2.9];                                    // the jaw joint
export const hinge = HINGE;
export function swing([x, y], angle) {
  const c = Math.cos(angle), s = Math.sin(angle), dx = x - HINGE[0], dy = y - HINGE[1];
  return [HINGE[0] + dx * c + dy * s, HINGE[1] - dx * s + dy * c];
}
/** How far the jaw has to drop for these gaps, as an angle. */
export function jawAngle(gap) {
  const lips = Math.min(1.8, gapAt(gap, 0.985)), front = Math.min(2.2, gapAt(gap, 0.76));
  return clamp(0.1 + 0.42 * lips + 0.3 * (front - 0.5), 0.05, 1.35) / 8.6;
}
/** How far below the roof the tongue is drawn. Narrow places are drawn a little narrower, so that the vowel is easy to read. */
const TIGHT = 0.2;
export const drawn = (gap) => (0.95 * gap * gap) / (gap + TIGHT);
/** The gap that is drawn this far below the roof. */
export const undrawn = (depth) => (depth + Math.sqrt(depth * depth + 3.8 * TIGHT * depth)) / 1.9;
/** Top of the tongue as `n + 1` points from the root to the tip. */
export function surface(gap, n = 72, from = ROOT) {
  const jaw = jawAngle(gap), raw = [];
  for (let i = 0; i <= n; i++) {
    const s = mix(from, TIP, i / n), p = wallAt(s), d = Math.max(0.17, drawn(clamp(gapAt(gap, s), 0.05, 2.7)));
    const q = [p.x + p.nx * d, p.y + p.ny * d];
    raw.push(q);
  }
  // The blade runs down to rest behind the lower teeth, however open the front of the mouth is.
  const k = Math.round(n * 0.79), hold = raw[k], low = clamp(Math.min(raw[n][1], hold[1] - 0.75), -2.3, -1.45), [reach] = swing([7.62, low], jaw);
  const tip = [reach, low];
  for (let i = k + 1; i <= n; i++) { const t = (i - k) / (n - k); raw[i] = [0, 1].map((c) => mix(raw[i][c], mix(hold[c], tip[c], c ? t ** 1.3 : t), smooth(0, 0.5, t))); }
  // smooth it, then give back the height of the arch that smoothing takes away
  const calm = (line) => { for (let r = (n / 72) ** 2 * 110; r > 0; r--) for (let i = 1; i < n; i++) { const [a, b, c] = [line[i - 1], line[i], line[i + 1]]; line[i] = [(a[0] + 2 * b[0] + c[0]) / 4, (a[1] + 2 * b[1] + c[1]) / 4]; } return line; };
  const rough = raw.map((p) => [...p]); calm(raw);
  calm(rough.map((p, i) => [p[0] - raw[i][0], p[1] - raw[i][1]])).forEach((d, i) => { raw[i][0] += d[0]; raw[i][1] += d[1]; });
  // never through the lower front teeth, wherever the jaw has taken them
  for (const p of raw) { const [bx, by] = swing(p, -jaw), stop = 7.72 - 0.42 * smooth(-1.2, -2.4, by); if (by < -1.0 && bx > stop) [p[0], p[1]] = swing([stop, by], jaw); }
  return even(raw, n);
}
