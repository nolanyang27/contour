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

const PATH = [[0.75, -6.3], [0.5, -5.5], [0.3, -4.4], [0.24, -3.0], [0.24, -1.6], [0.34, -0.6], [0.78, 0.02], [1.6, 0.42], [2.6, 0.56], [3.7, 0.5], [5.0, 0.52], [6.1, 0.36], [6.9, -0.06], [7.45, -0.6], [8.0, -1.0], [8.5, -1.32], [9.0, -1.22], [9.5, -1.2]];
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
/** Top of the tongue as `n + 1` points from the root to the tip. */
export function surface(gap, n = 72, from = ROOT) {
  const jaw = jawAngle(gap), raw = [];
  for (let i = 0; i <= n; i++) {
    const s = mix(from, TIP, i / n), p = wallAt(s), d = clamp(gapAt(gap, s), 0.05, 2.7) * 0.95;
    const q = [p.x + p.nx * d, p.y + p.ny * d];
    raw.push(q);
  }
  // The blade runs down to rest behind the lower teeth, however open the front of the mouth is.
  const k = Math.round(n * 0.84), hold = raw[k], low = Math.max(raw[n][1], hold[1] - 1.15), [reach] = swing([7.45, clamp(low, -2.4, -1.2)], jaw);
  const tip = [Math.min(raw[n][0] + 0.25, low < -0.9 ? reach : reach + 0.25), low];
  for (let i = k + 1; i <= n; i++) { const t = (i - k) / (n - k); raw[i] = [0, 1].map((c) => mix(raw[i][c], mix(hold[c], tip[c], c ? t ** 1.5 : t), smooth(0, 0.5, t))); }
  for (let r = 0; r < 4; r++) for (let i = 1; i < n; i++) raw[i] = [0, 1].map((c) => (raw[i - 1][c] + 2 * raw[i][c] + raw[i + 1][c]) / 4);
  return even(raw, n);
}
