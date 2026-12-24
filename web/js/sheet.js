// Surfaces that change shape every frame, and the textures drawn on them.
import * as T from "../vendor/three.js";
import { even } from "./tract.js";

/** A sheet of (n + 1) x (m + 1) points that can be moved every frame. */
export class Sheet {
  constructor(n, m, material) {
    this.n = n; this.m = m;
    const count = (n + 1) * (m + 1), index = [];
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const a = i * (m + 1) + j, b = a + m + 1; index.push(a, b, a + 1, b, b + 1, a + 1); }
    this.geometry = new T.BufferGeometry();
    this.pos = new Float32Array(count * 3); this.uv = new Float32Array(count * 2); this.extra = new Float32Array(count * 2).fill(1);
    for (let i = 1; i < this.extra.length; i += 2) this.extra[i] = 0;
    for (const [k, v, s] of [["position", this.pos, 3], ["uv", this.uv, 2], ["extra", this.extra, 2]]) { const a = new T.BufferAttribute(v, s); a.setUsage(T.DynamicDrawUsage); this.geometry.setAttribute(k, a); }
    this.geometry.setIndex(index);
    this.mesh = new T.Mesh(this.geometry, material); this.mesh.frustumCulled = false;
  }
  set(i, j, x, y, z, u, v, shade = 1) {
    const k = i * (this.m + 1) + j;
    this.pos[k * 3] = x; this.pos[k * 3 + 1] = y; this.pos[k * 3 + 2] = z;
    this.uv[k * 2] = u; this.uv[k * 2 + 1] = v; this.extra[k * 2] = shade;
  }
  done() {
    for (const a of ["position", "uv", "extra"]) this.geometry.attributes[a].needsUpdate = true;
    this.geometry.computeVertexNormals();
  }
}

function picture(size, draw, srgb = true) {
  const c = document.createElement("canvas"); c.width = c.height = size; draw(c.getContext("2d"), size);
  const t = new T.CanvasTexture(c); t.wrapS = t.wrapT = T.RepeatWrapping; t.anisotropy = 8; if (srgb) t.colorSpace = T.SRGBColorSpace;
  return t;
}
let seed = 7; const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
/** Muscle fibres, fanning out from where the tongue is anchored to the jaw. */
export const fibres = () => picture(1024, (c, n) => {
  c.fillStyle = "#e04a5a"; c.fillRect(0, 0, n, n);
  for (let i = 0; i < 2600; i++) {
    const x = rand() * n, y = rand() * n, l = n * (0.1 + rand() * 0.4), light = rand();
    c.strokeStyle = light > 0.6 ? `rgba(255,190,180,${0.05 + rand() * 0.16})` : `rgba(96,10,30,${0.05 + rand() * 0.2})`; c.lineWidth = 0.6 + rand() * 3;
    c.beginPath(); c.moveTo(x, y); c.bezierCurveTo(x + rand() * 6 - 3, y + l / 3, x + rand() * 10 - 5, y + l / 1.5, x + rand() * 10 - 5, y + l); c.stroke();
  }
});
export const grain = () => picture(512, (c, n) => {
  c.fillStyle = "#808080"; c.fillRect(0, 0, n, n);
  for (let i = 0; i < 9000; i++) { const r = 1.2 + rand() * 3, x = rand() * n, y = rand() * n, v = 110 + rand() * 120; const g = c.createRadialGradient(x, y, 0, x, y, r); g.addColorStop(0, `rgba(${v},${v},${v},.7)`); g.addColorStop(1, `rgba(${v},${v},${v},0)`); c.fillStyle = g; c.fillRect(x - r, y - r, r * 2, r * 2); }
}, false);

/** A glowing line that follows a list of points on the cut face. */
export class Glow {
  constructor(color, n, { width = 0.075, glow = 0.42, dashed = false, lift = 0.15 } = {}) {
    this.n = n; this.wide = glow;
    this.material = new T.ShaderMaterial({
      transparent: true, depthWrite: false, side: T.DoubleSide,
      uniforms: { color: { value: new T.Color(color) }, core: { value: width / glow }, power: { value: 1 }, lift: { value: lift }, dashed: { value: dashed ? 1 : 0 } },
      vertexShader: "varying vec2 q; void main() { q = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: `uniform vec3 color; uniform float core, power, dashed, lift; varying vec2 q;
        void main() {
          float d = abs(q.y), w = fwidth(d), line = 1.0 - smoothstep(core - w, core + w, d), halo = pow(max(0.0, 1.0 - d), 3.0) * 0.42;
          float ends = smoothstep(0.0, 0.05, q.x) * smoothstep(1.0, 0.95, q.x);
          float gap = mix(1.0, smoothstep(0.42, 0.5, abs(fract(q.x * 26.0) - 0.5) + 0.2), dashed);
          gl_FragColor = vec4(mix(mix(color * 0.12, color, smoothstep(0.55, 0.2, d) * 0.6), mix(color, vec3(1.0), lift), line), clamp(line * gap + halo * 1.5, 0.0, 1.0) * ends * power);
          #include <colorspace_fragment>
        }`,
    });
    this.sheet = new Sheet(n, 2, this.material); this.mesh = this.sheet.mesh; this.mesh.renderOrder = 5;
  }
  set(points, z = 0.06) {
    const p = even(points, this.n);
    for (let i = 0; i <= this.n; i++) {
      const a = p[Math.max(0, i - 1)], b = p[Math.min(this.n, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / l, ny = (b[0] - a[0]) / l;
      for (let j = 0; j < 3; j++) this.sheet.set(i, j, p[i][0] + nx * (j - 1) * this.wide, p[i][1] + ny * (j - 1) * this.wide, z, i / this.n, j - 1);
    }
    this.sheet.done();
  }
}
