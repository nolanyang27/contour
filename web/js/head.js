// The head: a polished face that opens to show the parts that shape a vowel. The face, jaw and teeth come
// from scans (see anatomy/); the tongue, lips and lining are rebuilt every frame from the model's estimate.
import * as T from "../vendor/three.js";
import { backdrop, enamel, mask, polished, profile, solid, traced, uniforms } from "./materials.js";
import { Particles } from "./particles.js";
import { Glow, Sheet, fibres, grain } from "./sheet.js";
import { clamp, curve, even, gapAt, jawAngle, mix, smooth, surface, swing, wall, wallAt } from "./tract.js";

const BLUE = "#5b9dff", OPEN = 36;                          // cm from the lips at which the whole head is open
const BONES = { jaw: () => solid("#4c4d53", { roughness: 0.45, transparent: true }, { root: [-1.7, -0.7] }), upper: () => enamel([-0.62, 0.35]), lower: () => enamel([-2.15, -2.75]) };

async function scan(base) {
  const [info, data] = await Promise.all([fetch(base + "head.json").then((r) => r.json()), fetch(base + "head.bin").then((r) => r.arrayBuffer())]);
  const out = {}, pad = (n) => (n + 3) & ~3;
  for (const [name, p] of Object.entries(info.parts)) {
    let at = p.at;
    const q = new Uint16Array(data, at, p.vertices * 3), pos = new Float32Array(q.length); at += pad(q.byteLength);
    for (let i = 0; i < q.length; i++) pos[i] = mix(info.lo[i % 3], info.hi[i % 3], q[i] / 65535);
    const a = new Uint8Array(data, at, p.vertices * 5), nor = new Float32Array(q.length), extra = new Float32Array(p.vertices * 2); at += pad(a.length);
    for (let i = 0; i < p.vertices; i++) {
      for (let k = 0; k < 3; k++) nor[i * 3 + k] = ((a[i * 5 + k] << 24) >> 24) / 127;
      extra[i * 2] = a[i * 5 + 3] / 255; extra[i * 2 + 1] = a[i * 5 + 4] / 255;
    }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.BufferAttribute(pos, 3)); g.setAttribute("normal", new T.BufferAttribute(nor, 3)); g.setAttribute("extra", new T.BufferAttribute(extra, 2));
    g.setIndex(new T.BufferAttribute(new Uint16Array(data, at, p.indices), 1));
    out[name] = g;
  }
  return out;
}

/** Used where 3D graphics are switched off: the words, dots and advice still work without the picture. */
const PLAIN = { canvas: null, ready: Promise.resolve(), draw() {}, frame() {}, place() {}, locate: () => null };

export class Head {
  static open(canvas) {
    try { return new Head(canvas); } catch { return { ...PLAIN, canvas }; }
  }
  constructor(canvas, { still = false, base = "data/" } = {}) {
    this.canvas = canvas; this.still = still; this.sharpness = 1;
    this.gl = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: still });
    this.gl.toneMapping = T.ACESFilmicToneMapping; this.gl.toneMappingExposure = 0.86;
    this.scene = new T.Scene(); this.camera = new T.PerspectiveCamera(20, 1, 1, 300);
    const room = new T.PMREMGenerator(this.gl); this.scene.environment = room.fromScene(new T.RoomEnvironment(), 0.04).texture;
    const lamp = (color, power, x, y, z) => { const l = new T.DirectionalLight(color, power); l.position.set(x, y, z); l.target.position.set(4, -1, 0); this.scene.add(l, l.target); return l; };
    lamp("#fff1e4", 1.55, 10, 15, 16); lamp("#cfe0ff", 2.6, 26, 6, -10); lamp("#ffffff", 0.3, -14, -8, 14);

    this.yaw = this.wantYaw = 0.46; this.pitch = 0.04; this.nod = 0; this.jaw = 0.02; this.round = 0;
    this.view = { x: 1.4, y: 2.6, size: 29, right: 0, down: 0, focus: 0, open: 1, burst: 0, flow: 1, bars: 0, warmth: 0.5 };
    this.want = { ...this.view }; this.level = 0;
    this.build();
    this.ready = scan(base).then((parts) => this.assemble(parts));
    if (!still) {
      new ResizeObserver(() => this.resize()).observe(canvas);
      const calm = this.calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      addEventListener("pointermove", (e) => { if (calm) return; this.sway = (e.clientX / innerWidth - 0.5) * 0.3; this.nod = (e.clientY / innerHeight - 0.5) * 0.12; uniforms.pointer.value.set(e.clientX / innerWidth, 1 - e.clientY / innerHeight); });
      let before = 0;
      if (!calm) this.view.burst = 1;                        // the particles gather into the head as it appears
      const tick = (now) => {
        requestAnimationFrame(tick);
        if (this.last && this.loaded && !this.asleep) { this.pace(now - before); this.paint(Math.min(0.05, (now - before) / 1000)); }
        before = now;
      };
      requestAnimationFrame(tick);
    }
    this.resize();
  }

  build() {
    const muscle = fibres(), bumps = grain(); bumps.repeat.set(9, 5);
    const wet = { roughness: 0.42, clearcoat: 0.55, clearcoatRoughness: 0.32 };
    this.tongue = new Sheet(72, 26, solid("#cf3a4b", { ...wet, bumpMap: bumps, bumpScale: 1.1 }));
    this.cut = new Sheet(72, 14, solid("#e0b4b0", { map: muscle, roughness: 0.6, clearcoat: 0.25, clearcoatRoughness: 0.5 }));
    const lining = () => solid("#4b3a3f", wet);
    this.lining = new Sheet(110, 18, lining());
    this.edge = new Sheet(110, 2, solid("#7d6468", { roughness: 0.5, clearcoat: 0.3 }));
    this.veil = new Sheet(40, 14, solid("#7d6468", wet)); this.veilCut = new Sheet(40, 2, solid("#98797e", { roughness: 0.5, clearcoat: 0.3 }));
    const lip = (c = "#9a4a52") => solid(c, { roughness: 0.5, clearcoat: 0.35, clearcoatRoughness: 0.4 });
    this.lips = [new Sheet(24, 20, lip()), new Sheet(24, 20, lip())]; this.lipCut = [0, 1].map(() => new Sheet(1, 20, solid("#6d3a40", { roughness: 0.6 })));
    this.rim = new Glow("#ff8d92", 72, { width: 0.035, glow: 0.22, lift: 0.5 }); this.goal = new Glow(BLUE, 80); this.guess = new Glow("#a9ccff", 80, { dashed: true });
    for (const o of [this.tongue, this.cut, this.lining, this.edge, this.veil, this.veilCut, ...this.lips, ...this.lipCut, this.rim, this.goal, this.guess]) this.scene.add(o.mesh);
    this.roof();
    this.air = new Particles(matchMedia("(max-width: 860px)").matches ? 3200 : 7000);
    this.scene.add(backdrop(), this.air.mesh);
  }
  assemble(parts) {
    const add = (geometry, material, order, near = false) => {
      const mesh = new T.Mesh(geometry, material); mesh.renderOrder = order; if (near) mesh.scale.z = -1;
      this.scene.add(mesh); return mesh;
    };
    for (const name in BONES) add(parts[name], BONES[name](), 0);
    add(parts.edge, profile(), 3); this.lines = add(parts.skin, traced(), -1);
    // the scan is one half of the face; the near half is its mirror image
    const [depth, face] = [mask(), polished()];
    this.closed = [false, true].flatMap((near) => [add(parts.skin, depth, 3, near), add(parts.skin, face, 4, near)]);
    this.loaded = true;
  }
  /** Back of the throat, soft palate and roof of the mouth: one continuous lining. */
  roof() {
    const from = 0.02, to = 0.86, n = this.lining.n;
    for (let i = 0; i <= n; i++) {
      const s = mix(from, to, i / n), p = wallAt(s), hard = smooth(0.58, 0.62, s);
      const wide = mix(1.35, 2.0, smooth(0.42, 0.62, s)) * mix(1, 0.72, smooth(0.74, 0.86, s)), deep = mix(1.1, 1.25, smooth(0.4, 0.6, s)) * mix(1, 0.15, smooth(0.78, 0.86, s));
      for (let j = 0; j <= this.lining.m; j++) {
        const a = (j / this.lining.m) * 1.45, d = deep * (1 - Math.cos(a)) ** 1.2;
        this.lining.set(i, j, p.x + p.nx * d, p.y + p.ny * d, -wide * Math.sin(a) - 0.01, s * 12, a, 0.95 - 0.35 * (a / 1.45));
      }
      const thick = mix(0.12, 0.16, hard) * smooth(0.86, 0.78, s) * (s < 0.5 ? smooth(0.45, 0.38, s) : hard) + 0.004;
      for (let j = 0; j < 3; j++) this.edge.set(i, j, p.x - p.nx * thick * j * 0.5, p.y - p.ny * thick * j * 0.5, 0.004, s * 12, j, 1);
    }
    this.lining.done(); this.edge.done();
    // the soft palate, raised as it is for a vowel, with the uvula hanging from its end
    const { n: rows, m } = this.veil, mid = even(curve([[4.1, 0.62], [3.2, 0.78], [2.2, 0.84], [1.35, 0.62], [0.92, 0.18], [0.84, -0.32], [0.9, -0.78]]), rows);
    mid.forEach(([x, y], i) => {
      const t = i / rows, a = mid[Math.max(0, i - 1)], b = mid[Math.min(rows, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]), nx = -(b[1] - a[1]) / l, ny = (b[0] - a[0]) / l;
      const half = (0.13 + 0.19 * Math.sin(Math.min(1, t * 1.5) * Math.PI * 0.62)) * (1 - 0.42 * smooth(0.5, 0.8, t)) * Math.sqrt(clamp(1 - Math.max(0, (t - 0.86) / 0.14) ** 2, 0, 1)), wide = mix(1.7, 0.22, smooth(0.35, 0.78, t));
      for (let j = 0; j <= m; j++) { const f = (j / m) * Math.PI; this.veil.set(i, j, x + nx * half * Math.cos(f), y + ny * half * Math.cos(f), 0.012 - wide * Math.sin(f), t, f, 0.95); }
      for (let j = 0; j < 3; j++) this.veilCut.set(i, j, x + nx * half * (1 - j), y + ny * half * (1 - j), 0.014, t * 4, j, 1);
    });
    this.veil.done(); this.veilCut.done();
  }
  shape(gap) {
    const { tongue, cut } = this, n = tongue.n, top = surface(gap, n), jaw = this.jaw;
    const [rx, ry] = top[0], [tx, ty] = top[n], anchor = swing([6.4, -3.2], jaw), under = swing([6.6, -2.55], jaw);
    const base = even(curve([[rx, ry], [rx + 0.06, ry - 0.45], [Math.max(rx + 0.4, 2.3), ry - 0.95], [3.4, -4.3], [4.8, mix(-4.2, anchor[1] - 0.45, 0.45)], [anchor[0] - 0.35, anchor[1] - 0.42], anchor, under,
      [mix(under[0], tx, 0.45), mix(under[1], ty - 0.5, 0.62)], [tx - 0.28, ty - 0.34], [tx + 0.02, ty - 0.1], [tx, ty]], 10), n);
    for (let i = 0; i <= n; i++) {
      const t = i / n, a = top[i], b = base[i], mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, hx = (a[0] - b[0]) / 2, hy = (a[1] - b[1]) / 2;
      const wide = (1.75 + 0.6 * smooth(0, 0.35, t)) * Math.sqrt(clamp(1 - Math.max(0, (t - 0.55) / 0.45) ** 2.6, 0, 1)) * Math.sqrt(smooth(-0.12, 0.12, t));
      for (let j = 0; j <= tongue.m; j++) {
        const f = (j / tongue.m) * Math.PI, c = Math.cos(f), s = Math.sin(f), flat = Math.sign(c) * Math.abs(c) ** 0.72;
        const dip = 0.07 * Math.exp(-((s / 0.22) ** 2)) * smooth(0.1, 0.4, t) * smooth(1, 0.8, t) * (c > 0 ? 1 : 0);
        tongue.set(i, j, mx + hx * (flat - dip), my + hy * (flat - dip), -wide * s ** 0.85, t * 1.0, j / tongue.m, c > 0 ? 1 : 0.45);
      }
      for (let j = 0; j <= cut.m; j++) {
        const q = j / cut.m, x = mix(a[0], b[0], q), y = mix(a[1], b[1], q), dx = x - anchor[0] - 0.5, dy = y - anchor[1] + 0.7;
        cut.set(i, j, x, y, 0, Math.atan2(dy, -dx) * 1.1, Math.hypot(dx, dy) * 0.16, mix(1, 0.3, smooth(0.25, 1, q)));
      }
    }
    tongue.done(); cut.done();
    this.mouth(jaw);
    this.rim.set(top.slice(0, n + 1), 0.03);
  }

  /** Two full lips, swept from the middle to the corner of the mouth. The lower one goes with the jaw. */
  mouth(jaw) {
    const FRONT = [[9.5, 9.45, 9.25, 8.95, 8.5, 8.05, 7.72], [9.17, 9.07, 8.82, 8.42, 7.97, 7.8, 7.7]], push = this.round;
    for (const low of [0, 1]) {
      const sheet = this.lips[low], cap = this.lipCut[low];
      for (let i = 0; i <= sheet.n; i++) {
        const t = i / sheet.n, at = t * 5.999, k = Math.floor(at), out = mix(FRONT[low][k], FRONT[low][k + 1], at - k), full = Math.sqrt(1 - t ** 2.2 * 0.97);
        const rx = (low ? 0.24 : 0.22) * full + 0.03, ry = (low ? 0.42 : 0.4) * full + 0.02, cy = low ? mix(-1.72, -1.36, t ** 1.5) : mix(-0.86, -1.3, t ** 1.5), z = -2.6 * t * (1 - 0.5 * push);
        for (let j = 0; j <= sheet.m; j++) {
          const f = (j / sheet.m) * 2 * Math.PI, c = Math.cos(f), s = Math.sin(f), up = low ? 1 : -1, p = [out - rx + 0.02 + rx * c * (1 + 0.35 * s * up) - (s * up < 0 ? 0.14 * s * s : 0) * full + push * (1 - t * t), cy + ry * s];
          const [x, y] = swing(p, jaw * (low ? 1 - 0.5 * t * t : 0.5 * t * t));
          sheet.set(i, j, x, y, z, t, f, 1);
          if (!i) { cap.set(0, j, x, y, 0.01, 0, f, 1); const [mx, my] = swing([out - rx + 0.02 + push, cy], low ? jaw : 0); cap.set(1, j, mx, my, 0.01, 1, f, 1); }
        }
      }
      sheet.done(); cap.done();
    }
  }

  resize() {
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width) return;
    this.gl.setPixelRatio(Math.min(1.75, globalThis.devicePixelRatio || 1) * this.sharpness);
    this.gl.setSize(width, height, false);
    uniforms.screen.value.set(this.canvas.width, this.canvas.height);
    this.camera.aspect = width / height; this.camera.updateProjectionMatrix();
  }
  /** Draws fewer pixels on a machine that cannot keep up. */
  pace(ms) {
    if (ms > 200) return;                                    // the tab was in the background
    this.slow = (this.slow ?? 16) * 0.96 + ms * 0.04; this.frames = (this.frames ?? 0) + 1;
    if (this.slow > 27 && this.frames > 50 && this.sharpness > 0.5) { this.sharpness *= 0.8; this.frames = 0; this.slow = 16; this.resize(); }
  }
  aim() {
    const v = this.view, size = Math.max(v.size, (v.size * 0.62) / this.camera.aspect), far = size / 2 / Math.tan((this.camera.fov * Math.PI) / 360);
    this.camera.position.set(v.x + far * Math.sin(this.yaw) * Math.cos(this.pitch), v.y + far * Math.sin(this.pitch), far * Math.cos(this.yaw) * Math.cos(this.pitch));
    const { width: w, height: h } = this.canvas; this.camera.setViewOffset(w, h, -v.right * w, -v.down * h, w, h);
    this.camera.lookAt(v.x, v.y, 0); this.camera.updateMatrixWorld();
    this.air.uniforms.tall.value = h / 2;
    const glow = new T.Vector3(3.6, 0.6, 0).project(this.camera); uniforms.glowAt.value.set(glow.x / 2 + 0.5, glow.y / 2 + 0.5);
  }
  /** Moves the camera: centre (x, y) and height of the view in cm, and where on the canvas that centre sits. */
  frame(view, now = false) { Object.assign(this.want, view); if (now) for (const k in this.view) this.view[k] = this.want[k]; }

  /** Where the words are on screen, so the particles can keep clear of them, and where the bars of sound stand. */
  place({ words, bars }) {
    const { text, box } = this.air.uniforms;
    text.value.set((words.left / innerWidth) * 2 - 1, 1 - (words.bottom / innerHeight) * 2, (words.right / innerWidth) * 2 - 1, 1 - (words.top / innerHeight) * 2);
    box.value.set(...bars);
  }

  /** Which part of the tongue a pointer is over, and how far below the roof it is. */
  locate(event) {
    const r = this.canvas.getBoundingClientRect(), ray = new T.Raycaster(), hit = new T.Vector3();
    ray.setFromCamera(new T.Vector2(((event.clientX - r.left) / r.width) * 2 - 1, 1 - ((event.clientY - r.top) / r.height) * 2), this.camera);
    if (!ray.ray.intersectPlane(new T.Plane(new T.Vector3(0, 0, 1), 0), hit)) return null;
    let best = null;
    for (const p of wall) {
      if (p.s < 0.18) continue;
      const dx = hit.x - p.x, dy = hit.y - p.y, along = dx * p.nx + dy * p.ny, off = Math.abs(dx * -p.ny + dy * p.nx);
      if (along < -1 || along > 4.5) continue;
      const cost = off + Math.max(0, along - 2.8);
      if (!best || cost < best.cost) best = { s: p.s, gap: Math.max(0, along / 0.95), cost };
    }
    return best && best.cost < 1.6 ? best : null;
  }
  /** The story and the app share one head; only the one on screen gets to move it. */
  draw(state, from = "app") { if (this.still || from === (this.owner ?? "app")) this.last = state; }

  paint(dt, now = false) {
    const { gap, target, guess, loud = 0, bands } = this.last, ease = now ? 1 : 1 - Math.exp(-dt * 4), quick = now ? 1 : 1 - Math.exp(-dt * 14), { view, air } = this;
    this.yaw += ((this.locked ? 0.12 : this.wantYaw + (this.sway ?? 0)) - this.yaw) * ease;
    this.pitch += (0.04 + (this.locked ? 0 : this.nod) - this.pitch) * ease;
    for (const k in view) view[k] += (this.want[k] - view[k]) * ease;
    this.jaw += (jawAngle(gap) - this.jaw) * quick;
    this.round += (smooth(0.7, 0.15, gapAt(gap, 0.98)) * 0.35 - this.round) * quick;
    this.level += (loud - this.level) * (now ? 1 : 0.2);

    const set = { jaw: this.jaw, round: this.round, voice: this.level, focus: view.focus, warmth: view.warmth, open: mix(-2, OPEN, view.open), form: 1 - 0.9 * view.burst };
    for (const k in set) uniforms[k].value = set[k];
    uniforms.time.value += this.calm ? dt * 0.15 : dt;
    for (const k of ["burst", "flow", "bars"]) air.uniforms[k].value = view[k];
    if (bands) air.hear(bands);
    air.follow(gap);
    for (const mesh of this.closed ?? []) mesh.visible = view.open < 0.985;

    this.shape(gap);
    this.goal.mesh.visible = !!target && view.open > 0.6; if (target) this.goal.set(surface(target, 80), 0.08);
    this.guess.mesh.visible = !!guess && view.open > 0.6; if (guess) this.guess.set(surface(guess, 80), 0.08);
    this.rim.mesh.visible = view.open > 0.3;
    this.aim();
    this.gl.render(this.scene, this.camera);
  }
}
