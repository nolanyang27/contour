// The head: a polished face that opens to show the parts that shape a vowel.
import * as T from "../vendor/three.js";
import { Mouth, ROOT } from "./anatomy.js";
import { glide } from "./glide.js";
import { backdrop, mask, polished, uniforms } from "./materials.js";
import { Particles } from "./particles.js";
import { scan } from "./scan.js";
import { Glow } from "./sheet.js";
import { mix, smooth, surface, undrawn, wall } from "./tract.js";

const BLUE = "#5b9dff", PHONE = matchMedia("(max-width: 860px), (max-width: 1000px) and (max-height: 500px)").matches;
/** Where the cut stands, in cm, from closed (0) to open (1). It passes the ear quickly, so that nobody sees half an ear. */
const sweep = (t) => 14 - 10 * smooth(0, 0.6, t) - 12 * smooth(0.34, 0.86, t) - 8 * smooth(0.6, 1, t);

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
    this.scene = new T.Scene(); this.camera = new T.PerspectiveCamera(20, 1, 1, 1200);
    const room = new T.PMREMGenerator(this.gl); this.scene.environment = room.fromScene(new T.RoomEnvironment(), 0.04).texture;
    const lamp = (color, power, x, y, z) => { const l = new T.DirectionalLight(color, power); l.position.set(x, y, z); l.target.position.set(4, -1.5, 0); this.scene.add(l, l.target); return l; };
    const key = this.key = lamp("#fff0e2", 2.0, 9, 13, 15); this.cold = lamp("#a9c4ff", 1.6, 24, 4, -8); lamp("#ff9a6a", 0.7, -12, -6, 9);
    this.gl.shadowMap.enabled = true; this.gl.shadowMap.type = T.PCFShadowMap; key.castShadow = true; key.shadow.mapSize.set(PHONE ? 512 : 1024, PHONE ? 512 : 1024); key.shadow.radius = 5; key.shadow.bias = -0.0006; key.shadow.normalBias = 0.03;
    Object.assign(key.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 5, far: 40 });

    this.yaw = this.wantYaw = 0.46; this.pitch = 0.04; this.nod = 0;
    this.view = { x: 1.4, y: 2.6, size: 29, right: 0, down: 0, focus: 0, open: 1, burst: 0, flow: 1, bars: 0, warmth: 0.5, lines: 1 };
    this.want = { ...this.view }; this.level = 0;
    this.build();
    this.ready = scan(base).then((found) => this.assemble(found));
    if (!still) {
      new ResizeObserver(() => (this.stale = true)).observe(canvas);   // resizing clears the picture, so it waits for the next one to be drawn
      const calm = this.calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      this.grab(); addEventListener("pointermove", (e) => { if (calm || this.held) return; this.sway = (e.clientX / innerWidth - 0.5) * 0.16; this.nod = (e.clientY / innerHeight - 0.5) * 0.07; uniforms.pointer.value.set(e.clientX / innerWidth, 1 - e.clientY / innerHeight); });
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
    this.mouth = new Mouth(); this.scene.add(this.mouth.group);
    this.goal = new Glow(BLUE, 80); this.guess = new Glow("#a9ccff", 80, { dashed: true });
    this.air = new Particles(PHONE ? 3400 : 7000);
    this.scene.add(this.goal.mesh, this.guess.mesh, backdrop(), this.air.mesh);
  }
  /** Lets people turn the head: drag sideways anywhere that is not a control. It keeps turning a little when let go. */
  grab() {
    const off = "a, button, input, select, textarea, label, summary, [role=button], [contenteditable]";
    this.canvas.addEventListener("mousedown", (e) => e.preventDefault());   // dragging must not select the words
    this.spin = 0; this.tip = 0; this.canvas.style.touchAction = "pan-y"; this.canvas.style.cursor = "grab";
    addEventListener("pointerdown", (e) => {
      if (this.locked || this.asleep || e.button || !(e.target instanceof Element) || e.target.closest(off)) return;
      this.held = { id: e.pointerId, x: e.clientX, y: e.clientY, spin: this.spin, tip: this.tip }; document.documentElement.style.userSelect = "none"; this.canvas.style.cursor = "grabbing";
    });
    addEventListener("pointermove", (e) => {
      if (e.pointerId !== this.held?.id) return;
      this.spin = this.held.spin - ((e.clientX - this.held.x) / Math.min(innerWidth, 1100)) * 3.6;
      if (e.pointerType === "mouse") this.tip = Math.max(-0.45, Math.min(0.55, this.held.tip + ((e.clientY - this.held.y) / innerHeight) * 1.1));
    });
    const drop = (e) => { if (e.pointerId === this.held?.id) { this.held = null; document.documentElement.style.userSelect = ""; this.canvas.style.cursor = "grab"; } };
    addEventListener("pointerup", drop); addEventListener("pointercancel", drop);
  }
  /** Turns the head back to the way the scene wants it. */
  face() { this.spin = Math.round((this.spin ?? 0) / (2 * Math.PI)) * 2 * Math.PI; this.tip = 0; }
  assemble(found) {
    // the model is one half of the face; the near half is its mirror image
    const [depth, face] = [mask(), polished()];
    this.shell = [false, true].map((near) => [[depth, near ? 4 : -2], [face, near ? 5 : -1]].map(([material, order]) => {
      const mesh = new T.Mesh(found.parts.skin, material); mesh.renderOrder = order; mesh.frustumCulled = false; if (near) mesh.scale.z = -1;
      this.scene.add(mesh); return mesh;
    }));
    uniforms.field.value = found.field; this.mouth.add(found); this.loaded = true;
  }

  resize() {
    const { width, height } = this.canvas.getBoundingClientRect(); this.stale = false;
    if (!width) return;
    this.gl.setPixelRatio(Math.min(2, globalThis.devicePixelRatio || 1) * this.sharpness);
    this.gl.setSize(width, height, false);
    uniforms.fine.value = Math.min(1, 0.25 + (0.75 * this.canvas.width) / width);
    uniforms.screen.value.set(this.canvas.width, this.canvas.height);
    this.camera.aspect = width / height; this.camera.updateProjectionMatrix();
  }
  /** Draws fewer pixels on a machine that cannot keep up. */
  pace(ms) {
    if (ms > 200) return;                                    // the tab was in the background
    this.slow = (this.slow ?? 16) * 0.96 + ms * 0.04; this.frames = (this.frames ?? 0) + 1;
    const still = Object.keys(this.want).every((k) => Math.abs(this.want[k] - this.view[k]) < 0.02);   // never while the picture is moving
    if (still && this.slow > 27 && this.frames > 50 && this.sharpness > 0.5) { this.sharpness *= 0.8; this.frames = 0; this.slow = 16; this.stale = true; }
  }
  aim() {
    const v = this.view, size = Math.max(v.size, (v.size * 0.62) / this.camera.aspect), far = size / 2 / Math.tan((this.camera.fov * Math.PI) / 360);
    this.camera.position.set(v.x + far * Math.sin(this.yaw) * Math.cos(this.pitch), v.y + far * Math.sin(this.pitch), far * Math.cos(this.yaw) * Math.cos(this.pitch));
    const { width: w, height: h } = this.canvas; this.camera.setViewOffset(w, h, -v.right * w, -v.down * h, w, h);
    this.camera.lookAt(v.x, v.y, 0); this.camera.updateMatrixWorld();
    uniforms.unproject.value.copy(this.camera.matrixWorld).multiply(this.camera.projectionMatrixInverse);
    this.air.uniforms.tall.value = h / 2; this.air.uniforms.wide.value = w / 2;
    const glow = new T.Vector3(3.6, 0.6, 0).project(this.camera); uniforms.glowAt.value.set(glow.x / 2 + 0.5, glow.y / 2 + 0.5);
  }
  /** Moves the camera: center (x, y) and height of the view in cm, and where on the canvas that center sits. */
  frame(view, now = false) { Object.assign(this.want, view); if (now) { for (const k in this.want) this.view[k] = this.want[k]; this.view.speed = {}; } }

  /** Where the words are on screen, so the particles can keep clear of them, and where the bars of sound stand. */
  place({ words, bars, quiet = 1 }) {
    const { text, box, hush } = this.air.uniforms, w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    text.value.set((words.left / w) * 2 - 1, 1 - (words.bottom / h) * 2, (words.right / w) * 2 - 1, 1 - (words.top / h) * 2);
    box.value.set((bars.left / w) * 2 - 1, 1 - (bars.bottom / h) * 2, (bars.width / w) * 2, (bars.height / h) * 2); hush.value = quiet;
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
      if (!best || cost < best.cost) best = { s: p.s, gap: undrawn(Math.max(0, along)), cost };
    }
    return best && best.cost < 1.6 ? best : null;
  }
  /** The story and the app share one head; only the one on screen gets to move it. */
  draw(state, from = "app") { if (this.still || from === (this.owner ?? "app")) this.last = state; }

  /** Draws a line on the tongue, and lets it fade in and out instead of switching. */
  trace(line, gap, step) {
    const power = line.material.uniforms.power, wanted = gap ? smooth(0.5, 0.9, this.view.open) : 0;
    power.value += (wanted - power.value) * (1 - Math.exp(-step * 7));
    line.mesh.visible = power.value > 0.01;
    if (gap) line.set(surface(gap, 72, ROOT).slice(5, -2), 0.2);
  }
  paint(dt, now = false) {
    const { target, guess, loud = 0, bands } = this.last, { view, air } = this, step = now ? 1e3 : dt;
    // a new scene faces its own way again
    if (Math.abs(this.wantYaw - (this.facing ??= this.wantYaw)) > 0.2) { this.facing = this.wantYaw; if (!this.held) this.face(); }
    glide(this, "yaw", (this.locked ? 0.12 : this.wantYaw + (this.sway ?? 0)) + (this.spin ?? 0), this.held ? 0.12 : 0.55, step);
    glide(this, "pitch", mix(0.10, 0.04, view.open) + (this.locked ? 0 : this.nod) + (this.tip ?? 0), this.held ? 0.12 : 0.55, step);
    for (const k in view) if (k !== "speed") glide(view, k, this.want[k], 0.42, step);
    // two gentle filters in a row take the flicker out of the estimate, and never overshoot
    const soft = now ? 1 : 1 - Math.exp(-dt * 18), to = this.last.gap;
    this.first = this.first ? this.first.map((v, i) => v + (to[i] - v) * soft) : Float32Array.from(to);
    const gap = this.shown = this.shown ? this.shown.map((v, i) => v + (this.first[i] - v) * soft) : Float32Array.from(to);
    this.level += (loud - this.level) * (now ? 1 : 0.2);

    // seen from the front, the face closes again and speaks
    const front = smooth(0.36, 0.62, 1 - Math.cos(this.yaw - 0.1));
    this.key.position.set(mix(9, 26, front), 13, mix(15, 5, front)); this.key.intensity = mix(2.0, 1.5, front); this.cold.intensity = mix(1.6, 0.25, front);
    // fine lines that sweep across the screen look like flashing, so the story fades them out while the camera travels
    const set = { front, lines: smooth(0.3, 0.75, view.open * (1 - front)), lit: view.lines * (PHONE ? 0.45 : 0.75), voice: this.level, focus: view.focus, warmth: view.warmth, wipe: sweep(view.open * (1 - front)), form: 1 - 0.9 * view.burst };
    for (const k in set) uniforms[k].value = set[k];
    uniforms.time.value += this.calm ? dt * 0.15 : dt;
    for (const k of ["burst", "flow", "bars"]) air.uniforms[k].value = view[k]; air.uniforms.flow.value *= 1 - front;
    if (bands) air.hear(bands);
    air.follow(gap);
    for (const mesh of this.shell?.[1] ?? []) mesh.visible = view.open < 0.985 || front > 0.01;
    this.mouth.group.visible = view.open > 0.02; for (const twin of this.mouth.near) twin.visible = front > 0.02 || view.open < 0.98; for (const piece of this.mouth.slabs) piece.visible = front < 0.97;

    this.mouth.front = front; this.mouth.pose(gap, smooth(0.04, 0.45, view.open));
    this.trace(this.goal, target, step); this.trace(this.guess, guess, step);
    if (this.stale) this.resize();
    this.aim();
    this.gl.render(this.scene, this.camera);
  }
}
