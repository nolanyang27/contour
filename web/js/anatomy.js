// The cutaway: the middle of the head, seen from the side. Only the parts that shape a vowel, each a clean solid piece.
// The teeth, gums and lips come from the head model; the tongue and the walls of the throat follow the model's estimate.
import * as T from "../vendor/three.js";
import { uniforms } from "./materials.js";
import { Sheet } from "./sheet.js";
import { Slab } from "./slab.js";
import { clamp, curve, even, gapAt, hinge, jawAngle, mix, smooth, surface, swing, wall, wallAt } from "./tract.js";

const FULL = 0.16;                                           // the jaw angle at which the scanned face is fully open
export const ROOT = 0.075;                                          // where along the throat the tongue begins
const roundOff = (points, steps = 6) => { const p = curve([...points.slice(-2), ...points, ...points.slice(0, 3)], steps); return p.slice(2 * steps, p.length - 1 - 2 * steps); };

/** Shared look: satin pieces that fade into the dark away from the mouth, and appear as the head opens. */
function matter(color, more = {}, { fade = 0, extra = "", shade = "", deep = true } = {}) {
  const m = new T.MeshPhysicalMaterial({ color, roughness: 0.5, envMapIntensity: 0.2, specularIntensity: 0.55, side: T.DoubleSide, clearcoat: 0.25, clearcoatRoughness: 0.45, ...more, transparent: fade > 0 });
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, uniforms);
    s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute float ao, lip; varying float vAo, vLip, vNear; varying vec3 vAt;")
      .replace("#include <project_vertex>", "#include <project_vertex>\nvAt = (modelMatrix * vec4(transformed, 1.0)).xyz; vAo = ao; vLip = lip; vNear = -modelMatrix[2][2];");
    s.fragmentShader = s.fragmentShader
      .replace("#include <common>", `#include <common>
        uniform float wipe, form, voice, warmth, time, jaw, front; varying float vAo, vLip, vNear; varying vec3 vAt;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }`)
      .replace("#include <color_fragment>", `#include <color_fragment>
        if (vNear > 0.0 && vAt.x > wipe - 6.0 * step(wipe, 12.5)) discard;   // the near half goes with the near half of the face
        ${extra}`)
      .replace("#include <opaque_fragment>", `
        ${shade}
        outgoingLight *= mix(vec3(1.0), ${deep ? "vec3(0.02 + 0.30 * smoothstep(5.4, 8.2, vAt.x))" : "mix(vec3(0.10, 0.02, 0.03), vec3(0.94, 0.90, 0.90), smoothstep(5.4, 8.1, vAt.x))"}, front);   // through open lips, the mouth gets darker with depth
        ${deep ? "outgoingLight += vec3(0.020, 0.004, 0.009) * front;" : ""}
        ${fade ? `float away = length((vAt.xy - vec2(4.6, -1.6)) * vec2(1.0, 0.92)); diffuseColor.a *= smoothstep(${(fade + 2.6).toFixed(1)}, ${(fade - 1.2).toFixed(1)}, away);` : ""}
        diffuseColor.a *= form;
        #include <opaque_fragment>`);
  };
  m.customProgramCacheKey = () => `${fade} ${extra} ${shade} ${deep}`;
  return m;
}
/** Smoked glass: a dark body with a fine bright line just inside its edge, and a soft sheen. */
function glass(body, edge, solid, glow) {
  return new T.ShaderMaterial({
    uniforms: { ...uniforms, body: { value: new T.Vector3(...body) }, edge: { value: new T.Vector3(...edge) } }, transparent: true, side: T.DoubleSide,
    vertexShader: "attribute float lip; varying float vLip; varying vec3 at, n, eye; void main() { vLip = lip; at = position; vec4 m = modelViewMatrix * vec4(position, 1.0); eye = -m.xyz; n = normalMatrix * normal; gl_Position = projectionMatrix * m; }",
    fragmentShader: `uniform vec3 body, edge; uniform float form, voice, warmth; varying float vLip; varying vec3 at, n, eye;
      void main() {
        vec3 N = normalize(n), V = normalize(eye), R = reflect(-V, N);
        float away = length((at.xy - vec2(5.2, -1.6)) * vec2(1.0, 0.95)), near = exp(-pow(distance(at.xy, vec2(5.2, -1.4)) / 5.0, 2.0));
        float rim = smoothstep(0.30, 0.62, vLip) * smoothstep(1.0, 0.72, vLip), sheen = exp((dot(R, normalize(vec3(-0.35, 0.75, 0.6))) - 1.0) * 9.0);
        vec3 c = body * (0.75 + 1.5 * near * (0.8 + 0.4 * voice)) + edge * (${glow.toFixed(2)} * rim * (0.55 + 0.45 * near) + 0.10 * sheen);
        gl_FragColor = vec4(c, clamp(${solid.toFixed(2)} + rim, 0.0, 1.0) * smoothstep(10.4, 6.2, away) * form);
        #include <colorspace_fragment>
      }`,
  });
}
const baked = "outgoingLight *= mix(0.14, 1.0, pow(smoothstep(0.0, 0.85, vAo), 1.2));";

export class Mouth {
  constructor() {
    this.group = new T.Group(); this.lipJaw = this.jaw = this.part = this.round = 0; this.near = []; this.slabs = [];
    const piece = (name, material, options, order = 0) => { const s = this[name] = new Slab(material, options); this.slabs.push(s.mesh); s.mesh.renderOrder = order; this.group.add(s.mesh); return s; };
    // everything that only holds the mouth together is smoked glass; colour is kept for what shapes the sound
    const smoke = glass([0.030, 0.017, 0.026], [1.0, 0.56, 0.38], 0.80, 0.55), bone = glass([0.135, 0.115, 0.115], [1.0, 0.86, 0.72], 0.88, 0.75), soft = glass([0.150, 0.040, 0.052], [1.0, 0.50, 0.46], 0.92, 0.75);
    for (const name of ["head", "chin"]) piece(name, smoke, { round: 0.13, deep: 0.45, tuck: 0.05 }, 1).mesh.castShadow = false;
    for (const name of ["gumUp", "gumLow", "velum"]) piece(name, soft, { z: 0.05, round: 0.12, deep: 0.3 }, 2);
    for (const name of ["palate", "mandible"]) piece(name, bone, { z: 0.08, round: 0.14, deep: 0.3 }, 2);
    piece("floor", glass([0.085, 0.018, 0.026], [1.0, 0.5, 0.46], 0.96, 0.12), { z: -0.02, round: 0.1, deep: 0.2 }, 1); piece("airway", glass([0.050, 0.010, 0.016], [1.0, 0.5, 0.46], 0.9, 0.0), { z: -1.5, round: 0.05, deep: 0.1 }, 0);
    piece("lid", soft, { z: 0.05, round: 0.05, deep: 0.4 }, 2);
    this.anchor = { value: new T.Vector2(6.6, -3.6) };
    const muscle = matter("#9d1b29", { roughness: 0.62, clearcoat: 0.10, clearcoatRoughness: 0.5, specularIntensity: 0.3, envMapIntensity: 0.06 }, { extra: `
      vec2 root = vAt.xy - fan; float turn = atan(root.y, -root.x), far = length(root);
      float fibre = noise(vec2(turn * 46.0, far * 0.9)) * 0.6 + noise(vec2(turn * 110.0, far * 1.6)) * 0.4;
      diffuseColor.rgb *= mix(1.0, 0.70 + 0.52 * fibre, 0.55 * smoothstep(0.3, 1.0, vLip) * smoothstep(0.2, 1.6, far));
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.45, 0.06, 0.12), 0.70 * smoothstep(4.6, 0.4, far) * smoothstep(0.4, 1.0, vLip));` });
    const inner = muscle.onBeforeCompile; muscle.onBeforeCompile = (s) => { inner(s); s.uniforms.fan = this.anchor; s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nuniform vec2 fan;"); };
    piece("tongue", muscle, { z: 0.16, round: 0.62, deep: 0.5, plump: true }, 3);
    this.back = new Sheet(72, 22, matter("#a81f2c", { roughness: 0.34, clearcoat: 0.7, clearcoatRoughness: 0.25 })); this.lining = new Sheet(90, 16, matter("#5c222c", { roughness: 0.45, clearcoat: 0.4, envMapIntensity: 0.15 }, { fade: 6.8, shade: "outgoingLight *= smoothstep(-3.0, 0.3, vAt.z) * 0.85 + 0.08;" }));
    for (const s of [this.back, this.lining]) { s.mesh.castShadow = s.mesh.receiveShadow = true; this.group.add(s.mesh); }
    this.hang = new T.Group(); this.hang.position.set(hinge[0], hinge[1], 0); this.group.add(this.hang);
    const twin = this.back.mesh.clone(); twin.scale.z = -1; twin.visible = false; this.near.push(twin); this.group.add(twin);
    this.still();
  }

  /** Adds the scanned teeth, gums and cheek. The lower ones hang from the jaw joint. */
  add({ parts, lines }) {
    const tooth = () => matter("#c9bfb0", { roughness: 0.32, clearcoat: 0.7, clearcoatRoughness: 0.18, envMapIntensity: 0.3 }, { shade: baked, deep: false }), gum = () => matter("#b34a57", { roughness: 0.34, clearcoat: 0.6, clearcoatRoughness: 0.3 }, { deep: false, shade: `${baked} outgoingLight = mix(vec3(0.055, 0.010, 0.015), outgoingLight, smoothstep(3.0, 6.6, vAt.x) * mix(0.8, 1.0, smoothstep(5.0, 7.0, vAt.x)));` });
    const place = (name, material, low) => {
      const m = new T.Mesh(parts[name], material); m.castShadow = m.receiveShadow = true; m.frustumCulled = false;
      if (low) m.position.set(-hinge[0], -hinge[1], 0);
      m.name = low ? "low" : name === "sock" ? "" : "high";
      const twin = m.clone(); twin.scale.z = -1; twin.castShadow = false; twin.visible = false; this.near.push(twin);
      (low ? this.hang : this.group).add(m, twin);
    };
    place("upper", tooth()); place("ugum", gum()); place("lower", tooth(), true); place("lgum", gum(), true);
    place("sock", matter("#5a2831", { roughness: 0.6, envMapIntensity: 0.15 }, { extra: "if (abs(vAt.z) < 1.7 * (1.0 - front) || vAt.x > mix(7.3, 6.9, front)) discard;", shade: "outgoingLight *= 0.55;" }));
    // the outline of the cut: keep every point near the lips, fewer elsewhere
    const thin = (line) => line.filter(([p], i) => (p[0] > 7 && Math.abs(p[1] + 1.2) < 2.2) || i % 3 === 0 || i === line.length - 1);
    [this.low, this.high] = lines[0][0][0][1] < -2 && lines[0][0][0][0] > 5 ? lines.map(thin) : [lines[1], lines[0]].map(thin);
    // how much room there is for the tongue between the lower teeth, every half centimetre from x = 2
    this.room = Array.from({ length: 13 }, (_, k) => {
      let w = 2.15; for (const name of ["lower", "lgum"]) { const p = parts[name].attributes.position; for (let i = 0; i < p.count; i++) if (Math.abs(p.getX(i) - 2 - k / 2) < 0.4 && p.getY(i) > -2.6 && p.getZ(i) < -0.3) w = Math.min(w, -p.getZ(i)); } return w - 0.1;
    });
    this.loaded = true;
  }
  /** A line of the scanned face, as it is with the present jaw and lips. */
  posed(line) { return line.map(([p, a, b, c]) => [0, 1].map((k) => p[k] + a[k] * this.lipJaw + b[k] * this.part + c[k] * this.round)); }

  /** The pieces that never move. */
  still() {
    this.roofLine = wall.filter((p, i) => p.s < 0.845 && i % 3 === 0).map((p) => [p.x, p.y]);
    this.palate.set([roundOff([[8.05, 1.0], [7.2, 1.3], [5.6, 1.32], [4.3, 1.2], [3.8, 1.02], [4.3, 0.86], [5.3, 0.88], [6.3, 0.66], [6.95, 0.28], [7.4, -0.12], [7.72, -0.3], [7.98, -0.2], [8.12, 0.3]], 5)]);
    this.velum.set([roundOff([[4.05, 1.02], [3.2, 1.12], [2.2, 0.98], [1.3, 0.56], [0.72, -0.12], [0.5, -0.72], [0.56, -1.12], [0.72, -1.2], [0.84, -0.92], [1.08, -0.42], [1.7, 0.1], [2.6, 0.42], [3.4, 0.6], [4.0, 0.7]], 5)]);
    this.gumUp.set([roundOff([[8.12, 0.55], [8.34, 0.0], [8.38, -0.38], [8.1, -0.5], [7.78, -0.56], [7.3, -0.46], [6.85, -0.04], [6.1, 0.4], [5.2, 0.62], [4.1, 0.64], [3.9, 0.86], [6.0, 0.95], [7.4, 0.95]], 5)]);
    // side walls of the throat and the vault of the palate
    const n = this.lining.n;
    for (let i = 0; i <= n; i++) {
      const s = mix(-0.3, 0.84, i / n), below = Math.min(0, s) * 16.2, at = wallAt(s), p = { ...at, x: at.x + below * 0.3, y: at.y + below }, wide = mix(1.3, 2.1, smooth(0.42, 0.62, s)), deep = mix(1.5, 1.35, smooth(0.4, 0.6, s)) * mix(1, 0.3, smooth(0.76, 0.84, s));
      for (let j = 0; j <= this.lining.m; j++) { const a = (j / this.lining.m) * 1.5, d = deep * (1 - Math.cos(a)) ** 1.15; this.lining.set(i, j, p.x + p.nx * d, p.y + p.ny * d, -wide * Math.sin(a) - 0.02, s, a); }
    }
    this.lining.done();
  }

  /** Moves everything to the mouth given by these gaps. */
  /** `awake` is 0 while the face is closed and at rest, and 1 when the head is open. */
  pose(gap, awake = 1) {
    const lips = clamp(gapAt(gap, 0.985), 0, 1.9);
    this.jaw = jawAngle(gap) * awake; this.lipJaw = this.jaw / FULL;
    this.part = clamp((lips - 1.5 * this.lipJaw) / 0.76, -1.95 * this.lipJaw, 1.25);
    this.round = smooth(0.75, 0.2, lips);
    this.part *= awake; this.round *= awake;
    Object.assign(uniforms.jaw, { value: this.lipJaw }); uniforms.part.value = this.part; uniforms.round.value = this.round;
    if (!this.loaded) return;
    this.hang.rotation.z = -this.jaw;
    // seen from the front, the lips frame the teeth: the upper row shows a little more, the lower row a little less
    const show = 0.2 * (this.front ?? 0) * smooth(0.2, 0.7, this.lipJaw + this.part);
    for (const m of this.rows ??= [this.hang, this.group].flatMap((g) => g.children.filter((c) => c.name))) m.position.y = (m.name === "low" ? -hinge[1] : 0) - show * (m.name === "low" ? 0.7 : 1);
    const drop = ([x, y], by) => swing([x, y], this.jaw * by), jawed = (p) => p.map((q) => drop(q, 1));

    // upper face, back of the head and neck, down to the roof of the mouth
    const roof = this.roofLine, high = this.posed(this.high);
    this.head.set([[...high, [7.55, -0.05], ...roof.toReversed(), [-0.55, -7.4], [-1.0, -9.0], [-1.7, -12.0], [-2.4, -15.0]]]);
    // lower lip, chin, front of the neck, and the floor of the mouth
    const bed = curve([[1.35, -9.0], [1.5, -7.4], [1.7, -6.5], [2.3, -5.7], [3.3, -4.9], [4.7, -4.2], [6.0, -3.7], [6.75, -3.2], [7.1, -2.75]], 5).map((p) => drop(p, smooth(1.4, 6.2, p[0])));
    this.chin.set([[...this.posed(this.low), [0.1, -15.0], [0.75, -12.0], ...bed]]);
    // the floor of the mouth under the tongue, and the open airway below it
    this.floor.set([jawed([[7.25, -2.35], [7.3, -3.0], [6.9, -3.75], [6.0, -4.1], [4.8, -4.6], [3.4, -5.2], [3.2, -3.6], [4.6, -3.0], [5.8, -2.75], [6.7, -2.55]])]);
    this.airway.set([[...this.roofLine.slice(0, 14).toReversed(), [-0.55, -7.4], [-1.0, -9.0], [-1.7, -12.0], [0.75, -12.0], ...bed.slice(0, 18), [2.6, -4.0]]]);
    this.gumLow.set([jawed(roundOff([[8.24, -2.05], [8.3, -2.5], [8.12, -3.0], [7.5, -3.4], [6.95, -3.5], [7.0, -2.95], [7.35, -2.3], [7.72, -1.98], [8.0, -1.95]], 5))]);
    this.mandible.set([jawed(roundOff([[7.36, -2.42], [7.72, -2.3], [8.0, -2.42], [8.02, -3.1], [7.86, -3.75], [7.98, -4.4], [8.0, -4.85], [7.66, -5.2], [7.1, -5.22], [6.68, -4.9], [6.58, -4.3], [6.72, -3.7], [7.02, -2.95]], 5))]);
    this.lick(gap);
  }

  lick(gap) {
    const n = this.back.n, top = surface(gap, n, ROOT), tip = top[n], root = top[0], A = swing([6.65, -3.95], this.jaw), U = swing([6.55, -2.95], this.jaw);
    this.anchor.value.set(A[0] + 0.25, A[1]);
    const under = [[tip[0] - 0.22, tip[1] - 0.30], [tip[0] - 0.72, tip[1] - 0.68], [mix(tip[0] - 1.0, U[0], 0.45), mix(tip[1] - 0.9, U[1], 0.55)], ...[[6.25, -3.3], [5.7, -4.05], [4.6, -4.75], [3.4, -5.35], [2.4, -5.85]].map((p) => swing(p, this.jaw * smooth(1.6, 6.4, p[0]))), [root[0] + 0.42, root[1] - 0.42]];
    const loop = even(curve([top[n - 1], tip, ...under, root, top[1]], 6).slice(6, -6), 60);
    const outline = [...top.map((p) => [...p]), ...loop.slice(1, -1)];
    for (let r = 0; r < 7; r++) for (let i = n - 7; i <= n + 9; i++) for (const c of [0, 1]) outline[i][c] = (outline[i - 1][c] + 2 * outline[i][c] + outline[i + 1][c]) / 4;   // a round tip
    const tight = outline.map((_, i) => { const d = Math.min(Math.abs(i - n), Math.abs(i - n - 3)); return mix(0.34, 1, smooth(0, 26, d)) * mix(0.6, 1, smooth(0, 10, Math.min(i, outline.length - i))); });
    this.tongue.set([outline], tight);
    // the far half of the tongue
    const base = even(loop, n).toReversed();
    for (let i = 0; i <= n; i++) {
      const t = i / n, e = smooth(0.86, 1, t), a = outline[i], b = [mix(base[i][0], outline[n][0], e), mix(base[i][1], outline[n][1], e)], mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2, hx = (a[0] - b[0]) / 2, hy = (a[1] - b[1]) / 2;
      const k = clamp((swing([mx, my], -this.jaw)[0] - 2) * 2, 0, 11.99), room = mix(this.room[Math.floor(k)], this.room[Math.floor(k) + 1], k % 1);
      const wide = Math.min(room, 1.5 + 0.6 * smooth(0, 0.4, t)) * Math.sqrt(clamp(1 - Math.max(0, (t - 0.6) / 0.4) ** 2.6, 0, 1)) + 0.02;
      for (let j = 0; j <= this.back.m; j++) {
        const f = (j / this.back.m) * Math.PI, c = Math.cos(f), s = Math.sin(f), flat = Math.sign(c) * Math.abs(c) ** 0.7;
        this.back.set(i, j, mx + hx * flat * 0.995, my + hy * flat * 0.995, -wide * s ** 0.85 + 0.02, t, j / this.back.m);
      }
    }
    this.back.done();
    // the epiglottis lies just behind the root and is carried by it
    const front = [], rear = [], at = (y) => { let i = 0; while (i < n / 2 && top[i + 1][1] < y) i++; return y < root[1] ? mix(1.95, root[0], smooth(-6.6, root[1], y)) : mix(top[i][0], top[i + 1][0], clamp((y - top[i][1]) / (top[i + 1][1] - top[i][1] || 1), 0, 1)); };
    for (let k = 0; k <= 7; k++) {
      const y = mix(-6.1, -4.0, k / 7), x = at(y) - 0.13, thick = 0.2 * Math.sqrt(1 - (k / 7.4) ** 4) + 0.02, back = wall[0].x + 0.36;
      front.push([Math.max(x, back + 0.09), y]); rear.push([Math.max(x - thick, back), y - 0.03]);
    }
    this.lid.set([roundOff([...front, ...rear.toReversed()], 4)]);
  }
}
