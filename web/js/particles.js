// A few thousand points that carry one scene into the next. The graphics card moves them: each point
// knows its place in the head, in the burst, in the stream of air and in the bars, and blends them.
import * as T from "../vendor/three.js";
import { uniforms } from "./materials.js";
import { clamp, gapAt, mix, wallAt } from "./tract.js";

const PATH = 24, BANDS = 48, SKULL = [-2.0, 7.2, 0.0];

export class Particles {
  constructor(count) {
    const home = new Float32Array(count * 3), seed = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      // inside the skull: a bright core behind the brow, thinning out toward the shell, where the points turn into streaks
      const up = Math.random() * 1.45 - 0.45, turn = Math.random() * 2 * Math.PI, r = i % 2 ? 0.97 - 0.2 * Math.random() ** 2 : 0.9 * Math.random() ** 1.3, flat = Math.sqrt(Math.max(0, 1 - up * up));
      home.set([SKULL[0] + 9.6 * r * flat * Math.cos(turn), SKULL[1] + 7.2 * r * up, 6.7 * r * flat * Math.sin(turn)], i * 3);
      for (let k = 0; k < 4; k++) seed[i * 4 + k] = Math.random();
    }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.BufferAttribute(home, 3)); g.setAttribute("seed", new T.BufferAttribute(seed, 4));
    this.path = Array.from({ length: PATH }, () => new T.Vector4()); this.bands = new Float32Array(BANDS);
    this.uniforms = {
      time: uniforms.time, voice: uniforms.voice, path: { value: this.path }, bands: { value: this.bands }, box: { value: new T.Vector4(0, -0.8, 0.9, 0.7) },
      burst: { value: 0 }, flow: { value: 0 }, bars: { value: 0 }, tall: { value: 900 }, wide: { value: 1400 }, text: { value: new T.Vector4(9, 9, 9, 9) }, hush: { value: 1 },
    };
    this.mesh = new T.Points(g, new T.ShaderMaterial({
      transparent: true, depthWrite: false, depthTest: false, blending: T.AdditiveBlending, uniforms: this.uniforms,
      vertexShader: `
        attribute vec4 seed; uniform float time, voice, burst, flow, bars, tall, wide, hush; uniform vec4 path[${PATH}], box, text; uniform float bands[${BANDS}];
        varying vec4 tint; varying vec3 streak; varying float crisp;
        const vec3 SKULL = vec3(${SKULL.map((v) => v.toFixed(1))}), ROOM = vec3(9.6, 7.2, 6.7);
        const vec3 GOLD = vec3(1.0, 0.76, 0.36), ROSE = vec3(0.98, 0.55, 0.47);
        // points do not all leave at once
        float late(float w) { return smoothstep(seed.w * 0.45, seed.w * 0.45 + 0.55, w); }
        void main() {
          float size = mix(0.05, 0.13, seed.z * seed.z), light = 0.55; vec3 p = position, metal = mix(GOLD, ROSE, smoothstep(0.1, 0.9, fract(seed.x * 57.0 + seed.y * 13.0))), color = metal;
          float grand = mix(1.0, 1.9, smoothstep(0.78, 1.0, fract(seed.z * 31.0 + seed.x * 17.0)));   // about one in five is larger
          // drifting around inside the head
          float a = time * 0.05 * (1.0 + voice) * (seed.x - 0.3), c = cos(a), s = sin(a); vec3 q = (p - SKULL) / ROOM; q.xz = mat2(c, s, -s, c) * q.xz;
          float r = length(q), pulse = 0.5 + 0.5 * sin(r * 7.0 - time * 2.2 + seed.w * 1.6);
          q *= min(1.0, 0.985 / max(r, 0.01)) * (1.0 - 0.05 * pulse * (1.0 - voice)); p = q * ROOM + SKULL;
          size = mix(0.035, 0.085, seed.z * seed.z); light = 0.8 * smoothstep(4.8, 6.8, p.y) * mix(0.35, 0.95, pulse) * mix(1.0, 0.75, r) * step(seed.x * 1.0, mix(0.55, 0.42, r)); size *= grand; color = mix(metal * 1.15 + 0.08, metal, smoothstep(0.2, 0.9, r));
          vec4 tail = projectionMatrix * modelViewMatrix * vec4(p, 1.0), head = projectionMatrix * modelViewMatrix * vec4(p * 1.0 + q * ROOM * 0.05, 1.0);
          vec2 run = head.xy / head.w - tail.xy / tail.w; run.x *= projectionMatrix[1][1] / projectionMatrix[0][0]; streak = vec3(normalize(run + 1e-5), smoothstep(0.55, 0.9, r) * step(0.25, seed.w) * smoothstep(0.002, 0.012, length(run)));

          // carried by the air: from the voice box to the lips, then out
          float f = late(flow), along = fract(seed.x + time * mix(0.10, 0.17, seed.y)) * 1.7, k = clamp(along, 0.0, 1.0) * ${(PATH - 1).toFixed(1)};
          vec4 here = mix(path[int(k)], path[min(int(k) + 1, ${PATH - 1})], fract(k)); float side = (seed.z * 2.0 - 1.0) * 0.72, out1 = max(0.0, along - 1.0);
          vec3 air = vec3(here.xy + here.zw * side, 0.12);
          float fan = side * 0.85 + 0.25 * sin(time * 2.0 + seed.w * 6.3);
          air += vec3(out1 * 13.0, out1 * 13.0 * fan * 0.62, (seed.w - 0.5) * out1 * 9.0);
          float beat = 0.5 + 0.5 * sin(along * 46.0 - time * 6.0);
          float airlight = smoothstep(0.0, 0.08, along) * smoothstep(1.7, 1.1, along) * mix(0.35, 1.0, beat) * (0.12 + 0.88 * min(1.0, voice * 1.4)) * step(seed.w, mix(0.16, 0.6, step(1.0, along))) * 0.75;
          p = mix(p, air, f); streak.z *= 1.0 - f; light = mix(light, airlight, f); size = mix(size, mix(0.03, 0.07, seed.y) * mix(1.0, grand, 0.6), f); color = mix(color, metal + 0.12, f);

          // stacked into the 48 bands that the network hears
          float b = late(bars), column = floor(seed.x * ${BANDS}.0), level = bands[int(column)] * mix(0.7, 1.0, voice), h = fract(seed.y + time * (0.05 + 0.12 * seed.z));   // the points keep climbing
          // the bars stand on the screen itself, level and sharp, whichever way the head is turned. Each one is two points wide
          vec2 bar = box.xy + vec2((column + 0.5 + (step(0.5, fract(seed.z * 7.0)) - 0.5) * 0.40) / ${BANDS}.0, h * max(level, 0.03)) * box.zw;
          float stay = step(0.12, seed.w); crisp = b * stay;
          light = mix(light, (0.42 + 0.45 * h * level + 0.35 * level) * smoothstep(0.0, 0.06, h) * smoothstep(1.0, 0.94, h), b * stay) * (1.0 - 0.7 * sin(3.1416 * b) * stay); color = mix(color, mix(metal, ROSE, 0.5 * level * h), b * stay);

          // between scenes they leave the head and circle it in a wide tilted ring; a few always float in the room
          float dust = step(seed.w, 0.07), w = max(late(burst), dust), ring = mix(11.0, 19.0, sqrt(seed.y)), way1 = 6.2832 * seed.x + time * 0.12 + 2.2 * w;
          vec3 way = normalize(vec3(sin(seed.x * 91.7), sin(seed.y * 57.3), sin(seed.z * 73.1)) + 0.001);
          vec3 far = vec3(1.0, 2.5, 0.0) + vec3(cos(way1) * ring, (seed.z - 0.5) * 2.4 + ring * 0.24 * sin(way1 + 0.7), sin(way1) * ring);
          far = mix(far, vec3(4.0, 0.0, 0.0) + way * mix(7.0, 34.0, seed.x) + 0.9 * sin(time * 0.4 + seed.yzx * 6.3), dust);
          p = mix(p, far, w); streak.z *= 1.0 - w; light = mix(light, 0.5, w); crisp *= 1.0 - w; size = mix(size, mix(0.05, 0.15, seed.z * seed.z) * grand, w);

          vec4 m = modelViewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * m; gl_Position.xy = mix(gl_Position.xy, bar * gl_Position.w, crisp);
          float px = size * (2.6 + 6.5 * streak.z) * projectionMatrix[1][1] * tall / max(1.0, -m.z); px = mix(px, box.z * wide / ${BANDS}.0 * 0.40 * mix(0.8, 1.15, grand - 1.0), crisp); gl_PointSize = clamp(px, 1.0, 60.0);
          // keep the words readable: dim whatever drifts behind them
          vec2 at = gl_Position.xy / gl_Position.w, off = max(max(text.xy - at, at - text.zw), 0.0);
          light *= mix(1.0, 0.16, hush * (1.0 - smoothstep(0.0, 0.12, length(off))) * (1.0 - crisp));
          tint = vec4(color, light * min(1.0, 26.0 / (px + 8.0)) * mix(smoothstep(2.0, 14.0, -m.z), 1.0, crisp));
        }`,
      fragmentShader: "varying vec4 tint; varying vec3 streak; varying float crisp; void main() { vec2 g = (gl_PointCoord - 0.5) * vec2(2.0, -2.0); g = vec2(dot(g, streak.xy), dot(g, vec2(-streak.y, streak.x)) * (1.0 + 6.0 * streak.z)); float d = 1.0 - min(1.0, length(g)), edge = fwidth(d); gl_FragColor = vec4(tint.rgb * tint.a * mix(0.35 * d * d + smoothstep(0.45, 0.8, d), smoothstep(0.0, 2.0 * edge, d), crisp), 1.0); }",
    }));
    this.mesh.frustumCulled = false; this.mesh.renderOrder = 6;
  }

  /** Keeps the stream of air inside the current mouth. */
  follow(gap) {
    this.path.forEach((point, i) => {
      const s = mix(0.02, 1, i / (PATH - 1)), w = wallAt(s), half = clamp(gapAt(gap, s), 0.1, 2.4) / 2;
      point.set(w.x + w.nx * half, w.y + w.ny * half, w.nx * half, w.ny * half);
    });
  }
  hear(bands) {
    const top = Math.max(...bands), low = Math.min(...bands);
    this.bands.forEach((old, i) => { this.bands[i] = mix(old, (bands[i] - low) / (top - low || 1), 0.35); });
  }
}
