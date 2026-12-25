// What the head is made of. Every material shares one set of uniforms, so the jaw, the opening
// of the head and the light move together.
import * as T from "../vendor/three.js";

export const uniforms = {
  jaw: { value: 0 }, part: { value: 0 }, round: { value: 0 },   // how far the jaw, the lips and the rounding have moved
  wipe: { value: 14 },                          // the near half of the head is cut away in front of this x, in cm
  focus: { value: 0 }, form: { value: 1 },      // fade the back of the head; how solid the shell is
  front: { value: 0 },                          // 1 when the face is seen from the front and has closed again
  field: { value: null }, lines: { value: 0 }, lit: { value: 1 },  // the flowing lines of the open head, how far they have taken over, and how bright they are
  fine: { value: 1 },                           // thin lines get fainter when fewer pixels are drawn
  voice: { value: 0 }, time: { value: 0 }, warmth: { value: 1 },
  pointer: { value: new T.Vector2(-9, -9) }, screen: { value: new T.Vector2(1, 1) }, unproject: { value: new T.Matrix4() }, glowAt: { value: new T.Vector2(0.5, 0.5) },
};

/** Flowing lines round the mouth and throat: level curves of one smooth field, so they never cross, break or touch. */
export const FLOW = `
  uniform sampler2D field; uniform float lines, lit;
  float height(vec2 p) {   // the field, read smoothly from a small picture of it
    vec2 q = (p - vec2(-20.0, -23.0)) / 46.0 * 160.0 - 0.5, i = floor(q), f = q - i, g = 1.0 - f;
    vec2 a = g * g * g / 6.0, b = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f), c = 2.0 / 3.0 - 0.5 * g * g * (2.0 - g), d = f * f * f / 6.0;
    vec2 u = a + b, v = c + d, s = (i - 0.5 + b / u) / 160.0, t = (i + 1.5 + d / v) / 160.0;
    return mix(mix(texture2D(field, t).r, texture2D(field, vec2(s.x, t.y)).r, u.x), mix(texture2D(field, vec2(t.x, s.y)).r, texture2D(field, s).r, u.x), u.y);
  }
  // where the line of sight through a point meets the middle plane
  vec2 onPlane(vec3 a) { vec3 way = a - cameraPosition; way.z = min(way.z, -1e-3); return (cameraPosition - way * (cameraPosition.z / way.z)).xy; }
  vec4 flowing(vec2 p, float time, float fine) {
    vec2 q = p + 0.42 * vec2(sin(p.y * 0.34 + time * 0.21) + 0.5 * sin(p.y * 0.19 - time * 0.13), cos(p.x * 0.30 - time * 0.17) + 0.5 * cos(p.x * 0.17 + time * 0.11));
    float h = height(q), k = h / 0.72 - time * 0.06, w = max(fwidth(h) / 0.72, 1e-4), line = 1.0 - smoothstep(0.5 * w, 1.6 * w, abs(fract(k) - 0.5));
    float main = step(3.5, mod(floor(k), 4.0)), glow = (0.55 + 0.45 * main) * (0.8 + 0.3 * sin(h * 0.55 - time * 0.45)), near = smoothstep(0.1, 0.7, h), far = smoothstep(17.0, 7.0, h) * smoothstep(-14.0, -3.0, p.x), edge = smoothstep(-19.0, -13.0, p.x) * smoothstep(25.0, 18.0, p.x) * smoothstep(-22.0, -15.0, p.y) * smoothstep(22.0, 15.0, p.y);
    return vec4(mix(vec3(1.0, 0.66, 0.52), vec3(0.66, 0.72, 0.95), smoothstep(1.0, 8.0, h)), line * near * edge * mix(0.18, 1.0, far) * glow * smoothstep(0.45, 0.10, w) * fine * lines * lit * 0.42);
  }`;

const MORPH = `
  attribute float ao, lip; attribute vec3 soft, jawAt, partAt, roundAt, jawTo, partTo, roundTo; uniform float jaw, part, round;
  vec3 posed() { return position + jawAt * jaw + partAt * part + roundAt * round; }
  vec3 turned() { return jawTo * jaw + partTo * part + roundTo * round; }`;
const SKIN_VERTEX = `${MORPH}
  varying vec3 at, n, broad, eye; varying float shade, vLip;
  void main() {
    at = position; at.z *= sign(modelMatrix[2][2]); shade = ao; vLip = lip;
    vec4 m = modelViewMatrix * vec4(posed(), 1.0);
    eye = -m.xyz; n = normalMatrix * normalize(normal + turned()); broad = normalMatrix * normalize(soft + turned() * 0.6);
    gl_Position = projectionMatrix * m;
  }`;
const skin = (fragmentShader, more) => new T.ShaderMaterial({ uniforms, vertexShader: SKIN_VERTEX, fragmentShader, transparent: true, ...more });
const near = "uniform float wipe; varying vec3 at; ";

/** Writes only depth, so that the polished face shows one surface and not everything behind it. */
export const mask = () => skin(`${near} void main() { if (at.z > 0.0 && at.x > wipe - 2.6) discard; gl_FragColor = vec4(0.0); }`, { colorWrite: false, side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 });

/** The face: polished chrome with a thin film of colour. The skull above the brow is clear, and lit from within. */
export const polished = () => skin(`${near} ${FLOW}
  uniform float voice, form, warmth, focus, time, fine; varying vec3 n, broad, eye; varying float shade, vLip;
  // thin lines, evenly spaced
  float contours(float depth, float step1) { float d = depth / step1, w = max(fwidth(d), 1e-4); return (1.0 - smoothstep(0.5 * w, 1.6 * w, abs(fract(d) - 0.5))) * smoothstep(0.32, 0.06, w) * fine; }
  // a large soft light, seen in the reflection
  float lamp(vec3 r, vec3 to, float tight) { return exp((dot(r, normalize(to)) - 1.0) * tight); }
  void main() {
    if (at.z > 0.0 && at.x > wipe) discard;
    vec3 V = normalize(eye), N = normalize(n); float inner = 0.0;
    if (dot(N, V) < 0.0) { N = -N; inner = 1.0; }
    if (inner > 0.5 && at.z > 0.0 && (at.x > wipe - 2.6 || at.x < 6.0 + 5.0 * smoothstep(14.0, 13.0, wipe))) discard;   // the inside of the near half is never needed, except behind the lips
    vec2 eyeAt = (vec2(abs(at.z), at.y) - vec2(2.97, 4.92)) / vec2(1.65, 0.75); float lid = exp(-dot(eyeAt, eyeAt)) * smoothstep(4.0, 5.5, at.x);
    float calm = smoothstep(3.0, 3.6, at.y) * smoothstep(5.6, 4.6, at.y) * smoothstep(4.0, 5.5, at.x);   // no ripples between lid and brow
    // the broad shape of the face carries the reflections, and the fine shape only bends them
    vec3 B = normalize(mix(N, normalize(broad) * (inner > 0.5 ? -1.0 : 1.0), mix(0.70, 0.94, calm) - 0.40 * vLip - 0.55 * lid)), R = reflect(-V, B), S = reflect(-V, N);
    float facing = clamp(dot(N, V), 0.0, 1.0), side = 1.0 - clamp(dot(mix(B, N, 0.4), V), 0.0, 1.0), rim = 0.35 * pow(side, 3.0) + 0.9 * pow(side, 9.0), edge = pow(1.0 - facing, 5.0);
    vec3 c = mix(vec3(0.030, 0.012, 0.022), vec3(0.105, 0.044, 0.046), smoothstep(-0.9, 0.9, R.y));
    c += vec3(0.62, 0.74, 1.00) * 0.62 * lamp(R, vec3(-0.80, 0.16, 0.72), 14.0);
    c += vec3(1.00, 0.66, 0.46) * 0.62 * lamp(R, vec3(0.86, 0.10, 0.62), 14.0);
    c += vec3(0.86, 0.80, 1.00) * 0.26 * lamp(R, vec3(-0.10, 0.95, 0.60), 7.0);
    c += vec3(0.85, 0.46, 0.50) * 0.16 * lamp(R, vec3(0.0, -0.9, 0.5), 3.0);
    // small bright glints keep it looking like metal
    c += vec3(1.0, 0.94, 0.90) * (0.34 * lamp(S, vec3(-0.62, 0.42, 0.75), 45.0) + 0.26 * lamp(S, vec3(0.70, 0.36, 0.70), 55.0) + 0.08 * lamp(S, vec3(0.05, -0.55, 0.85), 40.0));
    // a thin film over the bright parts
    float bright = dot(c, vec3(0.33)); vec3 film = 0.5 + 0.5 * cos(6.2832 * (vec3(0.0, 0.33, 0.67) + facing * 1.1 + B.x * 0.35 + B.y * 0.2 + 0.05));
    c = mix(c, bright * 2.0 * film, 0.24 * smoothstep(0.08, 0.45, bright));
    c *= mix(vec3(1.0), vec3(1.02, 0.66, 0.68), 0.62 * vLip); c += vec3(1.0, 0.84, 0.80) * 0.13 * exp(-at.z * at.z / 1.4) * pow(4.0 * vLip * (1.0 - vLip), 2.0) * smoothstep(0.4, 0.9, shade) * (0.4 + 0.6 * facing);
    // warm light from behind and from inside
    vec3 glow = vec3(1.0, 0.36, 0.15);
    c += glow * (0.13 * smoothstep(-0.05, -0.95, R.z) + 0.75 * rim) * warmth * mix(0.12, 1.0, smoothstep(0.45, 0.95, shade)) + vec3(1.0, 0.78, 0.62) * (edge * 0.55 + 0.10 * smoothstep(0.10, 0.0, abs(facing - 0.36)));
    c *= mix(0.03, 1.0, smoothstep(0.22, 0.92, shade));
    // fine lines of equal depth, quiet on the face and clearer round its edge
    float quiet = 1.0 - 0.93 * exp(-pow(distance(at * vec3(0.55, 0.9, 1.15), vec3(4.6, 1.2, 0.0)) / 6.6, 6.0));
    c += vec3(1.0, 0.80, 0.66) * contours(at.x + 0.12 * sin(at.y * 0.5 - time * 0.35) - time * 0.035, 0.62) * 0.20 * quiet * (1.0 - 0.9 * lid) * (1.0 - inner) * smoothstep(0.12, 0.62, facing);
    // the clear skull
    float clear = smoothstep(5.2, 7.4, at.y + 0.16 * (at.x - 7.0));
    vec3 toward = at + normalize(at - cameraPosition) * dot(vec3(1.0, 7.9, 0.0) - at, normalize(at - cameraPosition)); float core = exp(-pow(distance(toward, vec3(1.0, 7.9, 0.0)) / 3.2, 2.0));
    c = mix(c, c * 0.60 + (glow * (0.10 + 0.24 * core) + vec3(1.0, 0.80, 0.55) * 0.12 * core * core) * (1.0 + 0.7 * voice) * warmth, clear);
    float a = mix(1.0, clamp(0.30 + 0.9 * rim + dot(c, vec3(0.6)), 0.0, 1.0), clear);
    // where the head is open, the far shell steps back
    float open = smoothstep(wipe, wipe + 1.0, at.x), line = open > 0.0 ? 0.0 : smoothstep(1.1, 0.0, abs(wipe - 1.5 - at.x)) * step(0.0, at.z);
    c += vec3(1.0, 0.86, 0.80) * line * 0.12;
    // inside the far shell: dark glass with fine lines of equal depth
    if (inner > 0.5) {
      c = c * 0.045 + vec3(0.70, 0.76, 0.95) * 0.08 * edge; a = 0.9 * (1.0 - smoothstep(13.0, 14.0, wipe) * smoothstep(1.0, 0.9, form)); }   // while a closed head fades in, its far side must not show through
    // the inside of the lips and cheeks is flesh, not metal
    float mouthy = smoothstep(9.2, 8.8, at.x) * smoothstep(0.9, 0.5, abs(at.y + 1.25) - 1.3 * smoothstep(9.15, 8.75, at.x)) * smoothstep(6.4, 7.2, at.x) * smoothstep(2.9, 2.5, abs(at.z)) * max(inner, smoothstep(0.50, 0.20, shade));
    c = mix(c, vec3(0.115, 0.022, 0.028) * (0.25 + 0.75 * facing), mouthy); a = mix(a, 1.0, mouthy);
    if (at.z > 0.0) a *= smoothstep(wipe, wipe - 2.6, at.x);
    // seen from the side, the cut draws the profile; the far eye, brow and cheek would only peek past it in slivers. The lips stay
    if (at.z < 0.0 && inner < 0.5) {
      float turnedAway = smoothstep(0.52, 0.78, abs(normalize(cameraPosition - vec3(4.6, cameraPosition.y, 0.0)).x)), lips = smoothstep(-3.0, -2.5, at.y) * smoothstep(0.1, -0.4, at.y);
      a *= mix(1.0, max(turnedAway, lips), smoothstep(-7.0, -15.0, wipe) * smoothstep(-1.0, 1.0, at.x));
    }
    // behind the cut, the flowing lines run on over the back of the head and the neck
    if (lines > 0.01 && at.z < 0.0) { vec4 l = flowing(onPlane(at), time, fine); c += l.rgb * l.a * max(smoothstep(1.0, -2.0, at.x), smoothstep(-5.5, -7.5, at.y)); }
    float neck = smoothstep(-16.0, -8.5, at.y + 0.12 * at.x - 0.75 * max(0.0, abs(at.z) - 5.0));
    c *= 1.25; c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
    gl_FragColor = vec4(c, a * neck * form);
    #include <colorspace_fragment>
  }`, { side: T.DoubleSide, depthWrite: false });

/** Black, with slow curved light and a warm glow behind the head. */
export function backdrop() {
  const mesh = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
    uniforms, depthTest: false, depthWrite: false,
    vertexShader: "varying vec2 at; void main() { at = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }",
    fragmentShader: `${FLOW} uniform mat4 unproject; uniform vec2 screen, glowAt; uniform float fine, time, voice, warmth; varying vec2 at;
      // one soft edge of light along a large circle, bright on the inside
      float sweep(vec2 p, vec2 c, float r, float soft) { float d = r - length(p - c); return smoothstep(-0.05, 0.09, d) * exp(-max(d, 0.0) / soft); }
      void main() {
        float wide = screen.x / screen.y, t = time * 0.05; vec2 p = (at - 0.5) * vec2(wide, 1.0);
        vec3 c = vec3(0.0);
        c += vec3(0.42, 0.52, 0.72) * 0.075 * sweep(p, vec2(-1.5 + 0.10 * sin(t * 2.1), -1.15), 1.9 + 0.08 * sin(t * 1.7), 0.20) * smoothstep(-1.0, 0.3, p.y + p.x * 0.4);
        c += vec3(0.50, 0.56, 0.70) * 0.055 * sweep(p, vec2(1.75, 1.2 + 0.10 * cos(t * 1.3)), 1.75 + 0.07 * cos(t * 2.3), 0.16) * smoothstep(0.7, -0.4, p.y);
        c += vec3(0.80, 0.42, 0.40) * 0.05 * sweep(p, vec2(0.35 + 0.12 * cos(t), -2.1), 1.72 + 0.05 * sin(t * 3.0), 0.12) * smoothstep(1.1, 0.0, abs(p.x));
        float d = length((at - glowAt) * vec2(wide, 1.0)) / clamp(wide, 0.5, 1.0);
        c += (vec3(1.0, 0.34, 0.17) * 0.22 * exp(-d * d / 0.07) + vec3(0.62, 0.18, 0.20) * 0.08 * exp(-d / 0.22)) * (0.75 + 0.8 * voice) * warmth;
        // rings of thin light around the head
        vec2 o = (at - glowAt) * vec2(wide, 1.0) * vec2(1.08, 0.86); float turn = atan(o.y, o.x), ring = (length(o) * (1.0 + 0.035 * sin(turn * 3.0 + t * 5.0) + 0.02 * sin(turn * 5.0 - t * 4.0)) - 0.004 * voice * sin(turn * 9.0 + time * 3.0)) / 0.034, w = fwidth(ring);
        c += vec3(1.0, 0.66, 0.50) * (1.0 - smoothstep(0.4 * w, 1.5 * w, abs(fract(ring - t * 1.2) - 0.5))) * 0.07 * fine * (1.0 - smoothstep(0.0, 0.5, lines)) * smoothstep(0.20, 0.34, length(o)) * smoothstep(0.85, 0.36, length(o)) * warmth * step(w, 0.5);
        // the same flowing lines as inside the open head, on the same plane, so that every line runs on through the room
        if (lines > 0.01) { vec4 to = unproject * vec4(at * 2.0 - 1.0, 1.0, 1.0); vec4 l = flowing(onPlane(to.xyz / to.w), time, fine); c += l.rgb * l.a; }
        c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
        gl_FragColor = vec4(max(c, 0.0), 1.0);
        #include <colorspace_fragment>
      }`,
  }));
  mesh.frustumCulled = false; mesh.renderOrder = -10;
  return mesh;
}
