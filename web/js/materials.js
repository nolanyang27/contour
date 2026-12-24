// What the head is made of. Every material shares one set of uniforms, so the jaw, the opening
// of the head and the light move together.
import * as T from "../vendor/three.js";
import { hinge } from "./tract.js";

export const uniforms = {
  jaw: { value: 0 }, round: { value: 0 },      // articulation
  open: { value: -2 },                         // radius of the opening around the mouth, in cm
  focus: { value: 0 }, form: { value: 1 },     // fade the top of the head; how solid the shell is
  voice: { value: 0 }, time: { value: 0 }, warmth: { value: 1 },
  pointer: { value: new T.Vector2(-9, -9) }, screen: { value: new T.Vector2(1, 1) }, glowAt: { value: new T.Vector2(0.5, 0.5) },
};

const vec2 = ([x, y]) => `vec2(${x.toFixed(2)}, ${y.toFixed(2)})`;
const ARTICULATE = `
  attribute vec2 extra; uniform float jaw, round;
  vec2 turn(vec2 p, float a) { float c = cos(a), s = sin(a); return vec2(p.x * c + p.y * s, -p.x * s + p.y * c); }
  vec3 articulate(vec3 p) {
    vec3 q = vec3(turn(p.xy - ${vec2(hinge)}, jaw * extra.y) + ${vec2(hinge)}, p.z);
    q.x += round * exp(-pow(distance(p.xy, vec2(9.6, -1.3)) / 1.2, 2.0)) * smoothstep(8.3, 9.3, p.x) * smoothstep(3.0, 1.5, abs(p.z));
    return q;
  }`;
/** Positive inside the opening, which grows from the lips and has a slightly uneven border. */
const OPENING = `
  uniform float open;
  float inside(vec3 p) {
    float wave = 0.35 * sin(p.y * 0.8 + p.x * 0.5) + 0.12 * sin(p.z * 2.9 - p.y * 2.3 + p.x) + 0.05 * sin(p.x * 9.0 + p.y * 7.0);
    return open + wave - distance(p, vec3(8.5, -1.2, 0.0));
  }`;

/** Lets a standard material follow the jaw, use the baked shade, and stay hidden until the head opens. */
function articulated(material, { shade = 1, root = null } = {}) {
  material.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, uniforms);
    s.vertexShader = s.vertexShader
      .replace("#include <common>", `#include <common>\n${ARTICULATE}\nvarying float vShade; varying vec3 vAt;`)
      .replace("#include <beginnormal_vertex>", "#include <beginnormal_vertex>\nobjectNormal.xy = turn(objectNormal.xy, jaw * extra.y);")
      .replace("#include <begin_vertex>", "vec3 transformed = articulate(position); vShade = extra.x; vAt = position;");
    s.fragmentShader = s.fragmentShader
      .replace("#include <common>", `#include <common>\n${OPENING}\nvarying float vShade; varying vec3 vAt;`)
      .replace("#include <opaque_fragment>", `
        if (inside(vAt) < 0.0) discard;
        outgoingLight *= mix(1.0, smoothstep(0.0, 0.85, vShade), ${shade.toFixed(2)}) * smoothstep(-6.2, -3.9, vAt.y);
        ${root ? `float bare = smoothstep(${root[0].toFixed(2)}, ${root[1].toFixed(2)}, vAt.y); diffuseColor.a = 1.0 - bare; outgoingLight *= mix(vec3(1.0), vec3(0.75, 0.42, 0.45), smoothstep(0.0, 0.35, bare));` : ""}
        #include <opaque_fragment>`);
  };
  material.customProgramCacheKey = () => `articulated ${shade} ${root}`;
  return material;
}
export const solid = (color, more = {}, options) => articulated(new T.MeshPhysicalMaterial({ color, roughness: 0.62, metalness: 0, envMapIntensity: 0.32, side: T.DoubleSide, ...more }), options);
/** Teeth. The roots fade out where the gums would be, between the two heights given. */
export const enamel = (root) => solid("#e4e3e1", { roughness: 0.22, clearcoat: 0.8, clearcoatRoughness: 0.2, transparent: true, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4 }, { shade: 0.8, root });

const SKIN_VERTEX = `${ARTICULATE}
  varying vec3 at, n, eye;
  void main() {
    at = position;
    vec4 m = modelViewMatrix * vec4(articulate(position), 1.0);
    eye = -m.xyz; n = normalMatrix * vec3(turn(normal.xy, jaw * extra.y), normal.z);
    gl_Position = projectionMatrix * m;
  }`;
const CONTOURS = `
  // thin lines at equal depth, which ripple outwards from the lips with the voice
  float contours(vec3 p, float depth, float voice, float time) {
    float away = distance(p, vec3(8.5, -1.2, 0.0));
    float d = depth / 0.62 + voice * 0.3 * sin(away * 2.2 - time * 9.0) * exp(-away * 0.12), w = fwidth(d);
    return (1.0 - smoothstep(0.6 * w, 1.5 * w, abs(fract(d) - 0.5))) * smoothstep(0.45, 0.12, w);
  }`;
const skin = (fragmentShader, more) => new T.ShaderMaterial({ uniforms, vertexShader: SKIN_VERTEX, fragmentShader, transparent: true, ...more });

/** Writes only depth, so that the polished face shows one surface and not everything behind it. */
export const mask = () => skin(`${OPENING} varying vec3 at; void main() { if (inside(at) > 0.0) discard; gl_FragColor = vec4(0.0); }`, { colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 2 });

/** The closed face: dark polished glass that reflects a small studio and is lit from within. */
export const polished = () => skin(`${OPENING} ${CONTOURS}
  uniform float voice, time, form, warmth; varying vec3 at, n, eye;
  float panel(vec3 r, vec3 to, float inner, float outer) { return smoothstep(outer, inner, dot(r, normalize(to))); }
  void main() {
    float cut = inside(at); if (cut > 0.0) discard;
    vec3 N = normalize(n), V = normalize(eye), R = reflect(-V, N);
    float facing = clamp(dot(N, V), 0.0, 1.0), rim = pow(1.0 - facing, 3.0);
    // the studio: a long window on the left, a soft light above, a thin strip on the right
    float window = smoothstep(0.34, 0.12, abs(R.x + 0.72)) * smoothstep(-0.55, -0.1, R.y) * smoothstep(0.95, 0.7, R.y);
    float sky = panel(R, vec3(0.15, 1.0, 0.25), 0.98, 0.35), strip = smoothstep(0.2, 0.0, abs(R.x - 0.82)) * smoothstep(-0.7, 0.2, R.y);
    float horizon = smoothstep(0.02, 0.0, abs(R.y + 0.12)) * 0.12;
    vec3 film = 0.5 + 0.5 * cos(6.2832 * (vec3(0.0, 0.31, 0.62) + facing * 1.15 + N.y * 0.22));
    vec3 cool = mix(vec3(0.72, 0.82, 1.0), film, 0.42);
    vec3 light = cool * (window * 0.85 + sky * 0.62 + horizon) + vec3(1.0) * strip * 0.45 + mix(cool, vec3(1.0), 0.4) * rim * 0.75 + vec3(0.018, 0.022, 0.032);
    // a little fill from the front, so the eyes do not sink into shadow
    float eyes = exp(-pow(distance(vec3(at.xy, abs(at.z)), vec3(8.0, 5.2, 3.3)) / 2.1, 2.0));
    light += cool * facing * (0.05 + 0.34 * eyes);
    // warm light from the throat, seen best where the glass faces us
    float near = exp(-distance(at * vec3(1.0, 1.0, 0.7), vec3(4.5, -1.5, 0.0)) / 4.2);
    light += vec3(1.0, 0.24, 0.2) * near * (0.35 + 0.65 * facing) * (0.62 + 1.6 * voice) * warmth;
    light += contours(at, at.x * 0.8, voice, time) * (0.05 + 0.4 * near + 0.25 * voice) * vec3(1.0, 0.86, 0.84);
    light += vec3(1.0, 0.28, 0.3) * (0.5 * smoothstep(-1.6, 0.0, cut) + 1.4 * smoothstep(-0.16, 0.0, cut));
    float neck = smoothstep(-15.0, -7.0, at.y);
    gl_FragColor = vec4(light, clamp(0.42 + dot(light, vec3(0.5)), 0.0, 1.0) * neck * form);
    #include <colorspace_fragment>
  }`, { side: T.FrontSide, depthWrite: false });

/** The open face: only a rim of light and the contour lines are left of the glass. */
export const traced = () => skin(`${OPENING} ${CONTOURS}
  uniform float focus, voice, time, form; uniform vec2 pointer, screen; varying vec3 at, n, eye;
  void main() {
    float cut = inside(at); if (cut < 0.0) discard;
    float facing = abs(dot(normalize(n), normalize(eye))), rim = pow(1.0 - facing, 2.6);
    vec2 stretch = vec2(screen.x / screen.y, 1.0); float near = exp(-pow(distance(gl_FragCoord.xy / screen * stretch, pointer * stretch) / 0.13, 2.0));
    float lit = rim * 0.62 + contours(at, -at.z, voice, time) * (0.2 + 0.5 * near + 0.18 * voice) + 0.022;
    lit += smoothstep(1.3, 0.0, cut) * 0.5;
    float fade = smoothstep(-10.6, -5.5, at.y) * mix(1.0, 0.25, focus * smoothstep(3.0, 9.0, at.y)) * mix(1.0, smoothstep(-6.5, -0.5, at.x), focus * 0.92);
    // the eye socket and the ear canal are only seen from behind, and would distract
    float quiet = max(smoothstep(4.0, 3.0, distance(at, vec3(7.0, 5.3, -3.4))), smoothstep(4.6, 3.6, distance(at, vec3(0.5, 3.0, -8.0))));
    gl_FragColor = vec4(mix(vec3(0.62, 0.68, 0.8), vec3(1.0), rim), lit * fade * form * (1.0 - 0.94 * quiet));
    #include <colorspace_fragment>
  }`, { side: T.DoubleSide, depthWrite: false });

/** The profile line, where the head is cut. */
export const profile = () => skin(`${OPENING}
  uniform float focus, form; varying vec3 at;
  void main() {
    if (inside(at) < 0.0) discard;
    float fade = smoothstep(-10.6, -5.5, at.y) * mix(1.0, 0.25, focus * smoothstep(3.0, 9.0, at.y)) * mix(1.0, smoothstep(-6.5, -0.5, at.x), focus * 0.92);
    gl_FragColor = vec4(vec3(0.93, 0.95, 1.0), fade * 0.9 * form);
    #include <colorspace_fragment>
  }`, { side: T.DoubleSide, depthWrite: false });

/** Black, with slow curved light and a warm glow behind the head. */
export function backdrop() {
  const mesh = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({
    uniforms, depthTest: false, depthWrite: false,
    vertexShader: "varying vec2 at; void main() { at = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }",
    fragmentShader: `uniform vec2 screen, glowAt; uniform float time, voice, warmth; varying vec2 at;
      // one soft edge of light along a large circle, bright on the inside
      float sweep(vec2 p, vec2 c, float r, float soft) { float d = r - length(p - c); return smoothstep(-0.05, 0.09, d) * exp(-max(d, 0.0) / soft); }
      void main() {
        float wide = screen.x / screen.y, t = time * 0.05; vec2 p = (at - 0.5) * vec2(wide, 1.0);
        vec3 c = vec3(0.0);
        c += vec3(0.42, 0.52, 0.72) * 0.075 * sweep(p, vec2(-1.5 + 0.10 * sin(t * 2.1), -1.15), 1.9 + 0.08 * sin(t * 1.7), 0.20) * smoothstep(-1.0, 0.3, p.y + p.x * 0.4);
        c += vec3(0.50, 0.56, 0.70) * 0.055 * sweep(p, vec2(1.75, 1.2 + 0.10 * cos(t * 1.3)), 1.75 + 0.07 * cos(t * 2.3), 0.16) * smoothstep(0.7, -0.4, p.y);
        c += vec3(0.80, 0.42, 0.40) * 0.05 * sweep(p, vec2(0.35 + 0.12 * cos(t), -2.1), 1.72 + 0.05 * sin(t * 3.0), 0.12) * smoothstep(1.1, 0.0, abs(p.x));
        float d = length((at - glowAt) * vec2(wide, 1.0)) / clamp(wide, 0.5, 1.0);
        c += (vec3(1.0, 0.27, 0.22) * 0.15 * exp(-d * d / 0.045) + vec3(0.62, 0.16, 0.24) * 0.07 * exp(-d / 0.2)) * (0.75 + 1.1 * voice) * warmth;
        c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
        gl_FragColor = vec4(max(c, 0.0), 1.0);
        #include <colorspace_fragment>
      }`,
  }));
  mesh.frustumCulled = false; mesh.renderOrder = -10;
  return mesh;
}
