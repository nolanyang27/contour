// Reads the head: Google's GNM Head model (Apache 2.0), posed, cut in half and packed by anatomy/export.py.
import * as T from "../vendor/three.js";

const MORPHS = ["jaw", "part", "round"];

export async function scan(base) {
  const [info, data] = await Promise.all([fetch(base + "head.json").then((r) => r.json()), fetch(base + "head.bin").then((r) => r.arrayBuffer())]);
  const parts = {};
  for (const [name, p] of Object.entries(info)) {
    if (name === "chains" || name === "field") continue;
    const n = p.vertices, g = new T.BufferGeometry(), q = new Uint16Array(data, p.pos, n * 3), pos = new Float32Array(n * 3);
    for (let i = 0; i < pos.length; i++) pos[i] = p.lo[i % 3] + ((p.hi[i % 3] - p.lo[i % 3]) * q[i]) / 65535;
    const small = (at) => new T.BufferAttribute(new Int8Array(data, at, n * 3), 3, true);
    g.setAttribute("position", new T.BufferAttribute(pos, 3)); g.setAttribute("normal", small(p.nor)); if (p.soft) g.setAttribute("soft", small(p.soft));
    g.setAttribute("ao", new T.BufferAttribute(new Uint8Array(data, p.ao, n), 1, true));
    if (p.lip) g.setAttribute("lip", new T.BufferAttribute(new Uint8Array(data, p.lip, n), 1, true));
    p.morphs.forEach((m, k) => {
      const from = new Int16Array(data, m.pos, n * 3), move = Float32Array.from(from, (v) => (v / 32767) * m.scale), turn = Float32Array.from(new Int8Array(data, m.nor, n * 3), (v) => (v / 127) * 2);
      g.setAttribute(`${MORPHS[k]}At`, new T.BufferAttribute(move, 3)); g.setAttribute(`${MORPHS[k]}To`, new T.BufferAttribute(turn, 3));
    });
    g.setIndex(new T.BufferAttribute(new Uint16Array(data, p.idx, p.indices), 1));
    parts[name] = g;
  }
  // the outline of the cut: lower lip to neck, and neck over the skull to the upper lip
  const { position, jawAt, partAt, roundAt } = parts.skin.attributes;
  const lines = info.chains.map((chain) => chain.map((i) => [position, jawAt, partAt, roundAt].map((a) => [a.getX(i), a.getY(i)])));
  // how far each point of the middle plane is from the mouth: the flowing lines are its level curves
  const { at, n, lo, hi } = info.field, field = new T.DataTexture(Uint16Array.from(new Uint16Array(data, at, n * n), (v) => T.DataUtils.toHalfFloat(lo + ((hi - lo) * v) / 65535)), n, n, T.RedFormat, T.HalfFloatType);
  field.minFilter = field.magFilter = T.LinearFilter; field.needsUpdate = true;
  return { parts, lines, field };
}
