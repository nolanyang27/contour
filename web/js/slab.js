// Pieces of the cut face. Each one is a closed outline with a rounded edge, filled and lit like a solid object,
// and can change its outline every frame.
import * as T from "../vendor/three.js";

const area = (p) => { let a = 0; for (let i = 0, j = p.length - 1; i < p.length; j = i++) a += p[j][0] * p[i][1] - p[i][0] * p[j][1]; return a / 2; };

/** Rounded edge, from the back wall to the flat front: how far in, how far back, and which way it faces. */
const EDGE = [[0, -1, 1, 0], [0, -0.9, 1, 0], [0.12, -0.42, 0.88, 0.48], [0.42, -0.12, 0.48, 0.88], [1, 0, 0, 1]];
/** A plump edge, for the tongue. */
const PLUMP = [[0, -1, 1, 0], [0, -0.55, 1, 0], [0.05, -0.36, 0.9, 0.44], [0.18, -0.2, 0.66, 0.75], [0.42, -0.08, 0.38, 0.92], [0.72, -0.02, 0.15, 0.99], [1, 0, 0, 1]];

export class Slab {
  /** z: height of the front; round: size of the rounded edge; deep: how far back the wall goes; tuck: how far inside the outline it sits (all in cm). */
  constructor(material, { z = 0, round = 0.1, deep = 0.8, tuck = 0, plump = false } = {}) {
    Object.assign(this, { z, round, deep, tuck, rings: plump ? PLUMP : EDGE });
    this.geometry = new T.BufferGeometry(); this.mesh = new T.Mesh(this.geometry, material);
    this.mesh.frustumCulled = false; this.mesh.castShadow = true; this.mesh.receiveShadow = true;
  }
  /** loops: the outline, then any holes. tight: 0 to 1 per point of the outline, shrinks the edge where the piece is thin. */
  set(loops, tight = null, fresh = true) {
    const sizes = loops.map((l) => l.length), total = sizes.reduce((a, b) => a + b), R = this.rings.length;
    if (this.total !== total) this.grow(total, sizes);
    let at = 0;
    loops.forEach((p, l) => {
      const n = p.length, way = (area(p) > 0 ? 1 : -1) * (l ? -1 : 1);
      for (let i = 0; i < n; i++) {
        const a = p[(i + n - 1) % n], b = p[i], c = p[(i + 1) % n];
        let ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - b[0], vy = c[1] - b[1]; const ul = Math.hypot(ux, uy) || 1, vl = Math.hypot(vx, vy) || 1;
        let nx = (uy / ul + vy / vl) * way, ny = -(ux / ul + vx / vl) * way; const nl = Math.hypot(nx, ny) || 1; nx /= nl; ny /= nl;   // points out of the piece
        const size = this.round * (!l && tight ? tight[i] : 1);
        for (let r = 0; r < R; r++) {
          const [inset, back, out, front] = this.rings[r], k = (at + i + r * total) * 3, z = r === 0 ? this.z - this.deep : this.z + back * size;
          this.pos[k] = b[0] - nx * (inset * size + this.tuck); this.pos[k + 1] = b[1] - ny * (inset * size + this.tuck); this.pos[k + 2] = z;
          this.nor[k] = nx * out; this.nor[k + 1] = ny * out; this.nor[k + 2] = front;
        }
      }
      at += n;
    });
    if (fresh || !this.filled) this.fill(loops, total);
    this.geometry.attributes.position.needsUpdate = this.geometry.attributes.normal.needsUpdate = true;
  }
  grow(total, sizes) {
    const R = this.rings.length, count = total * R, side = [];
    this.total = total; this.pos = new Float32Array(count * 3); this.nor = new Float32Array(count * 3);
    const lip = new Float32Array(count); for (let i = 0; i < count; i++) lip[i] = Math.floor(i / total) / (R - 1);
    for (const [k, v, s] of [["position", this.pos, 3], ["normal", this.nor, 3], ["lip", lip, 1]]) { const a = new T.BufferAttribute(v, s); a.setUsage(T.DynamicDrawUsage); this.geometry.setAttribute(k, a); }
    let at = 0;
    for (const n of sizes) { for (let r = 0; r < R - 1; r++) for (let i = 0; i < n; i++) { const a = at + i + r * total, b = at + ((i + 1) % n) + r * total; side.push(a, b, a + total, b, b + total, a + total); } at += n; }
    this.index = new Uint16Array(side.length + (total + 2 * sizes.length) * 3); this.index.set(side); this.side = side.length;
    const index = new T.BufferAttribute(this.index, 1); index.setUsage(T.DynamicDrawUsage); this.geometry.setIndex(index);
  }
  fill(loops, total) {
    const top = total * (this.rings.length - 1), at = (i) => new T.Vector2(this.pos[(top + i) * 3], this.pos[(top + i) * 3 + 1]);
    let k = 0; const rings = loops.map((p) => p.map(() => at(k++)));
    // the triangulator reorders its input if it is wound the wrong way, so hand it copies wound as it likes
    const flip = rings.map((r, l) => (T.ShapeUtils.area(r) < 0) !== (l > 0)), order = []; let from = 0;
    rings.forEach((r, l) => { const ids = r.map((_, i) => from + i); from += r.length; if (flip[l]) { r.reverse(); ids.reverse(); } order.push(...ids); });
    const faces = T.ShapeUtils.triangulateShape(rings[0], rings.slice(1)); let j = this.side;
    for (const f of faces) for (const i of f) this.index[j++] = top + order[i];
    this.geometry.setDrawRange(0, j); this.geometry.index.needsUpdate = true; this.filled = true;
  }
}
