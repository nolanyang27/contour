// The figures further down the page. All of them are drawn from the real simulator, network or results.
import { REST, gaps, harmonics, render } from "./mouth.js";
import { RATE, SIZE, listen } from "./sound.js";
import { surface, wall } from "./tract.js";

const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const roof = wall.filter((p) => p.s > 0.12 && p.s < 0.9).map((p) => [p.x, p.y]);
const BOX = { x0: -0.2, y1: 1.1, w: 9.2, h: 5.6 };

function stroke(c, points, at, color, width, dash = []) {
  c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash); c.beginPath();
  points.forEach((p, i) => { const [x, y] = at(p); i ? c.lineTo(x, y) : c.moveTo(x, y); });
  c.stroke(); c.setLineDash([]);
}
function setup(canvas) {
  const r = canvas.getBoundingClientRect(), d = Math.min(2, devicePixelRatio), c = canvas.getContext("2d");
  if (canvas.width !== Math.round(r.width * d)) { canvas.width = Math.round(r.width * d); canvas.height = Math.round(r.height * d); }
  c.clearRect(0, 0, canvas.width, canvas.height); c.lineCap = c.lineJoin = "round";
  return { c, w: canvas.width, h: canvas.height, d };
}
const wave = (a, b, t) => Math.sin(a + t * b);
const wander = (k, t) => ({ ...REST, bodyAt: 0.5 + 0.3 * wave(k * 2.4, 0.31, t), bodyUp: 0.65 + 0.4 * wave(k * 1.7, 0.43, t), tipUp: 0.35 * Math.max(0, wave(k * 3.1, 0.37, t)), lips: 0.95 + 0.6 * wave(k * 0.9, 0.29, t) });

const FIGURES = {
  simulate(canvas) {
    return (t) => {
      const { c, w, h, d } = setup(canvas), cols = 8, rows = 5, cw = w / cols, ch = h / rows, k = Math.min(cw / (BOX.w + 1.2), ch / (BOX.h + 0.8));
      for (let i = 0; i < cols * rows; i++) {
        const ox = (i % cols) * cw + cw * 0.08, oy = Math.floor(i / cols) * ch + ch * 0.1, at = ([x, y]) => [ox + (x - BOX.x0) * k, oy + (BOX.y1 - y) * k];
        stroke(c, roof, at, "#4b4b51", 1.1 * d); stroke(c, surface(gaps(wander(i * 1.37, t)), 26), at, "#ff4d5e", 1.6 * d);
      }
    };
  },
  invert(canvas, { net }) {
    let last = -1, guess = null, bands = null;
    return (t) => {
      const { c, w, h, d } = setup(canvas), m = wander(2, t * 1.2), gap = gaps(m), k = Math.min(w / (BOX.w + 0.6), (h * 0.7) / BOX.h), at = ([x, y]) => [(w - BOX.w * k) / 2 + (x - BOX.x0) * k, (BOX.y1 - y) * k + 4 * d];
      if (t - last > 0.05 || t < last) { last = t; bands = listen(render(harmonics(gap, m.length, 118), 118, SIZE, RATE)).bands; guess = net.run(bands).gap; }
      stroke(c, roof, at, "#77777d", 2 * d); stroke(c, surface(gap, 60), at, "#ff4d5e", 5 * d); stroke(c, surface(guess, 60), at, "#cfe2ff", 3 * d, [0.1, 9 * d]);
      const top = Math.max(...bands), low = Math.min(...bands), step = w / bands.length;
      bands.forEach((v, i) => { const s = (v - low) / (top - low); c.fillStyle = `rgba(255,255,255,${0.2 + 0.6 * s})`; const tall = Math.max(2 * d, s * h * 0.2); c.fillRect(i * step + step * 0.22, h - tall, step * 0.56, tall); });
    };
  },
  adapt(canvas) {
    return (t) => {
      const { c, w, h, d } = setup(canvas), total = 2100, cols = Math.ceil(Math.sqrt((total * w) / h)), step = w / cols;
      for (let i = 0; i < total; i++) {
        const x = i % cols, y = Math.floor(i / cols), lit = Math.max(0, Math.sin(x * 0.17 + t * 0.9 + Math.sin(y * 0.21 + t * 0.35) * 2)) ** 6;
        c.fillStyle = lit > 0.04 ? `rgba(255,${Math.round(180 - 103 * lit)},${Math.round(180 - 86 * lit)},${0.35 + 0.65 * lit})` : "rgba(255,255,255,.3)";
        c.beginPath(); c.arc((x + 0.5) * step, (y + 0.5) * step, step * (0.16 + 0.16 * lit) + 0.2 * d, 0, 7); c.fill();
      }
    };
  },
};

export function figures({ net, results }) {
  // moving figures run only while they are on screen
  const watch = new IntersectionObserver((list) => list.forEach(({ target, isIntersecting }) => { target.live = isIntersecting; if (isIntersecting && calm) target.paint(3); }), { rootMargin: "80px" });
  const moving = [...document.querySelectorAll("canvas[data-figure]")];
  for (const canvas of moving) { canvas.paint = FIGURES[canvas.dataset.figure](canvas, { net }); watch.observe(canvas); }
  if (!calm) { const tick = (t) => { requestAnimationFrame(tick); for (const f of moving) if (f.live) f.paint(t / 1000); }; requestAnimationFrame(tick); }

  const { all, leading, one_moment: first, trained_on: trained } = results;
  const percent = (x) => `${(x * 100).toFixed(1)}%`, count = (n) => n.toLocaleString("en-US");
  const fill = (id, rows) => document.getElementById(id).append(...rows.map(([number, text]) => el("div", {}, el("dt", { textContent: number }), el("dd", { textContent: text }))));
  document.getElementById("speakers").textContent = count(all.speakers);
  fill("counts", [["589,824", "simulated mouths"], [count(trained.recordings), "real recordings"], [count(trained.speakers), "voices"], [count(trained.words), "different words"]]);
  fill("scores", [
    [percent(leading.score), `right on the first try, on the ${leading.pairs} pairs of vowels it tells apart best`],
    [percent(leading.sure.score), `right on those pairs when it gives a verdict. ${Math.round(leading.asks_again * 100)} times in 100, it asks to hear the word again`],
    [percent(all.score), `right on the first try, across all ${all.pairs} pairs`],
  ]);
  const fewer = 1 - (1 - all.score) / (1 - first.score);
  document.getElementById("method-note").append(`That is ${Math.round(fewer * 100)}% fewer mistakes than our first design, which hears a single moment of the vowel. The best ${leading.pairs} pairs were picked on other speakers, and the ${all.pairs} pairs leave out those among “hot”, “cup” and “dog”, which many Americans say alike. Contour covers English vowels and estimates the tongue from sound. `,
    el("a", { href: "https://github.com/nolanyang27/contour#results", textContent: "Every result" }), ".");
  document.getElementById("simerr").textContent = `${results.sim_mm.toFixed(1)} mm`;
  document.getElementById("simbase").textContent = `${results.sim_guess_mm.toFixed(1)} mm`;
}

/** Bars for the 48 bands the network hears. */
export function drawBands(canvas, bands, level = 1) {
  const r = canvas.getBoundingClientRect(), d = Math.min(2, devicePixelRatio);
  if (!r.width) return;
  const w = (canvas.width = r.width * d), h = (canvas.height = r.height * d), c = canvas.getContext("2d"), step = w / bands.length;
  const top = Math.max(...bands), low = Math.min(...bands);
  c.fillStyle = "#fff";
  bands.forEach((v, i) => {
    const t = ((v - low) / (top - low || 1)) * level, tall = Math.max(2 * d, t * h);
    c.globalAlpha = 0.28 + 0.72 * t; c.beginPath(); c.roundRect(i * step + step * 0.2, h - tall, step * 0.6, tall, step * 0.3); c.fill();
  });
}
