// The opening. Scrolling moves one camera through one head, and the particles carry each scene into the next.
import { REST, gaps, harmonics, render } from "./mouth.js";
import { RATE, SIZE, listen } from "./sound.js";
import { clamp, mix, smooth } from "./tract.js";

const phone = matchMedia("(max-width: 860px)"), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SPEAK = [["iy", "sheep"], ["ae", "bad"], ["uw", "two"], ["aw", "dog"], ["er", "bird"]];
const INSIDE = { open: 1, focus: 1, flow: 1, warmth: 0.55 };
/** What each scene looks at (centre and height of the view in cm), and the state of the head there. */
const SCENES = {
  hero: { x: 0, y: 2.6, size: 33, yaw: 1.12, warmth: 1 },
  shape: { x: 4.0, y: -0.9, size: 17, right: 0.2, yaw: 0.5, ...INSIDE },
  pair: { x: 4.6, y: -0.7, size: 13, right: 0.22, yaw: 0.26, ...INSIDE },
  sound: { x: 8.5, y: -1.2, size: 17, right: -0.12, yaw: 0.16, ...INSIDE, bars: 1 },
  practise: { x: 4.0, y: -0.9, size: 16, right: 0.24, yaw: 0.36, ...INSIDE },
  close: { x: 0, y: 5, size: 45, down: -0.19, yaw: Math.PI / 2, warmth: 1.2 },
};
const PHONE = {
  hero: { y: 0, size: 46, down: -0.17 }, shape: { size: 29, right: 0, down: -0.22 }, pair: { size: 25, right: 0, down: -0.22 },
  sound: { x: 5, y: -4, size: 36, right: 0, down: -0.18 }, practise: { x: 4.4, size: 30, right: 0, down: -0.25 }, close: { size: 52, down: -0.17 },
};
const REST_VIEW = { right: 0, down: 0, open: 0, focus: 0, flow: 0, bars: 0, burst: 0 };
/** Where the bars of sound stand: left, bottom, width and height in cm. */
const BARS = { wide: [12.6, -7.6, 11.5, 5.2], tall: [-4.5, -15, 19, 5] };
/** How strongly the particles are thrown outwards on the way into a scene. */
const BURST = { shape: 1, pair: 0, sound: 0.25, practise: 0.35 };

const stateOf = (name) => ({ ...REST_VIEW, ...SCENES[name], ...(phone.matches ? PHONE[name] : {}) });
const blend = (a, b, t) => Float32Array.from(a, (v, i) => v + (b[i] - v) * t);

export function story({ head, refs, net, onScene }) {
  const scenes = [...document.querySelectorAll(".scene")], page = document.getElementById("page"), now = document.getElementById("now"), mark = document.querySelector("#line i");
  let scene = null, gap = Float32Array.from(refs.aim.iy), guess = null, bands = null, beat = 0, heard = 0;

  /** Finds where the page is between two scenes, and moves the camera there. */
  const look = (jump) => {
    const middle = innerHeight / 2, box = page.getBoundingClientRect(), covered = box.top < 0 && box.bottom > innerHeight;
    mark.style.top = `calc(${clamp(scrollY / (document.documentElement.scrollHeight - innerHeight), 0, 1) * 100}% - 1.1rem)`;
    document.querySelector("header").classList.toggle("solid", scrollY > 40);
    head.canvas.classList.toggle("away", covered); head.asleep = covered;

    // each scene holds still around its centre; between two of them everything is in motion
    const hold = scenes.map((s) => { const r = s.getBoundingClientRect(), slack = Math.max(0, r.height - innerHeight) / 2; return [r.top + r.height / 2 - slack - middle, r.top + r.height / 2 + slack - middle]; });
    let i = hold.findLastIndex(([start]) => start <= 0); if (i < 0) i = 0;
    const from = scenes[i].dataset.scene, next = scenes[i + 1]?.dataset.scene, t = next ? clamp(-hold[i][1] / (hold[i + 1][0] - hold[i][1]), 0, 1) : 0;
    const name = t > 0.55 ? next : from, a = stateOf(from), b = next ? stateOf(next) : a, view = {};
    if (next === "close") Object.assign(view, t < 0.5 ? a : { ...b, burst: calm ? 0 : 1 - smooth(0.75, 1, t) });  // hidden behind the page in between
    else {
      for (const k in a) view[k] = mix(a[k], b[k], smooth(0.08, 0.92, t));
      view.open = mix(a.open, b.open, smooth(0.1, 0.8, t));
      view.burst = calm ? 0 : (BURST[next] ?? 0) * Math.sin(Math.PI * smooth(0.05, 1, t)) ** 1.5;
    }
    if (calm) { Object.assign(view, stateOf(name)); }
    head.wantYaw = view.yaw; head.frame(view, jump === true);
    const words = scenes.find((s) => s.dataset.scene === name).querySelector(".lead, #say, #move").parentElement;
    head.place({ words: words.getBoundingClientRect(), bars: phone.matches ? BARS.tall : BARS.wide });
    if (name !== scene) {
      scene = name; guess = null; head.owner = name === "practise" ? "app" : "story";
      scenes.forEach((s) => s.classList.toggle("on", s.dataset.scene === name)); onScene(name);
    }
  };
  addEventListener("scroll", look, { passive: true });
  addEventListener("resize", look);
  look(true);

  setInterval(() => { if (!document.hidden) beat++; }, 1900);
  const tick = (time) => {
    requestAnimationFrame(tick);
    if (scene === "practise" || head.asleep) return;
    if (scene === "pair") { gap = blend(gap, refs.aim.ih, 0.07); head.draw({ gap, target: refs.aim.iy, loud: 0.3 }, "story"); return; }
    if (scene === "sound") {
      // a slow walk through mouths the simulator can make
      const turn = calm ? 1 : time / 1000;
      const mouth = { ...REST, bodyAt: 0.52 + 0.24 * Math.sin(turn * 0.55), bodyUp: 0.72 + 0.28 * Math.sin(turn * 0.83 + 1), lips: 0.95 + 0.5 * Math.sin(turn * 0.4) };
      const shape = gaps(mouth); gap = blend(gap, shape, 0.2);
      if (time - heard > 45) {
        heard = time;
        const f0 = 118, sound = listen(render(harmonics(shape, mouth.length, f0), f0, SIZE, RATE)), out = net.run(sound.bands).gap;
        guess = guess ? blend(guess, out, 0.35) : out; bands = sound.bands;
      }
      head.draw({ gap, guess, bands, loud: 0.7 }, "story"); return;
    }
    const [vowel, word] = SPEAK[calm ? 0 : beat % SPEAK.length];
    gap = blend(gap, refs.aim[vowel], 0.085);
    if (now.textContent !== `“${word}”`) now.textContent = `“${word}”`;
    const pulse = 0.5 + 0.5 * Math.sin(time / 1900 * 2 * Math.PI);
    head.draw({ gap, loud: scene === "shape" ? 0.85 : calm ? 0.2 : 0.08 + 0.3 * pulse }, "story");
  };
  requestAnimationFrame(tick);
}
