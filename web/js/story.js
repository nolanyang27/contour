// The opening. Scrolling moves one camera through one head, and the particles carry each scene into the next.
import { glide } from "./glide.js";
import { REST, gaps, harmonics, render } from "./mouth.js";
import { RATE, SIZE, listen } from "./sound.js";
import { clamp, mix, smooth } from "./tract.js";

const phone = matchMedia("(max-width: 860px), (max-width: 1000px) and (max-height: 500px)"), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SPEAK = [["iy", "sheep"], ["ae", "bad"], ["uw", "two"], ["aw", "dog"], ["er", "bird"]];
const INSIDE = { open: 1, focus: 1, flow: 1, warmth: 0.55 };
/** What each scene looks at (center and height of the view in cm), and the state of the head there. */
const SCENES = {
  hero: { x: 0, y: 2.2, size: 32, yaw: 1.12, warmth: 1 },
  shape: { x: 4.6, y: -0.9, size: 15.5, right: 0.2, yaw: 0.42, ...INSIDE },
  pair: { x: 4.6, y: -0.7, size: 13.5, right: 0.22, yaw: 0.2, ...INSIDE },
  sound: { x: 8.5, y: -1.6, size: 18, right: -0.13, yaw: 0.3, ...INSIDE, bars: 1 },
  practice: { x: 4.0, y: -0.9, size: 15.5, right: 0.24, yaw: 0.36, ...INSIDE },
  close: { x: 0, y: 4.6, size: 44, down: -0.19, yaw: Math.PI / 2, warmth: 1.2 },
};
/** On a phone the picture stands above the words. These are the parts of it that must be seen: left, right, bottom and top in cm. */
const SEEN = {
  hero: [-8.5, 9.5, -9.5, 12], shape: [-2.5, 11, -6.8, 5], pair: [-1.5, 10.5, -5.8, 4],
  sound: [-4, 14, -15, 3.6], practice: [-1.8, 10.8, -6.2, 4.2], close: [-9.5, 9.5, -10.5, 12],
};
const REST_VIEW = { right: 0, down: 0, open: 0, focus: 0, flow: 0, bars: 0, burst: 0, lines: 1 };
/** How far the particles leave the head on the way into a scene. */
const BURST = { shape: 0.9 };

const stateOf = (name) => ({ ...REST_VIEW, ...SCENES[name], ...(phone.matches ? framed[name] : {}) });
const framed = {};
/** Starts and stops more softly than `smooth`. */
const ease = (t) => t * t * t * (t * (6 * t - 15) + 10);
const blend = (a, b, t) => Float32Array.from(a, (v, i) => v + (b[i] - v) * t);

export function story({ head, refs, net, onScene }) {
  document.body.classList.add("live");                        // from here on, only the current scene shows its words
  const scenes = [...document.querySelectorAll(".scene")], page = document.getElementById("page"), now = document.getElementById("now"), mark = document.querySelector("#line i");
  const names = scenes.map((s) => s.dataset.scene), at = { y: scrollY };
  let scene = null, gap = Float32Array.from(refs.aim.iy), guess = null, bands = null, heard = 0, holds = [], bars, cover = [0, 0], long = 1, ending;

  /** Fits the picture between the top bar and the words, whatever the height of the phone. */
  const fit = () => {
    const w = head.canvas.clientWidth, h = head.canvas.clientHeight, screen = scenes[0].querySelector("i.screen").offsetHeight;
    scenes.forEach((s, i) => {
      const [left, right, low, high] = SEEN[names[i]], top = names[i] === "close" ? 110 : 62;
      const words = names[i] === "practice" ? [document.getElementById("panel")] : [...s.children].filter((c) => c.matches("div, h1")), end = Math.max(...words.map((c) => c.offsetTop + c.offsetHeight)), tall = end - Math.min(...words.map((c) => c.offsetTop));
      const below = names[i] === "practice" ? 0 : parseFloat(getComputedStyle(s).paddingBottom), bottom = Math.max(screen * 0.34, screen - tall - below + (s.matches(".hero, .close") ? 0 : names[i] === "practice" ? 30 : 60));
      const size = Math.max(((high - low) * h) / (bottom - top), ((right - left) * h) / w);
      framed[names[i]] = { x: (left + right) / 2, y: (low + high) / 2, size: size / Math.max(1, (0.62 * h) / w), right: 0, down: (top + bottom) / 2 / h - 0.5 };
    });
  };
  /** Where the bars of sound stand, in pixels: level with the bottom of the screen, below the words or, on a phone, below the mouth. */
  const stand = () => {
    const w = head.canvas.clientWidth, h = head.canvas.clientHeight, pad = parseFloat(getComputedStyle(scenes[0]).paddingLeft), words = scenes[names.indexOf("sound")].firstElementChild;
    if (phone.matches) {
      const { y, size, down } = framed.sound ?? SCENES.sound, on = (cm) => h * (0.5 + (down ?? 0)) - ((cm - y) / size) * h;
      return { left: pad, width: w - 2 * pad, bottom: on(-14.4), height: on(-14.4) - on(-7.8) };
    }
    const left = words.getBoundingClientRect().left, bottom = innerHeight * 0.92, top = Math.max(innerHeight * 0.56, parseFloat(getComputedStyle(words).top) + words.offsetHeight + 28);
    return { left, width: w - pad - left, bottom, height: Math.max(innerHeight * 0.2, bottom - top) };
  };
  /** Scroll positions between which each scene holds still. */
  const measure = () => {
    if (phone.matches && head.view) fit();
    bars = stand();
    long = Math.max(1, document.documentElement.scrollHeight - innerHeight);
    // every scene rests as long as the practice section stays pinned, which style.css sets
    const pinned = document.getElementById("practice"), rest = pinned.offsetHeight - pinned.firstElementChild.offsetHeight;
    holds = scenes.map((s) => { const r = s.getBoundingClientRect(), slack = Math.min(rest, Math.max(0, r.height - innerHeight)) / 2, mid = scrollY + r.top + r.height / 2 - innerHeight / 2; return [mid - slack, mid + slack]; });
    const r = page.getBoundingClientRect(); cover = [scrollY + r.top, scrollY + r.bottom - innerHeight];
  };
  /** Moves the camera to where the (smoothed) scroll position is. */
  const look = (jump) => {
    const covered = at.y > cover[0] && at.y < cover[1] && scrollY > cover[0] && scrollY < cover[1];
    mark.style.top = `calc(${clamp(at.y / long, 0, 1) * 100}% - 1.1rem)`;
    jump ||= head.asleep && !covered;                        // it wakes up where it should be, not where it was
    document.body.style.setProperty("--left", (1 - smooth(0.12, 0.5, at.y / innerHeight)).toFixed(3));   // the title is gone before it reaches the top bar
    head.canvas.classList.toggle("away", covered); head.asleep = covered;

    let i = holds.findLastIndex(([start]) => start <= at.y); if (i < 0) i = 0;
    const from = names[i], next = names[i + 1], t = next ? clamp((at.y - holds[i][1]) / (holds[i + 1][0] - holds[i][1]), 0, 1) : 0;
    const name = t > (next === "practice" ? 0.7 : 0.55) ? next : from, a = stateOf(from), b = next ? stateOf(next) : a, view = {};
    if (next === "close") Object.assign(view, t < 0.5 ? a : { ...b, burst: calm ? 0 : 1 - smooth(0.75, 1, t) });  // hidden behind the page in between
    else {
      for (const k in a) view[k] = mix(a[k], b[k], ease(t));
      if (from === "sound") view.bars = 1 - smooth(0, 0.6, t);       // the sound lets go first, then the camera arrives
      view.open = mix(a.open, b.open, smooth(0.05, 1, t));
      view.lines = 1 - smooth(0, 0.3, t) * (1 - smooth(0.7, 1, t));
      view.burst = (BURST[next] ?? 0) * Math.sin(Math.PI * smooth(0, 1, t)) ** 2;
    }
    if (calm) Object.assign(view, stateOf(name));
    // the last scene starts behind the page. A fast scroll gets there early, so the head fades in whole instead of closing up in view
    const last = from === "close" || (next === "close" && t >= 0.5);
    if (last !== (ending ?? last)) { jump = true; if (!covered) head.canvas.animate?.([{ opacity: 0 }, { opacity: 1 }], { duration: 700, easing: "ease-out" }); }
    ending = last;
    head.wantYaw = view.yaw; head.frame(view, jump);
    const words = scenes[names.indexOf(name)].querySelector(".lead, #say").parentElement, quiet = name === from ? 1 - smooth(0.2, 0.5, t) : smooth(0.6, 0.9, t);
    head.place({ words: words.getBoundingClientRect(), bars, quiet });
    if (name !== scene) {
      scene = name; guess = null; head.owner = name === "practice" ? "app" : "story";
      scenes.forEach((s) => s.classList.toggle("on", s.dataset.scene === name)); onScene(name);
    }
  };
  const settle = () => { at.y = scrollY; at.speed = {}; look(true); };
  new ResizeObserver(measure).observe(document.body);
  /** Turning a phone changes how long every scene is, so it scrolls back to the scene that was showing. */
  let size = [innerWidth, innerHeight];
  addEventListener("resize", () => {
    const here = head.asleep ? 0 : names.indexOf(scene), turned = innerWidth !== size[0] || Math.abs(innerHeight - size[1]) > 160;
    size = [innerWidth, innerHeight]; measure();
    if (turned && here > 0) { scrollTo({ top: (holds[here][0] + holds[here][1]) / 2, behavior: "instant" }); settle(); }
  });
  measure(); settle();

  /** Links inside the page: the story scrolls there slowly, and anything further away is a cut, so the scenes do not rush past. */
  const travel = (to) => {
    const start = scrollY, began = performance.now();
    const step = (time) => { const t = clamp((time - began) / 2600, 0, 1); scrollTo({ top: mix(start, to, smooth(0, 1, t)), behavior: "instant" }); if (t < 1 && !stopped) requestAnimationFrame(step); };
    let stopped = false; for (const kind of ["wheel", "touchstart", "keydown"]) addEventListener(kind, () => (stopped = true), { once: true, passive: true });
    requestAnimationFrame(step);
  };
  document.addEventListener("click", (e) => {
    const link = e.target.closest?.('a[href^="#"]'), goal = link && document.getElementById(link.hash.slice(1));
    if (!goal || e.metaKey || e.ctrlKey) return;
    e.preventDefault(); history.replaceState(null, "", link.hash);
    if (goal.id === "story" && !calm) return travel(holds[names.indexOf("shape")][0] + 4);
    document.body.classList.add("cut");
    setTimeout(() => {
      goal.id === "top" ? scrollTo({ top: 0, behavior: "instant" }) : goal.scrollIntoView({ behavior: "instant" }); measure(); settle();
      goal.setAttribute("tabindex", "-1"); goal.focus({ preventScroll: true }); document.body.classList.remove("cut");
    }, 240);
  });

  let before = performance.now();
  const tick = (time) => {
    requestAnimationFrame(tick);
    const dt = Math.min(0.05, (time - before) / 1000), slowly = 1 - Math.exp(-dt * 4); before = time;
    glide(at, "y", scrollY, calm ? 0.05 : 0.5, dt);
    if (Math.abs(at.y - scrollY) < 0.3) at.y = scrollY;
    look(false);
    if (scene === "practice" || head.asleep) return;
    if (scene === "pair") { gap = blend(gap, refs.aim.ih, slowly); head.draw({ gap, target: refs.aim.iy, loud: 0.3 }, "story"); return; }
    if (scene === "sound") {
      // a slow walk through mouths the simulator can make
      const turn = calm ? 1 : time / 1150, beat = calm ? 1 : 0.5 + 0.5 * Math.sin(time / 210) * Math.sin(time / 930);
      const mouth = { ...REST, bodyAt: 0.52 + 0.24 * Math.sin(turn * 0.55), bodyUp: 0.72 + 0.28 * Math.sin(turn * 0.83 + 1), lips: 0.95 + 0.5 * Math.sin(turn * 0.4) };
      const shape = gaps(mouth); gap = blend(gap, shape, slowly * 2);
      if (time - heard > (phone.matches ? 70 : 45)) {
        heard = time;
        const f0 = 122 + 16 * Math.sin(turn * 0.9), sound = listen(render(harmonics(shape, mouth.length, f0), f0, SIZE, RATE)), out = net.run(sound.bands).gap;
        guess = guess ? blend(guess, out, 0.3) : out; bands = sound.bands;
      }
      head.draw({ gap, guess, bands, loud: beat }, "story"); return;
    }
    const [vowel, word] = SPEAK[calm ? 0 : Math.floor(time / 2600) % SPEAK.length];
    gap = blend(gap, refs.aim[vowel], slowly);
    if (now.textContent !== `“${word}”`) now.textContent = `“${word}”`;
    head.draw({ gap, loud: scene === "shape" ? 0.7 : calm ? 0.2 : 0.2 + 0.12 * Math.sin((time / 5200) * 2 * Math.PI) }, "story");
  };
  requestAnimationFrame(tick);
}
