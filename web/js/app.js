import { RATE, SIZE, listen, resample } from "./sound.js";
import { REST, gaps, harmonics, render } from "./mouth.js";
import { TongueNet, VowelNet, Vowels, movement, vowelMoments } from "./net.js";
import { slow } from "./slow.js";
import { Head } from "./head.js";
import { CLEAR, advise } from "./coach.js";
import { EXAMPLES, KEY_WORDS, Library } from "./library.js";
import { story } from "./story.js";
import { drawBands, figures } from "./figures.js";
import { animate } from "./words.js";

const HOP = 160;
const $ = (id) => document.getElementById(id);
const [refs, tongueWeights, results, list] = await Promise.all([
  fetch("data/vowels.json").then((r) => r.json()),
  fetch("data/tongue-net.bin").then((r) => r.arrayBuffer()),
  fetch("data/results.json").then((r) => r.json()),
  fetch("data/words.txt").then((r) => r.text()),
]);
const net = new TongueNet(tongueWeights, refs.tongue), vowels = new Vowels(refs), head = Head.open($("head"));
// the larger network gives the verdicts, so it loads after the head
const hearer = head.ready.catch(() => {}).then(() => fetch("data/vowel-net.bin")).then((r) => r.arrayBuffer()).then((weights) => new VowelNet(weights, refs.vowel));
const rest = gaps(REST), library = new Library(list);
let audio, pair = library.pair(EXAMPLES[0]), side = "left", dots = [], last = null, playing = null, mode = "say";

const context = () => { audio ??= new AudioContext(); audio.resume(); return audio; };
const goal = () => pair[side], other = () => pair[side === "left" ? "right" : "left"];
const target = () => refs.aim[goal().vowel];
const scoreOf = (gap) => vowels.between(gap, other().vowel, goal().vowel);

function show(gap, loud = 0) { head.draw({ gap, target: target(), loud }); }
/** What the network hears, as bars. */
function hearing(bands, level = 1) { drawBands($("ear"), bands ?? new Float32Array(48), level); }

/* Practice */
function drawWords() {
  $("pairs").replaceChildren(...EXAMPLES.filter((w) => library.words.has(w)).map((w) => button(w, () => choose(w), w === pair.left.word)));
  $("words").replaceChildren(...["left", "right"].map((s) => button(pair[s].word, () => { side = s; reset(); }, s === side)));
  $("words").style.setProperty("--letters", Math.max(9, pair.left.word.length + pair.right.word.length));
  $("goal").style.cssText = `width:${(1 - CLEAR) * 100}%; left:${side === "left" ? 0 : CLEAR * 100}%`;
  $("listen").disabled = !goal().recorded;
}
function choose(word) {
  const found = library.pair(word);
  if (!found) { $("advice").textContent = `“${word}” isn't in the library yet. Contour has ${library.list.length.toLocaleString("en")} common words with one steady vowel, such as “${EXAMPLES[0]}”.`; return; }
  pair = found; side = "left"; $("typed").value = ""; suggest(); reset();
}

/* Finding a word */
let marked = -1;
function suggest() {
  const typed = $("typed").value.trim().toLowerCase(), found = typed ? library.matches(typed) : [];
  marked = -1;
  $("matches").replaceChildren(...found.map((word) => {
    const li = document.createElement("li"), { rival } = library.words.get(word), against = document.createElement("small");
    li.role = "option"; li.id = `match-${word}`;
    if (rival.word !== KEY_WORDS[rival.vowel]) against.textContent = `or ${rival.word}`;
    li.append(word, " ", against);
    li.onpointerdown = (e) => { e.preventDefault(); choose(word); $("typed").blur(); };
    return li;
  }));
  $("matches").hidden = !found.length; $("typed").setAttribute("aria-expanded", !!found.length); $("typed").removeAttribute("aria-activedescendant");
}
$("typed").oninput = $("typed").onfocus = suggest;
$("typed").onblur = () => { $("matches").hidden = true; $("typed").setAttribute("aria-expanded", false); };
$("typed").onkeydown = (e) => {
  const items = [...$("matches").children];
  if (e.key === "Escape") { $("typed").value = ""; suggest(); }
  if (!items.length || (e.key !== "ArrowDown" && e.key !== "ArrowUp")) return;
  e.preventDefault(); marked = (marked + (e.key === "ArrowDown" ? 1 : items.length - (marked < 0 ? 0 : 1))) % items.length;
  items.forEach((li, i) => li.setAttribute("aria-selected", i === marked)); $("typed").setAttribute("aria-activedescendant", items[marked].id);
};
$("find").onsubmit = (e) => {
  e.preventDefault();
  const typed = $("typed").value.trim().toLowerCase();
  if (typed) { choose($("matches").children[marked]?.firstChild.textContent ?? typed); $("typed").blur(); }
};
$("surprise").onclick = () => choose(library.surprise());

function button(text, click, pressed) {
  const b = document.createElement("button");
  b.textContent = text; b.onclick = click;
  if (pressed !== undefined) b.setAttribute("aria-pressed", pressed);
  return b;
}
function reset() {
  stop(); dots = []; last = null; $("again").hidden = true;
  drawWords(); drawDots(); show(rest); hearing();
  $("advice").textContent = mic ? `Say “${goal().word}” and stretch the vowel.` : `The blue line shows where the tongue goes for “${goal().word}”. Say it and match the line.`;
}
/** One dot for each attempt, and a larger one that follows the sound while it plays. */
function drawDots(live) {
  const place = (score) => `${(side === "left" ? 1 - score : score) * 92 + 4}%`, row = $("dots");
  if (live !== undefined && row.lastChild?.className === "live") { row.lastChild.style.left = place(live); return; }
  row.replaceChildren(...[...dots, ...(live === undefined ? [] : [live])].map((score, i) => {
    const dot = document.createElement("b");
    dot.style.left = place(score); if (i === dots.length) dot.className = "live";
    return dot;
  }));
}
function analyze(samples) {
  const frames = [], padded = new Float32Array(samples.length + SIZE);
  padded.set(samples, SIZE / 2);
  for (let i = 0; i + SIZE <= padded.length; i += HOP) {
    const f = listen(padded.subarray(i, i + SIZE));
    frames.push({ ...f, ...net.run(f.bands) });
  }
  return frames;
}
async function judge(samples, clip) {
  const asked = goal(), frames = analyze(samples), span = asked.span, best = vowelMoments(frames, span);
  if (!best) {
    $("advice").textContent = clip ? `This speaker says “${clip}” too quickly to read the vowel, but you can still hear it.` : `That was too short to read. Say “${goal().word}” again and stretch the vowel.`;
    if (clip) last = { samples, frames, gap: rest, path: frames.map(() => ({ gap: rest, loud: 0 })) };
    return;
  }
  const { gap, says } = (await hearer).hear(best);
  if (goal() !== asked) return;                             // they picked another word in the meantime
  const score = vowels.verdict(says, other().vowel, goal().vowel), stray = !clip && vowels.stray(says, other().vowel, goal().vowel);
  if (stray) {
    last = { samples, frames, gap, path: movement(frames, rest, gap, span) };
    drawDots(); show(gap); $("again").hidden = false;
    $("advice").textContent = `That sounded closer to the vowel in “${KEY_WORDS[stray]}”. Say “${goal().word}” again and match the blue line.`;
    return;
  }
  dots = [...dots, score].slice(-8);
  const say = clip
    ? `This speaker’s “${clip}” lands ${score > CLEAR ? `on the “${goal().word}” side` : score < 1 - CLEAR ? `on the “${other().word}” side` : "between the two words"}.`
    : advise({ gap, target: target(), other: refs.aim[other().vowel], usual: refs.usual, score, goal: goal().word, rival: other().word });
  last = { samples, frames, gap, path: movement(frames, rest, gap, span) };
  drawDots(); show(gap); $("advice").textContent = say; $("again").hidden = false;
}
function stop() { if (playing) { playing.onended = null; try { playing.stop(); } catch {} playing = null; } }
function replay(speed) {
  if (!last) return;
  stop();
  const ctx = context(), take = last, sound = speed === 1 ? take.samples : slow(take.samples, speed), buffer = ctx.createBuffer(1, sound.length, RATE), src = ctx.createBufferSource(), level = ctx.createGain();
  const t0 = ctx.currentTime + 0.06, end = t0 + sound.length / RATE;
  buffer.copyToChannel(sound, 0); src.buffer = buffer; src.connect(level).connect(ctx.destination);
  level.gain.setValueAtTime(0, t0); level.gain.linearRampToValueAtTime(1, t0 + 0.02); level.gain.setValueAtTime(1, end - 0.04); level.gain.linearRampToValueAtTime(0, end);
  src.start(t0); playing = src;
  const tick = () => {
    if (playing !== src) return;
    const at = ((ctx.currentTime - (ctx.outputLatency || 0) - t0) * speed * RATE) / HOP, i = Math.min(take.path.length - 1, Math.max(0, Math.round(at)));
    const { gap, loud } = take.path[i];
    show(gap, loud); drawDots(scoreOf(gap)); if (loud) hearing(take.frames[i].bands);
    requestAnimationFrame(tick);
  };
  src.onended = () => { playing = null; show(take.gap); drawDots(); };
  tick();
}
const blend = (a, b, t) => Float32Array.from(a, (v, i) => v + (b[i] - v) * t);
/** Plays a real person saying the word, and reads their vowel like anyone else's. */
async function speaker(word) {
  const ctx = context(), data = await fetch(`voices/${word}.mp3`).then((r) => r.arrayBuffer()), sound = await ctx.decodeAudioData(data);
  if (mode !== "say" || goal().word !== word) return;       // they moved on while it was loading
  await judge(resample(sound.getChannelData(0), sound.sampleRate), word); replay(1);
}

/** Ignores a second click while the first is still starting something. */
const once = (start) => { let busy = false; return async () => { if (busy) return; busy = true; try { await start(); } finally { busy = false; } }; };
const say = (text) => { $(mode === "free" ? "heard" : "advice").textContent = text; };

/* Microphone */
let mic = null, away = false;
const listenTo = once(async () => {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch (error) {
    say(`${error.name === "NotAllowedError" ? "The browser didn't allow the microphone. Allow it in the address bar and try again." : "No microphone was found. Connect one and try again."}${mode === "say" && goal().recorded ? " You can still press “Hear a speaker”." : ""}`);
    return;
  }
  const ctx = context();
  await ctx.audioWorklet.addModule("js/tap.js");
  if (away || mode === "move") { stream.getTracks().forEach((t) => t.stop()); return; }     // they moved on while the browser was asking
  const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "tap");
  src.connect(node);
  mic = { stream, node, from: ctx.sampleRate, ring: new Float32Array(Math.ceil(ctx.sampleRate * 4)), total: 0, gap: rest, start: null, heard: 0, quiet: 0, floor: 0.003, waited: 0 };
  node.port.onmessage = ({ data }) => hear(data);
  $("mic").textContent = "Stop listening"; $("mic").classList.add("on");
  say(mode === "say" ? `Say “${goal().word}” and stretch the vowel.` : "Listening.");
});
function toggleMic() {
  if (!mic) return listenTo();
  mic.stream.getTracks().forEach((t) => t.stop()); mic.node.port.close(); mic.node.disconnect(); mic = null; $("mic").textContent = "Start speaking"; $("mic").classList.remove("on"); hearing(); if (mode === "free") quiet(); else show(last?.gap ?? rest);
}
const WAIT = 7;                                             // seconds of silence before it says something
function tail(seconds) {
  const n = Math.min(Math.floor(seconds * mic.from), mic.ring.length, mic.total), out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = mic.ring[(mic.total - n + i) % mic.ring.length];
  return out;
}
function hear(block) {
  if (!mic) return;
  for (const x of block) mic.ring[mic.total++ % mic.ring.length] = x;
  if (playing || mode === "move" || mic.total < mic.from * 0.1) return;
  const x = resample(tail((SIZE + 40) / RATE), mic.from).slice(-SIZE);
  if (x.length < SIZE) return;
  const f = listen(x), now = mic.total / mic.from, step = block.length / mic.from;
  const loud = f.loudness > Math.max(0.004, mic.floor * 3) && f.voicing > 0.6;
  if (!loud) mic.floor += (Math.min(f.loudness, 0.05) - mic.floor) * 0.03;
  if (mic.waited < WAIT && (mic.waited = loud ? WAIT : mic.waited + step) >= WAIT && !loud) say("Contour can't hear you yet. Move closer to the microphone and speak up.");
  if (loud) {
    const { gap } = net.run(f.bands);
    mic.start ??= now; mic.heard += step; mic.quiet = 0;
    mic.gap = blend(mic.gap, gap, 0.3);
    if (mode === "free") { light(mic.gap, f.bands); return; }
    show(mic.gap, 1); drawDots(scoreOf(mic.gap)); hearing(f.bands);
  } else if (mode === "free") { settle(step);
  } else if (mic.start !== null) {
    mic.quiet += step;
    if (mic.quiet > 0.3) {
      const long = Math.min(3.6, now - mic.start + 0.15), enough = mic.heard > 0.04;
      mic.start = null; mic.heard = 0;
      if (enough) judge(resample(tail(long), mic.from)); else { drawDots(); $("advice").textContent = `That was very short. Stretch the vowel in “${goal().word}”.`; }
    }
  } else if (!last) { mic.gap = blend(mic.gap, rest, 0.08); show(mic.gap); }
}

/* Speaking freely */
let odds = null, held = null, said = [];
$("board").append(...Object.entries(KEY_WORDS).map(([vowel, word]) => Object.assign(document.createElement("span"), { textContent: word, id: `v-${vowel}` })));
function drawBoard() { for (const vowel in KEY_WORDS) $(`v-${vowel}`).style.setProperty("--p", (odds?.[vowel] ?? 0).toFixed(3)); }
function light(gap, bands) {
  const now = vowels.odds(gap); odds ??= now;
  for (const vowel in now) odds[vowel] += (now[vowel] - odds[vowel]) * 0.35;
  const [top, p] = Object.entries(odds).sort((a, b) => b[1] - a[1])[0];
  held = p > 0.5 ? { vowel: top, long: held?.vowel === top ? held.long + 1 : 1 } : null;
  if (held?.long === 2 && said.at(-1) !== top) { said = [...said, top].slice(-7); $("heard").textContent = `Your last vowels: ${said.filter(Boolean).map((v) => KEY_WORDS[v]).join(", ")}`; }
  head.draw({ gap, loud: 1 }); hearing(bands); drawBoard();
}
/** The board fades between words. */
function settle(seconds) {
  if (!odds) return;
  for (const vowel in odds) odds[vowel] *= Math.exp(-seconds * 6);
  held = null; mic.quiet += seconds; if (mic.quiet > 0.3) { said.push(null); said = said.filter((v, i) => v || said[i - 1]); }
  mic.gap = blend(mic.gap, rest, 0.06); head.draw({ gap: mic.gap }); hearing(); drawBoard();
}
function quiet() { odds = held = null; said = []; drawBoard(); head.draw({ gap: rest }); hearing(); $("heard").textContent = "Press the button and talk."; }

/* Move the mouth */
let mouth = { ...REST }, voice = null, waiting = 0;
const words = { iy: "sheep", ih: "ship", eh: "bed", ae: "bad", ah: "cop", uh: "cup", uw: "two", er: "bird", aw: "dog" };
const presets = {
  sheep: { bodyAt: 0.72, bodyUp: 1.0, lips: 1.2 }, bad: { bodyAt: 0.3, bodyUp: 0.5, lips: 1.6 },
  cop: { bodyAt: 0.22, bodyUp: 0.9, lips: 1.6 }, two: { bodyAt: 0.6, bodyUp: 1.05, lips: 0.35, push: 1 },
};
const pitch = () => 120 * (17 / mouth.length) ** 1.9;
function drawMouth() {
  waiting = 0;
  const gap = gaps(mouth), f0 = pitch(), amps = harmonics(gap, mouth.length + mouth.push, f0);
  voice?.port.postMessage({ amps, f0 });
  const guess = net.run(listen(render(amps, f0, SIZE, RATE)).bands).gap;
  head.draw({ gap, guess, loud: voice ? 1 : 0 });
  let miss = 0;
  for (let i = 6; i < 40; i++) miss += (Math.abs(gap[i] - guess[i]) * 10) / 34;
  $("reading").textContent = `From the sound alone, the network places this near the vowel in “${words[vowels.nearest(guess)]}”, ${miss.toFixed(1)} mm off on average.`;
  $("lips").value = mouth.lips; $("tip").value = mouth.tipUp; $("size").value = mouth.length;
}
const later = () => { waiting ||= requestAnimationFrame(drawMouth); };
const sing = once(async () => {
  const ctx = context();
  await ctx.audioWorklet.addModule("js/voice.js");
  if (away || mode !== "move") return;
  voice = new AudioWorkletNode(ctx, "voice", { numberOfInputs: 0, outputChannelCount: [1] });
  voice.connect(ctx.destination);
  $("sound").textContent = "Stop the sound"; $("sound").classList.add("on"); drawMouth();
});
function toggleSound() {
  if (!voice) return sing();
  voice.disconnect(); voice = null; $("sound").textContent = "Play the sound"; $("sound").classList.remove("on");
}
function drag(e) {
  if (mode !== "move" || !e.buttons) return;
  const p = head.locate(e);
  if (!p) return;
  if (p.s > 0.93) mouth.lips = Math.min(1.7, Math.max(0.15, p.gap));
  else {
    const up = 1.25 - p.gap, s = Math.min(0.84, p.s);
    if (up >= 0) { mouth.bodyAt = Math.min(0.8, Math.max(0.15, s)); mouth.bodyUp = Math.min(1.2, up); }
    else { mouth.bodyAt = Math.min(0.8, Math.max(0.15, s > 0.5 ? s - 0.475 : s + 0.475)); mouth.bodyUp = Math.min(1.2, -up); }
  }
  later();
}
$("practice").addEventListener("pointerdown", (e) => { if (!e.target.closest("#panel")) { e.currentTarget.setPointerCapture(e.pointerId); drag(e); } });
$("practice").addEventListener("pointermove", (e) => { if (!e.target.closest("#panel")) drag(e); });

const KEYS = {
  free: '<span><i></i>Your tongue</span>',
  say: '<span><i></i>Your tongue</span><span><i class="line"></i>Aim here</span>',
  move: '<span><i></i>The shape you set</span><span><i class="dots"></i>The network’s estimate</span>',
};
function open(name) {
  mode = name; head.locked = name === "move"; stop();
  if (voice) toggleSound();
  for (const m of ["say", "free", "move"]) { $(m).hidden = m !== name; $(`tab-${m}`).setAttribute("aria-pressed", m === name); }
  $("ear").hidden = $("controls").hidden = name === "move"; $("listen").hidden = name !== "say";
  $("practice").classList.toggle("shaping", name === "move");
  $("key").innerHTML = head.view ? KEYS[name] : "3D graphics are turned off in this browser, so the head is missing. The coach still works.";
  if (name === "move") drawMouth(); else if (name === "say") reset(); else { $("again").hidden = true; quiet(); }
}
$("tab-say").onclick = () => open("say"); $("tab-free").onclick = () => open("free"); $("listen").onclick = () => speaker(goal().word); $("tab-move").onclick = () => { if (mic) toggleMic(); open("move"); };
$("mic").onclick = toggleMic; $("again").onclick = () => replay(0.5); $("sound").onclick = toggleSound;
$("lips").oninput = (e) => { mouth.lips = +e.target.value; later(); };
$("tip").oninput = (e) => { mouth.tipUp = +e.target.value; later(); };
$("size").oninput = (e) => { mouth.length = +e.target.value; later(); };
$("presets").append(...Object.entries(presets).map(([w, m]) => button(w, () => { mouth = { ...REST, length: mouth.length, ...m }; drawMouth(); })));

figures({ net, results }); animate();
open("say");
story({ head, refs, net, onScene(name) {
  const here = name === "practice"; away = !here;
  if (!here) { if (mic) toggleMic(); if (voice) toggleSound(); stop(); }
  head.locked = here && mode === "move";
  if (here) mode === "move" ? drawMouth() : mode === "say" ? show(last?.gap ?? rest) : head.draw({ gap: rest });
} });
head.ready.then(() => $("head").classList.add("ready"));
