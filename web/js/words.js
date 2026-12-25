// Headings that arrive word by word, and figures that count up.
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Wraps every word of a heading, so that each can slide up from behind its own line. */
function split(heading) {
  let order = 0;
  for (const node of [...heading.childNodes]) {
    if (node.nodeType !== Node.TEXT_NODE) continue;
    node.replaceWith(...node.textContent.split(/(\s+)/).filter(Boolean).map((part) => {
      if (!part.trim()) return " ";
      const mask = document.createElement("span"), word = document.createElement("span");
      mask.className = "word"; word.textContent = part; word.style.setProperty("--i", order++); mask.append(word);
      return mask;
    }));
  }
}
function count(el) {
  const [, before, number, after] = el.textContent.match(/^(\D*)([\d.,]+)(.*)$/), total = +number.replaceAll(",", ""), digits = (number.split(".")[1] ?? "").length, began = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - began) / 1300);
    el.textContent = before + (total * (1 - (1 - t) ** 4)).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }) + after;
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
export function animate() {
  if (calm) return;
  document.querySelectorAll(".scene h2, article h2").forEach(split);
  const watch = new IntersectionObserver((list) => list.forEach(({ target, isIntersecting }) => {
    if (!isIntersecting) return;
    watch.unobserve(target); target.classList.add("seen"); if (target.matches("dt")) count(target);
  }), { rootMargin: "0px 0px -12% 0px" });
  document.querySelectorAll("article h2, article .intro, dt").forEach((el) => { if (!el.matches("dt")) el.classList.add("arrives"); watch.observe(el); });
}
