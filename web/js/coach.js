// Turns the difference between two mouth shapes into one plain instruction.

// Parts of the mouth a learner can feel, as ranges of tubes, and what to do when the passage is too wide or too narrow there.
const REGIONS = [
  { from: 10, to: 20, wide: "Draw the back of the tongue toward the throat.", narrow: "Bring the whole tongue forward, away from the throat." },
  { from: 28, to: 37, wide: "Raise the tongue further forward, toward the roof of the mouth.", narrow: "Lower the front of the tongue a little." },
  { from: 42, to: 44, wide: "Bring the lips closer together.", narrow: "Open the mouth a little wider." },
];
const mean = (g, { from, to }) => { let s = 0; for (let i = from; i < to; i++) s += g[i]; return s / (to - from); };

/** Picks the change that matters most: far from the target, in a place where the two words differ. */
export function correction(gap, target, other, usual) {
  const ranked = REGIONS.map((r) => {
    const unit = mean(usual, r), off = (mean(gap, r) - mean(target, r)) / unit, telling = (mean(other, r) - mean(target, r)) / unit;
    return { r, off, weight: Math.max(0, off * telling) + 0.05 * Math.abs(off) };
  }).sort((a, b) => b.weight - a.weight)[0];
  return ranked.off > 0 ? ranked.r.wide : ranked.r.narrow;
}

/** From this score on, a vowel counts as one word and not the other. In between, the coach asks to hear it again. */
export const CLEAR = 0.7;

/** `score` runs from 0 (the other word) to 1 (the word being practiced). */
export function advise({ gap, target, other, usual, score, goal, rival }) {
  if (score > CLEAR) return `That reads as “${goal}”. That's the vowel you were aiming for.`;
  const change = correction(gap, target, other, usual);
  return score < 1 - CLEAR ? `That reads as “${rival}”. ${change}` : `That falls between “${goal}” and “${rival}”. ${change} Then say it again.`;
}
