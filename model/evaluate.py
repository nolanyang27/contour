"""Scores the networks on speakers they never heard and writes the results.

The score is always the same kind: given two vowels and a recording of one of
them, how often does the reading fall nearer the right one? Both vowels count
equally, however many recordings each has, so guessing gives 0.5.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from frontend import random_pitch, simulated_bands
from hillenbrand import VOWELS, load_measurements, load_references, vowel_scores
from mouth import RESPONSE_GRID, SECTIONS, gaps, random_mouths, response
from network import load_network, read_clips
from pronunciation import load_cmudict, stressed_vowel, vowel_span
from recordings import (
    HELD_OUT_FOLD, WORD_VOWELS, load_clips, load_held_out_voices, pick_frames,
)

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent.parent / "web" / "data" / "results.json"

WORD_PAIRS = [
    ("three", "six"), ("bed", "cat"), ("bird", "up"), ("three", "two"),
    ("stop", "up"), ("sheila", "six"), ("happy", "one"),
]

# Scored with heldout_words.pt, which never heard the first word of each pair.
UNSEEN_WORD_PAIRS = [
    ("yes", "cat"), ("tree", "six"), ("learn", "up"), ("learn", "one"), ("on", "up"),
    ("off", "up"), ("sheila", "six"), ("sheila", "visual"), ("happy", "yes"),
]
UNSEEN_WORDS = ["tree", "sheila", "yes", "happy", "on", "off", "learn", "one", "left"]

# Left out of the averages. These three sit close together, and many American
# speakers say two of them alike.
UNRELIABLE_CONTRASTS = {("ah", "uh"), ("ah", "aw"), ("uh", "aw")}

VOWEL_PART = (0.2, 0.8)
RESAMPLES = 1000
SIMULATED_MOUTHS = 8192
TONGUE_SECTIONS = slice(6, 40)  # without the larynx and the lips


def score_vowels(net, references, clips):
    """Score of each vowel for each clip. [clips, vowels]"""
    precision = torch.linalg.inv(references.covariance)
    return vowel_scores(read_clips(net, clips), references.means, precision).numpy()


def score_word_pair(scores, words, a, b):
    """Balanced accuracy on two words, with a 95% bootstrap interval."""
    vowel_a, vowel_b = VOWELS.index(WORD_VOWELS[a]), VOWELS.index(WORD_VOWELS[b])
    margin = scores[:, vowel_a] - scores[:, vowel_b]
    right_a, right_b = margin[words == a] > 0, margin[words == b] < 0

    rng = np.random.default_rng(0)
    resampled = [
        (rng.choice(right_a, len(right_a)).mean() + rng.choice(right_b, len(right_b)).mean()) / 2
        for _ in range(RESAMPLES)
    ]
    low, high = np.quantile(resampled, [0.025, 0.975])
    return {
        "a": a,
        "b": b,
        "n": [len(right_a), len(right_b)],
        "each": [round(float(right_a.mean()), 3), round(float(right_b.mean()), 3)],
        "score": round(float(right_a.mean() + right_b.mean()) / 2, 3),
        "low": round(float(low), 3),
        "high": round(float(high), 3),
    }


def cut_vowels(voices, pronunciations):
    """Pick frames from the stressed vowel, placed by the pronunciation alone."""
    spans = {word: vowel_span(pronunciations[word], *VOWEL_PART) for word in {w for w, _ in voices}}
    return np.array([bands[pick_frames(len(bands), spans[word])] for word, bands in voices])


def score_contrasts(scores, words, vowel_of):
    """Balanced accuracy for every pair of vowels that has recordings.

    Words count equally within a vowel, so a common word does not stand in for
    the rest.
    """
    def accuracy(vowel, rival):
        i, j = VOWELS.index(vowel), VOWELS.index(rival)
        margin = scores[:, i] - scores[:, j]
        return np.mean([(margin[words == w] > 0).mean() for w in by_vowel[vowel]])

    spoken = set(words)
    by_vowel = {
        vowel: [w for w in vowel_of if vowel_of[w] == vowel and w in spoken] for vowel in VOWELS
    }
    return {
        (a, b): float(accuracy(a, b) + accuracy(b, a)) / 2
        for a, b in combinations(VOWELS, 2) if by_vowel[a] and by_vowel[b]
    }


def as_table(contrasts):
    """9 x 9 nested list in the order of VOWELS, None where there is no score."""
    def cell(a, b):
        score = contrasts.get((a, b), contrasts.get((b, a)))
        return None if score is None else round(score, 3)
    return [[cell(a, b) for b in VOWELS] for a in VOWELS]


def summarise(contrasts):
    """Mean, best and worst, over the contrasts that count towards the average."""
    counted = {pair: s for pair, s in contrasts.items() if pair not in UNRELIABLE_CONTRASTS}

    def describe(pair):
        return {"a": pair[0], "b": pair[1], "score": round(counted[pair], 3)}

    return {
        "mean": round(float(np.mean(list(counted.values()))), 3),
        "best": describe(max(counted, key=counted.get)),
        "worst": describe(min(counted, key=counted.get)),
    }


@torch.no_grad()
def simulated_error(net):
    """Mean error on new simulated mouths in mm, and the error of always answering the average."""
    mouths = random_mouths(SIMULATED_MOUTHS)
    bands = simulated_bands(response(mouths, RESPONSE_GRID), random_pitch(mouths))
    true = gaps(mouths)
    read = net(bands)[0][:, :SECTIONS]

    def millimetres(difference):
        return round(float(difference[:, TONGUE_SECTIONS].abs().mean() * 10), 2)

    return millimetres(read - true), millimetres(true - true.mean(0))


def main():
    parser = argparse.ArgumentParser(description="Score the networks on held-out speakers.")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(5)
    references = load_references(DATA / "refs.pt")
    final = load_network(DATA / "final.pt")
    physics = load_network(DATA / "physics.pt")
    held_words = load_network(DATA / "heldout_words.pt")

    clips = load_clips()
    test = [clip for clip in clips if clip.fold == HELD_OUT_FOLD]
    test_words = np.array([clip.word for clip in test])
    test_bands = np.array([clip.bands for clip in test])
    final_scores, physics_scores, held_scores = (
        score_vowels(net, references, test_bands) for net in (final, physics, held_words)
    )

    pairs = []
    for a, b in WORD_PAIRS:
        result = score_word_pair(final_scores, test_words, a, b)
        result["physics"] = score_word_pair(physics_scores, test_words, a, b)["score"]
        pairs.append(result)

    pronunciations = load_cmudict()
    voices = load_held_out_voices()
    vowels = cut_vowels(voices, pronunciations)
    voice_words = np.array([word for word, _ in voices])

    def contrasts_for(net, words):
        chosen = np.isin(voice_words, words)
        vowel_of = {word: stressed_vowel(pronunciations[word]) for word in words}
        scores = score_vowels(net, references, vowels[chosen])
        return score_contrasts(scores, voice_words[chosen], vowel_of), int(chosen.sum())

    seen, seen_count = contrasts_for(final, list(WORD_VOWELS))
    unseen, unseen_count = contrasts_for(held_words, UNSEEN_WORDS)
    seen_summary, unseen_summary = summarise(seen), summarise(unseen)
    error, baseline_error = simulated_error(final)

    results = {
        "speakers": len({clip.speaker for clip in test}),
        "train_speakers": len({clip.speaker for clip in clips if clip.fold != HELD_OUT_FOLD}),
        "pairs": pairs,
        "unseen_words": [
            score_word_pair(held_scores, test_words, a, b) for a, b in UNSEEN_WORD_PAIRS
        ],
        "sim_mm": error,
        "sim_guess_mm": baseline_error,
        "hillenbrand": len(load_measurements()),
        "vowels": VOWELS,
        "contrasts": as_table(seen),
        "contrasts_unseen": as_table(unseen),
        "contrast_n": seen_count,
        "contrast_mean": seen_summary["mean"],
        "contrast_best": seen_summary["best"],
        "contrast_worst": seen_summary["worst"],
        "contrast_n_unseen": unseen_count,
        "contrast_mean_unseen": unseen_summary["mean"],
        "contrast_best_unseen": unseen_summary["best"],
        "contrast_worst_unseen": unseen_summary["worst"],
    }
    args.out.write_text(json.dumps(results, indent=1))

    for pair in pairs:
        print(f"{pair['a']} / {pair['b']}: {pair['score']} ({pair['low']} to {pair['high']})")
    for name, summary, count in (
        ("known", seen_summary, seen_count), ("unseen", unseen_summary, unseen_count),
    ):
        print(f"all contrasts, {name} words: {summary['mean']} on {count} recordings, "
              f"worst {summary['worst']}, best {summary['best']}")
    print(f"simulated mouths: {error} mm, average mouth {baseline_error} mm")


if __name__ == "__main__":
    main()
