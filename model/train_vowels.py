"""Trains the network that hears a whole vowel, on real voices and simulated ones.

Each step mixes recordings from Speech Commands and the Multilingual Spoken
Words Corpus, the same number for each vowel. A recording teaches two things:
which vowel was said, and that its shape should lie near the measured shape for
that vowel. Every third step adds simulated mouths, whose true shape is known.
"""
import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

import recordings
import spoken_words
from frontend import BANDS, random_pitch, simulated_bands
from hillenbrand import USED, VOWELS, load_references, vowel_scores
from mouth import SECTIONS
from network import TYPICAL_VOICED, VowelNet, targets
from pronunciation import load_cmudict, stressed_vowel, vowel_span
from simulate import load_simulated
from train_physics import HELD_BACK
from train_voices import PULL_SPREAD, PossibleShapes

DATA = Path(__file__).parent / "data"

COMMANDS_PER_VOWEL, SPOKEN_PER_VOWEL = 45, 27
SPAN_WOBBLE = 0.15  # of the length of the vowel
SIMULATED_BATCH, SIMULATED_EVERY = 160, 3

NAME_WEIGHT, NEAREST_WEIGHT, PULL_WEIGHT = 2, 0.25, 0.15
POSSIBLE_WEIGHT, PHYSICS_WEIGHT = 10, 10

# For the score on words the network never heard: these, and one word in ten of the corpus.
UNSEEN_WORDS = ["tree", "sheila", "yes", "happy", "on", "off", "learn", "one", "left"]


def spans_of(words):
    """Where the stressed vowel of each word lies, by the pronunciation alone. [words, 2]"""
    pronunciations = load_cmudict()
    spans = {w: vowel_span(pronunciations[w], *recordings.VOWEL_PART) for w in set(words)}
    return np.array([spans[w] for w in words])


def is_unseen(word):
    return word in UNSEEN_WORDS or zlib.crc32(word.encode()) % 10 == 0


class Recordings:
    """Vowels from one collection, drawn evenly across the nine vowels."""

    def __init__(self, vowels, per_vowel, evenly_by_word):
        pronunciations = load_cmudict()
        words = np.array([vowel.word for vowel in vowels])
        self.frames = np.array([vowel.frames for vowel in vowels])
        self.spans = spans_of(words)
        self.voiced = torch.tensor([float(vowel.voiced) for vowel in vowels])
        self.names = np.array([VOWELS.index(stressed_vowel(pronunciations[w])) for w in words])
        self.per_vowel = per_vowel
        groups = [np.flatnonzero(self.names == i) for i in sorted(set(self.names))]
        # with only a few words to a vowel, each word counts equally
        self.groups = [
            [group[words[group] == w] for w in sorted(set(words[group]))] if evenly_by_word else [group]
            for group in groups
        ]

    def draw(self):
        chosen = np.array([
            np.random.choice(group[np.random.randint(len(group))])
            for group in self.groups for _ in range(self.per_vowel)
        ])
        # the start and the end of a vowel are never certain, so they move each time
        shifts = np.random.normal(0, SPAN_WOBBLE, (len(chosen), 2))
        moments = recordings.pick_moments(self.frames[chosen], self.spans[chosen], shifts)
        return torch.tensor(moments), self.voiced[chosen], torch.tensor(self.names[chosen])


def vary_speaker(moments):
    """Slide and stretch the bands a little, as a longer or a shorter mouth would."""
    count = len(moments)
    places = torch.arange(BANDS) * (1 + torch.randn(count, 1) * 0.025) + torch.randn(count, 1) * 0.35
    places = places.clamp(0, BANDS - 1.001)[:, None].expand(-1, recordings.MOMENTS, -1)
    below = places.long()
    share = places - below
    return moments.gather(2, below) * (1 - share) + moments.gather(2, below + 1) * share


def vary_room(moments, voiced):
    """Another microphone, more background noise, and a word said faster or slower."""
    count = len(moments)
    position = torch.linspace(0, 1, BANDS)
    strength, phase = torch.randn(count, 3) * torch.tensor([0.35, 0.25, 0.2]), torch.rand(count, 3) * 6.28
    ripples = sum(
        strength[:, j:j + 1] * torch.cos((j + 1) * 3.14 * position + phase[:, j:j + 1]) for j in range(3)
    )
    # noise between 11 and 50 dB under the loudest band, on three recordings in five
    loudest = moments.amax((1, 2), keepdim=True)
    color = torch.randn(count, 1) * 1.2 * torch.linspace(1, -1, BANDS)
    noise = loudest - (torch.rand(count, 1, 1) * 9 + 2.6) + color[:, None]
    noisy = torch.rand(count, 1, 1) < 0.6
    moments = torch.where(noisy, torch.logaddexp(moments, noise), moments)
    moments = moments + ripples[:, None] + torch.randn_like(moments) * 0.1
    return moments, voiced * torch.exp(torch.randn(count) * 0.25)


def train(collections, references, steps):
    mouths, responses = load_simulated()
    wanted = targets(mouths)[:, :SECTIONS]
    possible = PossibleShapes(wanted)
    precision = torch.linalg.inv(references.covariance)

    net = VowelNet()
    optimizer = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, steps)
    start = time.time()
    for step in range(steps):
        moments, voiced, names = map(torch.cat, zip(*[c.draw() for c in collections]))
        shapes, scores = net(*vary_room(vary_speaker(moments), voiced))

        nearest = vowel_scores(shapes, references.means, precision)
        # A reading that sounds like another vowel is not dragged to the reference.
        support = torch.softmax(nearest, 1).gather(1, names[:, None]).detach()[:, 0]
        distance = (shapes[:, USED] - references.means[names]).pow(2).mean(1)
        loss = (
            NAME_WEIGHT * cross_entropy(scores, names, label_smoothing=0.05)
            + NEAREST_WEIGHT * cross_entropy(nearest / 2, names, label_smoothing=0.03)
            + PULL_WEIGHT * (support * distance).mean() / PULL_SPREAD
            + POSSIBLE_WEIGHT * possible.loss(shapes)
        )
        if step % SIMULATED_EVERY == 0:
            batch = torch.randint(0, len(mouths) - HELD_BACK, (SIMULATED_BATCH,))
            bands = simulated_bands(responses[batch], random_pitch(mouths[batch]))
            steady = bands[:, None].repeat(1, recordings.MOMENTS, 1)
            steady = steady + torch.randn_like(steady) * 0.12
            length = torch.exp(torch.randn(SIMULATED_BATCH) * 0.5) * 0.8 * TYPICAL_VOICED
            loss = loss + PHYSICS_WEIGHT * (net(steady, length)[0] - wanted[batch]).pow(2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0:
            print(f"step {step}  loss {loss.item():.2f}  {time.time() - start:.0f} s", flush=True)
    return net


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--steps", type=int, default=9000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold-out-words", action="store_true",
                        help="leave out the words used to test on new words")
    parser.add_argument("--out", type=Path, default=DATA / "vowels_0.pt")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def usable(vowel, *held_out):
        return vowel.fold not in held_out and not (args.hold_out_words and is_unseen(vowel.word))

    commands = [
        v for v in recordings.load_command_vowels()
        if usable(v, recordings.TUNING_FOLD, recordings.TEST_FOLD)
        and v.word not in recordings.TEST_ONLY_WORDS
    ]
    spoken = [
        v for v in spoken_words.load_spoken_words()
        if usable(v, spoken_words.TUNING_FOLD, spoken_words.TEST_FOLD)
    ]
    print(f"{len(commands)} vowels from Speech Commands, {len(spoken)} from sentences")
    collections = [
        Recordings(commands, COMMANDS_PER_VOWEL, evenly_by_word=True),
        Recordings(spoken, SPOKEN_PER_VOWEL, evenly_by_word=False),
    ]
    net = train(collections, load_references(DATA / "refs.pt"), args.steps)
    torch.save(net.state_dict(), args.out)


if __name__ == "__main__":
    main()
