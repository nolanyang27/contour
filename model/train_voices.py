"""Adapts the physics network to real voices.

Recordings only say which vowel was spoken. The mouth shape for that vowel comes
from hillenbrand.py. Four losses share each step:

- physics: keep reading simulated mouths correctly
- vowel: real voices should land nearest the reference for their vowel
- pull: and move toward that reference, only as far as the sound supports it
- shape: and stay within the range of shapes the simulated mouth can make
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from frontend import BANDS, level, random_pitch, simulated_bands
from hillenbrand import USED, VOWELS, reference_shapes, vowel_scores
from mouth import SECTIONS
from network import gaussian_loss, load_network, targets
from recordings import FRAMES_PER_CLIP, TEST_FOLD, TUNING_FOLD, WORD_VOWELS, load_clips
from simulate import load_simulated
from train_physics import HELD_BACK

DATA = Path(__file__).parent / "data"
SIMULATED_BATCH = 512
CLIPS_PER_VOWEL = 40  # equal numbers, because some vowels have far more recordings
SHAPE_DIRECTIONS = 9
PULL_SPREAD = 0.02  # cm^2

VOWEL_WEIGHT = 1.5
SHAPE_WEIGHT = 30


class VoiceBatches:
    """Random frames of real vowels, the same number for each vowel."""

    def __init__(self, clips):
        self.bands = torch.tensor(np.array([clip.bands for clip in clips]))
        self.labels = torch.tensor([VOWELS.index(WORD_VOWELS[clip.word]) for clip in clips])
        self.by_vowel = [torch.nonzero(self.labels == i)[:, 0] for i in range(len(VOWELS))]

    def draw(self):
        chosen = torch.cat([
            clips[torch.randint(0, len(clips), (CLIPS_PER_VOWEL,))] for clips in self.by_vowel
        ])
        frame = torch.randint(0, FRAMES_PER_CLIP, (len(chosen),))
        return level(vary_microphone(self.bands[chosen, frame])), self.labels[chosen]


def vary_microphone(bands):
    """Add a smooth random frequency response and a little noise."""
    count = len(bands)
    position = torch.linspace(0, 1, BANDS)
    strength = torch.randn(count, 3) * torch.tensor([0.35, 0.25, 0.2])
    ripples = sum(
        strength[:, j:j + 1] * torch.cos((j + 1) * 3.14 * position + torch.rand(count, 1) * 6.28)
        for j in range(3)
    )
    return bands + ripples + torch.randn_like(bands) * 0.1


class PossibleShapes:
    """The main directions in which the simulated mouth's shape varies."""

    def __init__(self, simulated_gaps):
        self.center = simulated_gaps.mean(0)
        spread = torch.cov((simulated_gaps[::20] - self.center).T)
        self.directions = torch.linalg.eigh(spread)[1][:, -SHAPE_DIRECTIONS:]

    def loss(self, shapes):
        """Squared distance from the nearest shape made of those directions."""
        offset = shapes - self.center
        return (offset - offset @ self.directions @ self.directions.T).pow(2).mean()


def train(net, mouths, responses, voices, references, steps):
    wanted = targets(mouths)
    trainable = len(mouths) - HELD_BACK
    possible = PossibleShapes(wanted[:, :SECTIONS])
    precision = torch.linalg.inv(references.covariance)

    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1.5e-3, steps)
    start = time.time()
    for step in range(steps):
        batch = torch.randint(0, trainable, (SIMULATED_BATCH,))
        simulated = simulated_bands(responses[batch], random_pitch(mouths[batch]))
        physics_loss = gaussian_loss(*net(simulated), wanted[batch])

        bands, labels = voices.draw()
        shapes = net(bands)[0][:, :SECTIONS]
        shape_loss = possible.loss(shapes)

        scores = vowel_scores(shapes, references.means, precision)
        vowel_loss = cross_entropy(scores, labels, label_smoothing=0.03)

        # A reading that sounds like another vowel is not dragged to the reference.
        support = torch.softmax(scores, 1).gather(1, labels[:, None]).detach()[:, 0]
        distance = (shapes[:, USED] - references.means[labels]).pow(2).mean(1)
        pull_loss = (support * distance).mean() / PULL_SPREAD

        loss = physics_loss + VOWEL_WEIGHT * vowel_loss + pull_loss + SHAPE_WEIGHT * shape_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0:
            print(
                f"step {step}  physics {physics_loss.item():.2f}  vowel {vowel_loss.item():.2f}"
                f"  pull {pull_loss.item():.2f}  shape {shape_loss.item():.5f}"
                f"  {time.time() - start:.0f} s", flush=True,
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--hold-out", nargs="*", default=[], metavar="WORD",
                        help="words to leave out of training")
    parser.add_argument("--hold-out-test", action="store_true",
                        help="leave out the test speakers too, to compare with the vowel networks")
    parser.add_argument("--out", type=Path, default=DATA / "final.pt",
                        help="the references are saved beside it as refs.pt")
    args = parser.parse_args()
    unknown = set(args.hold_out) - set(WORD_VOWELS)
    if unknown:
        parser.error(f"not training words: {', '.join(sorted(unknown))}")

    torch.set_num_threads(4)
    torch.manual_seed(1)
    mouths, responses = load_simulated()
    net = load_network(DATA / "physics.pt")
    references = reference_shapes(net)
    torch.save(tuple(references), args.out.parent / "refs.pt")

    folds = {TUNING_FOLD, TEST_FOLD} if args.hold_out_test else {TUNING_FOLD}
    clips = [
        clip for clip in load_clips()
        if clip.fold not in folds and clip.word not in args.hold_out
    ]
    print(f"{len(clips)} recordings, left out: {', '.join(args.hold_out) or 'no words'}")
    train(net, mouths, responses, VoiceBatches(clips), references, args.steps)
    torch.save(net.state_dict(), args.out)


if __name__ == "__main__":
    main()
