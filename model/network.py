"""The two networks. TongueNet reads a mouth shape from one moment of sound, VowelNet hears a whole vowel."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frontend import BANDS, level
from hillenbrand import VOWELS
from mouth import HIGHEST, LOWEST, PARAMETERS, SECTIONS, gaps
from recordings import MOMENTS, SHIFTS, pick_moments

DATA = Path(__file__).parent / "data"

HIDDEN = 320
OUTPUTS = SECTIONS + len(PARAMETERS)

VOWEL_HIDDEN = 640
TYPICAL_VOICED = 40  # frames


class TongueNet(nn.Module):
    """Predicts the gap in each section and the seven mouth parameters.

    Each output comes with a log variance, so the network can say how unsure it
    is. Several mouths can make the same sound.
    """

    def __init__(self):
        super().__init__()
        # The saved weights use the short names b (body) and o (output).
        self.b = nn.Sequential(
            nn.Linear(BANDS, HIDDEN), nn.GELU(),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
        )
        self.o = nn.Linear(HIDDEN, 2 * OUTPUTS)

    def forward(self, bands):
        mean, log_variance = self.o(self.b(bands)).chunk(2, -1)
        return mean, log_variance.clamp(-7, 3)


class VowelNet(nn.Module):
    """Hears nine moments of a vowel at once and gives its shape and its name.

    The name comes as one score for each of the nine vowels. To choose between
    two words, compare the scores of their two vowels.
    """

    def __init__(self, dropout=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(MOMENTS * BANDS + 1, VOWEL_HIDDEN), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(VOWEL_HIDDEN, VOWEL_HIDDEN), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(VOWEL_HIDDEN, SECTIONS + len(VOWELS)),
        )

    def forward(self, moments, voiced):
        """`moments` is [batch, MOMENTS, BANDS], not yet leveled; `voiced` counts voiced frames."""
        heard = torch.cat([level(moments).flatten(1), voiced[:, None] / TYPICAL_VOICED], 1)
        return self.layers(heard).split([SECTIONS, len(VOWELS)], 1)


def load_network(path, kind=TongueNet):
    net = kind()
    net.load_state_dict(torch.load(path))
    return net.eval()


def load_vowel_nets():
    """The networks that vote on each word. They differ only in the seed they were trained from."""
    return [load_network(path, VowelNet) for path in sorted(DATA.glob("vowels_[0-9].pt"))]


def targets(mouths):
    """What the network should answer: gaps in cm, then parameters scaled to 0..1."""
    return torch.cat([gaps(mouths), (mouths - LOWEST) / (HIGHEST - LOWEST)], 1)


def gaussian_loss(mean, log_variance, target):
    return (0.5 * log_variance + 0.5 * (target - mean) ** 2 * torch.exp(-log_variance)).mean()


@torch.no_grad()
def read_clips(net, clips):
    """One mouth shape per clip: the median over its frames.

    `clips` is an array of unleveled bands, [clips, frames, BANDS].
    """
    bands = level(torch.as_tensor(clips))
    shapes = net(bands.reshape(-1, BANDS))[0][:, :SECTIONS]
    return shapes.reshape(len(bands), -1, SECTIONS).median(1).values


@torch.no_grad()
def hear_words(nets, vowels, spans):
    """Shapes [words, SECTIONS] and vowel scores [words, 9] for a list of recordings.

    Every network hears every vowel at each of SHIFTS, and the answers are averaged.
    """
    frames = np.array([vowel.frames for vowel in vowels])
    voiced = torch.tensor([float(vowel.voiced) for vowel in vowels])
    answers = []
    for shift in SHIFTS:
        moments = torch.tensor(pick_moments(frames, spans, shift))
        for net in nets:
            parts = [net(m, v) for m, v in zip(moments.split(4000), voiced.split(4000))]
            answers.append([torch.cat(part) for part in zip(*parts)])
    shapes, scores = zip(*answers)
    return torch.stack(shapes).mean(0), torch.stack(scores).mean(0)
