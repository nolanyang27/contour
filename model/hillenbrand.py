"""Published vowel measurements, and the mouth shapes they imply.

Hillenbrand et al. (1995) measured the resonances of vowels said by men, women
and children. Nobody recorded their mouths, so the shape for each vowel is what
the physics network reads from those resonances.
"""
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from frontend import simulated_bands
from mouth import RESPONSE_GRID, SECTIONS

MEASUREMENTS = Path(__file__).parent / "data" / "hillenbrand-vowel-formatted.csv"

# Hillenbrand's codes, which are not always the obvious ones: ah as in father,
# aw as in caught, uh as in cut, oo as in foot.
MEASURED_VOWELS = ["iy", "ih", "eh", "ae", "ah", "aw", "oo", "uw", "uh", "er"]

# The vowels the site covers. Speech Commands has no word with the vowel of foot.
VOWELS = ["iy", "ih", "eh", "ae", "ah", "uh", "uw", "er", "aw"]

# Vowels are compared on these sections. The first six, next to the larynx,
# hardly move.
FIRST_USED = 6
USED = slice(FIRST_USED, SECTIONS)


class Measurement(NamedTuple):
    speaker: str  # m, w, b or g, then a number
    vowel: str
    pitch: float
    formants: tuple  # F1 to F4 in Hz


class References(NamedTuple):
    vowels: list
    means: torch.Tensor  # [vowels, used sections]
    covariance: torch.Tensor  # spread between speakers, shared by all vowels


def load_measurements(path=MEASUREMENTS):
    """Read F1 to F3 halfway through each vowel, plus F4. Zero means not measured."""
    measurements = []
    with open(path) as file:
        for row in csv.DictReader(file):
            speaker, vowel = row["ID"][:3], row["ID"][3:]
            pitch = float(row["F0"])
            f1, f2, f3, f4 = (float(row[key]) for key in ("F1_50", "F2_50", "F3_50", "F4"))
            if vowel not in MEASURED_VOWELS or 0 in (f1, f2, f3, pitch):
                continue
            if f4 < f3 + 300:  # missing, or a slip in tracking
                f4 = f3 * 1.38
            measurements.append(Measurement(speaker, vowel, pitch, (f1, f2, f3, f4)))
    return measurements


def bands_from_formants(measurements):
    """Rebuild the sound of each vowel from its measured resonances."""
    measured = torch.tensor([m.formants for m in measurements])
    pitch = torch.tensor([m.pitch for m in measurements])

    # Higher resonances were not measured but still tilt the spectrum.
    f5 = measured[:, 3:] * 1.27
    f6 = f5 * 1.22
    f7 = f6 * 1.19
    formants = torch.cat([measured, f5, f6, f7], 1)[..., None]
    half_bandwidth = (50 + formants * 0.035) / 2

    frequency = RESPONSE_GRID[None, None]
    pole = torch.complex(half_bandwidth, frequency - formants).abs()
    mirrored_pole = torch.complex(half_bandwidth, frequency + formants).abs()
    response = -(torch.log(pole) + torch.log(mirrored_pole) - 2 * torch.log(formants)).sum(1)
    return simulated_bands(response, pitch, clean=True)


@torch.no_grad()
def measured_shapes(physics, measurements):
    """The gaps the physics network reads for each measured vowel, with their labels."""
    shapes = physics(bands_from_formants(measurements))[0][:, :SECTIONS]
    return shapes, np.array([m.vowel for m in measurements])


def reference_shapes(physics):
    """The mean shape of each vowel and how much speakers vary around it."""
    shapes, labels = measured_shapes(physics, load_measurements())
    shapes = shapes[:, USED]
    means = torch.stack([shapes[labels == vowel].mean(0) for vowel in VOWELS])
    deviations = torch.cat([shapes[labels == vowel] - means[i] for i, vowel in enumerate(VOWELS)])
    covariance = torch.cov(deviations.T)

    # Neighbouring sections move together, so the covariance is close to
    # singular. Blending in a little of the identity makes it safe to invert.
    size = len(covariance)
    ridge = 0.15 * covariance.trace() / size + 1e-3
    return References(VOWELS, means, 0.85 * covariance + ridge * torch.eye(size))


def load_references(path):
    return References(*torch.load(path))


def vowel_scores(shapes, means, precision):
    """Gaussian log likelihood of each vowel, up to a constant. [shapes, vowels]"""
    distance = shapes[:, None, USED] - means
    return -0.5 * torch.einsum("bvi,ij,bvj->bv", distance, precision, distance)
