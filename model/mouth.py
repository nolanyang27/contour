"""A simulated mouth: seven numbers in, the sound it would make out.

The vocal tract, from the larynx to the lips, is cut into 44 short tubes. The
position of the tongue, lips and larynx sets how open each tube is, and the
physics of sound in lossy tubes gives the resonances.

Every function works on a batch of mouths: a tensor of shape [batch, 7] with
the columns named in PARAMETERS.
"""
import math

import torch

SECTIONS = 44
SPEED_OF_SOUND = 35000.0  # cm/s, in warm humid air
AIR_DENSITY = 0.00114  # g/cm^3

# Positions run from 0 at the larynx to 1 at the lips. Heights, the lip opening,
# lip protrusion and tract length are in cm.
PARAMETERS = [
    "body_position", "body_height", "tip_position", "tip_height",
    "lip_opening", "lip_protrusion", "tract_length",
]
LOWEST = torch.tensor([0.15, 0.0, 0.66, 0.0, 0.15, 0.0, 12.5])
HIGHEST = torch.tensor([0.80, 1.25, 0.90, 1.35, 1.7, 1.0, 18.5])

RESTING_GAP = 1.25
LARYNX_GAP = 0.75
WIDEST_GAP = 2.8

# The frequencies (Hz) at which simulated responses are stored.
RESPONSE_GRID = torch.arange(60, 5500, 40.0)


def random_mouths(count):
    """Draw mouths evenly from the whole range of positions."""
    return LOWEST + torch.rand(count, len(PARAMETERS)) * (HIGHEST - LOWEST)


def section_centres():
    return (torch.arange(SECTIONS) + 0.5) / SECTIONS


def gaps(mouths):
    """Distance in cm between the tongue and the roof of the mouth, per section."""
    where = section_centres()
    body_position, body_height, tip_position, tip_height, lips = (
        mouths[:, i:i + 1] for i in range(5)
    )

    # The body of the tongue is one broad hump. Where it narrows one end of the
    # tract it widens the other, because the tongue keeps its volume.
    hump = torch.cos((2 * math.pi * (where - body_position) / 0.95).clamp(-math.pi, math.pi))
    fade_at_ends = torch.sigmoid((where - 0.13) / 0.02) * torch.sigmoid((0.93 - where) / 0.02)
    gap = RESTING_GAP - body_height * hump * fade_at_ends

    tip = torch.exp(-((where - tip_position) / 0.045) ** 2)
    gap = gap - tip_height * tip

    gap = torch.where(where < 0.11, torch.tensor(LARYNX_GAP), gap)
    gap = torch.where(where > 0.945, lips, gap)
    return gap.clamp(0.0, WIDEST_GAP)


def areas(mouths):
    """Cross-sectional area in cm^2 of each section."""
    area = 1.8 * gaps(mouths).clamp(min=0.05) ** 1.5
    # Air still passes on both sides of a raised tongue tip.
    where = section_centres()
    leak = torch.where((where > 0.6) & (where < 0.94), 0.22, 0.06)
    return torch.maximum(area, leak)


def response(mouths, frequencies):
    """Log ratio of airflow at the lips to airflow at the vocal folds.

    Pressure and flow start at the lips and are carried back through the tubes
    one at a time. Losses come from friction, heat and the soft walls.
    Returns [batch, frequencies].
    """
    area = areas(mouths)
    protrusion, tract_length = mouths[:, 5], mouths[:, 6]
    section_length = (tract_length + protrusion) / SECTIONS
    wavenumber = 2 * math.pi * frequencies / SPEED_OF_SOUND

    # Radiation from the lips, treated as a small piston.
    lip_area = area[:, -1:]
    lip_size = wavenumber * (lip_area / math.pi).sqrt()
    radiation = (AIR_DENSITY * SPEED_OF_SOUND / lip_area) * torch.complex(
        lip_size ** 2 / 4, 0.61 * lip_size
    )

    pressure = radiation
    flow = torch.ones_like(pressure)
    for i in reversed(range(SECTIONS)):
        section_area = area[:, i:i + 1]
        radius = (section_area / math.pi).sqrt()
        friction = 3.0e-5 * frequencies.sqrt() / radius
        soft_walls = (0.0022 / radius) * (1 / (1 + (frequencies / 500) ** 2))
        loss = friction + soft_walls + 4e-4

        propagation = torch.complex(
            loss.expand(len(mouths), -1), wavenumber.expand(len(mouths), -1)
        ) * section_length[:, None]
        cosh, sinh = torch.cosh(propagation), torch.sinh(propagation)
        impedance = AIR_DENSITY * SPEED_OF_SOUND / section_area
        pressure, flow = (
            cosh * pressure + impedance * sinh * flow,
            sinh / impedance * pressure + cosh * flow,
        )
    return -torch.log(flow.abs() + 1e-9)
