"""Turns sound into the 48 numbers per frame that the network reads.

There are two ways in. `listen` takes a recording. `simulated_bands` takes the
response of a simulated mouth and works out what a microphone would have picked
up, so the network can train on both in the same form.
"""
import math

import numpy as np
import torch

from mouth import RESPONSE_GRID

SAMPLE_RATE = 16000
FFT_SIZE = 1024
BIN_WIDTH = SAMPLE_RATE / FFT_SIZE
HOP = 160  # 10 ms

BANDS = 48
LOWEST_BAND, HIGHEST_BAND = 80, 5200  # Hz

HARMONICS = 60
HIGHEST_HARMONIC = 5500  # Hz
DB_PER_LOG_UNIT = 8.686
TYPICAL_TRACT = 15.5  # cm

BAND_FLOOR = 5e-4


def mel(frequency):
    return 1127 * torch.log1p(frequency / 700)


def mel_bank():
    """Triangular filters, evenly spaced on the mel scale. [BANDS, bins]"""
    bins = mel(torch.arange(FFT_SIZE // 2 + 1) * BIN_WIDTH)
    lowest, highest = mel(torch.tensor(float(LOWEST_BAND))), mel(torch.tensor(float(HIGHEST_BAND)))
    edges = torch.linspace(lowest, highest, BANDS + 2)
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (bins - left) / (centre - left)
    falling = (right - bins) / (right - centre)
    return torch.minimum(rising, falling).clamp(min=0)


MEL_BANK = mel_bank()
WINDOW = np.hanning(FFT_SIZE + 1)[:FFT_SIZE]


def level(bands):
    """Flatten anything more than 33 dB under the loudest band, then remove the mean.

    Quiet bands hold mostly room noise, and the mean is only how loud the
    speaker was.
    """
    bands = bands - bands.max(-1, keepdim=True).values
    bands = torch.log(torch.exp(bands) + BAND_FLOOR)
    return bands - bands.mean(-1, keepdim=True)


def random_pitch(mouths):
    """Draw a pitch in Hz for each mouth. Shorter tracts tend to have higher voices."""
    tract_length = mouths[:, 6]
    centre = math.log(150) + (TYPICAL_TRACT - tract_length) * 0.13
    return torch.exp(torch.normal(centre, torch.tensor(0.28))).clamp(70, 420)


def simulated_bands(response, pitch, clean=False):
    """What `listen` would report for simulated mouths. [batch, BANDS]

    `response` is log flow on RESPONSE_GRID and `pitch` is in Hz. Unless `clean`
    is set, the voice, the microphone and the background noise all vary at
    random.
    """
    count = len(response)
    number = torch.arange(1, HARMONICS + 1.0)[None]
    harmonics = number * pitch[:, None]
    decibels = harmonic_levels(response, harmonics) * DB_PER_LOG_UNIT

    # A voice falls off by 4 to 18 dB per octave, and the lips give back 6.
    tilt = torch.full((count, 1), 11.0) if clean else torch.rand(count, 1) * 14 + 4
    decibels = decibels - tilt * torch.log2(number) + 6 * torch.log2(number)

    # A smooth random microphone response. The numbers are drawn even for clean
    # sound, so that a seed gives the same sequence either way.
    phase = torch.rand(count, 3) * 6.28
    strength = torch.randn(count, 3) * torch.tensor([5.0, 3.0, 2.0]) * (0 if clean else 1)
    position = mel(harmonics) / mel(torch.tensor(float(HIGHEST_BAND)))
    for j in range(3):
        ripple = torch.cos((j + 1) * 3.14 * position + phase[:, j:j + 1])
        decibels = decibels + strength[:, j:j + 1] * ripple

    decibels = torch.where(harmonics > HIGHEST_HARMONIC, torch.tensor(-200.0), decibels)
    decibels = decibels - decibels.max(1, keepdim=True).values
    energy = spectrum(harmonics, 10 ** (decibels / 10)) @ MEL_BANK.T
    loudest = energy.max(1, keepdim=True).values

    if clean:
        return level(torch.log(energy + 10 ** -4.5 * loudest))

    # Background noise 12 to 50 dB down, leaning towards either end of the range.
    noise = 10 ** (-(torch.rand(count, 1) * 38 + 12) / 10) * loudest
    colour = torch.exp(torch.randn(count, 1) * 1.5 * torch.linspace(1, -1, BANDS))
    energy = energy + noise * colour
    return level(torch.log(energy) + torch.randn(count, BANDS) * 0.12)


def harmonic_levels(response, harmonics):
    """Read the response at each harmonic, interpolating between grid points."""
    spacing = 40  # Hz between points of RESPONSE_GRID
    position = ((harmonics - RESPONSE_GRID[0]) / spacing).clamp(0, len(RESPONSE_GRID) - 1.001)
    below = position.long()
    fraction = position - below
    return response.gather(1, below) * (1 - fraction) + response.gather(1, below + 1) * fraction


def spectrum(harmonics, power):
    """Spread each harmonic over the FFT bins that a Hann window would smear it into."""
    last_bin = FFT_SIZE // 2
    bins = torch.zeros(len(harmonics), last_bin + 1)
    exact = harmonics / BIN_WIDTH
    nearest = exact.floor().long()
    for offset in (-1, 0, 1, 2):
        index = nearest + offset
        distance = (exact - index).abs()
        lobe = (torch.sinc(distance) / (1 - distance ** 2 + 1e-6)).abs().clamp(max=1) ** 2
        in_range = index < last_bin + 1
        bins.scatter_add_(1, index.clamp(max=last_bin), power * lobe * in_range)
    return bins


def listen(samples):
    """Analyse a 16 kHz recording every 10 ms.

    Returns the bands [frames, BANDS], the loudness and the voicing of each
    frame. Voicing is the height of the autocorrelation peak between 64 and
    400 Hz: near 1 for a steady vowel, low for hiss and silence. The bands still
    have to go through `level` before the network sees them.
    """
    samples = np.pad(samples, (FFT_SIZE // 2, FFT_SIZE // 2))
    count = 1 + (len(samples) - FFT_SIZE) // HOP
    frames = np.stack([samples[i * HOP:i * HOP + FFT_SIZE] for i in range(count)])
    loudness = np.sqrt((frames ** 2).mean(1))
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2

    padded = 2 * FFT_SIZE
    correlation = np.fft.irfft(np.abs(np.fft.rfft(frames * WINDOW, padded, axis=1)) ** 2, axis=1)
    window_correlation = np.fft.irfft(np.abs(np.fft.rfft(WINDOW, padded)) ** 2)
    lags = slice(40, 250)
    peak = (correlation[:, lags] / window_correlation[lags]).max(1)
    voicing = peak / (correlation[:, 0] / window_correlation[0] + 1e-12)

    energy = power @ MEL_BANK.numpy().T
    bands = np.log(energy + 1e-10 * power.sum(1, keepdims=True) + 1e-12)
    bands = bands - bands.mean(1, keepdims=True)
    return bands.astype("float32"), loudness, voicing
