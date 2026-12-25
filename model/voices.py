"""Picks one real recording for each word the site offers, and writes it as an MP3.

Most recordings come from sentences, so many are cut into the next word, noisy or
faint. This keeps the clip that starts and ends in quiet, stands clear of the
background and carries the vowel that the network expects. Words without a good
clip get none, and the site turns the button off for them.

Needs ffmpeg. Marks each word that has a recording in words.txt.
"""
import argparse
import io
import pickle
import subprocess
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile
import torch

import recordings
import spoken_words
from evaluate import MERGED, hear
from hillenbrand import VOWELS
from network import load_vowel_nets
from recordings import SPEECH_COMMANDS, load_command_vowels
from spoken_words import CLIPS, INDEX, load_spoken_words

WEB = Path(__file__).parent.parent / "web"

CANDIDATES = 60  # clips of each word that are looked at closely
CLEAR_LEAD = 1.0  # over every other vowel
SECONDS = (0.22, 1.1)
QUIET_EDGE, QUIET_ROOM = 0.16, 0.06  # against the loudest 10 ms
CLIPPED = 0.98
SILENCE, MARGIN = 0.02, 3  # quieter than this share of the peak is trimmed, but for 30 ms

LOUDNESS, PEAK = 0.11, 0.89  # of the loud part, and the most a sample may reach
FADE, PADDING = 0.012, 0.05  # seconds
BIT_RATE = "48k"


def loudness_of(samples, rate):
    """Every 10 ms."""
    hop = rate // 100
    return np.sqrt((samples[:len(samples) // hop * hop].reshape(-1, hop) ** 2).mean(1) + 1e-12)


def load_sound(place):
    """A recording without the silence around the word."""
    if isinstance(place, Path):
        samples, rate = soundfile.read(place, dtype="float32")
    else:
        start, size = place
        with open(CLIPS, "rb") as file:
            file.seek(start)
            samples, rate = soundfile.read(io.BytesIO(file.read(size)), dtype="float32")
    loud = loudness_of(samples, rate)
    sounding = np.flatnonzero(loud > SILENCE * loud.max())
    hop = rate // 100
    return samples[max(0, sounding[0] - MARGIN) * hop:(sounding[-1] + 1 + MARGIN) * hop], rate


def rate_sound(samples, rate):
    """How far the word stands above its surroundings, or None if it is cut, clipped or noisy."""
    if not SECONDS[0] <= len(samples) / rate <= SECONDS[1] or np.abs(samples).max() > CLIPPED:
        return None
    loud = loudness_of(samples, rate)
    edges, room = max(loud[:2].mean(), loud[-2:].mean()) / loud.max(), np.quantile(loud, 0.05) / loud.max()
    if edges > QUIET_EDGE or room > QUIET_ROOM:
        return None
    return -edges - room


def finish(samples, rate):
    """Even loudness, soft ends, and a moment of silence on both sides."""
    loud = loudness_of(samples, rate)
    level = np.sqrt((loud[loud > 0.3 * loud.max()] ** 2).mean())
    samples = samples * min(LOUDNESS / level, PEAK / np.abs(samples).max())
    ramp = np.sin(np.linspace(0, np.pi / 2, int(FADE * rate))) ** 2
    samples[:len(ramp)] *= ramp
    samples[-len(ramp):] *= ramp[::-1]
    return np.pad(samples, int(PADDING * rate))


def make(job):
    word, clips, folder = job
    best = None
    for lead, place in clips:
        samples, rate = load_sound(place)
        rating = rate_sound(samples, rate)
        if rating is not None and (best is None or rating + 0.03 * min(lead, 4) > best[0]):
            best = rating + 0.03 * min(lead, 4), samples, rate
    if best is None:
        return None
    _, samples, rate = best
    sound = io.BytesIO()
    soundfile.write(sound, finish(samples, rate), rate, format="WAV", subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", "-", "-ac", "1", "-ar", "24000", "-b:a", BIT_RATE,
         "-map_metadata", "-1", str(folder / f"{word}.mp3")],
        input=sound.getvalue(), check=True,
    )
    return word


def leads(nets, vowels, names):
    """How far each recording's own vowel leads the best of the others."""
    scores = hear(nets, vowels)
    alike = np.array([[a == b or (a, b) in MERGED or (b, a) in MERGED for b in VOWELS] for a in VOWELS])
    rivals = np.where(alike[names], -np.inf, scores).max(1)
    return scores[np.arange(len(scores)), names] - rivals


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", type=Path, default=WEB / "data" / "words.txt")
    parser.add_argument("--out", type=Path, default=WEB / "voices")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    lines = [line.split(" ")[:6] for line in args.words.read_text().splitlines()]
    vowel_of = {word: vowel for word, vowel, *_ in lines}
    places = {name: (start, size) for name, start, size in pickle.loads(INDEX.read_bytes())}
    commands = [v for v in load_command_vowels() if v.fold != recordings.TEST_FOLD]
    spoken = [v for v in load_spoken_words() if v.fold != spoken_words.TEST_FOLD]
    found = [(v, SPEECH_COMMANDS / v.word / v.file) for v in commands]
    found += [(v, places[v.file]) for v in spoken]
    vowels, places = zip(*[(v, place) for v, place in found if v.word in vowel_of])
    names = np.array([VOWELS.index(vowel_of[v.word]) for v in vowels])
    torch.set_num_threads(4)
    clips = defaultdict(list)
    for vowel, place, lead in zip(vowels, places, leads(load_vowel_nets(), vowels, names)):
        if lead > CLEAR_LEAD:
            clips[vowel.word].append((float(lead), place))
    jobs = [(word, sorted(found, key=lambda clip: -clip[0])[:CANDIDATES], args.out) for word, found in clips.items()]
    with Pool() as pool:
        recorded = {word for word in pool.imap_unordered(make, jobs, chunksize=8) if word}

    args.words.write_text("".join(f"{' '.join(line)} {int(line[0] in recorded)}\n" for line in lines))
    print(f"{len(recorded)} of {len(lines)} words have a recording")


if __name__ == "__main__":
    main()
