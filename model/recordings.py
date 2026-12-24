"""Cuts the vowel out of Speech Commands recordings.

Speech Commands is one-second clips of single words from thousands of
volunteers. Nothing in it says what the mouth was doing, only which word was
said, and so which vowel.

Run this file to build both caches in data/.
"""
import argparse
import pickle
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile

from frontend import listen

DATA = Path(__file__).parent / "data"
SPEECH_COMMANDS = DATA / "speech_commands"
TRAINING_CACHE = DATA / "frames.pkl"
HELD_OUT_CACHE = DATA / "held_out_voices.pkl"

WORD_VOWELS = {
    "three": "iy", "tree": "iy", "sheila": "iy",
    "six": "ih", "visual": "ih",
    "bed": "eh", "yes": "eh", "seven": "eh",
    "cat": "ae", "happy": "ae", "backward": "ae",
    "stop": "ah", "on": "ah",
    "up": "uh", "one": "uh",
    "two": "uw",
    "bird": "er", "learn": "er",
    "dog": "aw", "off": "aw",
}

# In no training set. Used to test on a word that no network has heard.
TEST_ONLY_WORDS = ["left"]

# Where the vowel sits in the voiced part of each word (0 = start, 1 = end), set
# by hand from how the word is said. The shipped network was trained with these.
# pronunciation.py came later and works for any word.
TRAINING_SPANS = {
    "three": (0.65, 0.9), "tree": (0.65, 0.9), "sheila": (0.15, 0.35),
    "visual": (0.1, 0.25),
    "yes": (0.4, 0.75), "seven": (0.15, 0.35),
    "happy": (0.1, 0.35), "backward": (0.1, 0.3),
    "on": (0.15, 0.45),
    "one": (0.35, 0.6),
    "two": (0.4, 0.85),
    "learn": (0.4, 0.65),
}
DEFAULT_SPAN = (0.3, 0.7)

FRAMES_PER_CLIP = 5
FEWEST_VOICED_FRAMES = 8

# One speaker in five is kept out of training.
FOLDS = 5
HELD_OUT_FOLD = 0


class Clip(NamedTuple):
    word: str
    speaker: str
    fold: int
    bands: np.ndarray  # [FRAMES_PER_CLIP, 48], not yet levelled
    file: str


def speaker_of(path):
    """File names start with an eight-character speaker id."""
    return Path(path).name[:8]


def fold_of(speaker):
    return zlib.crc32(speaker.encode()) % FOLDS


def voiced_frames(loudness, voicing):
    """Indices of frames that are loud enough and have a clear pitch."""
    return np.flatnonzero((voicing > 0.6) & (loudness > 0.2 * loudness.max()))


def pick_frames(count, span):
    """Indices of evenly spaced frames within a span of `count` voiced frames."""
    fractions = np.linspace(*span, FRAMES_PER_CLIP)
    return (fractions * (count - 1)).round().astype(int)


def list_files(words):
    return [(path, word) for word in words for path in sorted((SPEECH_COMMANDS / word).glob("*.wav"))]


def read_voiced(path):
    """Bands of the voiced frames of a recording, or None if there are too few."""
    samples, _ = soundfile.read(path)
    bands, loudness, voicing = listen(samples)
    voiced = voiced_frames(loudness, voicing)
    return bands[voiced] if len(voiced) >= FEWEST_VOICED_FRAMES else None


def read_clip(job):
    path, word = job
    bands = read_voiced(path)
    if bands is None:
        return None
    frames = pick_frames(len(bands), TRAINING_SPANS.get(word, DEFAULT_SPAN))
    speaker = speaker_of(path)
    return Clip(word, speaker, fold_of(speaker), bands[frames], path.name)


def read_voice(job):
    path, word = job
    bands = read_voiced(path)
    return None if bands is None else (word, bands)


def read_all(read, jobs):
    with Pool() as pool:
        results = pool.map(read, jobs, chunksize=64)
    return [result for result in results if result is not None]


def cached(path, build):
    """Load `path`, building and saving it first if it does not exist."""
    if not path.exists():
        path.write_bytes(pickle.dumps(build()))
    return pickle.loads(path.read_bytes())


def load_clips(cache=TRAINING_CACHE):
    """Five vowel frames from every recording of the training words, all speakers."""
    def build():
        # Saved as plain tuples so the file does not depend on this module.
        return [tuple(clip) for clip in read_all(read_clip, list_files(WORD_VOWELS))]
    return [Clip(*row) for row in cached(cache, build)]


def load_held_out_voices(cache=HELD_OUT_CACHE):
    """(word, bands) with every voiced frame, for the held-out speakers only."""
    def build():
        jobs = list_files([*WORD_VOWELS, *TEST_ONLY_WORDS])
        held_out = [job for job in jobs if fold_of(speaker_of(job[0])) == HELD_OUT_FOLD]
        return read_all(read_voice, held_out)
    return cached(cache, build)


def main():
    parser = argparse.ArgumentParser(description="Build the caches of vowel frames.")
    parser.add_argument("--out", type=Path, default=DATA, help="folder for the two caches")
    args = parser.parse_args()
    clips = load_clips(args.out / TRAINING_CACHE.name)
    voices = load_held_out_voices(args.out / HELD_OUT_CACHE.name)
    print(f"{len(clips)} training and test clips, {len(voices)} full words from held-out speakers")


if __name__ == "__main__":
    main()
