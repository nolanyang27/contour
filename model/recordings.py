"""Cuts the vowels out of Speech Commands recordings.

Speech Commands is one-second clips of single words from thousands of
volunteers. Nothing in it says what the mouth was doing, only which word was
said, and so which vowel.

Run this file to build the caches in data/.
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
VOWEL_CACHE = DATA / "command_vowels.pkl"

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

# For the network that hears a whole vowel at once. A word is kept as 32 frames
# spread over its voiced part, and the network gets nine of them.
FRAMES_PER_WORD = 32
MOMENTS = 9
VOWEL_PART = (0.1, 0.9)
FEWEST_VOICED = 6
# Nobody can say to the frame where a vowel starts, so it is read five times, with
# the start and the end moved by these shares of its length, and averaged.
SHIFTS = [(0, 0), (-0.15, -0.15), (0.15, 0.15), (-0.2, 0.2), (0.15, -0.15)]

FRAMES_PER_CLIP = 5
FEWEST_VOICED_FRAMES = 8

# Speakers are split in five. One fold tunes the vowel network and picks the words
# the site leads with. Another is used once, for the final score.
FOLDS = 5
TUNING_FOLD = 0
TEST_FOLD = 3


class Clip(NamedTuple):
    word: str
    speaker: str
    fold: int
    bands: np.ndarray  # [FRAMES_PER_CLIP, 48], not yet leveled
    file: str


class Vowel(NamedTuple):
    word: str
    speaker: str
    fold: int
    frames: np.ndarray  # [FRAMES_PER_WORD, 48], not yet leveled
    voiced: int  # frames in the voiced part before they were thinned out
    file: str
    gender: str = ""  # as the speaker gave it, where the corpus asks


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


def nearest_frame(places):
    """Rounds halves up, with a little room for the last digits, so that the browser agrees."""
    return np.floor(places + 0.500001).astype(int)


def spread_frames(bands, voiced):
    """The voiced part of a word as FRAMES_PER_WORD frames, evenly spaced."""
    places = np.linspace(0, 1, FRAMES_PER_WORD) * (len(voiced) - 1)
    return bands[voiced[nearest_frame(places)]].astype(np.float16)


def pick_moments(frames, spans, shifts=(0, 0)):
    """The moments the network hears. [words, MOMENTS, 48]

    `spans` is [words, 2], and `shifts` is one pair for all words or one for each.
    """
    spans, shifts = np.asarray(spans), np.asarray(shifts)
    spans = spans + shifts * (spans[:, 1:] - spans[:, :1])
    places = np.linspace(spans[:, 0], spans[:, 1], MOMENTS, axis=1).clip(0, 1)
    places = nearest_frame(places * (FRAMES_PER_WORD - 1))
    return frames[np.arange(len(frames))[:, None], places].astype(np.float32)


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


def read_vowel(job):
    path, word = job
    samples, _ = soundfile.read(path)
    bands, loudness, voicing = listen(samples)
    voiced = voiced_frames(loudness, voicing)
    if len(voiced) < FEWEST_VOICED:
        return None
    speaker = speaker_of(path)
    return Vowel(word, speaker, fold_of(speaker), spread_frames(bands, voiced), len(voiced), path.name)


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


def load_command_vowels(cache=VOWEL_CACHE):
    """Every recording as the network for whole vowels needs it."""
    def build():
        jobs = list_files([*WORD_VOWELS, *TEST_ONLY_WORDS])
        return [tuple(vowel) for vowel in read_all(read_vowel, jobs)]
    return [Vowel(*row) for row in cached(cache, build)]


def main():
    parser = argparse.ArgumentParser(description="Build the caches of vowel frames.")
    parser.add_argument("--out", type=Path, default=DATA, help="folder for the caches")
    args = parser.parse_args()
    clips = load_clips(args.out / TRAINING_CACHE.name)
    vowels = load_command_vowels(args.out / VOWEL_CACHE.name)
    print(f"{len(clips)} clips for the single-moment network, {len(vowels)} whole vowels")


if __name__ == "__main__":
    main()
