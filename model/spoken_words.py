"""Collects single words from the Multilingual Spoken Words Corpus.

The corpus (Mazumder et al., 2021, CC BY 4.0) cuts words out of sentences that
volunteers read aloud for Common Voice. Its English part is one 35 GB archive,
so this reads the archive as a stream and keeps only the clips it needs:

    python spoken_words.py choose
    curl -s $CORPUS/audio/en.tar.gz | python spoken_words.py keep
    python spoken_words.py listen

where CORPUS is https://storage.googleapis.com/public-datasets-mswc and
data/en_splits.csv comes from $CORPUS/splits/en.tar.gz. The words come
in random order, all clips of one after another, so the second step can be stopped
once there are enough.
"""
import argparse
import csv
import io
import pickle
import random
import sys
import tarfile
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import resample_poly

from frontend import SAMPLE_RATE, listen
from pronunciation import load_cmudict, stressed_index, stressed_vowel, syllables
from recordings import FEWEST_VOICED, Vowel, spread_frames, voiced_frames

DATA = Path(__file__).parent / "data"
SPLITS = DATA / "en_splits.csv"
WANTED = DATA / "spoken_wanted.pkl"
CLIPS = DATA / "spoken_clips.bin"
INDEX = DATA / "spoken_index.pkl"
VOWELS_HEARD = DATA / "spoken_vowels.pkl"

MOST_SYLLABLES = 3
SPEAKERS_PER_WORD = (12, 150)  # fewest worth keeping, and most
FOLDS = 20  # by speaker
TEST_FOLD, TUNING_FOLD = 0, 1  # the rest are for training
PADDING = 600  # samples of silence left around a word
FAINTEST = 0.004


def fold_of(speaker):
    return zlib.crc32(speaker.encode()) % FOLDS


def is_steady(phones):
    """One stressed vowel that the network covers, with no r after it to color it."""
    if not stressed_vowel(phones) or syllables(phones) > MOST_SYLLABLES:
        return False
    return phones[stressed_index(phones) + 1:][:1] != ["R"]


def choose():
    """Pick clips for as many words as possible, one for each speaker of a word."""
    pronunciations = load_cmudict()
    offers = defaultdict(dict)
    with open(SPLITS, encoding="utf8") as file:
        for row in csv.DictReader(file):
            word = row["WORD"]
            if row["VALID"] == "True" and word in pronunciations and is_steady(pronunciations[word]):
                offers[word].setdefault(row["SPEAKER"], (row["LINK"], row["GENDER"]))
    fewest, most = SPEAKERS_PER_WORD
    random.seed(1)
    wanted = {}
    for word, clips in offers.items():
        if len(clips) >= fewest:
            for speaker in random.sample(sorted(clips), min(most, len(clips))):
                link, gender = clips[speaker]
                wanted[link] = (word, speaker, gender)
    WANTED.write_bytes(pickle.dumps(wanted))
    print(f"{len(wanted)} clips of {len({word for word, *_ in wanted.values()})} words")


def keep(stream):
    """Copy the wanted clips out of the archive into one file."""
    wanted, index = pickle.loads(WANTED.read_bytes()), []
    with open(CLIPS, "wb") as out, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        try:
            for member in archive:
                archive.members = []  # or it would remember all seven million
                name = member.name.split("clips/", 1)[-1]
                if name in wanted:
                    sound = archive.extractfile(member).read()
                    index.append((name, out.tell(), len(sound)))
                    out.write(sound)
        except (KeyboardInterrupt, tarfile.ReadError):
            pass  # stopped early
    INDEX.write_bytes(pickle.dumps(index))
    print(f"{len(index)} clips kept")


def load_clip(entry):
    """Samples of one clip at 16 kHz, without the silence it was padded with."""
    _, start, size = entry
    with open(CLIPS, "rb") as file:
        file.seek(start)
        samples, rate = soundfile.read(io.BytesIO(file.read(size)), dtype="float32")
    samples = resample_poly(samples, SAMPLE_RATE, rate)
    sounding = np.flatnonzero(np.abs(samples) > 1e-6)
    if len(sounding) == 0:
        return samples[:0]
    return samples[max(0, sounding[0] - PADDING):sounding[-1] + PADDING]


def hear(job):
    entry, (word, speaker, gender) = job
    samples = load_clip(entry)
    if len(samples) < SAMPLE_RATE // 10:
        return None
    bands, loudness, voicing = listen(samples)
    voiced = voiced_frames(loudness, voicing)
    if len(voiced) < FEWEST_VOICED or loudness.max() < FAINTEST:
        return None
    return Vowel(word, speaker[:16], fold_of(speaker), spread_frames(bands, voiced), len(voiced), entry[0], gender)


def listen_to_all():
    wanted = pickle.loads(WANTED.read_bytes())
    jobs = [(entry, wanted[entry[0]]) for entry in pickle.loads(INDEX.read_bytes())]
    with Pool() as pool:
        heard = [tuple(v) for v in pool.imap_unordered(hear, jobs, chunksize=200) if v is not None]
    VOWELS_HEARD.write_bytes(pickle.dumps(heard))
    print(f"{len(heard)} vowels from {len({v[1] for v in heard})} speakers")


def load_spoken_words():
    return [Vowel(*row) for row in pickle.loads(VOWELS_HEARD.read_bytes())]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["choose", "keep", "listen"])
    step = parser.parse_args().step
    {"choose": choose, "keep": lambda: keep(sys.stdin.buffer), "listen": listen_to_all}[step]()


if __name__ == "__main__":
    main()
