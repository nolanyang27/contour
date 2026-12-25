"""Scores the networks on speakers they never heard and writes the results.

The score is always the same kind: given two vowels and a recording of one of
them, how often is the right one picked? Both vowels count equally, however many
recordings each has, so guessing gives 0.5. Intervals come from drawing the
speakers again a thousand times.

Everything that needed a choice, such as which pairs are reported on their own, was
settled on the tuning speakers. The test speakers are only scored.
"""
import argparse
import json
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile
import torch

import recordings
import spoken_words
from frontend import listen, random_pitch, simulated_bands
from hillenbrand import VOWELS, load_measurements, load_references, vowel_scores
from mouth import RESPONSE_GRID, SECTIONS, gaps, random_mouths, response
from network import VowelNet, hear_words, load_network, load_vowel_nets, read_clips
from pronunciation import load_cmudict, stressed_vowel
from train_vowels import is_unseen, spans_of

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent.parent / "web" / "data" / "results.json"

# Left out of the averages. These three sit close together, and many American
# speakers say two of them alike.
MERGED = {("ah", "uh"), ("ah", "aw"), ("uh", "aw")}

# The site gives a verdict from this lead on, and otherwise asks to hear the word
# again. It is the same rule as CLEAR in web/js/coach.js: log(0.7 / 0.3).
CLEAR_LEAD = 0.8473
LEADING = 0.95  # pairs that reach this on the tuning speakers are also reported on their own

RESAMPLES = 1000
NOISE_LEVELS = [30, 20, 10, 5]  # dB between the speech and the noise
NOISY_RECORDINGS = 3000  # drawn at random from the test
SIMULATED_MOUTHS = 8192
TONGUE_SECTIONS = slice(6, 40)  # without the larynx and the lips


class Test:
    """Scores for a set of recordings, with everything needed to resample its speakers."""

    def __init__(self, vowels, evenly_by_word):
        pronunciations = load_cmudict()
        self.vowels = vowels
        self.words = np.array([vowel.word for vowel in vowels])
        self.names = np.array([VOWELS.index(stressed_vowel(pronunciations[w])) for w in self.words])
        self.speakers = np.unique([vowel.speaker for vowel in vowels], return_inverse=True)[1]
        # where a vowel has only a few words, each counts equally
        self.groups = {}
        for i in set(self.names):
            own = self.names == i
            words = sorted(set(self.words[own])) if evenly_by_word else [None]
            self.groups[i] = [np.flatnonzero(own & ((self.words == w) if w else True)) for w in words]
        rng = np.random.default_rng(0)
        count = self.speakers.max() + 1
        draws = rng.multinomial(count, np.full(count, 1 / count), size=RESAMPLES)
        self.weights = np.concatenate([np.ones((1, count)), draws])  # first the speakers as they are

    def share(self, hits, i):
        """Share of hits among recordings of vowel i. [1 + RESAMPLES]"""
        shares = []
        for group in self.groups[i]:
            count = self.weights.shape[1]
            hit = np.bincount(self.speakers[group], hits[group], count)
            heard = np.bincount(self.speakers[group], minlength=count)
            shares.append((self.weights @ hit) / np.maximum(self.weights @ heard, 1))
        return np.mean(shares, 0)

    def contrasts(self, scores):
        """For each pair of vowels: how often it is told apart, and the same with a clear lead only."""
        out = {}
        for i, j in combinations(sorted(self.groups), 2):
            lead = scores[:, i] - scores[:, j]
            right = (self.share(lead > 0, i) + self.share(lead < 0, j)) / 2
            sure_right = (self.share(lead > CLEAR_LEAD, i) + self.share(lead < -CLEAR_LEAD, j)) / 2
            sure = (self.share(abs(lead) > CLEAR_LEAD, i) + self.share(abs(lead) > CLEAR_LEAD, j)) / 2
            out[VOWELS[i], VOWELS[j]] = right, sure_right / np.maximum(sure, 1e-9), 1 - sure
        return out

    def summary(self, scores, pairs=None):
        """Averages over `pairs`, or over all that count."""
        contrasts = self.contrasts(scores)
        chosen = [pair for pair in contrasts if (pair in pairs if pairs else pair not in MERGED)]
        right, sure_right, unsure = np.mean([contrasts[pair] for pair in chosen], 0)
        return {
            "speakers": int(self.speakers.max() + 1), "recordings": len(self.words), "pairs": len(chosen),
            **with_interval(right), "sure": with_interval(sure_right), "asks_again": rounded(unsure[0]),
        }


def rounded(value):
    return round(float(value), 4)


def with_interval(samples):
    low, high = np.quantile(samples[1:], [0.025, 0.975])
    return {"score": rounded(samples[0]), "low": rounded(low), "high": rounded(high)}


def hear(nets, vowels):
    """Scores of the nine vowels from the networks that hear whole vowels. [recordings, 9]"""
    return hear_words(nets, vowels, spans_of([vowel.word for vowel in vowels]))[1].numpy()


def read_shapes(net, references, vowels):
    """The same from a network that reads one moment at a time: the median shape is compared
    with the reference shapes. It gets the middle of the vowel."""
    precision = torch.linalg.inv(references.covariance)
    frames = np.array([vowel.frames for vowel in vowels])
    middle = recordings.pick_moments(frames, spans_of([vowel.word for vowel in vowels]), (0.1, -0.1))
    return vowel_scores(read_clips(net, middle), references.means, precision).numpy()


def add_noise(samples, decibels, rng):
    """Pink noise, set against the loudness of the word itself."""
    spectrum = np.fft.rfft(rng.standard_normal(len(samples)))
    spectrum /= np.sqrt(np.maximum(np.arange(len(spectrum)), 1))
    noise = np.fft.irfft(spectrum, len(samples))
    frames = samples[:len(samples) // 400 * 400].reshape(-1, 400)
    speech = np.sqrt(np.quantile((frames ** 2).mean(1), 0.9))
    return samples + noise * speech / np.sqrt((noise ** 2).mean()) * 10 ** (-decibels / 20)


def read_in_noise(job):
    vowel, decibels, seed = job
    samples, _ = soundfile.read(recordings.SPEECH_COMMANDS / vowel.word / vowel.file)
    bands, loudness, voicing = listen(add_noise(samples, decibels, np.random.default_rng(seed)))
    voiced = recordings.voiced_frames(loudness, voicing)
    if len(voiced) < recordings.FEWEST_VOICED:
        return None
    return vowel._replace(frames=recordings.spread_frames(bands, voiced), voiced=len(voiced))


def score_in_noise(nets, vowels):
    chosen = np.random.default_rng(0).permutation(len(vowels))[:NOISY_RECORDINGS]
    vowels = [vowels[i] for i in chosen]
    results = []
    with Pool() as pool:
        for decibels in NOISE_LEVELS:
            jobs = [(vowel, decibels, seed) for seed, vowel in enumerate(vowels)]
            heard = [v for v in pool.imap(read_in_noise, jobs, chunksize=64) if v is not None]
            results.append({"decibels": decibels, "unreadable": rounded(1 - len(heard) / len(vowels)),
                            **Test(heard, True).summary(hear(nets, heard))})
    return results


@torch.no_grad()
def simulated_error(net):
    """Mean error on new simulated mouths in mm, and the error of always answering the average."""
    mouths = random_mouths(SIMULATED_MOUTHS)
    bands = simulated_bands(response(mouths, RESPONSE_GRID), random_pitch(mouths))
    true = gaps(mouths)
    read = net(bands)[0][:, :SECTIONS]

    def millimeters(difference):
        return round(float(difference[:, TONGUE_SECTIONS].abs().mean() * 10), 2)

    return millimeters(read - true), millimeters(true - true.mean(0))


def as_table(contrasts):
    """9 x 9 nested list in the order of VOWELS, None on the diagonal."""
    def cell(a, b):
        found = contrasts.get((a, b), contrasts.get((b, a)))
        return None if found is None else rounded(found[0][0])
    return [[cell(a, b) for b in VOWELS] for a in VOWELS]


def main():
    parser = argparse.ArgumentParser(description="Score the networks on held-out speakers.")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--without", type=Path, nargs="*", default=[], metavar="NAME.pt",
                        help="networks trained with a part left out, scored on the same test")
    parser.add_argument("--rehearse", action="store_true",
                        help="score the tuning speakers, to try things out and leave the test speakers alone")
    args = parser.parse_args()
    command_fold = recordings.TUNING_FOLD if args.rehearse else recordings.TEST_FOLD
    spoken_fold = spoken_words.TUNING_FOLD if args.rehearse else spoken_words.TEST_FOLD

    torch.set_num_threads(4)
    torch.manual_seed(5)
    references = load_references(DATA / "refs.pt")
    nets = load_vowel_nets()
    unseen_nets = [load_network(DATA / "vowels_unseen.pt", VowelNet)]
    # final.pt drives the live tongue and has heard the test speakers, so another copy is compared
    moment_net, physics_net = load_network(DATA / "moment.pt"), load_network(DATA / "physics.pt")

    commands = [v for v in recordings.load_command_vowels() if v.word not in recordings.TEST_ONLY_WORDS]
    left = [v for v in recordings.load_command_vowels() if v.word in recordings.TEST_ONLY_WORDS]
    spoken = spoken_words.load_spoken_words()

    def fold(vowels, number):
        return [vowel for vowel in vowels if vowel.fold == number]

    tuning = fold(commands, recordings.TUNING_FOLD)
    leading = [pair for pair, (right, *_) in Test(tuning, True).contrasts(hear(nets, tuning)).items()
               if right[0] >= LEADING and pair not in MERGED]

    tested = fold(commands, command_fold)
    test, scores = Test(tested, True), hear(nets, tested)
    contrasts = test.contrasts(scores)

    sentences = fold(spoken, spoken_fold)
    sentence_test = Test(sentences, False)
    by_gender = {}
    for gender in ("FEMALE", "MALE"):
        group = [vowel for vowel in sentences if vowel.gender == gender]
        by_gender[gender.lower()] = Test(group, False).summary(hear(nets, group))

    new_words = [v for v in fold([*commands, *left], command_fold) if is_unseen(v.word)]
    new_sentences = [v for v in sentences if is_unseen(v.word)]
    trained_on = [
        *[v for v in commands if v.fold not in (recordings.TUNING_FOLD, recordings.TEST_FOLD)],
        *[v for v in spoken if v.fold not in (spoken_words.TUNING_FOLD, spoken_words.TEST_FOLD)],
    ]
    error, baseline_error = simulated_error(load_network(DATA / "final.pt"))

    results = {
        "trained_on": {
            "recordings": len(trained_on), "speakers": len({v.speaker for v in trained_on}),
            "words": len({v.word for v in trained_on}),
        },
        "vowels": VOWELS,
        "all": test.summary(scores),
        "all_with_merged": test.summary(scores, set(contrasts)),
        "leading": {"vowels": leading, **test.summary(scores, set(leading))},
        "contrasts": as_table(contrasts),
        "pairs": [{"a": a, "b": b, **with_interval(right), "sure": rounded(sure[0]), "asks_again": rounded(unsure[0])}
                  for (a, b), (right, sure, unsure) in contrasts.items()],
        "one_moment": test.summary(read_shapes(moment_net, references, tested)),
        "physics_only": test.summary(read_shapes(physics_net, references, tested)),
        "without": {path.stem: test.summary(hear([load_network(path, VowelNet)], tested)) for path in args.without},
        "new_words": Test(new_words, True).summary(hear(unseen_nets, new_words)),
        "noise": score_in_noise(nets, tested),
        "sentences": {
            "words": len({v.word for v in sentences}), **sentence_test.summary(hear(nets, sentences)),
            "one_moment": sentence_test.summary(read_shapes(moment_net, references, sentences)),
            "without": {path.stem: sentence_test.summary(hear([load_network(path, VowelNet)], sentences))
                        for path in args.without},
            "new_words": {"words": len({v.word for v in new_sentences}),
                          **Test(new_sentences, False).summary(hear(unseen_nets, new_sentences))},
            **by_gender,
        },
        "sim_mm": error,
        "sim_guess_mm": baseline_error,
        "hillenbrand": len(load_measurements()),
    }
    args.out.write_text(json.dumps(results, indent=1))

    def line(name, summary):
        print(f"{name}: {summary['score']:.3f} ({summary['low']:.3f} to {summary['high']:.3f}), "
              f"when sure {summary['sure']['score']:.3f}, asks again {summary['asks_again']:.3f}, "
              f"{summary['pairs']} pairs, {summary['speakers']} speakers")

    for name in ("all", "all_with_merged", "leading", "one_moment", "physics_only", "new_words"):
        line(name, results[name])
    for name, summary in results["without"].items():
        line(f"without {name}", summary)
    for summary in results["noise"]:
        line(f"noise at {summary['decibels']} dB", summary)
    line("sentences", results["sentences"])
    for name in ("one_moment", "new_words", "female", "male"):
        line(f"sentences, {name}", results["sentences"][name])
    for name, summary in results["sentences"]["without"].items():
        line(f"sentences, without {name}", summary)
    print(f"simulated mouths: {error} mm, average mouth {baseline_error} mm")


if __name__ == "__main__":
    main()
