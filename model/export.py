"""Writes what the site needs: weights, vowel shapes, sample clips, test fixtures."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile
import torch

from frontend import BANDS, DB_PER_LOG_UNIT, SAMPLE_RATE, level, listen
from hillenbrand import (
    FIRST_USED, VOWELS, load_measurements, load_references, measured_shapes, vowel_scores,
)
from mouth import SECTIONS, gaps, response
from network import HIDDEN, OUTPUTS, load_network, read_clips
from pronunciation import load_cmudict, vowel_span
from recordings import (
    DEFAULT_SPAN, HELD_OUT_FOLD, SPEECH_COMMANDS, TRAINING_SPANS, WORD_VOWELS, load_clips,
    pick_frames, speaker_of, voiced_frames,
)

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parent.parent

SAMPLE_WORDS = [
    "three", "six", "bed", "cat", "bird", "up", "two", "dog", "stop", "yes", "happy", "learn",
]
FEWEST_FRAMES = 16
# Lead over the runner-up, in log likelihood. The second is for words that no
# speaker says clearly enough for the first.
CLEAR_MARGINS = [2, 1]
CLIPPED = 0.98

FIXTURE_WORDS = ["three", "cat", "up"]
FIXTURE_MOUTHS = [
    [0.72, 1.0, 0.85, 0.0, 1.2, 0.0, 17.0],
    [0.3, 0.4, 0.88, 1.3, 1.2, 0.0, 14.0],
]
FIXTURE_FREQUENCIES = [300.0, 1000.0, 2500.0, 4000.0]


def rounded(values, digits=4):
    return [round(float(value), digits) for value in values]


def export_weights(net, path):
    """All layers in order, each as weights then biases, in little-endian float32."""
    layers = [layer for layer in [*net.b, net.o] if isinstance(layer, torch.nn.Linear)]
    parts = [part.detach().numpy().ravel() for layer in layers for part in (layer.weight, layer.bias)]
    np.concatenate(parts).astype("<f4").tofile(path)


def aim_shapes(net, references, precision, clips):
    """The shape to aim for: the middle reading of the speakers who were read correctly."""
    labels = np.array([VOWELS.index(WORD_VOWELS[clip.word]) for clip in clips])
    shapes = read_clips(net, np.array([clip.bands for clip in clips]))
    nearest = vowel_scores(shapes, references.means, precision).argmax(1).numpy()
    correct = nearest == labels
    return {
        vowel: rounded(shapes[torch.tensor(correct & (labels == i))].median(0).values)
        for i, vowel in enumerate(VOWELS)
    }


def export_vowels(final, physics, references, precision, clips, path):
    """Reference shape, target shape and spread of each vowel."""
    shapes, labels = measured_shapes(physics, load_measurements())
    shapes = shapes.numpy()
    means = {vowel: shapes[labels == vowel].mean(0) for vowel in VOWELS}
    deviations = np.concatenate([shapes[labels == vowel] - means[vowel] for vowel in VOWELS])
    training = [clip for clip in clips if clip.fold != HELD_OUT_FOLD]
    path.write_text(json.dumps({
        "sizes": [BANDS, HIDDEN, HIDDEN, HIDDEN, 2 * OUTPUTS],
        "used": [FIRST_USED, SECTIONS],
        "shapes": {vowel: rounded(means[vowel]) for vowel in VOWELS},
        "aim": aim_shapes(final, references, precision, training),
        "usual": rounded(deviations.std(0)),
        "precision": [rounded(row) for row in precision],
    }))


def first_recordings(word, clips):
    """One file per held-out speaker, in order of speaker id."""
    speakers = {clip.speaker for clip in clips if clip.word == word and clip.fold == HELD_OUT_FOLD}
    files = {}
    for path in sorted((SPEECH_COMMANDS / word).glob("*.wav")):
        files.setdefault(speaker_of(path), path)
    return [files[speaker] for speaker in sorted(speakers)]


def rate_recording(path, vowel, spans, net, references, precision):
    """How clearly the vowel reads and how clean the recording is.

    The lead is the smallest over `spans`, so a clip has to read clearly wherever
    the vowel is cut. Cleanness compares loud frames with quiet ones. Returns
    None for recordings that are cut short, clipped or barely voiced.
    """
    samples, _ = soundfile.read(path)
    if len(samples) != SAMPLE_RATE or np.abs(samples).max() > CLIPPED:
        return None
    bands, loudness, voicing = listen(samples)
    voiced = voiced_frames(loudness, voicing)
    if len(voiced) < FEWEST_FRAMES:
        return None

    cuts = np.array([bands[voiced[pick_frames(len(voiced), span)]] for span in spans])
    scores = vowel_scores(read_clips(net, cuts), references.means, precision)
    own = scores[:, VOWELS.index(vowel)]
    rivals = scores[:, [i for i, other in enumerate(VOWELS) if other != vowel]]
    lead = float((own - rivals.max(1).values).min())
    cleanness = float(np.quantile(loudness, 0.95) / (np.quantile(loudness, 0.1) + 1e-4))
    return lead, cleanness


def choose_recording(ratings):
    """The cleanest recording among those that read clearly."""
    for margin in CLEAR_MARGINS:
        clear = {path: cleanness for path, (lead, cleanness) in ratings.items() if lead >= margin}
        if clear:
            return max(clear, key=clear.get), margin, len(clear)
    raise ValueError("no recording reads clearly")


def export_samples(net, references, precision, clips, folder):
    """One recording of each sample word, from speakers held out of training."""
    pronunciations = load_cmudict()
    samples = {}
    for word in SAMPLE_WORDS:
        vowel, span = WORD_VOWELS[word], vowel_span(pronunciations[word])
        spans = [span, TRAINING_SPANS.get(word, DEFAULT_SPAN)]
        ratings = {}
        for path in first_recordings(word, clips):
            rating = rate_recording(path, vowel, spans, net, references, precision)
            if rating is not None:
                ratings[path] = rating
        chosen, margin, count = choose_recording(ratings)
        print(f"{word}: {chosen.name}, cleanest of {count} with a lead of {margin}, from {len(ratings)}")

        copy = folder / f"{word}.wav"
        shutil.copyfile(chosen, copy)
        samples.setdefault(vowel, []).append({"word": word, "file": copy.name, "span": rounded(span)})
    (folder / "samples.json").write_text(json.dumps(samples))


@torch.no_grad()
def export_fixtures(net, samples, path):
    """Known answers that the browser code is tested against."""
    frames = []
    for word in FIXTURE_WORDS:
        recording, _ = soundfile.read(samples / f"{word}.wav")
        bands, loudness, voicing = listen(recording)
        bands = level(torch.tensor(bands))
        loudest = int(loudness.argmax())
        gap = net(bands[loudest:loudest + 1])[0][0, :SECTIONS]
        frames.append({
            "word": word,
            "frame": loudest,
            "bands": bands[loudest].numpy().round(5).tolist(),
            "loudness": float(loudness[loudest]),
            "voicing": float(voicing[loudest]),
            "gap": rounded(gap, 5),
        })

    frequencies = torch.tensor(FIXTURE_FREQUENCIES)
    mouths = []
    for parameters in torch.tensor(FIXTURE_MOUTHS):
        mouth = parameters[None]
        mouths.append({
            "p": parameters.tolist(),
            "gap": gaps(mouth)[0].tolist(),
            "db": (response(mouth, frequencies)[0] * DB_PER_LOG_UNIT).tolist(),
        })
    path.write_text(json.dumps({"frames": frames, "mouths": mouths, "f": frequencies.tolist()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", type=Path, default=ROOT / "web", help="holds data/ and samples/")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "tests" / "fixtures.json")
    args = parser.parse_args()

    torch.set_num_threads(4)
    final = load_network(DATA / "final.pt")
    physics = load_network(DATA / "physics.pt")
    references = load_references(DATA / "refs.pt")
    precision = torch.linalg.inv(references.covariance)
    clips = load_clips()

    export_weights(final, args.web / "data" / "tongue-net.bin")
    export_vowels(final, physics, references, precision, clips, args.web / "data" / "vowels.json")
    export_samples(final, references, precision, clips, args.web / "samples")
    export_fixtures(final, args.web / "samples", args.fixtures)


if __name__ == "__main__":
    main()
