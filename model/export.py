"""Writes what the site needs: weights and vowel shapes. Also the fixtures for the tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile
import torch

from frontend import BANDS, DB_PER_LOG_UNIT, level, listen
from hillenbrand import FIRST_USED, VOWELS, load_measurements, load_references, measured_shapes
from mouth import SECTIONS, gaps, response
from network import HIDDEN, OUTPUTS, VOWEL_HIDDEN, hear_words, load_network, load_vowel_nets
from pronunciation import load_cmudict, stressed_vowel, vowel_span
from recordings import (
    MOMENTS, TEST_FOLD, TUNING_FOLD, VOWEL_PART, WORD_VOWELS, Vowel, load_command_vowels,
    spread_frames, voiced_frames,
)
from train_vowels import spans_of

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parent.parent

FIXTURE_WORDS = ["tea", "bad", "choose"]
FIXTURE_MOUTHS = [
    [0.72, 1.0, 0.85, 0.0, 1.2, 0.0, 17.0],
    [0.3, 0.4, 0.88, 1.3, 1.2, 0.0, 14.0],
]
FIXTURE_FREQUENCIES = [300.0, 1000.0, 2500.0, 4000.0]


def rounded(values, digits=4):
    return [round(float(value), digits) for value in values]


def export_weights(nets, path):
    """Every layer in order, weights then biases, as 16-bit integers with one scale for each block.

    Returns the scales.
    """
    blocks, scales = [], []
    for net in nets:
        for layer in net.modules():
            if isinstance(layer, torch.nn.Linear):
                for part in (layer.weight, layer.bias):
                    scale = float(part.detach().abs().max()) / 32767
                    blocks.append((part / scale).round().detach().numpy().astype("<i2").ravel())
                    scales.append(float(f"{scale:.9g}"))
    np.concatenate(blocks).tofile(path)
    return scales


def aim_shapes(nets, vowels):
    """The shape to aim for: the middle reading of the speakers who were heard correctly."""
    words = [vowel.word for vowel in vowels]
    labels = np.array([VOWELS.index(WORD_VOWELS[word]) for word in words])
    shapes, scores = hear_words(nets, vowels, spans_of(words))
    correct = scores.argmax(1).numpy() == labels
    return {
        vowel: rounded(shapes[torch.tensor(correct & (labels == i))].median(0).values)
        for i, vowel in enumerate(VOWELS)
    }


def export_vowels(scales, nets, physics, precision, vowels, path):
    """Reference shape, target shape and spread of each vowel."""
    shapes, labels = measured_shapes(physics, load_measurements())
    shapes = shapes.numpy()
    means = {vowel: shapes[labels == vowel].mean(0) for vowel in VOWELS}
    deviations = np.concatenate([shapes[labels == vowel] - means[vowel] for vowel in VOWELS])
    training = [v for v in vowels if v.fold not in (TUNING_FOLD, TEST_FOLD) and v.word in WORD_VOWELS]
    path.write_text(json.dumps({
        "tongue": {"sizes": [BANDS, HIDDEN, HIDDEN, HIDDEN, 2 * OUTPUTS], "scales": scales[0]},
        "vowel": {
            "sizes": [MOMENTS * BANDS + 1, VOWEL_HIDDEN, VOWEL_HIDDEN, SECTIONS + len(VOWELS)],
            "scales": scales[1],
        },
        "vowels": VOWELS,
        "used": [FIRST_USED, SECTIONS],
        "shapes": {vowel: rounded(means[vowel]) for vowel in VOWELS},
        "aim": aim_shapes(nets, training),
        "usual": rounded(deviations.std(0)),
        "precision": [rounded(row) for row in precision],
    }))


@torch.no_grad()
def export_fixtures(net, nets, folder):
    """Known answers that the browser code is tested against, and the recordings they belong to."""
    frames, heard = [], []
    pronunciations = load_cmudict()
    for word in FIXTURE_WORDS:
        recording, _ = soundfile.read(folder / f"{word}.wav")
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
        voiced = voiced_frames(loudness, voicing)
        whole = Vowel(word, "", 0, spread_frames(listen(recording)[0], voiced), len(voiced), "")
        span = vowel_span(pronunciations[word], *VOWEL_PART)
        shape, scores = hear_words(nets, [whole], [span])
        heard.append({"word": word, "span": rounded(span), "vowel": stressed_vowel(pronunciations[word]),
                      "gap": rounded(shape[0], 5), "says": rounded(scores[0], 5)})

    frequencies = torch.tensor(FIXTURE_FREQUENCIES)
    mouths = []
    for parameters in torch.tensor(FIXTURE_MOUTHS):
        mouth = parameters[None]
        mouths.append({
            "p": parameters.tolist(),
            "gap": gaps(mouth)[0].tolist(),
            "db": (response(mouth, frequencies)[0] * DB_PER_LOG_UNIT).tolist(),
        })
    (folder / "fixtures.json").write_text(json.dumps(
        {"frames": frames, "words": heard, "mouths": mouths, "f": frequencies.tolist()}
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "web" / "data")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "tests" / "fixtures")
    args = parser.parse_args()

    torch.set_num_threads(4)
    final = load_network(DATA / "final.pt")
    physics = load_network(DATA / "physics.pt")
    nets = load_vowel_nets()
    precision = torch.linalg.inv(load_references(DATA / "refs.pt").covariance)

    scales = [
        export_weights([final], args.data / "tongue-net.bin"),
        export_weights(nets, args.data / "vowel-net.bin"),
    ]
    export_vowels(scales, nets, physics, precision, load_command_vowels(), args.data / "vowels.json")
    export_fixtures(final, nets, args.fixtures)


if __name__ == "__main__":
    main()
