"""Builds the list of words the site can coach.

A word is offered if its stressed vowel is one of the nine the network knows, if
CMUdict gives it only one reading, and if people use it often enough. Each word
is paired with a rival: the same word with another vowel, such as ship for
sheep, or failing that the best known word with the vowel most like it.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from wordfreq import top_n_list

from evaluate import MERGED
from hillenbrand import VOWELS
from pronunciation import CMUDICT, stressed_index, stressed_vowel, syllables, vowel_span
from recordings import VOWEL_PART

SITE_DATA = Path(__file__).parent.parent / "web" / "data"

OFFERED = 9000  # of the commonest words in English
MOST_SYLLABLES = 3
FEWEST_LETTERS = 3

KEY_WORDS = {
    "iy": "sheep", "ih": "ship", "eh": "bed", "ae": "bad", "ah": "hot",
    "uh": "cup", "uw": "two", "er": "bird", "aw": "dog",
}

# Said with a weak vowel in running speech, or in too many ways across accents.
UNSTEADY = set("""
and the that this than them then was were has had have his him her been because from what want
wanted wants just does can cannot could should would shall will into upon until some such but
our ours your yours their theirs for are mrs etc
""".split())
UNSUITABLE = set("""
sex sexy sexual sexually porn shit shitty bullshit fuck fucking fucked fucker bitch bitches ass
asshole damn dick dicks cock cocks cum cunt pussy tits tit boob boobs slut sluts whore rape raped
rapist nigger nigga fag faggot anal anus penis vagina dildo orgasm masturbation erotic hentai
piss pissed crap bastard hell kill killed killing killer murder murdered suicide nazi nazis
heroin cocaine meth drug drugs terrorist terror terrorism dead death gun guns bomb nude naked
""".split())


def load_pronunciations(path=CMUDICT):
    """Every listed pronunciation of each word made only of letters."""
    words = defaultdict(list)
    with open(path) as file:
        for line in file:
            word, *phones = line.split("#")[0].split()
            word = re.sub(r"\(\d+\)$", "", word)
            if word.isalpha() and word.isascii():
                words[word].append(phones)
    return words


def is_readable(readings):
    """One steady stressed vowel, whichever reading a speaker picks, and no r to color it."""
    vowels = {stressed_vowel(phones) for phones in readings}
    if len(vowels) != 1 or None in vowels:
        return False
    phones = readings[0]
    following = phones[stressed_index(phones) + 1:]
    return syllables(phones) <= MOST_SYLLABLES and following[:1] != ["R"] and following[:1] != ["NG"]


def frame_of(phones):
    """The word with its stressed vowel left blank. Words that share it are minimal pairs."""
    index = stressed_index(phones)
    return tuple("_" if i == index else phone.rstrip("012") for i, phone in enumerate(phones))


def load_contrasts(path):
    """How often each pair of vowels was told apart, without those that many speakers say alike."""
    results = json.loads(path.read_text())
    return {
        (a, b): results["contrasts"][i][j]
        for i, a in enumerate(results["vowels"]) for j, b in enumerate(results["vowels"])
        if a != b and (a, b) not in MERGED and (b, a) not in MERGED
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=SITE_DATA / "results.json")
    parser.add_argument("--out", type=Path, default=SITE_DATA / "words.txt")
    args = parser.parse_args()

    readings = load_pronunciations()
    contrasts = load_contrasts(args.results)
    ranked = {vowel: sorted(
        (other for other in VOWELS if (vowel, other) in contrasts),
        key=lambda other: contrasts[vowel, other],
    ) for vowel in VOWELS}

    common = [
        word for word in top_n_list("en", OFFERED)
        if word in readings and len(word) >= FEWEST_LETTERS
        and word not in UNSTEADY | UNSUITABLE and is_readable(readings[word])
    ]
    common += [word for word in KEY_WORDS.values() if word not in common]
    siblings = defaultdict(dict)
    for word in common:
        phones = readings[word][0]
        siblings[frame_of(phones)].setdefault(stressed_vowel(phones), word)

    lines, pairs, counts = [], 0, defaultdict(int)
    for word in common:
        phones = readings[word][0]
        vowel = stressed_vowel(phones)
        family = siblings[frame_of(phones)]
        rival = next((family[other] for other in ranked[vowel] if other in family), None)
        pairs += rival is not None
        rival = rival or KEY_WORDS[ranked[vowel][0]]
        start, end = vowel_span(phones, *VOWEL_PART)
        rival_vowel = stressed_vowel(readings[rival][0])
        lines.append(f"{word} {vowel} {start * 100:.0f} {end * 100:.0f} {rival} {rival_vowel}")
        counts[vowel] += 1
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} words, {pairs} with a minimal pair, {dict(counts)}")


if __name__ == "__main__":
    main()
