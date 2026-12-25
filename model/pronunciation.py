"""Finds the stressed vowel in a word from its entry in the CMU dictionary."""
from pathlib import Path

CMUDICT = Path(__file__).parent / "data" / "cmudict.dict"

VOWEL_PHONES = {
    "IY", "IH", "EH", "AE", "AA", "AH", "UW", "ER", "AO", "UH", "EY", "AY", "OY", "OW", "AW",
}

# CMUdict symbols to the vowel codes used here. Diphthongs are left out because
# the mouth moves during them, so there is no single shape to aim for.
VOWEL_CODES = {
    "IY": "iy", "IH": "ih", "EH": "eh", "AE": "ae", "AA": "ah",
    "AH": "uh", "UW": "uw", "ER": "er", "AO": "aw",
}

# Rough lengths, as a share of a stressed vowel. Only the voiced part of a word
# is measured, so consonants without voicing take up no room.
STRESSED = 1.0
UNSTRESSED = 0.6
FINAL_STRETCH = 1.5  # vowels are drawn out at the end of a word
CONSONANT_LENGTHS = {
    "L": 0.5, "R": 0.5, "W": 0.45, "Y": 0.4,
    "M": 0.5, "N": 0.5, "NG": 0.5,
    "B": 0.3, "D": 0.3, "G": 0.3,
    "V": 0.35, "DH": 0.3, "Z": 0.35, "ZH": 0.35, "JH": 0.3,
}


def load_cmudict(path=CMUDICT):
    """Map each word to its first listed pronunciation, a list such as [K, AE1, T]."""
    words = {}
    with open(path) as file:
        for line in file:
            word, *phones = line.split("#")[0].split()
            words.setdefault(word, phones)
    return words


def syllables(phones):
    return sum(phone[-1].isdigit() for phone in phones)


def stressed_index(phones):
    """Position of the only phone with primary stress, or None."""
    stressed = [i for i, phone in enumerate(phones) if phone.endswith("1")]
    return stressed[0] if len(stressed) == 1 else None


def stressed_vowel(phones):
    """Code of the stressed vowel, or None if it is not one we can show."""
    index = stressed_index(phones)
    return None if index is None else VOWEL_CODES.get(phones[index][:-1])


def voiced_length(phones, index):
    """Estimated length of one phone's voiced part."""
    phone = phones[index].rstrip("012")
    if phone not in VOWEL_PHONES:
        return CONSONANT_LENGTHS.get(phone, 0)
    length = STRESSED if phones[index].endswith("1") else UNSTRESSED
    is_final = index == len(phones) - 1
    return length * FINAL_STRETCH if is_final else length


def vowel_span(phones, start=0.2, end=0.8):
    """Where the stressed vowel sits in the voiced part of a word.

    Returns two fractions, 0 at the first voiced frame and 1 at the last. `start`
    and `end` trim the vowel itself, whose edges blend into the consonants.
    Returns None for words without exactly one primary stress.
    """
    stressed = stressed_index(phones)
    if stressed is None:
        return None
    lengths = [voiced_length(phones, i) for i in range(len(phones))]
    before, vowel, total = sum(lengths[:stressed]), lengths[stressed], sum(lengths)
    return (before + start * vowel) / total, (before + end * vowel) / total
