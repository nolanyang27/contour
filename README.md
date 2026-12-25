# Contour

**See how you speak.** Contour is an AI pronunciation coach that runs in the browser. Say a word, and it estimates the shape of your mouth from the sound, draws it live inside a 3D head, and tells you what to change to reach the vowel you were aiming for.

**[contour-speech.vercel.app](https://contour-speech.vercel.app)**

![Contour's practice screen, with the head opened to show the tongue](docs/practice.jpg)

It runs on a custom AI model, trained from scratch on simulated mouths, 589,824 of them, and 341,491 recordings of 35,847 people.

| Tested on 522 people it had never heard | Accuracy |
| --- | --- |
| First try, on the 22 pairs of vowels it tells apart best | **97.5%** |
| The same pairs, when it gives a verdict (4 times in 100 it asks to hear the word again) | **98.9%** |
| First try, across all 33 pairs | **96.3%** |

## What it does

- **Practice a word.** 4,540 common words, each set against a rival that differs in its vowel, such as cheese and choose. 1,848 of them come with a recording of a real person, chosen for a clear vowel.
- **Speak freely.** Say anything, and watch your tongue and your vowels as you talk.
- **Explore.** Drag the tongue and lips, hear the sound that shape makes, and see what the network infers from it.

No audio leaves the device. There is no server and no account.

## How it works

Recordings of speech are easy to find. Recordings that also show the inside of the mouth are not. So Contour learns from two sources:

1. **A simulated mouth.** 44 tubes from the larynx to the lips, with the acoustics worked out for 589,824 random shapes. Here the right answer is always known.
2. **Real voices.** 341,491 recordings by 35,847 speakers, where only the word is known, out of 5,084 different ones. Each vowel is tied to a reference shape, rebuilt from the resonances that Hillenbrand et al. measured in American speakers.

Two networks run in the browser. One reads a single moment of sound and moves the tongue live. The other hears the whole vowel, nine moments from start to end, and gives the verdict. Both are plain JavaScript, checked against the Python originals by the tests.

## Results

Every score answers the same question: given a recording and two vowels, how often is the right one picked? Both vowels count equally, so guessing gives 50%. The speakers were never used in training. Choices were made on a separate group, including which 22 pairs count as the best, and the shipped networks were scored on these speakers once. The third row uses a separate copy that never heard those words.

| Test | Accuracy | 95% interval | When it gives a verdict | Asks again |
| --- | --- | --- | --- | --- |
| All 33 pairs of vowels (522 speakers) | 96.3% | 95.8 to 96.8% | 98.4% | 7% |
| The 22 pairs it tells apart best, picked on other speakers (522 speakers) | 97.5% | 97.1 to 97.9% | 98.9% | 4% |
| Words left out of training, 18 pairs (517 speakers) | 91.6% | 90.9 to 92.4% | 95.3% | 14% |
| Words cut from running sentences, 4,061 different ones (1,900 speakers) | 87.2% | 86.7 to 87.8% | 92.3% | 19% |

The first design, which hears a single moment of the vowel, makes three times as many mistakes on the same people. The averages leave out the three pairs among the vowels of "hot", "cup" and "dog", which many Americans say alike. The hardest pairs score lower: "sheep" and "ship" are told apart 91.5% of the time, and "bed" and "bad" 87.3%. Contour covers English vowels, and the tongue it draws is an estimate from sound, not a measurement. [`model/README.md`](model/README.md#results) has the score of every pair, how the versions compare, and how the network copes with noise.

## Run it

```
npm start     # serves web/ on http://localhost:8000
npm test      # needs Node 20 or newer
```

There is no build step. [`model/`](model) holds the simulator, the training and the evaluation, with instructions to reproduce everything above. [`anatomy/`](anatomy) keeps the scripts that built the head, for reference.

| Folder | What is in it |
| --- | --- |
| `web/js/mouth.js`, `sound.js`, `net.js` | the simulator, the analysis of sound, the networks |
| `web/js/head.js`, `particles.js`, `story.js` | the 3D head and the scrolling story |
| `web/js/app.js`, `coach.js`, `library.js` | practice, advice and the word library |
| `tests/` | the browser code against the Python code |

## Sources and credits

- Recordings: [Speech Commands](https://arxiv.org/abs/1804.03209), Pete Warden, 2018, and the [Multilingual Spoken Words Corpus](https://mlcommons.org/datasets/multilingual-spoken-words/), Mazumder et al., 2021, both CC BY 4.0. The clips in `web/voices` come from both, trimmed, leveled and converted.
- Vowel measurements: [Hillenbrand et al., 1995](https://doi.org/10.1121/1.411872)
- Pronunciations: [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict). Word frequencies: [wordfreq](https://github.com/rspeer/wordfreq)
- Head and teeth: [GNM Head](https://github.com/google/GNM) by Google, Apache License 2.0, reshaped (license in `licenses/`)
- [three.js](https://threejs.org), MIT (license in `licenses/`), and the [Geist](https://vercel.com/font) typeface, SIL Open Font License

Built by Nolan Yang for FRONTIER//26. Code under the MIT license.
