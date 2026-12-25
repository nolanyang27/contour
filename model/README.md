# Model

This folder trains the two networks behind the site and scores them. Everything runs on a CPU. Times are for four cores.

- `TongueNet` reads the shape of the mouth from one moment of sound. It moves the tongue live.
- `VowelNet` hears a whole vowel and says which of the nine it was. It gives the verdict on a word. Three copies, trained from different seeds, vote.

## Data

Needs Python 3.13 and ffmpeg. Run `pip install -r requirements.txt`, then put these in `data/`:

| What | Where it goes |
| --- | --- |
| [Speech Commands v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) (2.3 GB), unpacked | `data/speech_commands/` |
| [Splits of the Multilingual Spoken Words Corpus](https://storage.googleapis.com/public-datasets-mswc/splits/en.tar.gz) | `data/en_splits.csv` |
| `hillenbrand-vowel-formatted.csv` from [julian3rd/hillenbrand-vowel-clustering](https://github.com/julian3rd/hillenbrand-vowel-clustering) | `data/` |
| [CMUdict](https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict) | `data/cmudict.dict` |

## Run

Set this first. numpy only multiplies small matrices here, and its own threads make reading the recordings several times slower.

```
export OPENBLAS_NUM_THREADS=1
```

Simulate 589,824 mouths, about 4 minutes:

```
for seed in 1 2 3 4; do python simulate.py --seed $seed --batches 36 & done; wait
for seed in 5 6 7; do python simulate.py --seed $seed --batches 48 & done; wait
```

Then, in this order:

| Command | Writes | Time |
| --- | --- | --- |
| `python recordings.py` | `frames.pkl`, `command_vowels.pkl` | 5 min |
| `python spoken_words.py choose` | the list of clips to keep | 2 min |
| `curl -s https://storage.googleapis.com/public-datasets-mswc/audio/en.tar.gz \| python spoken_words.py keep` | the clips; stop it when there are enough | up to 1 h |
| `python spoken_words.py listen` | `spoken_vowels.pkl` | 10 min |
| `python train_physics.py` | `physics.pt` | 3 min |
| `python train_voices.py` | `final.pt`, `refs.pt` | 2 min |
| `for s in 0 1 2; do python train_vowels.py --seed $s --out data/vowels_$s.pt; done` | the three voters | 5 min each |
| `python train_voices.py --hold-out-test --out data/moment.pt` | the same without the test speakers, for comparison | 2 min |
| `python train_vowels.py --hold-out-words --out data/vowels_unseen.pt` | a copy that never heard some words | 5 min |
| `python evaluate.py` | `../web/data/results.json` | 3 min |
| `python library.py` | `../web/data/words.txt` | 10 s |
| `python voices.py` | `../web/voices` | 3 min |
| `python export.py` | the weights and shapes in `../web/data`, and the fixtures for the tests | 1 min |

`mouth.py` is the simulator, `frontend.py` turns sound into bands, `hillenbrand.py` gives the reference shape of each vowel, and `pronunciation.py` finds the stressed vowel in a word.

## How the speakers are split

| | Training | Tuning | Test |
| --- | --- | --- | --- |
| Speech Commands, by speaker, in five folds | 1, 2, 4 | 0 | 3 |
| Spoken Words, by speaker, in twenty folds | 2 to 19 | 1 | 0 |

Every choice behind the scores was made on the tuning speakers: the size of the network, how recordings are varied, the number of readings, and which pairs of vowels count as the best. `evaluate.py --rehearse` scores those speakers. The shipped networks were scored on the test speakers once, when they were final. The two copies that exist only for comparison, `moment.pt` and `vowels_unseen.pt`, were scored right after.

`final.pt`, which moves the tongue live, was trained on every fold but 0, so it has heard the test speakers. The comparison below uses `moment.pt` instead, the same network trained without them.

## Results

What each part adds, on the same speakers:

| Version | Single words | Words cut from sentences |
| --- | --- | --- |
| Physics only, one moment | 74.5% |  |
| One moment, real voices | 88.3% | 77.1% |
| **Whole vowel, everything, as shipped** | 96.3% | 87.2% |

With background noise added to 3,000 of the single words:

| Speech above noise | Accuracy | When it gives a verdict | Asks again |
| --- | --- | --- | --- |
| 30 dB | 95.7% | 98.0% | 7% |
| 20 dB | 95.5% | 98.0% | 8% |
| 10 dB | 92.5% | 97.0% | 15% |
| 5 dB | 90.0% | 95.9% | 21% |

And every pair of vowels, by the word that stands for it:

| | sheep | ship | bed | bad | hot | cup | two | bird |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ship | 91 |  |  |  |  |  |  |  |
| bed | 96 | 94 |  |  |  |  |  |  |
| bad | 97 | 94 | 87 |  |  |  |  |  |
| hot | 99 | 99 | 97 | 95 |  |  |  |  |
| cup | 99 | 99 | 97 | 95 | 87 |  |  |  |
| two | 96 | 96 | 97 | 97 | 99 | 99 |  |  |
| bird | 97 | 96 | 92 | 92 | 97 | 96 | 98 |  |
| dog | 99 | 98 | 97 | 96 | 79 | 88 | 98 | 96 |

The averages leave out the three pairs among the vowels of "hot", "cup" and "dog", which many Americans say alike. With them the average is 95.3%.

### Reading them

- Nobody's tongue was measured. The recordings say which vowel was spoken, and the shape for it comes from the simulator and Hillenbrand's measurements. The scores show that vowels are told apart, not that the drawn shape is right.
- The words cut from sentences are much shorter and less clear than words said alone, and score lower.
- `vowels_unseen.pt` never heard thirteen of the Speech Commands words, nor one word in ten of the other corpus. It exists only to test new words.
- The intervals come from drawing the test speakers again a thousand times. They don't cover the chance that another training run comes out a little differently.
