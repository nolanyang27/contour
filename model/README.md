# Model

This folder trains the network behind the site: 48 bands of sound in, the shape of the mouth out. It runs on a CPU. Times are for four cores.

## Data

Needs Python 3.13. Run `pip install -r requirements.txt`, then put these in `data/`:

| What | Where it goes |
| --- | --- |
| [Speech Commands v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) (2.3 GB), unpacked | `data/speech_commands/` |
| `hillenbrand-vowel-formatted.csv` from [julian3rd/hillenbrand-vowel-clustering](https://github.com/julian3rd/hillenbrand-vowel-clustering) | `data/` |
| [CMUdict](https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict) | `data/cmudict.dict` |

## Run

Set this first. numpy only multiplies small matrices here, and its own threads make `recordings.py` and `export.py` several times slower.

```
export OPENBLAS_NUM_THREADS=1
```

Simulate 589,824 mouths, about 4 minutes:

```
for seed in 1 2 3 4; do python simulate.py --seed $seed --batches 36 & done; wait
for seed in 5 6 7; do python simulate.py --seed $seed --batches 48 & done; wait
```

Then, in this order:

| Command | Reads | Writes | Time |
| --- | --- | --- | --- |
| `python recordings.py` | Speech Commands | `frames.pkl`, `held_out_voices.pkl` | 3 min |
| `python train_physics.py` | simulated mouths | `physics.pt` | 2.5 min |
| `python train_voices.py` | all of the above, Hillenbrand | `final.pt`, `refs.pt` | 2 min |
| `python train_voices.py --hold-out tree sheila yes happy on off learn one --out data/heldout_words.pt` | the same | `heldout_words.pt`, `refs.pt` | 2 min |
| `python evaluate.py` | the networks, both caches, CMUdict, Hillenbrand | `../web/data/results.json` | 10 s |
| `python export.py` | the networks, Speech Commands, CMUdict, Hillenbrand | `../web/data`, `../web/samples`, `../tests/fixtures.json` | 15 s |

`mouth.py` is the simulator, `frontend.py` turns sound into bands, `network.py` is the network, `hillenbrand.py` gives the reference shape of each vowel, and `pronunciation.py` finds the stressed vowel in a word.

## Reading the results

- One speaker in five is never trained on. All scores on recordings come from those 486 people.
- `heldout_words.pt` also never heard the eight words listed above, nor "left". It exists only to test new words. The site uses `final.pt`.
- Nobody's tongue was measured. The recordings say which vowel was spoken, and the shape for it comes from the simulator and Hillenbrand's measurements. The scores show that vowels are told apart, not that the drawn shape is right.
- The contrast averages leave out the three contrasts among the vowels of "stop", "up" and "dog", which score 0.60, 0.70 and 0.74. With them the averages drop from 0.888 to 0.871 on known words and from 0.826 to 0.794 on new ones. The full table is in `results.json`.
- The word pairs use spans set by hand for each word. The contrast table uses the automatic rule in `pronunciation.py`.
- The average contrast scores use the middle 60% of each vowel, a setting compared with four others on these same speakers. All five gave averages within 0.006 of each other.
- The sample clips were picked because the network reads them clearly. They are not typical recordings.

Retraining gives nearly the same weights, not identical ones. A second run changed no score on two words by more than 0.004.
