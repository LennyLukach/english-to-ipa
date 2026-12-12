# Neural Seq2Seq Model (BiLSTM Encoder + Attention Decoder)

Neural model by Ayan.

## What's here

**Code (`src/`)**

- `model.py`: the neural network. An encoder reads each word's letters forward and backward, and a decoder writes the pronunciation one sound at a time, using attention to pick which letters matter at each step. It has about 4.6M parameters (4,629,802). Technically, it's a 2-layer bidirectional LSTM encoder and a 2-layer LSTM decoder with additive (Bahdanau) attention and input feeding.
- `dataset.py`: reads the splits in `data/processed/`, builds the letter and sound vocabularies, and groups words into batches.
- `train.py`: trains the model and keeps the epoch with the lowest dev PER.
- `inference.py`: loads the trained model and predicts pronunciations in batches.
- `predict.py`: writes the model's pronunciation for every unique word in a split.
- `score.py`: grades those predictions with the shared scorer, `models/espeak/src/evaluate.py`.
- `metrics.py`: a small WER/PER check, used only to pick the best epoch during training.

**Outputs (`outputs/`)**

- `best.pt`: the trained weights (18 MB).
- `config.json`: the settings, vocabularies, and best epoch.
- `train_log.json`: loss and dev scores for each epoch.
- `neural_<split>_metrics.json`: the scores for dev, test, and cmu_test.
- `neural_<split>_timing.json` and `neural_train_timing.json`: how long predicting and training took.

The per-word prediction files are also written to `outputs/`, but they're gitignored. Rerun the commands below to regenerate them.

## How to recreate the numbers

Run everything from the repo root.

**1. Set up the environment**

```
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy rapidfuzz==3.14.6 panphon
```

**2. Train the model (optional)**

The trained weights are already saved in `outputs/best.pt`, so this step can be skipped. Retraining took about 34 minutes on a CPU.

```
python models/neural/src/train.py
```

**3. Predict and score each split**

This takes under a minute for all three splits.

```
for s in dev test cmu_test; do
  python models/neural/src/predict.py --split data/processed/$s.tsv
  python models/neural/src/score.py --split $s
done
```

The scores are written to `outputs/neural_<split>_metrics.json`. The code uses a GPU if one is available, otherwise the CPU. A different device or torch version can change the numbers slightly.

**Settings used**

The defaults in `train.py` (also saved in `outputs/config.json`):

- Embedding and hidden size 256, with 2 encoder layers and 2 decoder layers
- Dropout 0.3, Adam with learning rate 0.001, batch size 128, gradient clipping 1.0, seed 4120
- The learning rate is halved after 2 epochs without dev improvement, and training stops after 5
- Decoding is greedy, so the model takes the most likely phone at each step

## Results

Scores from the best checkpoint (epoch 21 of 25). Lower is better for all three.

| Split | WER (neural / eSpeak) | PER (neural / eSpeak) | Feature distance (neural / eSpeak) |
|---|---|---|---|
| dev | 33.92% / 38.98% | 8.57% / 10.65% | 0.26 / 0.31 |
| test | 35.27% / 40.15% | 8.75% / 10.84% | 0.26 / 0.31 |
| cmu_test | 47.65% / 46.32% | 13.03% / 12.50% | 0.39 / 0.35 |

What the columns mean:

- **WER (word error rate):** the percent of words with at least one wrong sound. A word counts as correct if it matches any of its accepted pronunciations.
- **PER (phone error rate):** the percent of individual sounds that are wrong (added, missing, or swapped), compared with the closest accepted pronunciation.
- **Feature distance:** how far off the wrong sounds are, measured with PanPhon and averaged per sound. A low number means most mistakes are near misses, like one vowel for a similar vowel.

**Takeaways**

- On dev and test, the neural model beats eSpeak by about 5 points of WER and 2 points of PER.
- On cmu_test (CMUdict words that aren't in WikiPron, mostly names), eSpeak is slightly better.
- Both models make the same most common mistake: confusing unstressed vowels (ə vs ɪ, i vs ɪ).

**Speed**

The neural model handles about 3,700 to 5,500 words per second in batches of 256, or about 90 to 200 words per second one word at a time, on a CPU. Training took about 34 minutes. eSpeak runs at about 300 words per second with 8 workers and needs no training.
