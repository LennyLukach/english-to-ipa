# Neural Seq2Seq Model (BiLSTM Encoder + Attention Decoder)

Neural model by Ayan.

## What's here

- `src/model.py` is the model: a 2-layer bidirectional LSTM encoder over character embeddings, a bridge that initializes the decoder, and a 2-layer LSTM decoder with additive (Bahdanau) attention and input feeding. About 4.6M parameters (4,629,802).
- `src/dataset.py` reads the splits in `data/processed/`, builds the character and phone vocabularies and batches the data. `src/inference.py` loads a trained model and runs batched decoding.
- `src/train.py` trains with cross-entropy and teacher forcing and keeps the epoch with the lowest dev PER.
- `src/predict.py` writes the model's pronunciation for every unique word in a split, and `src/score.py` scores it with the shared scorer `models/espeak/src/evaluate.py`. `src/metrics.py` is a small WER/PER used only to pick the best epoch during training.
- `outputs/` holds the trained weights (`best.pt`, 18 MB), `config.json` (hyper-parameters, vocabularies, best epoch), `train_log.json` (per-epoch loss and dev scores), and the scores (`neural_<split>_metrics.json`) and timing (`neural_<split>_timing.json`, `neural_train_timing.json`) for dev, test and cmu_test. The per-word predictions TSVs are written here too but are gitignored (regenerate them with the commands below).

## How to recreate the numbers

Run these from the repo root. Training took about 34 minutes on CPU (8 threads); predicting and scoring all three splits takes under a minute. The device is picked automatically (cuda, then mps, then cpu). A different device or torch version can give slightly different numbers.

```
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy rapidfuzz==3.14.6 panphon

python models/neural/src/train.py

for s in dev test cmu_test; do
  python models/neural/src/predict.py --split data/processed/$s.tsv
  python models/neural/src/score.py --split $s
done
```

`outputs/best.pt` is not gitignored, so the predict and score steps can be run from the saved weights without retraining.

Hyper-parameters (defaults in `train.py`, saved in `outputs/config.json`): embedding 256, hidden 256, 2 encoder and 2 decoder layers, dropout 0.3, Adam with lr 1e-3, batch size 128, gradient clipping 1.0, teacher forcing 1.0, seed 4120. ReduceLROnPlateau halves the learning rate after 2 epochs without dev PER improvement, and training stops early after 5 such epochs. Decoding is greedy; beam search (beam 5) gave no gain on dev.

## Results (greedy decoding, best epoch 21 of 25)

| Split | Model | WER | PER (micro) | Feature distance per sound |
|---|---|---|---|---|
| dev | neural | 33.92% | 8.57% | 0.26 |
| dev | eSpeak | 38.98% | 10.65% | 0.31 |
| test | neural | 35.27% | 8.75% | 0.26 |
| test | eSpeak | 40.15% | 10.84% | 0.31 |
| cmu_test | neural | 47.65% | 13.03% | 0.39 |
| cmu_test | eSpeak | 46.32% | 12.50% | 0.35 |

- **WER**: share of words where the whole pronunciation is wrong. A word counts as right if it matches any of its accepted pronunciations.
- **PER**: share of individual sounds that are wrong (added, missing, or swapped), measured against the closest accepted pronunciation.
- **Feature distance**: how different the wrong sounds are (using PanPhon), per reference sound. Lower means the mistakes are near misses.
- **Speed**: about 3,700 to 5,500 words/sec in batches of 256, and about 90 to 200 words/sec one word at a time (CPU, 8 threads), plus 34 minutes of training. eSpeak runs at about 300 words/sec with 8 workers and needs no training.

On dev and test the neural model is better than eSpeak by about 5 points of WER and 2 points of PER. On cmu_test (CMUdict words not in WikiPron, mostly names) eSpeak is slightly better. The most common neural mistakes on dev are the same unstressed-vowel confusions as eSpeak (ə vs ɪ, i vs ɪ).
