# eSpeak NG Baseline (Rule-Based Model)

Added by Ayan. This is our first working model and a shared scoring script that the other models can reuse.

## What's here

- `run_espeak.py` runs eSpeak NG (an existing rule-based pronunciation tool, no training needed) on every word in a split and saves its raw IPA output.
- `evaluate.py` converts eSpeak's output into our 39 phones (using Lenny's `normalize_phones` from `src/prep_data.py`) and scores it against the reference pronunciations.
- `espeak_dev_metrics.json` holds the dev-set scores, and `espeak_dev_predictions.tsv` shows each word's prediction next to its references.

## How to recreate the numbers

Run these from the repo root (the folder with `src/` and `data/`). It takes about a minute.

```
brew install espeak-ng            # Linux: sudo apt-get install espeak-ng
python3 -m venv .venv && source .venv/bin/activate
pip install rapidfuzz==3.14.6 panphon

python espeak_baseline/run_espeak.py --split data/dev.tsv --out espeak_baseline/espeak_raw_dev.tsv
python espeak_baseline/evaluate.py --raw espeak_baseline/espeak_raw_dev.tsv --split data/dev.tsv --repo . --prefix dev
```

To score another model, save its output as `word<TAB>prediction` and run `evaluate.py` on it.

## Dev results (7,828 words, eSpeak NG 1.52.0)

| Metric | Result | What it means |
|---|---|---|
| Word error rate | 40.0% | Share of words where the whole pronunciation is wrong. A word counts as right if it matches any of its accepted pronunciations. |
| Phoneme error rate | 10.9% | Share of individual sounds that are wrong (added, missing, or swapped). Most words are close even when not exactly right. |
| Feature distance | 0.31 per sound | How different the wrong sounds are (using PanPhon). Lower means the mistakes are near misses, like one vowel for a similar vowel. |
| Speed | ~500 to 1,300 words/sec | Depends on the computer. eSpeak needs no training time. |

## What we learned

- Most mistakes are vowels in unstressed syllables, like "i" vs "ɪ" or "ə" vs "ɪ".
- Some "US" WikiPron entries use the British "go" vowel (ə ʊ), so eSpeak gets marked wrong on words it pronounces correctly for US English. We should decide whether to fix this in `prep_data.py` before training Phonetisaurus.
