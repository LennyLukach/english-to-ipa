# eSpeak NG Baseline (Rule-Based Model)

Initial baseline and shared scoring script by Ayan; evaluation on all splits and analysis by Lenny.

## What's here

- `src/run_espeak.py` runs eSpeak NG (an existing rule-based pronunciation tool, no training needed) on every word in a split and saves its raw IPA output.
- `src/evaluate.py` converts eSpeak's output into our 39 phones (using `normalize_phones` from `data/prep_data.py`) and scores it against the reference pronunciations. It's the shared scorer for all three models.
- `outputs/` holds the scores (`espeak_<split>_metrics.json`) and timing (`espeak_raw_<split>_timing.json`) for dev, test and cmu_test. The raw eSpeak output and per-word predictions TSVs are written here too but are gitignored (regenerate them with the commands below).
- `writeup/` holds the draft notes for the report.

## How to recreate the numbers

Run these from the repo root. Dev and test take about 30 seconds each, cmu_test about 5 minutes.

```
brew install espeak-ng            # Linux: sudo apt-get install espeak-ng
python3 -m venv .venv && source .venv/bin/activate
pip install rapidfuzz==3.14.6 panphon

for s in dev test cmu_test; do
  python models/espeak/src/run_espeak.py --split data/processed/$s.tsv --out models/espeak/outputs/espeak_raw_$s.tsv
  python models/espeak/src/evaluate.py --raw models/espeak/outputs/espeak_raw_$s.tsv --split data/processed/$s.tsv --repo . --prefix $s
done
```

To score another model, save its output as `word<TAB>prediction` and run `evaluate.py` on it with `--outdir models/<name>/outputs --name <name>` so the results land in that model's folder (see `models/llm/README.md`).

## Results (eSpeak NG 1.52.0)

| Split | WER | PER (micro) | Feature distance per sound |
|---|---|---|---|
| dev | 38.98% | 10.65% | 0.31 |
| test | 40.15% | 10.84% | 0.31 |
| cmu_test | 46.32% | 12.50% | 0.35 |

- **WER**: share of words where the whole pronunciation is wrong. A word counts as right if it matches any of its accepted pronunciations.
- **PER**: share of individual sounds that are wrong (added, missing, or swapped). Most words are close even when not exactly right.
- **Feature distance**: how different the wrong sounds are (using PanPhon). Lower means the mistakes are near misses.
- **Speed**: ~300 words/sec with 8 workers on Lenny's Mac (Ayan's computer got 500 to 1,300; it depends on the machine). No training time.

## What we learned

- Most mistakes are vowels in unstressed syllables, like "i" vs "ɪ" or "ə" vs "ɪ". Consonants are almost always right.
- Some "US" WikiPron entries used the British "go" vowel (ə ʊ). This is now fixed in `data/prep_data.py` (PR #4), which lowered dev WER from 40.0% to 39.0%.

See `writeup/rule_based_notes.txt` for the full breakdown.
