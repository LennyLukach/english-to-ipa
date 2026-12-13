# english-to-ipa

Grapheme-to-phoneme conversion for US English.

Given an English word, predict its pronunciation as a sequence of IPA phones. For example, `cat` becomes `k æ t`.

**Team:** Ayan Chandra and Lenny Lukach.

**Team change:** Our third team member, Marselis Singh took a leave of absence before starting his part, a Phonetisaurus n-gram model. With the professor's approval, we replaced it with a simpler zero-shot LLM method.

We compare three models:

1. **eSpeak NG**: an existing rule-based tool.
2. **Neural**: a model we trained that reads a word letter by letter and writes out its sounds.
3. **LLM**: Qwen3-8B, asked for each pronunciation with no training or examples.

All three are graded by the same script, `models/espeak/src/evaluate.py`.

## How to run it

Run every command from the main folder of the repo. The data, the trained neural model, and the LLM's answers are already in the repo, so you don't need to download data or train anything. Everything runs on a normal laptop CPU in about 10 minutes.

**Step 1: Set up.** Use Python 3.9 to 3.12. On Python 3.13, `panphon` may fail to install.

```bash
git clone https://github.com/LennyLukach/english-to-ipa.git
cd english-to-ipa
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install espeak-ng            # on Linux: sudo apt-get install espeak-ng
```

**Step 2: eSpeak** This runs and grades eSpeak on every word.

```bash
for s in dev test cmu_test; do
  python models/espeak/src/run_espeak.py --split data/processed/$s.tsv --out models/espeak/outputs/espeak_raw_$s.tsv
  python models/espeak/src/evaluate.py --raw models/espeak/outputs/espeak_raw_$s.tsv --split data/processed/$s.tsv --repo . --prefix $s
done
```

**Step 3: Neural model** This uses the saved model in `models/neural/outputs/best.pt` to predict every word, then grades it.

```bash
for s in dev test cmu_test; do
  python models/neural/src/predict.py --split data/processed/$s.tsv
  python models/neural/src/score.py --split $s
done
```

**Step 4: LLM** This grades the LLM answers saved in `models/llm/outputs/`.

```bash
for s in dev test cmu_test; do
  python models/espeak/src/evaluate.py --raw models/llm/outputs/llm_raw_$s.tsv \
    --split data/processed/$s.tsv --repo . --prefix $s --outdir models/llm/outputs --name llm
done
```

Each step prints its scores and saves them to `models/<model>/outputs/<model>_<split>_metrics.json`. They should match the table below. Speeds will differ on your machine.

## Results

Lower is better for every score.

| Split | Model | WER | PER | Feature distance |
|---|---|---:|---:|---:|
| dev | eSpeak NG | 38.98% | 10.65% | 0.31 |
| dev | Neural | 33.92% | 8.57% | 0.26 |
| dev | LLM | 91.19% | 94.37% | 5.03 |
| test | eSpeak NG | 40.15% | 10.84% | 0.31 |
| test | Neural | 35.27% | 8.75% | 0.26 |
| test | LLM | 90.75% | 94.68% | 5.04 |
| cmu_test | eSpeak NG | 46.32% | 12.50% | 0.35 |
| cmu_test | Neural | 47.65% | 13.03% | 0.39 |
| cmu_test | LLM | 90.07% | 75.43% | 3.57 |

What the scores mean:

- **WER (word error rate):** the percent of words with at least one wrong sound. A word counts as right if it matches any of its accepted pronunciations.
- **PER (phone error rate):** the percent of sounds that are wrong (added, missing, or swapped), compared with the closest accepted pronunciation.
- **Feature distance:** how far off the wrong sounds are, using PanPhon. A small number means the mistakes are close, like one vowel swapped for a similar vowel.

Speed:

- eSpeak NG: about 300 words per second using 8 processes, or about 110 one word at a time, on a MacBook Pro CPU.
- Neural: about 4,500 to 13,900 words per second in batches, or 128 to 165 one word at a time, on a MacBook Pro GPU. Training took about 34 minutes.
- LLM: about 25 to 28 words per second on two Tesla T4 GPUs on Kaggle. No training.

## Rerunning the slow parts (optional)

- **Retrain the neural model** (about 34 minutes): `python models/neural/src/train.py --out_dir models/neural/new_run`. Using a new folder keeps the saved model safe. See `models/neural/README.md`.
- **Rerun the LLM:** this needs a GPU and Kaggle. The steps are in `models/llm/README.md` and the extra packages are in `requirements-llm.txt`.
- **Rebuild the data:** see the Data section below.

## What's in the repo

```
data/
  prep_data.py        builds the data splits from the raw dictionaries
  processed/          the data splits every model uses
models/
  espeak/             eSpeak model and the shared grading script
  neural/             neural model (saved model in outputs/best.pt)
  llm/                LLM model (run on Kaggle)
  each model has:
    src/              code
    outputs/          scores, timing, and predictions
requirements.txt      packages needed to run steps 1 to 4
requirements-llm.txt  extra packages, only for rerunning the LLM
```

## Data

We use two pronunciation dictionaries:

- **WikiPron** (US English): split by word into train (80%), dev (10%), and test (10%). Every pronunciation of a word stays in the same split.
- **CMUdict**: we keep only words that are not in WikiPron. This is `cmu_test`, a harder test set made up mostly of names and rare words.

| Split | Words | Pronunciations |
|---|---:|---:|
| train | 62,624 | 81,278 |
| dev | 7,828 | 10,032 |
| test | 7,829 | 10,120 |
| cmu_test | 90,169 | 95,341 |

Each file has one pronunciation per line, in the form `word<TAB>sounds separated by spaces`. 22.1% of WikiPron words have more than one accepted pronunciation.

To rebuild the splits from scratch:

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://raw.githubusercontent.com/CUNY-CL/wikipron/master/data/scrape/tsv/eng_latn_us_broad.tsv
curl -LO https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict
cd ../..
python3 data/prep_data.py --wikipron data/raw/eng_latn_us_broad.tsv --cmudict data/raw/cmudict.dict --out data/processed/
```

### How sounds are written

All models use the same set of 39 American English sounds, with no stress marks:

`a b d dʒ e f h i j k l m n o p s t tʃ u v w z æ ð ŋ ɑ ɔ ə ɚ ɛ ɝ ɡ ɪ ɹ ʃ ʊ ʌ ʒ θ`

- Two-part vowels are written as two sounds, for example `a ɪ` in "my" and `o ʊ` in "go".
- `tʃ` (as in "church") and `dʒ` (as in "judge") count as one sound.
- A few British-style vowels in WikiPron are changed to the American version. Pronunciations with sounds outside this list are dropped (1,226 of them).
- Every model's output goes through the same cleanup function, `normalize_phones` in `data/prep_data.py`, so they are all graded the same way.
