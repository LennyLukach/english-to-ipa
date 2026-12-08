# english-to-ipa

Given an English word, predict its pronunciation as a sequence of IPA phones.

Grapheme-to-phoneme conversion for US English. Team: Lenny Lukach (data, rule-based, zero-shot LLM), Ayan Chandra (neural).

## Repo layout

```
data/
  prep_data.py      builds the splits from the raw dictionaries
  processed/        the splits every model trains and evaluates on
  raw/              downloaded WikiPron + CMUdict (gitignored, see below)
models/
  espeak/           rule-based model (eSpeak NG) and the shared scorer
  llm/              zero-shot LLM model (Qwen3-8B, run on Kaggle)
    src/            code
    outputs/        metrics, timing, predictions
    writeup/        report notes
checkin_notes/      data-prep notes for the report
```

## Data

Rebuild the splits from scratch (from the repo root):

```bash
mkdir -p data/raw && cd data/raw
curl -LO https://raw.githubusercontent.com/CUNY-CL/wikipron/master/data/scrape/tsv/eng_latn_us_broad.tsv
curl -LO https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict
cd ../..
python3 data/prep_data.py --wikipron data/raw/eng_latn_us_broad.tsv --cmudict data/raw/cmudict.dict --out data/processed/
```

Python 3.9+, standard library only. Seed 4120. Output is deterministic.

### Files in `data/processed/`

| File | Contents |
|---|---|
| `train.tsv` / `dev.tsv` / `test.tsv` | WikiPron, 80/10/10 split **by word** (all pronunciations of a word stay in one split) |
| `cmu_test.tsv` | CMUdict words not in WikiPron: out-of-domain robustness set |
| `graphemes.txt`, `phonemes.txt` | Vocabularies, built from train only |
| `stats.json` | Everything below and more |

Format: `word<TAB>space-separated phones`, one row per pronunciation. A word with 3 pronunciations has 3 rows.

### Conventions (all models must use these)

- **39 phones**, General American, no stress, no length: `a b d dʒ e f h i j k l m n o p s t tʃ u v w z æ ð ŋ ɑ ɔ ə ɚ ɛ ɝ ɡ ɪ ɹ ʃ ʊ ʌ ʒ θ`
- Diphthongs are **two phones**: `a ɪ`, `a ʊ`, `e ɪ`, `o ʊ`, `ɔ ɪ`. Affricates are **one**: `tʃ`, `dʒ`.
- Unstressed r-colored schwa is `ɚ` and stressed is `ɝ`. `ə ɹ` is rewritten to `ɚ`, matching CMUdict.
- Syllabic consonants are schwa + consonant: `l̩` → `ə l`.
- `ɒ` → `ɑ`, `ɜ` → `ɝ`. Before r, `o`/`e` → `ɔ`/`ɛ`.
- British diphthongs in WikiPron's US file are mapped to US: `ə ʊ` → `o ʊ` (go), `ʌ ɪ` → `a ɪ` (my).
- WikiPron pronunciations with phones outside the inventory (`ɾ`, `ʔ`, `x`, nasal vowels, …) are dropped (1,226 rows). If that leaves a word with no pronunciation, the word is dropped too.
- Words: lowercased, letters plus internal `'`/`-` only, ≤ 30 chars.

Mapping your model's output (or eSpeak's) into this inventory? Use `normalize_phones` (`from data.prep_data import normalize_phones`, run from the repo root), so every system goes through the same normalization.

**Stress:** WikiPron's US broad transcriptions contain no stress marks, so the WikiPron splits are stress-free either way. `--keep_stress` only adds stress to `cmu_test.tsv`.

### Evaluation

A word can have several valid pronunciations. A prediction counts as correct (for WER) if it matches **any** reference. PER uses the **closest** reference. Score every model with `models/espeak/src/evaluate.py` (see `models/espeak/README.md`).

## Dataset stats (from `stats.json`)

| | Words | Rows |
|---|---:|---:|
| train | 62,624 | 81,278 |
| dev | 7,828 | 10,032 |
| test | 7,829 | 10,120 |
| cmu_test | 90,169 | 95,341 |

- 22.1% of WikiPron words have more than one pronunciation (mean 1.30, max 24).
- Word length: mean 7.8 chars. Pronunciation length: mean 7.1 phones.
- No phones appear in dev/test that are absent from train.
- CMUdict vs WikiPron: 81.5% of the 34,943 shared words have at least one identical pronunciation. Most remaining disagreements are reduced vowels (`ə`↔`ɪ`) and cot/caught (`ɔ`↔`ɑ`), which are real variation, not formatting problems.
