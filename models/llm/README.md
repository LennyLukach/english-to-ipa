# Zero-shot LLM model

Replaces the n-gram model. A free, open-weights LLM (**Qwen3-8B**) is prompted zero-shot to transcribe each word into our 39 phones. It sees instructions only, with no examples, no training and no fine-tuning. The prompt was fixed before any results were seen.

- One word per prompt: a system prompt (task, the 39-phone inventory, our conventions) and the word as the user message.
- Greedy decoding (temperature 0), max 64 new tokens, Qwen3 thinking turned off.
- The reply's first line is kept and `/ [ ]` are stripped. Then it goes through the same `convert()` → `normalize_phones` step as eSpeak in `evaluate.py`. Phones outside the inventory count as errors.

Prompt: `src/prompts.py` (run `python3 models/llm/src/prompts.py` to print it).

## Running it (Kaggle, free GPU T4 x2)

From the repo root, with a Kaggle CLI ≥ 2.0 logged in (`pip install kaggle six` in the venv):

```bash
sh models/llm/make_kaggle_bundle.sh                      # stage splits + code (the repo is private)
kaggle datasets create -p models/llm/kaggle_dataset       # first time; later: kaggle datasets version -p ... -m "update"
kaggle kernels push -p models/llm --accelerator NvidiaTeslaT4
kaggle kernels status lennylukach/english-to-ipa-zero-shot-llm
kaggle kernels output lennylukach/english-to-ipa-zero-shot-llm -p models/llm/kaggle_out
```

The notebook (`kaggle_run.ipynb`, settings in `kernel-metadata.json`) tries vLLM first. If vLLM won't install or run on the T4s, it falls back to plain `transformers`. It first does a 50-word format check, then runs dev, test and cmu_test. Copy the `outputs/llm_raw_*` files it produces into `models/llm/outputs/`.

## Scoring (locally, same scorer as every model)

```bash
source .venv/bin/activate   # rapidfuzz + panphon
for s in dev test cmu_test; do
  python models/espeak/src/evaluate.py --raw models/llm/outputs/llm_raw_$s.tsv \
    --split data/processed/$s.tsv --repo . --prefix $s --outdir models/llm/outputs --name llm
done
```

This writes `llm_<split>_metrics.json` (committed) and `llm_<split>_predictions.tsv` (gitignored). The raw outputs `llm_raw_<split>.tsv` and the `llm_raw_<split>_timing.json` files are committed because they need a GPU to regenerate.

## Results (Qwen3-8B zero-shot, vLLM 0.35.0, 2x Tesla T4)

| Split | Words | WER | PER micro | PER macro | PanPhon / ref phone | Out-of-inventory output phones |
|---|---:|---|---|---|---|---|
| dev | 7,828 | 91.19% | 94.37% | 90.93% | 5.03 | 6.96% |
| test | 7,829 | 90.75% | 94.68% | 91.11% | 5.04 | 6.13% |
| cmu_test | 90,169 | 90.07% | 75.43% | 75.57% | 3.57 | 6.72% |

eSpeak NG on the same splits: WER 38.98 / 40.15 / 46.32%, PER micro 10.65 / 10.84 / 12.50%.

- **Speed:** ~25 words/s on dev and test, ~28 words/s on cmu_test (inference only; model load ~1–2 min per run). Total GPU inference ~64 min for all three splits. Training time 0.
- **Runaway repetition:** 12.8% of dev and test outputs (7.6% of cmu_test) loop until the 64-token limit (e.g. `papyri → p ə p ə r ɪ ə ɪ ɚ i ə r ɪ ə …`). This drives the insertions (dev: 29,602 insertions, 13,695 substitutions, 9,416 deletions). It's also why PER can exceed 90%: PER counts edits against the reference length, so long outputs push it up.
- **Without the runaway words** (dev): WER 89.9%, PER micro 48.6%. Even its non-looping outputs are mostly wrong.
- **Formatting:** the model often ignores "one phone per space" and glues phones into syllables (`tʃɛk pɔɪnt`, `zɪks`), or uses symbols outside the inventory (`əʊ`, `əɪ`, `ɜr`, `y`). These count as errors.

Details: `writeup/llm_notes.txt`.
