"""Run eSpeak NG (en-us) on every unique word of a split, one process per word (batch -f mode
merges lines into sentences and breaks 1:1 alignment), and save raw IPA output.
Usage (from the repo root):
  python models/espeak/src/run_espeak.py --split data/processed/dev.tsv --out models/espeak/outputs/espeak_raw_dev.tsv
"""

import argparse, json, platform, subprocess, time
from concurrent.futures import ThreadPoolExecutor


def espeak(word):
    r = subprocess.run(
        ["espeak-ng", "-v", "en-us", "-q", "--ipa", "--sep=_", word],
        capture_output=True,
        text=True,
        check=True,
    )
    return " ".join(
        r.stdout.split()
    )  # multi-line/space output kept but whitespace-normalized


ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seq_sample", type=int, default=500)
a = ap.parse_args()
words = list(
    dict.fromkeys(
        l.split("\t")[0] for l in open(a.split, encoding="utf-8") if l.strip()
    )
)
t0 = time.perf_counter()
with ThreadPoolExecutor(a.workers) as ex:
    outs = list(ex.map(espeak, words))
par = time.perf_counter() - t0
t0 = time.perf_counter()
for w in words[: a.seq_sample]:
    espeak(w)
seq = time.perf_counter() - t0
assert len(outs) == len(words)
with open(a.out, "w", encoding="utf-8") as f:
    for w, o in zip(words, outs):
        f.write(f"{w}\t{o}\n")
ver = subprocess.run(
    ["espeak-ng", "--version"], capture_output=True, text=True
).stdout.strip()
timing = {
    "espeak_version": ver,
    "n_words": len(words),
    "workers": a.workers,
    "parallel_wall_s": round(par, 2),
    "parallel_words_per_s": round(len(words) / par, 1),
    "sequential_sample_words": a.seq_sample,
    "sequential_wall_s": round(seq, 2),
    "sequential_words_per_s": round(a.seq_sample / seq, 1),
}
json.dump(timing, open(a.out.replace(".tsv", "_timing.json"), "w"), indent=2)
print(json.dumps(timing, indent=2))
