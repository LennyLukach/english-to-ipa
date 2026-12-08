"""Convert eSpeak NG IPA to the repo's 39-phone inventory and evaluate against a split.
Usage (from the repo root):
  python models/espeak/src/evaluate.py --raw models/espeak/outputs/espeak_raw_dev.tsv --split data/processed/dev.tsv --repo . --prefix dev
Writes espeak_<prefix>_metrics.json and espeak_<prefix>_predictions.tsv to models/espeak/outputs/.
Other models: pass --outdir and --name to write <name>_<prefix>_* into their own folder, e.g.
  python models/espeak/src/evaluate.py --raw models/llm/outputs/llm_raw_dev.tsv --split data/processed/dev.tsv --repo . --prefix dev --outdir models/llm/outputs --name llm
"""

import argparse, json, sys
from collections import Counter

sys.dont_write_bytecode = (
    True  # never write __pycache__ into the (read-only) repo snapshot
)
from rapidfuzz.distance import Levenshtein
import panphon.distance

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--prefix", default="dev")
ap.add_argument("--outdir", default=None)
ap.add_argument("--name", default="espeak")  # other models' output folder / file prefix
a = ap.parse_args()
sys.path.insert(0, a.repo)
from data.prep_data import normalize_phones, INVENTORY  # shared repo normalization

STRIP = {"ˈ", "ˌ", "ː", "͡", "‿", "."}  # stress, length, tie, linking, syllable marks
# Explicit eSpeak-token -> repo-phone(s) table, applied BEFORE the repo's normalize_phones
# (which then handles ɜ->ɝ, ɐ->ə, ᵻ->ɪ, r->ɹ, n̩->ə n, ə ɹ->ɚ, o ɹ->ɔ ɹ, etc.).
ESPEAK_MAP = {
    # diphthongs -> two phones
    "aɪ": ["a", "ɪ"],
    "aʊ": ["a", "ʊ"],
    "eɪ": ["e", "ɪ"],
    "oʊ": ["o", "ʊ"],
    "ɔɪ": ["ɔ", "ɪ"],
    # eSpeak's fused vowel+r / triphthong / centering tokens -> split
    "ɑɹ": ["ɑ", "ɹ"],
    "ɔɹ": ["ɔ", "ɹ"],
    "ɛɹ": ["ɛ", "ɹ"],
    "ɪɹ": ["ɪ", "ɹ"],
    "ʊɹ": ["ʊ", "ɹ"],
    "oɹ": ["ɔ", "ɹ"],
    "iə": ["i", "ə"],
    "aɪə": ["a", "ɪ", "ə"],
    "aɪɚ": ["a", "ɪ", "ɚ"],
    "aʊɚ": ["a", "ʊ", "ɚ"],
    "aʊə": ["a", "ʊ", "ə"],
    # syllabic l written as schwa+l token
    "əl": ["ə", "l"],
    # allophones absent from the inventory (WikiPron US broad writes the phoneme)
    "ɾ": ["t"],  # flap (water, butter) -> /t/ (most flaps are underlying /t/)
    "ʔ": ["t"],  # glottal stop (button) -> /t/
    "ɬ": ["l"],
}


def convert(raw):
    toks = [t for t in raw.replace(" ", "_").split("_") if t]
    out = []
    for t in toks:
        t = "".join(c for c in t if c not in STRIP)
        if t:
            out.extend(ESPEAK_MAP.get(t, [t]))
    return normalize_phones(out)


PANPHON = {
    "dʒ": "d͡ʒ",
    "tʃ": "t͡ʃ",
    "ɚ": "ə˞",
    "ɝ": "ɜ˞",
}  # inventory symbol -> panphon segment
dist = panphon.distance.Distance()


def feat(p, r):
    return dist.weighted_feature_edit_distance(
        "".join(PANPHON.get(x, x) for x in p), "".join(PANPHON.get(x, x) for x in r)
    )


refs = {}
for l in open(a.split, encoding="utf-8"):
    if l.strip():
        w, p = l.rstrip("\n").split("\t")
        refs.setdefault(w, []).append(p.split())
raw = dict(l.rstrip("\n").split("\t", 1) for l in open(a.raw, encoding="utf-8"))
assert set(raw) == set(refs), "raw output not aligned with split words"

n_out = n_unmapped = 0
unmapped = Counter()
correct = 0
sum_d = sum_len = 0
per_word = []
feat_sum = 0.0
feat_words = []
subs = Counter()
ins = Counter()
dels = Counter()
rows = []
for w, rs in refs.items():
    pred = convert(raw[w])
    n_out += len(pred)
    bad = [p for p in pred if p not in INVENTORY]
    n_unmapped += len(bad)
    unmapped.update(bad)
    ok = pred in rs
    correct += ok
    # closest reference = min edit distance
    # ties -> lower normalized PER
    d, ref = min(
        ((Levenshtein.distance(pred, r), r) for r in rs),
        key=lambda x: (x[0], x[0] / len(x[1])),
    )
    sum_d += d
    sum_len += len(ref)
    per_word.append(d / len(ref))
    fd = feat(pred, ref)
    feat_sum += fd
    feat_words.append(fd)
    for op in Levenshtein.editops(ref, pred):
        if op.tag == "replace":
            subs[(ref[op.src_pos], pred[op.dest_pos])] += 1
        elif op.tag == "delete":
            dels[ref[op.src_pos]] += 1
        else:
            ins[pred[op.dest_pos]] += 1
    rows.append(
        (
            w,
            raw[w],
            " ".join(pred),
            " | ".join(" ".join(r) for r in rs),
            int(ok),
            d,
            len(ref),
            round(fd, 3),
        )
    )

N = len(refs)
m = {
    "split": a.split,
    "n_words": N,
    "n_reference_rows": sum(len(r) for r in refs.values()),
    "WER_pct": round(100 * (1 - correct / N), 2),
    "word_accuracy_pct": round(100 * correct / N, 2),
    "PER_micro_pct": round(100 * sum_d / sum_len, 2),
    "PER_macro_pct": round(100 * sum(per_word) / N, 2),
    "panphon_wfed_mean_per_word": round(feat_sum / N, 3),
    "panphon_wfed_per_ref_phone": round(feat_sum / sum_len, 4),
    "output_phones": n_out,
    "unmapped_phones": n_unmapped,
    "unmapped_pct": round(100 * n_unmapped / n_out, 3),
    "unmapped_counts": dict(unmapped.most_common()),
    "unmapped_handling": "kept as-is in the prediction (so they count as errors)",
    "top_substitutions_ref_to_pred": [
        {"ref": r, "pred": p, "count": c} for (r, p), c in subs.most_common(15)
    ],
    "top_deletions": dict(dels.most_common(8)),
    "top_insertions": dict(ins.most_common(8)),
    "edit_totals": {
        "sub": sum(subs.values()),
        "del": sum(dels.values()),
        "ins": sum(ins.values()),
    },
    "definitions": {
        "WER": "% of words whose converted prediction matches none of the word's reference pronunciations",
        "PER_micro": "sum over words of Levenshtein(pred, closest ref) / sum of closest-ref lengths",
        "PER_macro": "mean over words of Levenshtein(pred, closest ref) / len(closest ref)",
        "closest_ref": "reference with minimum edit distance to pred (ties: lower normalized PER)",
        "panphon_wfed": "panphon weighted_feature_edit_distance(pred, closest ref); dʒ,tʃ,ɚ,ɝ mapped to d͡ʒ,t͡ʃ,ə˞,ɜ˞ for panphon",
    },
}
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = a.outdir or os.path.join(
    os.path.dirname(HERE), "outputs"
)  # default models/espeak/outputs/
os.makedirs(OUT, exist_ok=True)
with open(
    os.path.join(OUT, f"{a.name}_{a.prefix}_predictions.tsv"), "w", encoding="utf-8"
) as f:
    f.write(
        f"word\t{a.name}_raw\tpred\treferences\tcorrect\tedits_to_closest\tclosest_ref_len\tpanphon_wfed\n"
    )
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
json.dump(
    m,
    open(os.path.join(OUT, f"{a.name}_{a.prefix}_metrics.json"), "w"),
    ensure_ascii=False,
    indent=2,
)
print(
    json.dumps(
        {k: v for k, v in m.items() if k != "definitions"}, ensure_ascii=False, indent=1
    )
)
