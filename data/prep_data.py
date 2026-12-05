"""
Prepare G2P data for WikiPron + CMUdict.

Outputs (in --out):
  train.tsv, dev.tsv, test.tsv   WikiPron, 80/10/10 split by word
  cmu_test.tsv                   CMUdict words not in WikiPron (robustness set)
  graphemes.txt, phonemes.txt    vocabularies from train only
  stats.json                     dataset statistics

what i used(lenny), from the repo root:
  python3 data/prep_data.py --wikipron data/raw/eng_latn_us_broad.tsv --cmudict data/raw/cmudict.dict --out data/processed/
"""

import argparse
import difflib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, OrderedDict

SEED = 4120

# Letters, optionally joined by a single internal apostrophe or hyphen.
WORD_RE = re.compile(r"^[a-z]+(?:['-][a-z]+)*$")

STRESS = {"ˈ", "ˌ"}
LENGTH = "ː"
TIE = "͡"  # combining double inverted breve (t͡ʃ)
TIE_BELOW = "͜"
SYLLABIC = "̩"
NON_SYLLABIC = "̯"

# Target inventory: General American, no stress/length. Diphthongs are two
# phones (a ɪ, a ʊ, e ɪ, o ʊ, ɔ ɪ), matching WikiPron's segmentation.
CONSONANTS = "p b t d k ɡ f v θ ð s z ʃ ʒ h tʃ dʒ m n ŋ l ɹ j w".split()
VOWELS = "i ɪ e ɛ æ ɑ ɔ o ʊ u ʌ ə ɚ ɝ a".split()
INVENTORY = set(CONSONANTS + VOWELS)

# Single-phone rewrites applied after tie bars/stress/length are removed.
# Anything still outside INVENTORY afterwards drops that pronunciation.
PHONE_MAP = {
    "g": "ɡ",
    "r": "ɹ",
    "ɒ": "ɑ",  # no father-bother split in US English
    "ɜ": "ɝ",  # ɜ(ː) only appears in non-rhotic / UK-style variants
    "ɐ": "ə",
    "ɨ": "ɪ",
    "ᵻ": "ɪ",
    "ɪ̈": "ɪ",
    "ɪ̟": "ɪ",
    "ɫ": "l",
    "ʍ": "w",
    "˞": "ɹ",  # stray rhotic hook token: "ɑ ˞" = "ɑ ɹ"
    "ɹ̩": "ɚ",
    "ɚ̯": "ɚ",
}

# Syllabic consonants become schwa + consonant, as in CMUdict (AH0 L).
SYLLABIC_MAP = {"l": ["ə", "l"], "n": ["ə", "n"], "m": ["ə", "m"]}

ARPABET = {
    "AA": ["ɑ"],
    "AE": ["æ"],
    "AO": ["ɔ"],
    "AW": ["a", "ʊ"],
    "AY": ["a", "ɪ"],
    "EH": ["ɛ"],
    "EY": ["e", "ɪ"],
    "IH": ["ɪ"],
    "IY": ["i"],
    "OW": ["o", "ʊ"],
    "OY": ["ɔ", "ɪ"],
    "UH": ["ʊ"],
    "UW": ["u"],
    "B": ["b"],
    "CH": ["tʃ"],
    "D": ["d"],
    "DH": ["ð"],
    "F": ["f"],
    "G": ["ɡ"],
    "HH": ["h"],
    "JH": ["dʒ"],
    "K": ["k"],
    "L": ["l"],
    "M": ["m"],
    "N": ["n"],
    "NG": ["ŋ"],
    "P": ["p"],
    "R": ["ɹ"],
    "S": ["s"],
    "SH": ["ʃ"],
    "T": ["t"],
    "TH": ["θ"],
    "V": ["v"],
    "W": ["w"],
    "Y": ["j"],
    "Z": ["z"],
    "ZH": ["ʒ"],
}
STRESS_MARK = {"0": "", "1": "ˈ", "2": "ˌ"}


def clean_word(w, max_len):
    """
    lowercases each word
    keeps only letters ( allows ' and - if not at the start or end of the word)
    drops words over 30 characters (max len)
    """
    w = unicodedata.normalize("NFC", w.strip().lower())
    if " " in w or len(w) > max_len or not WORD_RE.match(w):
        return None
    return w


def normalize_phones(phones, keep_stress=False, keep_length=False):
    """
    Normalize phones to INVENTORY, removing tie bars, stress, and length
    If keep_stress or keep_length is True, the corresponding diacritic is kept on the first phone.
    """
    out = []
    for p in phones:
        p = unicodedata.normalize("NFC", p)
        p = p.replace(TIE, "").replace(TIE_BELOW, "")
        stress = "".join(c for c in p if c in STRESS)
        p = "".join(c for c in p if c not in STRESS)
        length = LENGTH if LENGTH in p else ""
        p = p.replace(LENGTH, "")
        if not p:
            continue
        p = PHONE_MAP.get(p, p)
        if p.endswith(NON_SYLLABIC):
            p = p[:-1]
        if p.endswith(SYLLABIC) and PHONE_MAP.get(p[:-1], p[:-1]) in SYLLABIC_MAP:
            out.extend(SYLLABIC_MAP[PHONE_MAP.get(p[:-1], p[:-1])])
            continue
        p = PHONE_MAP.get(p, p)
        if keep_stress:
            p = stress + p
        if keep_length:
            p = p + length
        out.append(p)
    return rewrite_sequences(out)


PAIR_MAP = {
    ("t", "ʃ"): ["tʃ"],
    ("d", "ʒ"): ["dʒ"],
    ("o", "ɹ"): ["ɔ", "ɹ"],
    ("e", "ɹ"): ["ɛ", "ɹ"],
    ("ə", "ɹ"): ["ɚ"],
    ("ə", "ʊ"): ["o", "ʊ"],  # British GOAT vowel -> US o ʊ
    ("ʌ", "ɪ"): ["a", "ɪ"],  # British PRICE vowel -> US a ɪ
}
R_COLORED = {"ɹ", "ɝ", "ɚ"}


def rewrite_sequences(phones):
    """
    Rewrite sequences of phones to match INVENTORY, e.g. t + ʃ -> tʃ, ə + ɹ -> ɚ.
    """
    out = []
    i = 0
    while i < len(phones):
        p = phones[i]
        if i + 1 < len(phones):
            new = PAIR_MAP.get((base(p), base(phones[i + 1])))
            if new:
                stress = "".join(c for c in p if c in STRESS)
                length = LENGTH if LENGTH in phones[i] + phones[i + 1] else ""
                out.extend(
                    [stress + new[0] + (length if len(new) == 1 else "")] + new[1:]
                )
                i += 2
                continue
        if out and base(p) == "ɹ" and base(out[-1]) in R_COLORED:
            i += 1
            continue
        out.append(p)
        i += 1
    return out


def base(p):
    return "".join(c for c in p if c not in STRESS and c != LENGTH)


def in_inventory(phones):
    return all(base(p) in INVENTORY for p in phones)


def load_wikipron(path, args, drops):
    lex = OrderedDict()
    oov = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                drops["wikipron_malformed"] += 1
                continue
            w = clean_word(parts[0], args.max_len)
            if w is None:
                drops["wikipron_bad_word"] += 1
                continue
            phones = normalize_phones(
                parts[1].split(), args.keep_stress, args.keep_length
            )
            if not phones:
                drops["wikipron_empty_pron"] += 1
                continue
            if not in_inventory(phones):
                drops["wikipron_oov_phone"] += 1
                oov.update(base(p) for p in phones if base(p) not in INVENTORY)
                continue
            prons = lex.setdefault(w, [])
            if phones not in prons:
                prons.append(phones)
    return lex, oov


def load_cmudict(path, args, drops):
    lex = OrderedDict()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            word, *arpa = line.split()
            word = re.sub(r"\(\d+\)$", "", word)
            w = clean_word(word, args.max_len)
            if w is None:
                drops["cmu_bad_word"] += 1
                continue
            phones = []
            for a in arpa:
                sym, stress = a.rstrip("012"), a[len(a.rstrip("012")) :]
                if sym == "AH":
                    ipa = ["ə"] if stress == "0" else ["ʌ"]
                elif sym == "ER":
                    ipa = ["ɚ"] if stress == "0" else ["ɝ"]
                else:
                    ipa = list(ARPABET[sym])
                if args.keep_stress and stress:
                    ipa[0] = STRESS_MARK[stress] + ipa[0]
                phones.extend(ipa)
            prons = lex.setdefault(w, [])
            if phones not in prons:
                prons.append(phones)
    return lex


def split_words(words, seed):
    words = sorted(words)
    random.Random(seed).shuffle(words)
    n = len(words)
    a, b = int(0.8 * n), int(0.9 * n)
    return words[:a], words[a:b], words[b:]


def write_tsv(path, lex, words):
    rows = 0
    with open(path, "w", encoding="utf-8") as f:
        for w in words:
            for p in lex[w]:
                f.write(f"{w}\t{' '.join(p)}\n")
                rows += 1
    return rows


def length_stats(xs):
    return {
        "mean": round(statistics.mean(xs), 2),
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--wikipron", required=True)
    ap.add_argument("--cmudict", required=True)
    ap.add_argument("--out", default="data/processed/")
    ap.add_argument("--max_len", type=int, default=30)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--keep_stress", action="store_true")
    ap.add_argument("--keep_length", action="store_true")
    args = ap.parse_args()

    import os

    os.makedirs(args.out, exist_ok=True)
    drops = Counter()

    wp, oov = load_wikipron(args.wikipron, args, drops)
    cmu = load_cmudict(args.cmudict, args, drops)

    train, dev, test = split_words(wp.keys(), args.seed)
    cmu_only = sorted(w for w in cmu if w not in wp)

    sizes = {}
    for name, words, lex in [
        ("train", train, wp),
        ("dev", dev, wp),
        ("test", test, wp),
        ("cmu_test", cmu_only, cmu),
    ]:
        rows = write_tsv(os.path.join(args.out, f"{name}.tsv"), lex, words)
        sizes[name] = {"words": len(words), "rows": rows}

    graphemes = sorted({c for w in train for c in w})
    train_phones = Counter(p for w in train for pron in wp[w] for p in pron)
    with open(os.path.join(args.out, "graphemes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(graphemes) + "\n")
    with open(os.path.join(args.out, "phonemes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(train_phones)) + "\n")

    def unseen(words):
        return sorted(
            {p for w in words for pron in wp[w] for p in pron} - set(train_phones)
        )

    # CMU vs WikiPron on shared words.
    shared = [w for w in cmu if w in wp]
    agree = sum(1 for w in shared if any(p in wp[w] for p in cmu[w]))
    subs = Counter()
    for w in shared:
        if any(p in wp[w] for p in cmu[w]):
            continue
        a, b = cmu[w][0], wp[w][0]
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, a, b, autojunk=False
        ).get_opcodes():
            if op != "equal":
                subs[(" ".join(a[i1:i2]) or "∅", " ".join(b[j1:j2]) or "∅")] += 1

    cmu_phones = {base(p) for prons in cmu.values() for pron in prons for p in pron}
    wp_phones = {base(p) for prons in wp.values() for pron in prons for p in pron}
    n_prons = [len(wp[w]) for w in wp]

    stats = {
        "settings": {
            "seed": args.seed,
            "max_len": args.max_len,
            "keep_stress": args.keep_stress,
            "keep_length": args.keep_length,
        },
        "split_sizes": sizes,
        "wikipron_words": len(wp),
        "prons_per_word": {
            "mean": round(statistics.mean(n_prons), 3),
            "max": max(n_prons),
            "distribution": dict(sorted(Counter(n_prons).items())),
        },
        "pct_words_multiple_prons": round(
            100 * sum(n > 1 for n in n_prons) / len(n_prons), 2
        ),
        "word_length_chars": length_stats([len(w) for w in wp]),
        "pron_length_phones": length_stats([len(p) for w in wp for p in wp[w]]),
        "phoneme_inventory_size": len(train_phones),
        "grapheme_inventory_size": len(graphemes),
        "train_phone_counts": dict(train_phones.most_common()),
        "phones_in_dev_not_train": unseen(dev),
        "phones_in_test_not_train": unseen(test),
        "dropped": dict(drops),
        "wikipron_oov_phones_dropped": dict(oov.most_common()),
        "cmu_wikipron": {
            "shared_words": len(shared),
            "agree_any_pron": agree,
            "agreement_pct": round(100 * agree / len(shared), 2) if shared else None,
            "top_disagreement_edits_cmu_to_wikipron": [
                {"cmu": a, "wikipron": b, "count": c}
                for (a, b), c in subs.most_common(30)
            ],
        },
        "cmu_phones_missing_from_wikipron": sorted(cmu_phones - wp_phones),
        "wikipron_phones_missing_from_cmu": sorted(wp_phones - cmu_phones),
    }
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(
        f"words: train {sizes['train']['words']}  dev {sizes['dev']['words']}  "
        f"test {sizes['test']['words']}  cmu_test {sizes['cmu_test']['words']}"
    )
    print(f"phoneme inventory ({len(train_phones)}): {' '.join(sorted(train_phones))}")
    print(f"multi-pron words: {stats['pct_words_multiple_prons']}%")
    print(
        f"CMU/WikiPron agreement: {stats['cmu_wikipron']['agreement_pct']}% of {len(shared)} shared words"
    )
    print(
        f"CMU phones missing from WikiPron: {stats['cmu_phones_missing_from_wikipron']}"
    )
    print(
        f"WikiPron phones missing from CMU: {stats['wikipron_phones_missing_from_cmu']}"
    )
    print(f"dropped: {dict(drops)}")


if __name__ == "__main__":
    main()
