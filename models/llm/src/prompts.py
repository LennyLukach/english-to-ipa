"""Zero-shot prompt for the LLM G2P model.

Standard library only (runs on Kaggle and locally). The prompt was fixed before
seeing any results; do not tune it on dev/test.

Preview from the repo root:
  python3 models/llm/src/prompts.py --word photograph
"""
import argparse
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
from data.prep_data import CONSONANTS, VOWELS  # shared 39-phone inventory

SYSTEM = f"""You convert English words to their General American English pronunciation in broad IPA.

Use only these 39 phones:
consonants: {" ".join(CONSONANTS)}
vowels: {" ".join(VOWELS)}

Rules:
- Write each phone separated by a single space.
- Diphthongs are two phones: a ɪ, a ʊ, e ɪ, o ʊ, ɔ ɪ.
- The affricates tʃ and dʒ are one phone each.
- Unstressed r-colored schwa is ɚ (never "ə ɹ"); stressed is ɝ.
- Syllabic consonants are schwa + consonant (e.g. "ə l").
- No stress marks, length marks, slashes, or brackets.

Reply with only the phones separated by spaces."""


def build_messages(word):
    """Zero-shot chat messages for one word: instructions only, no examples."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": word}]


def clean_output(text):
    """First non-empty line of the reply, minus slashes/brackets, tabs collapsed.
    Phones outside the inventory are left in (they count as errors when scored)."""
    for line in text.strip().splitlines():
        line = line.strip().strip("/[]").strip()
        if line:
            return " ".join(line.replace("\t", " ").split())
    return ""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--word", default="photograph")
    for m in build_messages(ap.parse_args().word):
        print(f"--- {m['role']} ---\n{m['content']}")
