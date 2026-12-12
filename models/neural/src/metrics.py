"""Word and phone error rates used for model selection during training.

WER (word error rate) is the percentage of words whose predicted pronunciation
doesn't exactly match any reference pronunciation.
PER (phone error rate) is the total number of phone edits divided by the total
number of reference phones.

These follow the shared scorer (models/espeak/src/evaluate.py): a word is correct if it
matches any reference, and PER uses the closest reference by Levenshtein distance. They
skip the scorer's phone normalization and PanPhon distance, so they are only used to
pick the best epoch. All reported results come from evaluate.py via score.py.
"""

def levenshtein(a, b):
    """Edit distance between two sequences (insert, delete, substitute all cost 1)."""
    # Keep a as the longer sequence so only one row of length len(b) + 1 is stored.
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def closest_reference(pred, refs):
    """Return (distance, reference) for the reference nearest to pred.
    Ties go to the lower normalized error, as in evaluate.py."""
    return min(((levenshtein(pred, r), r) for r in refs), key=lambda x: (x[0], x[0] / len(x[1])))


def score(predictions, references):
    """Return corpus-level WER and micro-averaged PER, both as percentages.
    
    predictions maps each word to its predicted list of phones.
    references maps each word to a list of acceptable pronunciations.
    Micro-averaged PER sums edits over all words before dividing, so longer
    words carry proportionally more weight.
    """
    wrong = edits = ref_len = 0
    for word, refs in references.items():
        pred = predictions[word]
        wrong += pred not in refs
        dist, ref = closest_reference(pred, refs)
        edits += dist
        ref_len += len(ref)
    return {"WER_pct": 100.0 * wrong / len(references), "PER_micro_pct": 100.0 * edits / ref_len}
