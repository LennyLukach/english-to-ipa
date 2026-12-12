"""Loads the data for the neural model.
Reads the train/dev/test files in data/processed/. Each line is a word, a tab,
and its phones separated by spaces. A word with several pronunciations has
several lines. This file turns letters and phones into numbers and groups
words into batches the model can train on.
"""
import random
from collections import OrderedDict

import torch

# Special tokens:
#   <pad>  filler so every word in a batch has the same length
#   <unk>  stands for unseen characters
#   <s>    start of a pronunciation
#   </s>   end of a pronunciation
PAD, UNK, SOS, EOS = "<pad>", "<unk>", "<s>", "</s>"


class Vocab:
    """Bidirectional symbol <-> index map. Index 0 is always <pad>."""

    def __init__(self, symbols, specials):
        self.itos = list(specials) + [s for s in symbols if s not in specials]  # index -> symbol
        self.stoi = {s: i for i, s in enumerate(self.itos)}  # symbol -> index

    @classmethod
    def from_file(cls, path, specials):
        with open(path, encoding="utf-8") as f:
            symbols = [line.rstrip("\n") for line in f if line.rstrip("\n")]
        return cls(symbols, specials)

    @classmethod
    def from_list(cls, itos):
        # Rebuild a vocab saved in config.json (specials already included).
        vocab = cls([], [])
        vocab.itos = list(itos)
        vocab.stoi = {s: i for i, s in enumerate(itos)}
        return vocab

    def __len__(self):
        return len(self.itos)

    def index(self, symbol):
        if symbol in self.stoi:
            return self.stoi[symbol]
        if UNK in self.stoi:
            return self.stoi[UNK]
        raise KeyError(f"symbol {symbol!r} not in vocabulary and no <unk> token")


def grapheme_vocab(path):
    # <pad>, <unk>, then the train graphemes
    return Vocab.from_file(path, [PAD, UNK])


def phone_vocab(path):
    # <pad>, <s>, </s>, then the 39 phones
    return Vocab.from_file(path, [PAD, SOS, EOS])


def read_split(path, max_rows=None):
    """Return [(word, [phone, ...]), ...], one entry per TSV row."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            word, pron = line.split("\t", 1)
            rows.append((word, pron.split()))
            if max_rows and len(rows) >= max_rows:
                break
    return rows


def group_references(rows):
    """Group pronunciations by word, so each word maps to all of its correct answers."""
    refs = OrderedDict()
    for word, phones in rows:
        refs.setdefault(word, []).append(phones)
    return refs


def encode_word(word, chars):
    return [chars.index(c) for c in word]


def encode_pron(phones, phone_vocab_):
    # Wrap the pronunciation in <s> ... </s>.
    return [phone_vocab_.stoi[SOS]] + [phone_vocab_.index(p) for p in phones] + [phone_vocab_.stoi[EOS]]


def pad(seqs, value=0):
    """Right-pad a list of int lists with <pad> into a LongTensor of shape (batch, max_len)."""
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def make_batches(items, batch_size, key, shuffle, rng=None):
    """Group words of similar length into batches to reduce padding and speed up training.

    Sorts by length within shuffled chunks of 50 batches, then shuffles the batch
    order, so the batches change every epoch.
    """
    items = list(items)
    if shuffle:
        rng.shuffle(items)
    chunk = batch_size * 50
    batches = []
    for start in range(0, len(items), chunk):
        block = sorted(items[start : start + chunk], key=key)
        batches.extend(block[i : i + batch_size] for i in range(0, len(block), batch_size))
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate_train(batch, char_unk_prob=0.0, unk_index=1, rng=None):
    """Turn a batch of (char_ids, phone_ids) pairs into padded tensors for training.

    If char_unk_prob > 0, letters are randomly replaced with <unk> so the model learns
    to handle unseen characters.

    Returns:
    src       (B, S)  letter IDs
    src_lens  (B,)    real word lengths before padding (on CPU)
    tgt_in    (B, T)  phones starting with <s>, fed to the decoder
    tgt_out   (B, T)  the same phones shifted by one and ending with </s>, the targets
    """
    srcs = []
    for chars, _ in batch:
        if char_unk_prob > 0:
            chars = [unk_index if rng.random() < char_unk_prob else c for c in chars]
        srcs.append(chars)
    src = pad(srcs)
    src_lens = torch.tensor([len(s) for s in srcs], dtype=torch.long)
    tgt = pad([phones for _, phones in batch])
    return src, src_lens, tgt[:, :-1], tgt[:, 1:]


def collate_words(words, chars):
    """Encode words for prediction (no pronunciations needed).
    Returns src (B, S) and src_lens (B,) on CPU."""
    ids = [encode_word(w, chars) for w in words]
    return pad(ids), torch.tensor([len(i) for i in ids], dtype=torch.long)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    return random.Random(seed)


def pick_device(requested="auto"):
    """Requested device, or the best available: cuda, then mps, then cpu."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
