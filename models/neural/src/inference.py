"""Inference helpers: load a trained checkpoint and predict pronunciations in batches.

Used by predict.py and train.py to evaluate on dev after each epoch.
"""
import json
import os

import torch

from dataset import Vocab, collate_words
from model import build_model


def predict_words(model, words, chars, phones, device, batch_size=256, max_len=40):
    """Predict phones for every word and return {word: [phone, ...]}.

    Words are decoded in length-sorted batches to reduce padding. Uses greedy decoding.
    """
    model.eval()
    order = sorted(range(len(words)), key=lambda i: len(words[i]))
    predictions = {}
    for start in range(0, len(order), batch_size):
        batch_words = [words[i] for i in order[start : start + batch_size]]
        src, src_lens = collate_words(batch_words, chars)
        src = src.to(device)
        seqs = model.greedy_decode(src, src_lens, max_len=max_len)
        for word, seq in zip(batch_words, seqs):
            predictions[word] = [phones.itos[i] for i in seq]
    return predictions


def load_checkpoint(ckpt_dir, device):
    """Load a trained model from ckpt_dir (normally models/neural/outputs).

    Rebuilds the vocabs and model from config.json so the indices match training,
    then loads the weights from best.pt. Returns (model, chars, phones, config),
    with the model in eval mode on device.
    """
    with open(os.path.join(ckpt_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    chars = Vocab.from_list(config["grapheme_vocab"])
    phones = Vocab.from_list(config["phone_vocab"])
    model = build_model(config["hparams"], len(chars), len(phones),
                        phones.stoi["<s>"], phones.stoi["</s>"])
    state = torch.load(os.path.join(ckpt_dir, "best.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), chars, phones, config
