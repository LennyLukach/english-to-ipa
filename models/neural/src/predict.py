"""Predict pronunciations for each unique word in a split with the trained model.

Writes a headerless TSV (word<TAB>space-separated phones) in the format
models/espeak/src/evaluate.py reads with --raw, plus a timing JSON matching
eSpeak's.

Usage (from repo root):
    python models/neural/src/predict.py --split data/processed/dev.tsv
"""
import argparse
import json
import os
import time

import torch

from dataset import group_references, pick_device, read_split, seed_everything
from inference import load_checkpoint, predict_words


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="e.g. data/processed/dev.tsv")
    ap.add_argument("--ckpt_dir", default="models/neural/outputs", help="folder with best.pt and config.json")
    ap.add_argument("--out", default=None,
                    help="predictions TSV (default: models/neural/outputs/neural_<split>_predictions_raw.tsv)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--seq_sample", type=int, default=500,
                    help="also time this many words one at a time (batch size 1), like eSpeak's sequential timing")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=4120)
    return ap.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = pick_device(args.device)
    split_name = os.path.splitext(os.path.basename(args.split))[0]
    out = args.out or os.path.join(args.ckpt_dir, f"neural_{split_name}_predictions_raw.tsv")
    model, chars, phones, config = load_checkpoint(args.ckpt_dir, device)
    words = list(group_references(read_split(args.split)))
    max_len = config["max_decode_len"]

    # Batched: whole split in batches of --batch_size.
    t0 = time.perf_counter()
    preds = predict_words(model, words, chars, phones, device, args.batch_size, max_len)
    if device.type == "cuda":
        torch.cuda.synchronize()
    batch_s = time.perf_counter() - t0

    # Sequential: a sample one word at a time, comparable to eSpeak's per-word timing.
    sample = words[: args.seq_sample]
    t0 = time.perf_counter()
    for word in sample:
        predict_words(model, [word], chars, phones, device, 1, max_len)
    seq_s = time.perf_counter() - t0

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for word in words:  # same word order as the split
            f.write(f"{word}\t{' '.join(preds[word])}\n")
    timing = {"model": "neural seq2seq", "device": str(device), "torch_threads": torch.get_num_threads(),
              "n_words": len(words), "batch_size": args.batch_size,
              "batched_wall_s": round(batch_s, 2), "batched_words_per_s": round(len(words) / batch_s, 1),
              "sequential_sample_words": len(sample), "sequential_wall_s": round(seq_s, 2),
              "sequential_words_per_s": round(len(sample) / seq_s, 1) if seq_s else None}
    timing_path = os.path.join(os.path.dirname(out) or ".", f"neural_{split_name}_timing.json")
    with open(timing_path, "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    print(f"wrote {out}")
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
