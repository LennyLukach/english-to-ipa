"""Train the character-level encoder-decoder G2P model with attention.

The model is trained on every (word, pronunciation) row of the train split
using cross-entropy loss and teacher forcing. After each epoch, greedy decoding
is evaluated on the dev split, and the weights with the lowest dev PER are kept.
Training stops early when dev PER has not improved for a set number of epochs
(--patience), and the learning rate is halved after a shorter stall (--lr_patience).

Run from the repository root:
    python models/neural/src/train.py

Output files, written to --out_dir (models/neural/outputs/):
    best.pt                    model weights from the best epoch
    config.json                hyperparameters, vocabularies, best epoch and its dev scores
    train_log.json             per-epoch training loss, dev WER and PER, learning rate, and time
    neural_train_timing.json   total training time, device, and parameter count
"""
import argparse
import json
import os
import platform
import time

import torch
from torch import nn

from dataset import (collate_train, encode_pron, encode_word, grapheme_vocab, group_references,
                  make_batches, phone_vocab, pick_device, read_split, seed_everything, UNK)
from inference import predict_words
from metrics import score
from model import build_model

SEED = 4120  # project seed


def parse_args():
    """Read command-line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/processed", help="folder with the split TSVs and vocab files")
    ap.add_argument("--out_dir", default="models/neural/outputs")
    ap.add_argument("--emb_dim", type=int, default=256, help="character and phone embedding size")
    ap.add_argument("--hidden", type=int, default=256, help="LSTM hidden size (per direction in the encoder)")
    ap.add_argument("--enc_layers", type=int, default=2)
    ap.add_argument("--dec_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--char_unk_prob", type=float, default=0.01,
                    help="prob. of replacing a training character with <unk> (teaches the <unk> embedding)")
    ap.add_argument("--teacher_forcing", type=float, default=1.0,
                    help="prob. of feeding the gold previous phone during training")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0, help="max gradient norm")
    ap.add_argument("--epochs", type=int, default=40, help="maximum number of epochs")
    ap.add_argument("--patience", type=int, default=5, help="early-stopping patience on dev PER")
    ap.add_argument("--lr_patience", type=int, default=2, help="epochs without improvement before halving the LR")
    ap.add_argument("--max_hours", type=float, default=0, help="stop after this much training time (0 = no limit)")
    ap.add_argument("--max_train_rows", type=int, default=0, help="use only the first N train rows (smoke tests)")
    ap.add_argument("--max_dev_words", type=int, default=0, help="evaluate on only the first N dev words")
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), or e.g. cpu")
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args()


def train_epoch(model, batches, optimizer, loss_fn, args, chars, rng, device):
    """Run one pass over all training batches and return the average loss per phone."""
    model.train()
    total_loss = total_tokens = 0
    for batch in batches:
        src, src_lens, tgt_in, tgt_out = collate_train(batch, args.char_unk_prob, chars.stoi[UNK], rng)
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        logits = model(src, src_lens, tgt_in, teacher_forcing=args.teacher_forcing)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        n_tokens = int((tgt_out != 0).sum())  # non-padding target phones, to weight the batch loss
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    return total_loss / total_tokens


def main():
    args = parse_args()
    rng = seed_everything(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    chars = grapheme_vocab(os.path.join(args.data_dir, "graphemes.txt"))
    phones = phone_vocab(os.path.join(args.data_dir, "phonemes.txt"))
    train_rows = read_split(os.path.join(args.data_dir, "train.tsv"), args.max_train_rows or None)
    dev_refs = group_references(read_split(os.path.join(args.data_dir, "dev.tsv")))
    if args.max_dev_words:
        dev_refs = dict(list(dev_refs.items())[: args.max_dev_words])
    dev_words = list(dev_refs)
    examples = [(encode_word(w, chars), encode_pron(p, phones)) for w, p in train_rows]
    max_pron = max(len(p) for _, p in train_rows)  # decoding is capped a few phones past this

    hparams = {k: getattr(args, k) for k in
               ("emb_dim", "hidden", "enc_layers", "dec_layers", "dropout", "char_unk_prob",
                "teacher_forcing", "batch_size", "lr", "clip", "epochs", "patience", "lr_patience", "seed")}
    model = build_model(hparams, len(chars), len(phones), phones.stoi["<s>"], phones.stoi["</s>"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                           patience=args.lr_patience)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)  # don't score padding
    print(f"device={device} params={n_params:,} train_rows={len(examples):,} dev_words={len(dev_words):,}",
          flush=True)

    best_per, best_epoch, stale, log = float("inf"), 0, 0, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        batches = make_batches(examples, args.batch_size, key=lambda e: len(e[0]), shuffle=True, rng=rng)
        loss = train_epoch(model, batches, optimizer, loss_fn, args, chars, rng, device)
        train_s = time.perf_counter() - t0
        preds = predict_words(model, dev_words, chars, phones, device, max_len=max_pron + 5)
        dev = score(preds, dev_refs)
        scheduler.step(dev["PER_micro_pct"])
        entry = {"epoch": epoch, "train_loss": round(loss, 4), "dev_WER_pct": round(dev["WER_pct"], 2),
                 "dev_PER_micro_pct": round(dev["PER_micro_pct"], 2), "lr": optimizer.param_groups[0]["lr"],
                 "train_s": round(train_s, 1), "epoch_s": round(time.perf_counter() - t0, 1)}
        log.append(entry)
        # Keep the weights with the lowest dev PER; count epochs since the last improvement.
        improved = dev["PER_micro_pct"] < best_per
        if improved:
            best_per, best_epoch, stale = dev["PER_micro_pct"], epoch, 0
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
        else:
            stale += 1
        print(json.dumps(entry) + ("  *best*" if improved else ""), flush=True)
        with open(os.path.join(args.out_dir, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)
        elapsed_h = (time.perf_counter() - start) / 3600
        if stale >= args.patience or (args.max_hours and elapsed_h >= args.max_hours):
            print(f"stopping after epoch {epoch} (no dev improvement for {stale} epochs or time limit)")
            break
    total_s = time.perf_counter() - start

    best = log[best_epoch - 1]
    config = {"hparams": hparams, "grapheme_vocab": chars.itos, "phone_vocab": phones.itos,
              "max_decode_len": max_pron + 5, "best_epoch": best_epoch,
              "best_dev_WER_pct": best["dev_WER_pct"], "best_dev_PER_micro_pct": best["dev_PER_micro_pct"],
              "train_rows": len(examples), "data_dir": args.data_dir}
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    timing = {"model": "neural seq2seq (BiLSTM encoder + attentional LSTM decoder)",
              "device": str(device), "torch_version": torch.__version__, "torch_threads": torch.get_num_threads(),
              "machine": f"{platform.system()} {platform.machine()}", "n_params": n_params,
              "train_rows": len(examples), "epochs_run": len(log), "best_epoch": best_epoch,
              "train_wall_s": round(total_s, 1), "mean_epoch_s": round(total_s / len(log), 1)}
    with open(os.path.join(args.out_dir, "neural_train_timing.json"), "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
