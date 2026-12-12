"""Score neural predictions with the project's shared scorer.

The shared scorer, models/espeak/src/evaluate.py, always writes its results to
models/espeak/outputs/ with names beginning espeak_. Running it directly on a
split such as dev would overwrite eSpeak's saved results. This script runs the
scorer unchanged with a neural_<split> prefix, then moves its two output files
into models/neural/outputs/ as neural_<split>_metrics.json and
neural_<split>_scored.tsv. This keeps the neural and eSpeak results scored
identically while stored separately.

Run from the repository root after predict.py, for example:
    python models/neural/src/score.py --split dev
"""
import argparse
import os
import shutil
import subprocess
import sys

EVALUATE = os.path.join("models", "espeak", "src", "evaluate.py")
ESPEAK_OUT = os.path.join("models", "espeak", "outputs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="dev, test or cmu_test")
    ap.add_argument("--pred_dir", default=os.path.join("models", "neural", "outputs"))
    ap.add_argument("--data_dir", default=os.path.join("data", "processed"))
    args = ap.parse_args()

    prefix = f"neural_{args.split}"
    raw = os.path.join(args.pred_dir, f"neural_{args.split}_predictions_raw.tsv")
    split = os.path.join(args.data_dir, f"{args.split}.tsv")
    subprocess.run([sys.executable, EVALUATE, "--raw", raw, "--split", split, "--repo", ".",
                    "--prefix", prefix], check=True)
    moves = {f"espeak_{prefix}_metrics.json": f"neural_{args.split}_metrics.json",
             f"espeak_{prefix}_predictions.tsv": f"neural_{args.split}_scored.tsv"}
    for src_name, dst_name in moves.items():
        shutil.move(os.path.join(ESPEAK_OUT, src_name), os.path.join(args.pred_dir, dst_name))
        print(f"-> {os.path.join(args.pred_dir, dst_name)}")


if __name__ == "__main__":
    main()
