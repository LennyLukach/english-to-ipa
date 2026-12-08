#!/bin/sh
# Stage what the Kaggle notebook needs (the repo is private, so Kaggle can't clone it).
# Run from the repo root:  sh models/llm/make_kaggle_bundle.sh
# First upload:  kaggle datasets create -p models/llm/kaggle_dataset          (private by default)
# Later updates: kaggle datasets version -p models/llm/kaggle_dataset -m "update"
set -e
cd "$(dirname "$0")/../.."
D=models/llm/kaggle_dataset
rm -rf "$D" && mkdir -p "$D"
zip -q "$D/kaggle_bundle.zip" data/prep_data.py data/processed/*.tsv models/llm/src/*.py
cat > "$D/dataset-metadata.json" <<'JSON'
{"title": "english-to-ipa g2p bundle", "id": "lennylukach/english-to-ipa-g2p-bundle", "licenses": [{"name": "CC-BY-SA-4.0"}]}
JSON
echo "staged $D ($(du -h "$D/kaggle_bundle.zip" | cut -f1))"
