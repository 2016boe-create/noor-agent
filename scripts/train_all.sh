#!/usr/bin/env bash
# Train Noor completely from scratch: corpus -> BPE -> transformer -> evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS="${STEPS:-800}"
EXAMPLES="${EXAMPLES:-8000}"
OUT="${OUT:-checkpoints}"

echo "== 1/4 generate dialogue corpus =="
python3 -m noor.corpus data "$EXAMPLES"

echo "== 2/4 train BPE tokenizer + Noor-Small transformer =="
python3 -m noor.train --steps "$STEPS" --batch 16 --seq-len 96 --lr 3e-3 --warmup 60 \
  --eval-every 100 --log-every 25 --out "$OUT"

echo "== 3/4 unit tests =="
python3 -m unittest discover -s tests -v

echo "== 4/4 end-to-end agent evaluation =="
python3 -m noor.evaluate --model "$OUT/noor-small.npz" --tokenizer "$OUT/tokenizer.json" \
  --out reports/eval.json
