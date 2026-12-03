#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-data/daxuly}"
RUNS="${RUNS:-checkpoints}"
OUT="${OUT:-logs}"
RUN_NAME="${RUN_NAME:-smoke_spxlstm_H16_seed0}"
DEVICE="${DEVICE:-auto}"
EPOCHS="${EPOCHS:-2}"

cd "$(dirname "$0")/.."
mkdir -p "$RUNS" "$OUT"

run() {
  python profile_models.py

  if [ ! -f "$RUNS/$RUN_NAME/summary.json" ]; then
    resume=()
    if [ -f "$RUNS/$RUN_NAME/last.pt" ]; then
      resume=(--resume "$RUNS/$RUN_NAME/last.pt")
    fi
    python train.py --data-dir "$DATA_DIR" --profile smoke_tiny --output-dir "$RUNS" --run-name "$RUN_NAME" \
      --epochs "$EPOCHS" --patience 2 --batch-size 32 --eval-batch-size 64 --train-stride 8 \
      --max-train-samples 128 --max-eval-samples 64 --seed 0 --device "$DEVICE" \
      ${resume[@]+"${resume[@]}"} "$@"
  fi

  python evaluate.py --checkpoint "$RUNS/$RUN_NAME/best.pt" --data-dir "$DATA_DIR" --split test \
    --batch-size 64 --max-eval-samples 64 --device "$DEVICE"
}

run "$@" 2>&1 | tee "$OUT/smoke.txt"
