#!/usr/bin/env bash
set -euo pipefail

RAW_CSV="${RAW_CSV:-}"
DATA_DIR="${DATA_DIR:-data/daxuly}"
RUNS="${RUNS:-checkpoints}"
RESULTS="${RESULTS:-results}"
FIGURES="${FIGURES:-docs/figures}"
OUT="${OUT:-logs}"
MODELS="${MODELS:-lstm xlstm transformer spxlstm}"
HORIZONS="${HORIZONS:-96 192 336 720}"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-10}"
PATIENCE="${PATIENCE:-3}"
BATCH_SIZE="${BATCH_SIZE:-512}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1024}"
TRAIN_STRIDE="${TRAIN_STRIDE:-4}"
LR="${LR:-5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-5e-4}"
DROPOUT="${DROPOUT:-0.15}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
DEVICE="${DEVICE:-auto}"
AMP="${AMP:-auto}"
WORKERS="${WORKERS:-0}"

cd "$(dirname "$0")/.."
mkdir -p "$RUNS" "$RESULTS" "$FIGURES" "$OUT"

run() {
  if [ ! -f "$DATA_DIR/data_scaled.npy" ]; then
    if [ -z "$RAW_CSV" ]; then
      echo "no $DATA_DIR/data_scaled.npy: set RAW_CSV to jena_climate_2009_2016.csv"
      exit 1
    fi
    python prepare_data.py --raw-csv "$RAW_CSV" --output-dir "$DATA_DIR"
  fi

  python run_benchmark.py --data-dir "$DATA_DIR" --output-dir "$RUNS" --results-dir "$RESULTS" \
    --models $MODELS --horizons $HORIZONS --seeds $SEEDS --epochs "$EPOCHS" --patience "$PATIENCE" \
    --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE" --train-stride "$TRAIN_STRIDE" \
    --lr "$LR" --weight-decay "$WEIGHT_DECAY" --dropout "$DROPOUT" --grad-clip "$GRAD_CLIP" \
    --device "$DEVICE" --amp "$AMP" --workers "$WORKERS" "$@"

  python plot_results.py --runs-csv "$RESULTS/benchmark_runs.csv" --output-dir "$FIGURES" --which all
}

run "$@" 2>&1 | tee -a "$OUT/benchmark.txt"
