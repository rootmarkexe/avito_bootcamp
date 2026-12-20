#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
DATA_DIR="${DATA_DIR:-data}"
OUT_DIR="${OUT_DIR:-output}"
FINAL_DIR="${FINAL_DIR:-$OUT_DIR/final}"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
mkdir -p "$OUT_DIR"
for part in train val test; do
    test -f "$DATA_DIR/$part.csv" || { echo "Missing $DATA_DIR/$part.csv" >&2; exit 1; }
done
QWEN_FULL_SCORES="$OUT_DIR/qwen_full_scores"
QWEN_SHORT_SCORES="$OUT_DIR/qwen_short_scores"

case "${1:-}" in
    --reuse-scores)
        if [[ ! -d "$QWEN_FULL_SCORES" && -d "$OUT_DIR/v16" ]]; then
            QWEN_FULL_SCORES="$OUT_DIR/v16"
        fi
        if [[ ! -d "$QWEN_SHORT_SCORES" && -d "$OUT_DIR/v18" ]]; then
            QWEN_SHORT_SCORES="$OUT_DIR/v18"
        fi
        ;;
    "")
        python -u src/classic.py --data "$DATA_DIR" --out "$OUT_DIR/classic"
        python -u src/train_ranker.py --data "$DATA_DIR" --out "$OUT_DIR/listwise" --epochs 3 --batch-size 24 --max-length 192 --lr 2e-5 --services-weight 1.5 --seed 42
        python -u src/train_qa.py --data "$DATA_DIR" --out "$OUT_DIR/qa" --epochs 3 --batch-size 16 --max-length 256 --lr 2e-5 --seed 42
        python -u src/qwen.py train --data "$DATA_DIR" --adapter "$OUT_DIR/qwen_short_adapter" --epochs 1 --batch-size 2 --accum 8 --max-length 1024 --other-chats 3000 --lr 1e-4
        python -u src/qwen.py train --data "$DATA_DIR" --adapter "$OUT_DIR/qwen_full_adapter" --epochs 2 --batch-size 2 --accum 8 --max-length 1536 --other-chats 20000 --lr 5e-5
        python -u src/qwen.py score --data "$DATA_DIR" --adapter "$OUT_DIR/qwen_full_adapter" --fallback "$OUT_DIR/listwise" --out "$OUT_DIR/qwen_full_scores" --max-length 1536
        python -u src/qwen.py score --data "$DATA_DIR" --adapter "$OUT_DIR/qwen_short_adapter" --fallback "$OUT_DIR/listwise" --out "$OUT_DIR/qwen_short_scores" --max-length 1024
        ;;
    *) echo "Usage: bash run.sh [--reuse-scores]" >&2; exit 2 ;;
esac
python -u src/blend.py --data "$DATA_DIR" --classic "$OUT_DIR/classic" \
    --neural "$OUT_DIR/listwise" "$OUT_DIR/qa" "$QWEN_FULL_SCORES" "$QWEN_SHORT_SCORES" --out "$FINAL_DIR"
python src/check_submission.py "$DATA_DIR/test.csv" "$FINAL_DIR/answer.csv"
python src/metrics.py "$FINAL_DIR/validation_predictions.csv"
