#!/usr/bin/env bash
set -e

# Few-Shot Calibration One-Click Cloud Runner
# Suitable for Tencent Cloud HAI / AutoDL / Linux GPU servers

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_DIR="${DATA_DIR:-./data}"
CKPT_DIR="${CKPT_DIR:-./checkpoints}"
OUT_DIR="${OUT_DIR:-./outputs}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-auto}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAML_WORKERS="${MAML_WORKERS:-2}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${DATA_DIR}" "${CKPT_DIR}" "${OUT_DIR}"

log_step() {
    local step="$1"
    local title="$2"
    echo ""
    echo "========================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${step} ${title}"
    echo "========================================================================"
}

START_TS=$(date +%s)

log_step "[1/7]" "Preparing mini-ImageNet dataset (HF mirror / ModelScope / local)"
"${PYTHON_BIN}" prepare_data.py \
    --data_dir "${DATA_DIR}" \
    --source "auto" \
    --seed "${SEED}"

log_step "[2/7]" "Training Baseline (ResNet18 + Linear Fine-Tuning)"
"${PYTHON_BIN}" train_baseline.py \
    --data_dir "${DATA_DIR}" \
    --epochs 40 \
    --batch_size 128 \
    --lr 0.05 \
    --weight_decay 5e-4 \
    --num_workers "${NUM_WORKERS}" \
    --seed "${SEED}" \
    --test_episodes 600 \
    --n_way 5 \
    --k_shot 5 \
    --q_query 15 \
    --ft_steps 50 \
    --ft_lr 0.01 \
    --save_dir "${CKPT_DIR}" \
    --output_dir "${OUT_DIR}" \
    --device "${DEVICE}"

log_step "[3/7]" "Training Base Backbone 1/2: ResNet12 (Standard CE)"
"${PYTHON_BIN}" train_base.py \
    --data_dir "${DATA_DIR}" \
    --epochs 60 \
    --batch_size 128 \
    --lr 0.05 \
    --weight_decay 5e-4 \
    --num_workers "${NUM_WORKERS}" \
    --seed "${SEED}" \
    --val_episodes 100 \
    --save_name "resnet12_ce" \
    --save_dir "${CKPT_DIR}" \
    --output_dir "${OUT_DIR}" \
    --device "${DEVICE}"

log_step "[4/7]" "Training Base Backbone 2/2: ResNet12 (CE + AlignLoss + CalUnit)"
"${PYTHON_BIN}" train_base.py \
    --data_dir "${DATA_DIR}" \
    --epochs 60 \
    --batch_size 128 \
    --lr 0.05 \
    --weight_decay 5e-4 \
    --num_workers "${NUM_WORKERS}" \
    --seed "${SEED}" \
    --use_align_loss \
    --use_cal_unit \
    --lambda_align 0.2 \
    --intra_weight 1.0 \
    --inter_weight 0.5 \
    --val_episodes 100 \
    --save_name "resnet12_align" \
    --save_dir "${CKPT_DIR}" \
    --output_dir "${OUT_DIR}" \
    --device "${DEVICE}"

log_step "[5/7]" "Training Meta-Learning Reference: FOMAML (ResNet12)"
"${PYTHON_BIN}" train_maml.py \
    --data_dir "${DATA_DIR}" \
    --epochs 60 \
    --episodes_per_epoch 100 \
    --meta_batch_size 4 \
    --n_way 5 \
    --k_shot 5 \
    --q_query 15 \
    --inner_lr 0.01 \
    --inner_steps 5 \
    --outer_lr 0.001 \
    --val_episodes 100 \
    --test_episodes 600 \
    --num_workers "${MAML_WORKERS}" \
    --seed "${SEED}" \
    --save_dir "${CKPT_DIR}" \
    --output_dir "${OUT_DIR}" \
    --device "${DEVICE}"

log_step "[6/7]" "Running Ablation & Hyperparameter Sensitivity Evaluation"
"${PYTHON_BIN}" eval_ablation.py \
    --data_dir "${DATA_DIR}" \
    --checkpoints_dir "${CKPT_DIR}" \
    --output_dir "${OUT_DIR}" \
    --test_episodes 600 \
    --q_query 15 \
    --top_k 2 \
    --alpha 0.21 \
    --beta 0.5 \
    --apu_iters 3 \
    --apu_temp 10.0 \
    --apu_momentum 0.5 \
    --seed "${SEED}" \
    --device "${DEVICE}"

log_step "[7/7]" "Generating Publication Figures, Summary Tables & Packaging results.zip"
"${PYTHON_BIN}" plot_results.py --output_dir "${OUT_DIR}"

if command -v zip >/dev/null 2>&1; then
    rm -f results.zip
    zip -r results.zip "${OUT_DIR}"
else
    echo "[Info] 'zip' binary not found, using Python zipfile fallback..."
    "${PYTHON_BIN}" -c "
import os, zipfile
out_dir = '${OUT_DIR}'
with zipfile.ZipFile('results.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(out_dir):
        for f in files:
            full = os.path.join(root, f)
            zf.write(full, os.path.relpath(full, '.'))
print('Created results.zip successfully.')
"
fi

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
echo ""
echo "========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] All 7 steps finished in ${ELAPSED}s!"
echo "Figures:       ${OUT_DIR}/figures/"
echo "Metrics:       ${OUT_DIR}/metrics/"
echo "Summary Table: ${OUT_DIR}/summary_table.md"
echo "Archive:       ${SCRIPT_DIR}/results.zip"
echo "========================================================================"
