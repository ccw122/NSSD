#!/usr/bin/env bash
# Student training only. The full pipeline lives in ../run.sh.
# alpha = --logits-shift 0.9
# beta  = --dkd-beta 0.1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}/train"

PYTHON="${PYTHON:-python}"
: "${CUDA_VISIBLE_DEVICES:=0}"
: "${TRAIN_DIR:=${ROOT}/recover/syn_data/imagenet/2}"
: "${VAL_DIR:?Set VAL_DIR to the ImageNet validation directory}"
: "${FKD_PATH:=${ROOT}/relabel/FKD_cutmix_fp16/imagenet/2}"
: "${OUTPUT_DIR:=${ROOT}/train/save/reproduce_E2_B01_T20_S1_K250}"
: "${LOG_DIR:=${ROOT}/logs/reproduce_E2_B01_T20_S1_K250}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
"${PYTHON}" train_FKD.py \
    --dataset imagenet \
    --model resnet18 \
    --input-size 224 \
    --batch-size 100 \
    --epochs 300 \
    --workers 8 \
    --gradient-accumulation-steps 1 \
    --exp-name reproduce_E2_B01_T20_S1_K250 \
    --cos \
    --adamw-lr 0.001 \
    --adamw-weight-decay 0.01 \
    --temperature 20 \
    --train-dir "${TRAIN_DIR}" \
    --val-dir "${VAL_DIR}" \
    --fkd-path "${FKD_PATH}" \
    --fkd_seed 42 \
    --seed 42 \
    --mix-type cutmix \
    --soft-label-mode reuse_head \
    --soft-label-epochs 300 \
    --reuse-phase-epochs 300 \
    --reuse-repeat 6 \
    --topk-k 250 \
    --topk-schedule-starts 0 100 200 \
    --topk-schedule-values 400 250 100 \
    --floor-value -25 \
    --head-alpha 1.0 \
    --head-beta 1.0 \
    --logits-shift 0.9 \
    --distill-mode dkd \
    --dkd-eta 2.0 \
    --dkd-beta 0.1 \
    --output-dir "${OUTPUT_DIR}" \
    --checkpoint-epochs 30 150 290 \
    2>&1 | tee "${LOG_DIR}/run.log"

