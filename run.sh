#!/usr/bin/env bash
# ImageNet student pipeline, starting from synthetic images:
#   1. reuse the synthetic images for experiment -x
#   2. pretrain the ResNet-18 teacher for 100 epochs
#   3. generate 300 epochs of CutMix soft labels
#   4. train the student with alpha=--logits-shift 0.9 and beta=--dkd-beta 0.1
#
# Default run, after the synthetic images are in recover/syn_data/imagenet/<exp>/:
#   bash run.sh -r /path/to/imagenet -u 0
#
# IPC=50 images use experiment 2. IPC=10 images use experiment 4:
#   bash run.sh -x 4 -r /path/to/imagenet -u 0
#
# -f synthesizes images first. The default run keeps the existing synthetic images.
# -r is the ImageNet root, or its parent. It must contain train/ and val/.
# -S alpha / logits-shift. -B beta / dkd-beta. -u GPU index.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"

RUN_SYNTHESIS=false
SEED=42
DATASET="imagenet"
MODEL="resnet18"
EVAL_MODEL="resnet18"
DATA_ROOT=""
EXPERIMENT=2
MODEL_EXP=2
ITERATION=2000
KD_EPOCHS=300
IPC=50
GPU=0
R_WB=1
WB=true
CDA=false
PER_CLASS_BN=true
R_BN=0.01
LR=0.25
PRETRAIN_EPOCHS=100
TEACHER_EPOCH=99
PRETRAIN_BATCH_SIZE=32

REUSE_REPEAT=6
TOPK=250
TOPK_SCHEDULE_STARTS=(0 100 200)
TOPK_SCHEDULE_VALUES=(400 250 100)
LOGITS_SHIFT=0.9
DISTILL_MODE="dkd"
TEMPERATURE=20
DKD_ETA=2.0
DKD_BETA=0.1
CHECKPOINT_EPOCHS=(30 150 290)
TRAIN_EXP_NAME="reproduce_E2_B01_T20_S1_K250"

while getopts ":pfld:m:e:x:y:r:i:z:c:u:b:a:t:L:S:T:E:B:s:" opt; do
  case $opt in
    p) ;;
    f) RUN_SYNTHESIS=true ;;
    l) ;;
    d) DATASET="$OPTARG" ;;
    m) MODEL="$OPTARG" ;;
    e) EVAL_MODEL="$OPTARG" ;;
    x) EXPERIMENT="$OPTARG" ;;
    y) MODEL_EXP="$OPTARG" ;;
    r) DATA_ROOT="$OPTARG" ;;
    i) ITERATION="$OPTARG" ;;
    z) KD_EPOCHS="$OPTARG" ;;
    c) IPC="$OPTARG" ;;
    u) GPU="$OPTARG" ;;
    b) R_BN="$OPTARG" ;;
    a) LR="$OPTARG" ;;
    t) R_WB="$OPTARG" ;;
    L) REUSE_REPEAT="$OPTARG" ;;
    S) LOGITS_SHIFT="$OPTARG" ;;
    T) TEMPERATURE="$OPTARG" ;;
    E) DKD_ETA="$OPTARG" ;;
    B) DKD_BETA="$OPTARG" ;;
    s) SEED="$OPTARG" ;;
    \?) echo "Invalid option -$OPTARG" >&2; exit 1 ;;
    :) echo "Option -$OPTARG requires an argument." >&2; exit 1 ;;
  esac
done

if [ -z "${DATA_ROOT}" ]; then
  echo "Pass -r /path/to/imagenet. The directory, or its imagenet/ child, must contain train/ and val/." >&2
  exit 1
fi

if [ -d "${DATA_ROOT}/train" ] && [ -d "${DATA_ROOT}/val" ]; then
  DATA_PATH="${DATA_ROOT}"
elif [ -d "${DATA_ROOT}/imagenet/train" ] && [ -d "${DATA_ROOT}/imagenet/val" ]; then
  DATA_PATH="${DATA_ROOT}/imagenet"
else
  echo "Could not find train/ and val/ under ${DATA_ROOT}." >&2
  exit 1
fi

TEACHER_CKPT="${ROOT}/pretrain/output/${DATASET}_${MODEL}/${MODEL_EXP}/model_${TEACHER_EPOCH}.pth"
SYN_DIR="${ROOT}/recover/syn_data/${DATASET}/${EXPERIMENT}"
FKD_DIR="${ROOT}/relabel/FKD_cutmix_fp16/${DATASET}/${EXPERIMENT}"
TRAIN_OUTPUT_DIR="${ROOT}/train/save/${TRAIN_EXP_NAME}"
LOG_DIR="${ROOT}/logs/${TRAIN_EXP_NAME}"
mkdir -p "${LOG_DIR}"

soft_labels_ready() {
  local epoch
  [ -d "${FKD_DIR}" ] || return 1
  for epoch in $(seq 0 $((KD_EPOCHS - 1))); do
    [ -d "${FKD_DIR}/epoch_${epoch}" ] || return 1
  done
  return 0
}

ensure_teacher() {
  if [ -s "${TEACHER_CKPT}" ]; then
    echo "Using existing teacher checkpoint: ${TEACHER_CKPT}"
    return 0
  fi
  echo "Teacher checkpoint not found: ${TEACHER_CKPT}"
  echo "Pretraining the teacher for ${PRETRAIN_EPOCHS} epochs."
  cd "${ROOT}/pretrain"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" pretrain.py \
    --dataset "${DATASET}" \
    --model "${MODEL}" \
    --data-path "${DATA_PATH}" \
    --exp-name "${MODEL_EXP}" \
    --opt sgd \
    --lr 0.025 \
    --wd 1e-4 \
    --batch-size "${PRETRAIN_BATCH_SIZE}" \
    --lr-scheduler cosine \
    --epochs "${PRETRAIN_EPOCHS}" \
    --augmix-severity 0 \
    --ra-magnitude 0 \
    2>&1 | tee "${LOG_DIR}/pretrain.log"
  cd "${ROOT}"
  if [ ! -s "${TEACHER_CKPT}" ]; then
    echo "Teacher checkpoint was not written: ${TEACHER_CKPT}" >&2
    exit 1
  fi
}

echo "ImageNet root: ${DATA_PATH}"
echo "Teacher checkpoint: ${TEACHER_CKPT}"
echo "Synthetic images: ${SYN_DIR}"
echo "Soft labels: ${FKD_DIR}"
echo "alpha (logits-shift)=${LOGITS_SHIFT}  beta (dkd-beta)=${DKD_BETA}  eta=${DKD_ETA}  T=${TEMPERATURE}"

if [ "${RUN_SYNTHESIS}" = false ] && { [ ! -d "${SYN_DIR}" ] || [ ! -f "${SYN_DIR}/sample_weights.txt" ]; }; then
  echo "Synthetic images not found: ${SYN_DIR}" >&2
  echo "Extract the released images there, or rerun with -f to synthesize them." >&2
  exit 1
fi

ensure_teacher

if [ "${RUN_SYNTHESIS}" = true ]; then
  cd "${ROOT}/recover"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" data_synthesis_new.py \
    --dataset "${DATASET}" \
    --model "${MODEL}" \
    --ckpt-path "${TEACHER_CKPT}" \
    --real-data-path "${DATA_PATH}" \
    --syn-data-path "${ROOT}/recover/syn_data" \
    --exp-name "${EXPERIMENT}" \
    --wb "${WB}" \
    --ipc "${IPC}" \
    --batch-size 100 \
    --lr "${LR}" \
    --iteration "${ITERATION}" \
    --l2-scale 0 \
    --tv-l2 0 \
    --r-bn "${R_BN}" \
    --verifier \
    --store-best-images \
    --cda "${CDA}" \
    --per-class-bn "${PER_CLASS_BN}" \
    --weight-wb false \
    --r-wb "${R_WB}" \
    2>&1 | tee "${LOG_DIR}/synthesis.log"
  cd "${ROOT}"
fi

if [ ! -d "${SYN_DIR}" ] || [ ! -f "${SYN_DIR}/sample_weights.txt" ]; then
  echo "Synthetic images not found: ${SYN_DIR}" >&2
  echo "Extract the released images there, or rerun with -f to synthesize them." >&2
  exit 1
fi

echo "Generating ${KD_EPOCHS} epochs of soft labels from ${SYN_DIR}"
cd "${ROOT}/relabel"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" generate_soft_label.py \
  --dataset "${DATASET}" \
  --model "${MODEL}" \
  --exp-name "${EXPERIMENT}" \
  --ckpt-path "${TEACHER_CKPT}" \
  --batch-size 100 \
  --epochs "${KD_EPOCHS}" \
  --workers 8 \
  --seed "${SEED}" \
  --fkd-seed "${SEED}" \
  --input-size 224 \
  --min-scale-crops 0.08 \
  --max-scale-crops 1 \
  --use-fp16 \
  --fkd-path "${ROOT}/relabel/FKD_cutmix_fp16" \
  --mode fkd_save \
  --mix-type cutmix \
  --data "${SYN_DIR}" \
  2>&1 | tee "${LOG_DIR}/relabel.log"
cd "${ROOT}"
if ! soft_labels_ready; then
  echo "Soft labels are still incomplete under ${FKD_DIR}" >&2
  exit 1
fi

SOFT_LABEL_EPOCHS="$(find -L "${FKD_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'epoch_*' | wc -l)"

cd "${ROOT}/train"
CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" train_FKD.py \
  --dataset "${DATASET}" \
  --model "${EVAL_MODEL}" \
  --input-size 224 \
  --batch-size 100 \
  --epochs "${KD_EPOCHS}" \
  --workers 8 \
  --gradient-accumulation-steps 1 \
  --exp-name "${TRAIN_EXP_NAME}" \
  --cos \
  --adamw-lr 0.001 \
  --adamw-weight-decay 0.01 \
  --temperature "${TEMPERATURE}" \
  --train-dir "${SYN_DIR}" \
  --val-dir "${DATA_PATH}/val" \
  --fkd-path "${FKD_DIR}" \
  --fkd_seed "${SEED}" \
  --seed "${SEED}" \
  --mix-type cutmix \
  --soft-label-mode reuse_head \
  --soft-label-epochs "${SOFT_LABEL_EPOCHS}" \
  --reuse-phase-epochs "${KD_EPOCHS}" \
  --reuse-repeat "${REUSE_REPEAT}" \
  --topk-k "${TOPK}" \
  --topk-schedule-starts "${TOPK_SCHEDULE_STARTS[@]}" \
  --topk-schedule-values "${TOPK_SCHEDULE_VALUES[@]}" \
  --floor-value -25 \
  --head-alpha 1.0 \
  --head-beta 1.0 \
  --logits-shift "${LOGITS_SHIFT}" \
  --distill-mode "${DISTILL_MODE}" \
  --dkd-eta "${DKD_ETA}" \
  --dkd-beta "${DKD_BETA}" \
  --output-dir "${TRAIN_OUTPUT_DIR}" \
  --checkpoint-epochs "${CHECKPOINT_EPOCHS[@]}" \
  2>&1 | tee "${LOG_DIR}/train.log"
cd "${ROOT}"

