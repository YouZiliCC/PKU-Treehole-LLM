#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/yzl/pku_treehole_v3"
SCRIPTS="${ROOT}/scripts"
DATA_V3="${ROOT}/work/datasets_v3"
MODEL="/zfs/models/huggingface/Qwen3.8-27B"
LOGS="${ROOT}/logs"
mkdir -p "${LOGS}"

source "${ROOT}/.venv/bin/activate"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# NOTE: Do NOT set expandable_segments:True on ROCm 7.2 RDNA3 (leaks KFD VA space on W7800!)
unset PYTORCH_HIP_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF || true
export NCCL_DEBUG=WARN
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5
export OMP_NUM_THREADS=4

echo "[$(date '+%F %T')] === v3 sc2 6xW7800-48GB Pipeline Starting (BF16 ZeRO-3 + FLA Triton, 288GB VRAM) ==="

# Remap SFT image paths once for sc2 local path
if [ ! -f "${DATA_V3}/sft_v3_8fam_sc2.jsonl" ]; then
    sed 's|/mnt/zhitai/yzl/pku_treehole/data/mmbench_cn/|/home/yzl/pku_treehole_v3/data/mmbench_cn/|g' \
        "${DATA_V3}/sft_v3_8fam_train.jsonl" > "${DATA_V3}/sft_v3_8fam_sc2.jsonl"
    echo "[$(date '+%F %T')] Prepared sft_v3_8fam_sc2.jsonl"
fi

# 1. Stage 1: Era-Weighted DFS CPT (300 steps x 36 eff_bs x 1536 = 16.59M tokens = 2.8x v2, LoRA r=128, ~9.9h)
CPT_OUT="${ROOT}/outputs/ckpt_v3_stage1_cpt"
if [ ! -f "${CPT_OUT}/final_adapter/adapter_model.safetensors" ]; then
    RESUME_ARG=""
    LATEST_CKPT=$(ls -dt "${CPT_OUT}"/checkpoint-* 2>/dev/null | head -n 1 || true)
    if [ -n "${LATEST_CKPT}" ]; then
        RESUME_ARG="--resume_from_checkpoint ${LATEST_CKPT}"
        echo "[$(date '+%F %T')] Resuming Stage 1 CPT from ${LATEST_CKPT}"
    fi
    echo "[$(date '+%F %T')] >>> Launching Stage 1 v3 CPT on 6x W7800-48GB (ZeRO-3 + FLA, micro_bs=2, ga=3, eff_bs=36, 300 steps = 16.59M tok, r=128)..."
    torchrun --nproc_per_node=6 --master_port=29731 "${SCRIPTS}/04_train_cpt.py" \
        --model_path "${MODEL}" \
        --train_file "${DATA_V3}/cpt_v3_full_train.jsonl" \
        --eval_file "${DATA_V3}/eval_v3_heldout_dfs_recent.jsonl" \
        --output_dir "${CPT_OUT}" \
        --deepspeed "${SCRIPTS}/ds_zero3_w7800.json" \
        --block_size 1536 \
        --max_train_blocks 38400 \
        --max_eval_blocks 160 \
        --micro_batch_size 2 \
        --grad_accum 3 \
        --lr 9e-5 \
        --lora_r 128 \
        --lora_alpha 256 \
        --max_steps 300 \
        --warmup_steps 20 \
        --eval_steps 100 \
        --save_steps 100 \
        --save_total_limit 2 \
        ${RESUME_ARG} \
        2>&1 | tee "${LOGS}/v3_sc2_stage1_cpt.log"
    echo "[$(date '+%F %T')] <<< Stage 1 v3 CPT DONE on sc2!"
fi

# 2. Stage 2: 8-Family Pure Tree-Chain + Multi-#tag + Cross-Hole Citation SFT (36,000 balanced samples, ~540 steps, ~9.5h)
SFT_OUT="${ROOT}/outputs/ckpt_v3_stage2_sft"
if [ ! -f "${SFT_OUT}/final_adapter/adapter_model.safetensors" ]; then
    RESUME_ARG=""
    LATEST_CKPT=$(ls -dt "${SFT_OUT}"/checkpoint-* 2>/dev/null | head -n 1 || true)
    if [ -n "${LATEST_CKPT}" ]; then
        RESUME_ARG="--resume_from_checkpoint ${LATEST_CKPT}"
        echo "[$(date '+%F %T')] Resuming Stage 2 SFT from ${LATEST_CKPT}"
    fi
    echo "[$(date '+%F %T')] >>> Launching Stage 2 v3 8-Family SFT on 6x W7800-48GB (ZeRO-3 + FLA, 36K samples, eff_bs=66)..."
    torchrun --nproc_per_node=6 --master_port=29732 "${SCRIPTS}/05_train_sft.py" \
        --model_path "${MODEL}" \
        --cpt_adapter_dir "${CPT_OUT}/final_adapter" \
        --train_file "${DATA_V3}/sft_v3_8fam_sc2.jsonl" \
        --output_dir "${SFT_OUT}" \
        --deepspeed "${SCRIPTS}/ds_zero3_w7800.json" \
        --max_samples 36000 \
        --max_length 1536 \
        --grad_accum 11 \
        --lr 5e-5 \
        --num_epochs 1.0 \
        --warmup_steps 25 \
        --eval_steps 180 \
        --save_steps 180 \
        --save_total_limit 2 \
        --val_size 250 \
        ${RESUME_ARG} \
        2>&1 | tee "${LOGS}/v3_sc2_stage2_sft.log"
    echo "[$(date '+%F %T')] <<< Stage 2 v3 SFT DONE on sc2!"
fi

echo "[$(date '+%F %T')] === sc2 W7800 TRAINING STAGES COMPLETE ==="
