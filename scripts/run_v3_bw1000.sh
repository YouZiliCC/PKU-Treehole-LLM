#!/usr/bin/env bash
set -euo pipefail

ROOT="/work/pku_treehole_v3"
SCRIPTS="${ROOT}/scripts"
DATA_V3="${ROOT}/work/datasets_v3"
MODEL="${ROOT}/models/Qwen3.8-27B"
LOGS="${ROOT}/logs"
mkdir -p "${LOGS}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
unset NCCL_TOPO_FILE PYTORCH_HIP_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF || true
export NCCL_IB_DISABLE=1
export NCCL_DEBUG=WARN
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=4

echo "[$(date '+%F %T')] === v3 BW1000 8x64GB-HBM Pipeline Starting (4-Replica x 2-GPU-Split Pure BF16 DDP, ZERO weight all_gather!) ==="

# Remap SFT image paths once for container /work path
if [ ! -f "${DATA_V3}/sft_v3_8fam_bw1000.jsonl" ]; then
    sed 's|/mnt/zhitai/yzl/pku_treehole/data/mmbench_cn/|/work/pku_treehole_v3/data/mmbench_cn/|g' \
        "${DATA_V3}/sft_v3_8fam_train.jsonl" > "${DATA_V3}/sft_v3_8fam_bw1000.jsonl"
    echo "[$(date '+%F %T')] Prepared sft_v3_8fam_bw1000.jsonl"
fi

# 1. Stage 1: Full Era-Weighted DFS CPT (38,400 blocks x 1536 = 58.98M tokens, eff_bs=32, 1200 steps, r=128)
# Identical dataset, batch size, and hyperparameters to sc4 2xA100!
CPT_OUT="${ROOT}/outputs/ckpt_v3_stage1_cpt"
if [ ! -f "${CPT_OUT}/final_adapter/adapter_model.safetensors" ]; then
    RESUME_ARG=""
    LATEST_CKPT=$(ls -dt "${CPT_OUT}"/checkpoint-* 2>/dev/null | head -n 1 || true)
    if [ -n "${LATEST_CKPT}" ]; then
        RESUME_ARG="--resume_from_checkpoint ${LATEST_CKPT}"
        echo "[$(date '+%F %T')] Resuming Stage 1 CPT from ${LATEST_CKPT}"
    fi
    echo "[$(date '+%F %T')] >>> Launching Stage 1 v3 CPT on 8x BW1000 (4x2-GPU MP-DDP, micro_bs=2, ga=4, eff_bs=32, 1200 steps = 58.98M tok, r=128)..."
    torchrun --nproc_per_node=4 --master_port=29831 "${SCRIPTS}/15_train_bw1000_mp_ddp.py" \
        --mode cpt \
        --model_path "${MODEL}" \
        --train_file "${DATA_V3}/cpt_v3_full_train.jsonl" \
        --eval_file "${DATA_V3}/eval_v3_heldout_dfs_recent.jsonl" \
        --output_dir "${CPT_OUT}" \
        --block_size 1536 \
        --max_train_blocks 38400 \
        --max_eval_blocks 160 \
        --micro_batch_size 2 \
        --grad_accum 4 \
        --lr 8e-5 \
        --lora_r 128 \
        --lora_alpha 256 \
        --split_layer 35 \
        --warmup_steps 40 \
        --eval_steps 150 \
        --save_steps 150 \
        --save_total_limit 2 \
        ${RESUME_ARG} \
        2>&1 | tee "${LOGS}/v3_bw1000_stage1_cpt.log"
    echo "[$(date '+%F %T')] <<< Stage 1 v3 CPT DONE on 8x BW1000!"
fi

# 2. Stage 2: Full 60,213 8-Family SFT (4x2-GPU MP-DDP, micro_bs=1, ga=16, eff_bs=64)
SFT_OUT="${ROOT}/outputs/ckpt_v3_stage2_sft"
if [ ! -f "${SFT_OUT}/final_adapter/adapter_model.safetensors" ]; then
    RESUME_ARG=""
    LATEST_CKPT=$(ls -dt "${SFT_OUT}"/checkpoint-* 2>/dev/null | head -n 1 || true)
    if [ -n "${LATEST_CKPT}" ]; then
        RESUME_ARG="--resume_from_checkpoint ${LATEST_CKPT}"
        echo "[$(date '+%F %T')] Resuming Stage 2 SFT from ${LATEST_CKPT}"
    fi
    echo "[$(date '+%F %T')] >>> Launching Stage 2 v3 8-Family SFT on 8x BW1000 (4x2-GPU MP-DDP, full 60.2K samples, eff_bs=64)..."
    torchrun --nproc_per_node=4 --master_port=29832 "${SCRIPTS}/15_train_bw1000_mp_ddp.py" \
        --mode sft \
        --model_path "${MODEL}" \
        --cpt_adapter_dir "${CPT_OUT}/final_adapter" \
        --train_file "${DATA_V3}/sft_v3_8fam_bw1000.jsonl" \
        --output_dir "${SFT_OUT}" \
        --block_size 1536 \
        --max_samples 65000 \
        --val_size 300 \
        --micro_batch_size 1 \
        --grad_accum 16 \
        --split_layer 35 \
        --lr 4.5e-5 \
        --warmup_steps 30 \
        --eval_steps 150 \
        --save_steps 150 \
        --save_total_limit 2 \
        ${RESUME_ARG} \
        2>&1 | tee "${LOGS}/v3_bw1000_stage2_sft.log"
    echo "[$(date '+%F %T')] <<< Stage 2 v3 SFT DONE on 8x BW1000!"
fi

echo "[$(date '+%F %T')] === BW1000 8x64GB TRAINING STAGES COMPLETE ==="
