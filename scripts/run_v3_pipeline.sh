#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/zhitai/yzl/pku_treehole"
SCRIPTS="${ROOT}/scripts"
DATA_V3="${ROOT}/work/datasets_v3"
LOGS="${ROOT}/logs"
mkdir -p "${LOGS}"

source "${ROOT}/.venv/bin/activate"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

get_free_gpu_list() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F',' '$2+0 < 1500 {gsub(/ /,"",$1); print $1}' \
        | paste -sd',' -
}

# Require >=2 GPUs to stay continuously idle (<1500 MiB) for 90 consecutive seconds (3 x 30s)
# so we NEVER jump into a 5-second gap between someone else's chained `&&` commands!
acquire_free_gpus() {
    local prev_set=""
    local stable_hits=0
    while true; do
        local cur_set
        cur_set=$(get_free_gpu_list)
        local nfree=0
        if [ -n "${cur_set}" ]; then
            nfree=$(echo "${cur_set}" | awk -F',' '{print NF}')
        fi

        if [ "${nfree}" -ge 2 ]; then
            if [ "${cur_set}" = "${prev_set}" ]; then
                stable_hits=$((stable_hits + 1))
            else
                prev_set="${cur_set}"
                stable_hits=1
            fi
            echo "[$(date '+%F %T')] Detected ${nfree}/4 free GPUs (${cur_set}), stability check ${stable_hits}/3..."
            if [ "${stable_hits}" -ge 3 ]; then
                if [ "${nfree}" -ge 4 ]; then
                    SELECTED_GPUS=$(echo "${cur_set}" | cut -d',' -f1-4)
                    SELECTED_NGPU=4
                else
                    SELECTED_GPUS=$(echo "${cur_set}" | cut -d',' -f1-2)
                    SELECTED_NGPU=2
                fi
                echo "[$(date '+%F %T')] Confirmed stable free GPUs=${SELECTED_GPUS} (ngpu=${SELECTED_NGPU}) for 90s!"
                return 0
            fi
            sleep 30
        else
            prev_set=""
            stable_hits=0
            echo "[$(date '+%F %T')] Waiting for >=2 free A100 GPUs on sc4 (currently ${nfree}/4 free)..."
            sleep 60
        fi
    done
}

# Run a stage with automatic retry if an external job collides during startup
run_stage_with_retry() {
    local stage_name="$1"
    local done_marker="$2"
    shift 2
    local attempt=0
    while [ ! -f "${done_marker}" ]; do
        attempt=$((attempt + 1))
        acquire_free_gpus
        local t_start
        t_start=$(date +%s)
        set +e
        "$@"
        local rc=$?
        set -e
        local elapsed=$(( $(date +%s) - t_start ))
        if [ "${rc}" -eq 0 ] && [ -f "${done_marker}" ]; then
            echo "[$(date '+%F %T')] <<< ${stage_name} DONE in ${elapsed}s!"
            return 0
        fi
        echo "[$(date '+%F %T')] WARN: ${stage_name} attempt #${attempt} exited rc=${rc} after ${elapsed}s; waiting 180s before re-acquiring free GPUs..."
        if [ "${attempt}" -ge 6 ]; then
            echo "[$(date '+%F %T')] ERROR: ${stage_name} failed ${attempt} times, stopping for manual inspection."
            return 1
        fi
        sleep 180
    done
}

run_cpt() {
    local cpt_ga=$((32 / SELECTED_NGPU))
    local resume_arg=""
    local latest_ckpt
    latest_ckpt=$(ls -dt "${CPT_OUT}"/checkpoint-* 2>/dev/null | head -n 1 || true)
    if [ -n "${latest_ckpt}" ]; then
        resume_arg="--resume_from_checkpoint ${latest_ckpt}"
        echo "[$(date '+%F %T')] Resuming Stage 1 CPT from ${latest_ckpt}"
    fi
    echo "[$(date '+%F %T')] >>> Launching Stage 1 v3 CPT on GPUs=${SELECTED_GPUS} (ngpu=${SELECTED_NGPU}, grad_accum=${cpt_ga}, eff_bs=32, 58.98M tokens, r=128)..."
    CUDA_VISIBLE_DEVICES="${SELECTED_GPUS}" torchrun --nproc_per_node="${SELECTED_NGPU}" --master_port=29631 "${SCRIPTS}/04_train_cpt.py" \
        --model_path "${ROOT}/models/Qwen3.8-27B" \
        --train_file "${DATA_V3}/cpt_v3_full_train.jsonl" \
        --eval_file "${DATA_V3}/eval_v3_heldout_dfs_recent.jsonl" \
        --output_dir "${CPT_OUT}" \
        --deepspeed "${SCRIPTS}/ds_zero2.json" \
        --block_size 1536 \
        --max_train_blocks 38400 \
        --max_eval_blocks 160 \
        --micro_batch_size 1 \
        --grad_accum "${cpt_ga}" \
        --lr 8e-5 \
        --lora_r 128 \
        --lora_alpha 256 \
        --num_epochs 1.0 \
        --warmup_steps 40 \
        --eval_steps 150 \
        --save_steps 200 \
        --save_total_limit 2 \
        ${resume_arg} \
        2>&1 | tee "${LOGS}/v3_stage1_cpt.log"
}

run_sft() {
    local sft_ga=$((64 / SELECTED_NGPU))
    local resume_arg=""
    local latest_ckpt
    latest_ckpt=$(ls -dt "${SFT_OUT}"/checkpoint-* 2>/dev/null | head -n 1 || true)
    if [ -n "${latest_ckpt}" ]; then
        resume_arg="--resume_from_checkpoint ${latest_ckpt}"
        echo "[$(date '+%F %T')] Resuming Stage 2 SFT from ${latest_ckpt}"
    fi
    echo "[$(date '+%F %T')] >>> Launching Stage 2 v3 8-Family SFT on GPUs=${SELECTED_GPUS} (ngpu=${SELECTED_NGPU}, grad_accum=${sft_ga}, eff_bs=64)..."
    CUDA_VISIBLE_DEVICES="${SELECTED_GPUS}" torchrun --nproc_per_node="${SELECTED_NGPU}" --master_port=29632 "${SCRIPTS}/05_train_sft.py" \
        --model_path "${ROOT}/models/Qwen3.8-27B" \
        --cpt_adapter_dir "${CPT_OUT}/final_adapter" \
        --train_file "${DATA_V3}/sft_v3_8fam_train.jsonl" \
        --output_dir "${SFT_OUT}" \
        --deepspeed "${SCRIPTS}/ds_zero2.json" \
        --max_samples 65000 \
        --max_length 1536 \
        --grad_accum "${sft_ga}" \
        --lr 4.5e-5 \
        --num_epochs 1.0 \
        --warmup_steps 30 \
        --eval_steps 150 \
        --save_steps 200 \
        --save_total_limit 2 \
        --val_size 300 \
        ${resume_arg} \
        2>&1 | tee "${LOGS}/v3_stage2_sft.log"
}

run_eval() {
    local eval_gpus
    eval_gpus=$(echo "${SELECTED_GPUS}" | cut -d',' -f1,2)
    echo "[$(date '+%F %T')] >>> Launching Stage 3 Eval (v2_final vs v3) on GPUs=${eval_gpus}..."
    CUDA_VISIBLE_DEVICES="${eval_gpus}" python3 -u "${SCRIPTS}/13_eval_v3_vs_v2.py" 2>&1 | tee "${LOGS}/v3_eval_ab.log"
}

echo "[$(date '+%F %T')] === v3 Full Pipeline Starting (90s Debounce + Auto-Resume + Ports 29631/29632) ==="

CPT_OUT="${ROOT}/outputs/ckpt_v3_stage1_cpt"
SFT_OUT="${ROOT}/outputs/ckpt_v3_stage2_sft"

run_stage_with_retry "Stage 1 v3 CPT" "${CPT_OUT}/final_adapter/adapter_model.safetensors" run_cpt
run_stage_with_retry "Stage 2 v3 SFT" "${SFT_OUT}/final_adapter/adapter_model.safetensors" run_sft
run_stage_with_retry "Stage 3 Eval v2 vs v3" "${ROOT}/outputs/eval_v3_ab/v2_vs_v3_summary.json" run_eval

if [ ! -f "/ocean/yzl/pku_treehole/merged_treehole_27b_v3/model.safetensors.index.json" ]; then
    echo "[$(date '+%F %T')] >>> Merging v3 weights to /ocean/yzl/pku_treehole/merged_treehole_27b_v3..."
    python3 -u "${SCRIPTS}/14_merge_v3.py" 2>&1 | tee "${LOGS}/v3_merge.log"
    echo "[$(date '+%F %T')] <<< Merge DONE!"
fi

echo "[$(date '+%F %T')] === ALL v3 PIPELINE STAGES COMPLETE ==="
