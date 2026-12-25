#!/usr/bin/env python3
"""
Merge Qwen3.8-27B + v3 Stage 2 SFT LoRA (r=128) into standalone BF16 weights on /ocean (12TB shared storage),
ready for sc1 NF4 inference hot-swap!
"""

import os
import time
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
ADAPTER_PATH = os.environ.get("V3_ADAPTER", "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_v3_stage2_sft/final_adapter")
OUT_DIR = os.environ.get("MERGED_OUT", "/ocean/yzl/pku_treehole/merged_treehole_27b_v3")

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"[Merge v3] Loading base {MODEL_PATH} in BF16 on CPU...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    print(f"[Merge v3] Loading LoRA adapter {ADAPTER_PATH}...", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    print("[Merge v3] Merging weights...", flush=True)
    model = model.merge_and_unload()
    print(f"[Merge v3] Saving merged BF16 model to {OUT_DIR}...", flush=True)
    model.save_pretrained(OUT_DIR, safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(OUT_DIR)
    print(f"[Merge v3] DONE in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)

if __name__ == "__main__":
    main()
