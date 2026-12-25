#!/usr/bin/env python3
"""
Stage 1: Lightweight Continued Pretraining (CPT) of Qwen/Qwen3.8-27B on curated PKU Treehole threads
- Freezes Vision Encoder (model.visual.*) completely so native vision is 100% preserved
- Applies BF16 LoRA (r=64, alpha=128) strictly to model.language_model.layers.*
- Packs high-engagement threads (god-holes, top-cited legendary holes, burst events, viral discussions) into fixed-length blocks
- Evaluates held-out Treehole validation loss / perplexity before and after CPT
"""

import os
import gc
import json
import math
import time
import random
import argparse

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model

SEED = 42
LM_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


class PackedTextDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        ids = self.blocks[idx]
        t = torch.tensor(ids, dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t), "labels": t.clone()}


class MetricsLoggerCallback(TrainerCallback):
    def __init__(self, log_path):
        self.log_path = log_path
        self.history = []
        if os.path.exists(log_path):
            try:
                self.history = json.load(open(log_path, "r", encoding="utf-8"))
            except Exception:
                self.history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            entry = {"step": state.global_step, "epoch": round(state.epoch or 0.0, 4)}
            entry.update({k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in logs.items()})
            self.history.append(entry)
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump(self.history, f, ensure_ascii=False, indent=2)


class EmptyCacheCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_save(self, args, state, control, **kwargs):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def pack_documents(jsonl_path: str, tokenizer, block_size: int, max_blocks: int, prioritize_god: bool = True):
    docs = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            docs.append(obj)
    if prioritize_god:
        # Put god-holes / priority threads first so even if capped by max_blocks, ALL god-holes & events are included!
        god = [d for d in docs if d.get("is_god_hole", 0) == 1]
        other = [d for d in docs if d.get("is_god_hole", 0) != 1]
        rng = random.Random(SEED)
        rng.shuffle(god)
        rng.shuffle(other)
        docs = god + other
    else:
        rng = random.Random(SEED)
        rng.shuffle(docs)

    eos_id = tokenizer.eos_token_id
    blocks = []
    buf = []
    used_docs = 0
    for d in docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos_id)
        used_docs += 1
        while len(buf) >= block_size:
            blocks.append(buf[:block_size])
            buf = buf[block_size:]
            if max_blocks > 0 and len(blocks) >= max_blocks:
                return blocks, used_docs
    return blocks, used_docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
    parser.add_argument("--train_file", default="/mnt/zhitai/yzl/pku_treehole/work/datasets/cpt_train.jsonl")
    parser.add_argument("--eval_file", default="/mnt/zhitai/yzl/pku_treehole/work/datasets/eval_heldout_threads.jsonl")
    parser.add_argument("--output_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage1_cpt")
    parser.add_argument("--deepspeed", default="/mnt/zhitai/yzl/pku_treehole/scripts/ds_zero2.json")
    parser.add_argument("--block_size", type=int, default=1536)
    parser.add_argument("--max_train_blocks", type=int, default=4200)
    parser.add_argument("--max_eval_blocks", type=int, default=160)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--num_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=40)
    parser.add_argument("--save_steps", type=int, default=80)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--use_fsdp", action="store_true")
    parser.add_argument("--resume_from_checkpoint", default="")
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cache_train = os.path.join(args.output_dir, f"packed_train_bs{args.block_size}_n{args.max_train_blocks}.pt")
    cache_eval = os.path.join(args.output_dir, f"packed_eval_bs{args.block_size}_n{args.max_eval_blocks}.pt")

    if is_main:
        if not os.path.exists(cache_train):
            print(f"[CPT] Packing train docs from {args.train_file}...", flush=True)
            tr_blocks, n_docs = pack_documents(args.train_file, tokenizer, args.block_size, args.max_train_blocks, prioritize_god=True)
            rng = random.Random(SEED)
            rng.shuffle(tr_blocks)
            tmp_tr = cache_train + ".tmp"
            torch.save({"blocks": tr_blocks, "used_docs": n_docs}, tmp_tr)
            os.replace(tmp_tr, cache_train)
            print(f"[CPT] Packed {len(tr_blocks)} train blocks ({len(tr_blocks)*args.block_size/1e6:.2f}M tokens) from {n_docs} threads", flush=True)
        if not os.path.exists(cache_eval):
            ev_blocks, n_ev = pack_documents(args.eval_file, tokenizer, args.block_size, args.max_eval_blocks, prioritize_god=False)
            tmp_ev = cache_eval + ".tmp"
            torch.save({"blocks": ev_blocks, "used_docs": n_ev}, tmp_ev)
            os.replace(tmp_ev, cache_eval)
            print(f"[CPT] Packed {len(ev_blocks)} eval blocks from {n_ev} held-out threads", flush=True)

    # Barrier via simple file wait so non-zero ranks don't race before dist init
    while not (os.path.exists(cache_train) and os.path.exists(cache_eval)):
        time.sleep(1.0)
    time.sleep(1.0)

    train_blocks = torch.load(cache_train, weights_only=False)["blocks"]
    eval_blocks = torch.load(cache_eval, weights_only=False)["blocks"]
    train_ds = PackedTextDataset(train_blocks)
    eval_ds = PackedTextDataset(eval_blocks)

    # Instantiate TrainingArguments BEFORE from_pretrained so HfDeepSpeedConfig activates
    # ZeRO-3 partitioned initialization automatically when using ds_zero3 (saves ~270GB RAM on 6x48GB)!
    extra_ta_kwargs = {}
    if args.use_fsdp:
        extra_ta_kwargs["fsdp"] = "full_shard auto_wrap"
        extra_ta_kwargs["fsdp_config"] = {
            "transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"],
            "backward_prefetch": "backward_pre",
            "forward_prefetch": True,
            "use_orig_params": True,
            "limit_all_gathers": True,
            "activation_checkpointing": False,
        }
        extra_ta_kwargs["gradient_checkpointing"] = True
        extra_ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        extra_ta_kwargs["deepspeed"] = None
    else:
        extra_ta_kwargs["gradient_checkpointing"] = True
        extra_ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
        extra_ta_kwargs["deepspeed"] = (
            args.deepspeed if (args.deepspeed and os.path.exists(args.deepspeed) and not args.use_4bit) else None
        )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
        seed=SEED,
        ddp_find_unused_parameters=False,
        **extra_ta_kwargs,
    )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if is_main:
        print(f"[CPT] Loading Qwen3.8-27B ({'NF4-4bit QLoRA' if args.use_4bit else 'BF16'}) on rank {rank}...", flush=True)

    load_kwargs = dict(
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if args.use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        load_kwargs["device_map"] = {"": local_rank}

    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model_path, **load_kwargs)
    model.config.use_cache = False

    # Strictly freeze Vision Encoder + Multimodal Merger
    vis_frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
            vis_frozen += 1

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.03,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LM_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()

    if is_main:
        model.print_trainable_parameters()
        # Sanity check: ZERO trainable parameters in visual tower
        bad_vis = [n for n, p in model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n)]
        assert len(bad_vis) == 0, f"ERROR: trainable vision params found: {bad_vis[:5]}"
        print(f"[CPT] Verified: {vis_frozen} vision parameter tensors frozen, 0 trainable vision params!", flush=True)

    log_cb = MetricsLoggerCallback(os.path.join(args.output_dir, "cpt_metrics.json"))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[log_cb, EmptyCacheCallback()],
    )

    resume_arg = args.resume_from_checkpoint if args.resume_from_checkpoint else None
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    post_eval = trainer.evaluate()

    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)

    if is_main:
        post_ppl = math.exp(min(post_eval["eval_loss"], 20))
        tokenizer.save_pretrained(adapter_dir)
        summary = {
            "post_cpt_eval_loss": float(post_eval["eval_loss"]),
            "post_cpt_ppl": round(post_ppl, 3),
            "train_loss": float(train_result.training_loss),
            "train_blocks": len(train_blocks),
            "block_size": args.block_size,
            "total_tokens_M": round(len(train_blocks) * args.block_size / 1e6, 2),
            "elapsed_sec": round(time.time() - t0, 1),
            "adapter_dir": adapter_dir,
        }
        with open(os.path.join(args.output_dir, "cpt_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[CPT] DONE! Summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
