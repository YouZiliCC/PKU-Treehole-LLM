#!/usr/bin/env python3
"""
Stage 2: Multi-Task Style + Slang + Event Memory + Multimodal Vision SFT for Qwen/Qwen3.8-27B
- Continues cleanly from Stage 1 CPT LoRA adapter (preserving domain distribution & god-hole memory)
- Strictly freezes Vision Encoder (model.visual.*) while training LLM LoRA on BOTH text & real images
- Exact assistant-only label masking aligned with Qwen3.8-27B enable_thinking=False template
- Handles mixed text-only and image+text samples cleanly (micro_batch_size=1 + DeepSpeed ZeRO-2)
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
from torch.utils.data import Dataset, Sampler
from PIL import Image
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, PeftModel, get_peft_model

SEED = 42
LM_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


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


def find_subseq_all(seq: list, sub: list):
    res = []
    n, m = len(seq), len(sub)
    if m == 0 or n < m:
        return res
    i = 0
    while i <= n - m:
        if seq[i:i+m] == sub:
            res.append(i)
            i += m
        else:
            i += 1
    return res


class TreeholeMixedSFTDataset(Dataset):
    def __init__(self, records, processor, max_length=1536, max_image_side=560):
        self.records = records
        self.processor = processor
        self.tok = processor.tokenizer
        self.max_length = max_length
        self.max_image_side = max_image_side

        # Exact token patterns for assistant turn boundaries in Qwen3.8-27B enable_thinking=False
        self.asst_think_prefix = self.tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        self.asst_plain_prefix = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end_id = self.tok.convert_tokens_to_ids("<|im_end|>")

    def __len__(self):
        return len(self.records)

    def _build_labels(self, input_ids: list) -> list:
        labels = [-100] * len(input_ids)
        # First check full prefix with empty think block
        starts = find_subseq_all(input_ids, self.asst_think_prefix)
        plen = len(self.asst_think_prefix)
        if not starts:
            starts = find_subseq_all(input_ids, self.asst_plain_prefix)
            plen = len(self.asst_plain_prefix)

        n = len(input_ids)
        for s in starts:
            ans_start = s + plen
            # Unmask until <|im_end|> (inclusive)
            j = ans_start
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == self.im_end_id:
                    break
                j += 1
        return labels

    def __getitem__(self, idx):
        rec = self.records[idx]
        msgs = rec["messages"]
        img_path = rec.get("image_path")

        text = self.processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )

        if img_path and os.path.exists(img_path):
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((self.max_image_side, self.max_image_side))
            enc = self.processor(
                text=[text],
                images=[im],
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = enc["input_ids"][0]
            attention_mask = enc["attention_mask"][0]
            labels = torch.tensor(self._build_labels(input_ids.tolist()), dtype=torch.long)
            item = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "pixel_values": enc["pixel_values"],
                "image_grid_thw": enc["image_grid_thw"],
            }
            if "mm_token_type_ids" in enc:
                item["mm_token_type_ids"] = enc["mm_token_type_ids"][0]
            return item
        else:
            enc = self.tok(
                text,
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )
            input_ids = enc["input_ids"][0]
            attention_mask = enc["attention_mask"][0]
            labels = torch.tensor(self._build_labels(input_ids.tolist()), dtype=torch.long)
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }


class ModalityGroupedSampler(Sampler):
    """
    Global sampler that groups indices into consecutive blocks of size `group_size` (= world_size),
    where every block is EITHER 100% multimodal (has existing image_path) OR 100% text-only.
    When accelerate wraps this sampler with BatchSamplerShard(split_batches=False), every micro-step
    across all ranks runs the EXACT same modality—preventing ZeRO-3 deadlocks on frozen visual towers
    and eliminating mixed-modality straggler sync waits.
    """
    def __init__(self, dataset, group_size=1, shuffle=True, seed=42):
        self.dataset = dataset
        self.group_size = max(1, int(group_size))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.vis_indices = []
        self.txt_indices = []
        for idx, rec in enumerate(dataset.records):
            p = rec.get("image_path")
            if p and os.path.exists(p):
                self.vis_indices.append(idx)
            else:
                self.txt_indices.append(idx)

        self.n_vis_groups = math.ceil(len(self.vis_indices) / self.group_size) if self.vis_indices else 0
        self.n_txt_groups = math.ceil(len(self.txt_indices) / self.group_size) if self.txt_indices else 0
        self.total_len = (self.n_vis_groups + self.n_txt_groups) * self.group_size

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.total_len

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        g = self.group_size
        blocks = []
        for pool in (self.vis_indices, self.txt_indices):
            if not pool:
                continue
            items = list(pool)
            if self.shuffle:
                rng.shuffle(items)
            rem = len(items) % g
            if rem != 0:
                need = g - rem
                pad = [items[i % len(items)] for i in range(need)]
                items.extend(pad)
            for i in range(0, len(items), g):
                blocks.append(items[i:i + g])
        if self.shuffle:
            rng.shuffle(blocks)
        flat = [idx for blk in blocks for idx in blk]
        return iter(flat)


class ModalitySyncTrainer(Trainer):
    def _get_train_sampler(self, train_dataset=None):
        ds = train_dataset if train_dataset is not None else self.train_dataset
        if ds is not None and hasattr(ds, "records") and self.args.world_size > 1:
            return ModalityGroupedSampler(
                ds, group_size=self.args.world_size, shuffle=True, seed=self.args.seed
            )
        return super()._get_train_sampler(train_dataset)

    def _get_eval_sampler(self, eval_dataset):
        if eval_dataset is not None and hasattr(eval_dataset, "records") and self.args.world_size > 1:
            return ModalityGroupedSampler(
                eval_dataset, group_size=self.args.world_size, shuffle=False, seed=self.args.seed
            )
        return super()._get_eval_sampler(eval_dataset)


def single_item_collator(features):
    """Collator tailored for micro_batch_size=1 supporting seamless mixed text + vision samples."""
    assert len(features) == 1, "Use per_device_train_batch_size=1 with gradient_accumulation_steps for mixed text+vision!"
    f = features[0]
    batch = {
        "input_ids": f["input_ids"].unsqueeze(0),
        "attention_mask": f["attention_mask"].unsqueeze(0),
        "labels": f["labels"].unsqueeze(0),
    }
    if "pixel_values" in f:
        batch["pixel_values"] = f["pixel_values"]
        batch["image_grid_thw"] = f["image_grid_thw"]
    if "mm_token_type_ids" in f:
        batch["mm_token_type_ids"] = f["mm_token_type_ids"].unsqueeze(0)
    return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
    parser.add_argument("--cpt_adapter_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage1_cpt/final_adapter")
    parser.add_argument("--train_file", default="/mnt/zhitai/yzl/pku_treehole/work/datasets/sft_final_train.jsonl")
    parser.add_argument("--output_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2_sft")
    parser.add_argument("--deepspeed", default="/mnt/zhitai/yzl/pku_treehole/scripts/ds_zero2.json")
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--max_length", type=int, default=1280)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--num_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--warmup_steps", type=int, default=15)
    parser.add_argument("--eval_steps", type=int, default=80)
    parser.add_argument("--save_steps", type=int, default=120)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--val_size", type=int, default=250)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--use_fsdp", action="store_true")
    parser.add_argument("--resume_from_checkpoint", default="")
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0
    t0 = time.time()

    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    all_recs = [json.loads(l) for l in open(args.train_file, "r", encoding="utf-8")]
    rng = random.Random(SEED)

    # Ensure ALL high-leverage enriched slang, event memory, vision, hard-trap, multi-#tag, and citation samples are prioritized!
    PRIORITY_PREFIXES = (
        "enriched_", "mmbench_vqa",
        "v3_enriched_", "v3_atomic_slang", "v3_combo_slang", "v3_open_slang_guide",
        "v3_godhole_memory", "v3_vision_treehole",
        "v3_3party_hard_trap", "v3_post_multitag", "v3_cross_hole_cite",
    )
    priority = [r for r in all_recs if r.get("source", "").startswith(PRIORITY_PREFIXES)]
    others = [r for r in all_recs if not r.get("source", "").startswith(PRIORITY_PREFIXES)]
    rng.shuffle(priority)
    rng.shuffle(others)

    if args.max_samples > 0 and len(priority) + len(others) > args.max_samples:
        rem = max(0, args.max_samples - len(priority))
        selected = priority + others[:rem]
    else:
        selected = priority + others
    rng.shuffle(selected)

    # Small clean validation split
    val_recs = selected[:args.val_size]
    train_recs = selected[args.val_size:]

    train_ds = TreeholeMixedSFTDataset(train_recs, processor, max_length=args.max_length)
    val_ds = TreeholeMixedSFTDataset(val_recs, processor, max_length=args.max_length)

    if is_main:
        n_vis = sum(1 for r in train_recs if r.get("image_path"))
        print(f"[SFT] Loaded train={len(train_recs):,} (multimodal={n_vis:,}), val={len(val_recs)}", flush=True)
        # Sanity check label masking on 1 text + 1 vision item
        for kind_lbl, cond in [("TEXT", lambda r: not r.get("image_path")), ("VISION", lambda r: bool(r.get("image_path")))]:
            for idx_i, rr in enumerate(train_recs):
                if cond(rr):
                    ex = train_ds[idx_i]
                    sup_ids = [t for t, l in zip(ex["input_ids"].tolist(), ex["labels"].tolist()) if l != -100]
                    print(f"[SFT Sanity {kind_lbl}] total_tok={len(ex['input_ids'])}, supervised_tok={len(sup_ids)}, decoded_target={processor.tokenizer.decode(sup_ids)[:120]!r}", flush=True)
                    break

    # Instantiate TrainingArguments BEFORE from_pretrained for ZeRO-3 partitioned loading compatibility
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
        per_device_train_batch_size=1,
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

    # Strictly freeze vision encoder
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False

    if args.cpt_adapter_dir and os.path.exists(args.cpt_adapter_dir):
        if is_main:
            print(f"[SFT] Loading Stage 1 CPT adapter from {args.cpt_adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, args.cpt_adapter_dir, is_trainable=True)
    else:
        if is_main:
            print("[SFT] Initializing fresh LoRA adapter...", flush=True)
        lora_cfg = LoraConfig(
            r=64, lora_alpha=128, lora_dropout=0.03,
            bias="none", task_type="CAUSAL_LM", target_modules=LM_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)

    model.enable_input_require_grads()

    if is_main:
        model.print_trainable_parameters()
        bad_vis = [n for n, p in model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n)]
        assert len(bad_vis) == 0, f"ERROR: trainable vision params found: {bad_vis[:5]}"
        print("[SFT] Verified: 0 trainable parameters in visual tower!", flush=True)

    log_cb = MetricsLoggerCallback(os.path.join(args.output_dir, "sft_metrics.json"))
    trainer = ModalitySyncTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=single_item_collator,
        callbacks=[log_cb, EmptyCacheCallback()],
    )

    resume_arg = args.resume_from_checkpoint if args.resume_from_checkpoint else None
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    eval_result = trainer.evaluate()

    adapter_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(adapter_dir)

    if is_main:
        processor.save_pretrained(adapter_dir)
        summary = {
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "train_loss": float(train_result.training_loss),
            "eval_loss": float(eval_result["eval_loss"]),
            "elapsed_sec": round(time.time() - t0, 1),
            "adapter_dir": adapter_dir,
        }
        with open(os.path.join(args.output_dir, "sft_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[SFT] DONE! Summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
