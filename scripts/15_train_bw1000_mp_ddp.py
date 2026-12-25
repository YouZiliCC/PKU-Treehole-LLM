#!/usr/bin/env python3
"""
High-Throughput 4-Replica x 2-GPU-Split Pure BF16 DDP Trainer for 8x Hygon BW1000 (64GB HBM)
- Eliminates ALL ZeRO-3 / FSDP 54GB weight all_gather communication overhead!
- Each of the 4 data-parallel ranks owns 2 dedicated 1-hop HSW BW1000 GPUs: (0,1), (2,3), (4,5), (6,7).
  - dev0 (2*r): visual + embed_tokens + rotary_emb + layers 0..30 (~28.2 GB BF16)
  - dev1 (2*r+1): layers 31..63 + norm + lm_head (~28.9 GB BF16)
- Only the 30MB hidden activation crosses dev0 -> dev1 (<0.5ms over 1-hop HSW);
  only the 870M LoRA gradients (~1.7GB BF16) all_reduce ONCE per optimizer step across 4 ranks (~60ms)!
- Supports BOTH Stage 1 CPT (--mode cpt) and Stage 2 8-Family Multimodal SFT (--mode sft)
  with exact same hyperparameters, dataset, and PEFT adapter format as sc4 2xA100!
"""

import os
import gc
import sys
import json
import math
import time
import random
import shutil
import argparse
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import (
    AutoTokenizer,
    AutoProcessor,
    Qwen3_5ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, PeftModel, get_peft_model

SEED = 42
LM_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PackedTextDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        t = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t), "labels": t.clone()}


def find_subseq_all(seq: list, sub: list):
    res = []
    n, m = len(seq), len(sub)
    if m == 0 or n < m:
        return res
    i = 0
    while i <= n - m:
        if seq[i:i + m] == sub:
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
        self.asst_think_prefix = self.tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        self.asst_plain_prefix = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end_id = self.tok.convert_tokens_to_ids("<|im_end|>")

    def __len__(self):
        return len(self.records)

    def _build_labels(self, input_ids: list) -> list:
        labels = [-100] * len(input_ids)
        starts = find_subseq_all(input_ids, self.asst_think_prefix)
        plen = len(self.asst_think_prefix)
        if not starts:
            starts = find_subseq_all(input_ids, self.asst_plain_prefix)
            plen = len(self.asst_plain_prefix)
        n = len(input_ids)
        for s in starts:
            j = s + plen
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
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        if img_path and os.path.exists(img_path):
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((self.max_image_side, self.max_image_side))
            enc = self.processor(
                text=[text], images=[im], return_tensors="pt",
                truncation=True, max_length=self.max_length,
            )
            input_ids = enc["input_ids"][0]
            attention_mask = enc["attention_mask"][0]
            labels = torch.tensor(self._build_labels(input_ids.tolist()), dtype=torch.long)
            item = {
                "input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
                "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
            }
            if "mm_token_type_ids" in enc:
                item["mm_token_type_ids"] = enc["mm_token_type_ids"][0]
            return item
        else:
            enc = self.tok(
                text, return_tensors="pt", add_special_tokens=False,
                truncation=True, max_length=self.max_length,
            )
            input_ids = enc["input_ids"][0]
            attention_mask = enc["attention_mask"][0]
            labels = torch.tensor(self._build_labels(input_ids.tolist()), dtype=torch.long)
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def sft_single_collator(features):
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


def build_two_gpu_device_map(dev0: int, dev1: int, split_layer: int = 31):
    dmap = {
        "model.visual": dev0,
        "model.language_model.embed_tokens": dev0,
        "model.language_model.rotary_emb": dev0,
        "model.language_model.norm": dev1,
        "lm_head": dev1,
    }
    for i in range(64):
        dmap[f"model.language_model.layers.{i}"] = dev0 if i < split_layer else dev1
    return dmap


def sync_lora_grads_across_ranks(trainable_params, dev0: torch.device, dev1: torch.device, world_size: int):
    """All-reduce LoRA grads across the 4 ranks using 2 flat BF16 buffers (dev0 + dev1->dev0->dev1)."""
    if world_size <= 1:
        return
    p0 = [p for p in trainable_params if p.device == dev0]
    p1 = [p for p in trainable_params if p.device == dev1]

    for dev_params, is_dev1 in ((p0, False), (p1, True)):
        if not dev_params:
            continue
        grads = []
        for p in dev_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p.data)
            grads.append(p.grad.detach().to(torch.bfloat16).reshape(-1))
        flat = torch.cat(grads)
        if is_dev1:
            buf = flat.to(dev0, non_blocking=False)
            dist.all_reduce(buf, op=dist.ReduceOp.AVG)
            flat.copy_(buf, non_blocking=False)
            del buf
        else:
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        offset = 0
        for p in dev_params:
            n = p.numel()
            p.grad.copy_(flat[offset:offset + n].view_as(p.grad).to(p.grad.dtype))
            offset += n
        del flat


def clip_global_grad_norm(trainable_params, max_norm: float, dev0: torch.device) -> float:
    total_sq = torch.zeros((), device=dev0, dtype=torch.float32)
    for p in trainable_params:
        if p.grad is not None:
            g_sq = p.grad.detach().float().pow(2).sum()
            total_sq += g_sq.to(dev0)
    total_norm = total_sq.sqrt().item()
    if max_norm > 0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for p in trainable_params:
            if p.grad is not None:
                p.grad.mul_(scale)
    return total_norm


@torch.no_grad()
def evaluate_model(model, eval_loader, dev0: torch.device, world_size: int) -> float:
    model.eval()
    loss_sum = torch.zeros((), device=dev0, dtype=torch.float64)
    n_batches = torch.zeros((), device=dev0, dtype=torch.float64)
    for batch in eval_loader:
        inputs = {k: v.to(dev0, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inputs)
        loss_sum += out.loss.detach().to(dev0, dtype=torch.float64)
        n_batches += 1.0
    if world_size > 1:
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(n_batches, op=dist.ReduceOp.SUM)
    model.train()
    return (loss_sum / max(n_batches.item(), 1.0)).item()


def save_checkpoint(model, optimizer, scheduler, out_dir, step, history, save_total_limit=2):
    ckpt_dir = os.path.join(out_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, os.path.join(ckpt_dir, "trainer_ckpt.pt"))
    with open(os.path.join(ckpt_dir, "trainer_state.json"), "w") as f:
        json.dump({"global_step": step}, f)
    # Prune older checkpoints
    ckpts = sorted(
        [d for d in os.listdir(out_dir) if d.startswith("checkpoint-")],
        key=lambda x: int(x.split("-")[-1]),
    )
    while len(ckpts) > save_total_limit:
        old = ckpts.pop(0)
        shutil.rmtree(os.path.join(out_dir, old), ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpt", "sft"], required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--cpt_adapter_dir", default="")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--eval_file", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--block_size", type=int, default=1536)
    parser.add_argument("--max_train_blocks", type=int, default=38400)
    parser.add_argument("--max_eval_blocks", type=int, default=160)
    parser.add_argument("--max_samples", type=int, default=65000)
    parser.add_argument("--val_size", type=int, default=300)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora_r", type=int, default=128)
    parser.add_argument("--lora_alpha", type=int, default=256)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--warmup_steps", type=int, default=40)
    parser.add_argument("--eval_steps", type=int, default=150)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--split_layer", type=int, default=31)
    parser.add_argument("--resume_from_checkpoint", default="")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = (rank == 0)

    dev0_idx = local_rank * 2
    dev1_idx = local_rank * 2 + 1
    torch.cuda.set_device(dev0_idx)
    dev0 = torch.device(f"cuda:{dev0_idx}")
    dev1 = torch.device(f"cuda:{dev1_idx}")

    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    set_seed(SEED)
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    if is_main:
        print(f"[BW1000-MP-DDP] mode={args.mode} world_size={world_size} (2 GPUs/rank -> {world_size*2} GPUs total), "
              f"micro_bs={args.micro_batch_size}, ga={args.grad_accum}, eff_bs={args.micro_batch_size*args.grad_accum*world_size}", flush=True)

    # 1. Load dataset
    if args.mode == "cpt":
        tok_or_proc = AutoTokenizer.from_pretrained(args.model_path)
        if tok_or_proc.pad_token is None:
            tok_or_proc.pad_token = tok_or_proc.eos_token
        cache_train = os.path.join(args.output_dir, f"packed_train_bs{args.block_size}_n{args.max_train_blocks}.pt")
        cache_eval = os.path.join(args.output_dir, f"packed_eval_bs{args.block_size}_n{args.max_eval_blocks}.pt")
        assert os.path.exists(cache_train) and os.path.exists(cache_eval), f"Missing packed cache in {args.output_dir}"
        train_blocks = torch.load(cache_train, weights_only=False)["blocks"]
        eval_blocks = torch.load(cache_eval, weights_only=False)["blocks"]
        # Shard deterministically across 4 ranks
        train_ds = PackedTextDataset(train_blocks[rank::world_size])
        eval_ds = PackedTextDataset(eval_blocks[rank::world_size])
        collate_fn = None
        if is_main:
            print(f"[CPT] Loaded {len(train_blocks):,} train blocks ({len(train_blocks)*args.block_size/1e6:.2f}M tok), {len(eval_blocks)} eval blocks", flush=True)
    else:
        tok_or_proc = AutoProcessor.from_pretrained(args.model_path)
        if tok_or_proc.tokenizer.pad_token is None:
            tok_or_proc.tokenizer.pad_token = tok_or_proc.tokenizer.eos_token
        all_recs = [json.loads(l) for l in open(args.train_file, "r", encoding="utf-8")]
        rng = random.Random(SEED)
        PRIORITY_PREFIXES = (
            "enriched_", "mmbench_vqa", "v3_enriched_", "v3_atomic_slang", "v3_combo_slang",
            "v3_open_slang_guide", "v3_godhole_memory", "v3_vision_treehole",
            "v3_3party_hard_trap", "v3_post_multitag", "v3_cross_hole_cite",
        )
        priority = [r for r in all_recs if r.get("source", "").startswith(PRIORITY_PREFIXES)]
        others = [r for r in all_recs if not r.get("source", "").startswith(PRIORITY_PREFIXES)]
        rng.shuffle(priority)
        rng.shuffle(others)
        selected = (priority + others[:max(0, args.max_samples - len(priority))]) if (args.max_samples > 0 and len(priority) + len(others) > args.max_samples) else (priority + others)
        rng.shuffle(selected)
        val_recs = selected[:args.val_size]
        train_recs = selected[args.val_size:]
        train_ds = TreeholeMixedSFTDataset(train_recs[rank::world_size], tok_or_proc, max_length=args.block_size)
        eval_ds = TreeholeMixedSFTDataset(val_recs[rank::world_size], tok_or_proc, max_length=args.block_size)
        collate_fn = sft_single_collator
        if is_main:
            n_vis = sum(1 for r in train_recs if r.get("image_path"))
            print(f"[SFT] Loaded {len(train_recs):,} train ({n_vis:,} vision), {len(val_recs)} val", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.micro_batch_size, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate_fn,
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=1, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False, collate_fn=collate_fn,
    )

    total_steps = len(train_loader) // args.grad_accum
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    # 2. Load 27B BF16 model split across (dev0, dev1) — ZERO weight all_gather!
    dmap = build_two_gpu_device_map(dev0_idx, dev1_idx, split_layer=args.split_layer)
    if is_main:
        print(f"[Rank 0] Loading Qwen3.8-27B BF16 split across cuda:{dev0_idx} (layers 0..{args.split_layer-1}) & cuda:{dev1_idx} (layers {args.split_layer}..63)...", flush=True)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False
    for name, p in model.named_parameters():
        p.requires_grad = False

    # Load or init PEFT LoRA
    resume_dir = args.resume_from_checkpoint if (args.resume_from_checkpoint and os.path.exists(args.resume_from_checkpoint)) else ""
    if resume_dir:
        if is_main:
            print(f"[Resume] Loading LoRA weights from {resume_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
    elif args.mode == "sft" and args.cpt_adapter_dir and os.path.exists(args.cpt_adapter_dir):
        if is_main:
            print(f"[SFT] Continuing from Stage 1 CPT adapter {args.cpt_adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, args.cpt_adapter_dir, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.03,
            bias="none", task_type="CAUSAL_LM", target_modules=LM_TARGET_MODULES,
        )
        model = get_peft_model(model, lora_cfg)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Verify 0 trainable vision params
    bad_vis = [n for n, p in model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n)]
    assert len(bad_vis) == 0, f"Trainable vision params found: {bad_vis[:5]}"
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if is_main:
        model.print_trainable_parameters()
        n0 = sum(p.numel() for p in trainable_params if p.device == dev0)
        n1 = sum(p.numel() for p in trainable_params if p.device == dev1)
        print(f"[BW1000-MP-DDP] Trainable split: dev0={n0/1e6:.1f}M, dev1={n1/1e6:.1f}M, total_steps={total_steps}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps)

    start_step = 0
    if resume_dir and os.path.exists(os.path.join(resume_dir, "trainer_ckpt.pt")):
        ck = torch.load(os.path.join(resume_dir, "trainer_ckpt.pt"), map_location="cpu", weights_only=False)
        start_step = int(ck["step"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if is_main:
            print(f"[Resume] Restored optimizer & scheduler at step {start_step}/{total_steps}", flush=True)

    metrics_path = os.path.join(args.output_dir, f"{args.mode}_metrics.json")
    history = []
    if os.path.exists(metrics_path):
        try:
            history = json.load(open(metrics_path))
        except Exception:
            history = []

    # Broadcast initial LoRA weights from rank 0 so all 4 replicas start bit-identical
    if world_size > 1:
        with torch.no_grad():
            for p in trainable_params:
                if p.device == dev1:
                    buf = p.data.to(dev0)
                    dist.broadcast(buf, src=0)
                    p.data.copy_(buf)
                    del buf
                else:
                    dist.broadcast(p.data, src=0)
        dist.barrier()

    # 3. Training loop
    model.train()
    loader_iter = iter(train_loader)
    # Fast-forward dataloader if resuming
    if start_step > 0:
        skip_micro = start_step * args.grad_accum
        if is_main:
            print(f"[Resume] Fast-forwarding {skip_micro} micro-batches...", flush=True)
        for _ in range(skip_micro):
            next(loader_iter)

    running_loss = 0.0
    log_steps_acc = 0
    step_times = []
    train_loss_total = 0.0
    train_loss_count = 0

    for step in range(start_step + 1, total_steps + 1):
        t_step = time.time()
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=dev0, dtype=torch.float32)

        valid_micro = 0
        for micro in range(args.grad_accum):
            batch = next(loader_iter)
            # Skip samples whose assistant labels were fully truncated (all -100 -> NaN CE loss)
            if (batch["labels"] != -100).sum().item() == 0:
                continue
            inputs = {k: v.to(dev0, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inputs)
                if not torch.isfinite(out.loss):
                    continue
                loss = out.loss / args.grad_accum
            loss.backward()
            step_loss += out.loss.detach().to(dev0, dtype=torch.float32)
            valid_micro += 1
        if valid_micro > 0:
            step_loss /= valid_micro

        sync_lora_grads_across_ranks(trainable_params, dev0, dev1, world_size)
        if world_size > 1:
            dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)

        grad_norm = clip_global_grad_norm(trainable_params, 1.0, dev0)
        optimizer.step()
        scheduler.step()

        dt = time.time() - t_step
        step_times.append(dt)
        loss_val = step_loss.item()
        running_loss += loss_val
        log_steps_acc += 1
        train_loss_total += loss_val
        train_loss_count += 1

        if is_main and (step <= 5 or step % 5 == 0 or step == total_steps):
            avg_loss = running_loss / max(log_steps_acc, 1)
            avg_dt = sum(step_times[-10:]) / len(step_times[-10:])
            eta_h = (total_steps - step) * avg_dt / 3600.0
            lr_now = scheduler.get_last_lr()[0]
            print(f"[Step {step:4d}/{total_steps}] loss={avg_loss:.4f} grad_norm={grad_norm:.4f} "
                  f"lr={lr_now:.2e} step={dt:.2f}s (avg10={avg_dt:.2f}s, ETA={eta_h:.2f}h)", flush=True)
            if step % 5 == 0 or step == total_steps:
                history.append({
                    "step": step, "epoch": round(step / total_steps, 4),
                    "loss": round(avg_loss, 6), "grad_norm": round(grad_norm, 6),
                    "learning_rate": lr_now, "step_sec": round(dt, 2),
                })
                with open(metrics_path, "w") as f:
                    json.dump(history, f, ensure_ascii=False, indent=2)
                running_loss = 0.0
                log_steps_acc = 0

        if args.eval_steps > 0 and step % args.eval_steps == 0 and step < total_steps:
            t_ev = time.time()
            ev_loss = evaluate_model(model, eval_loader, dev0, world_size)
            gc.collect(); torch.cuda.empty_cache()
            if is_main:
                ppl = math.exp(min(ev_loss, 20))
                print(f"[Eval @ Step {step}] eval_loss={ev_loss:.4f} ppl={ppl:.3f} ({time.time()-t_ev:.1f}s)", flush=True)
                history.append({"step": step, "epoch": round(step / total_steps, 4), "eval_loss": ev_loss, "eval_ppl": round(ppl, 3)})
                with open(metrics_path, "w") as f:
                    json.dump(history, f, ensure_ascii=False, indent=2)

        if args.save_steps > 0 and step % args.save_steps == 0 and step < total_steps:
            if is_main:
                save_checkpoint(model, optimizer, scheduler, args.output_dir, step, history, args.save_total_limit)
                print(f"[Save @ Step {step}] Saved checkpoint-{step}", flush=True)
            if world_size > 1:
                dist.barrier()
            gc.collect(); torch.cuda.empty_cache()

    # 4. Final eval & final adapter save
    final_eval_loss = evaluate_model(model, eval_loader, dev0, world_size)
    if is_main:
        adapter_dir = os.path.join(args.output_dir, "final_adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        model.save_pretrained(adapter_dir)
        tok_or_proc.save_pretrained(adapter_dir)
        summary = {
            "mode": args.mode,
            "total_steps": total_steps,
            "train_loss": round(train_loss_total / max(train_loss_count, 1), 6),
            "eval_loss": round(final_eval_loss, 6),
            "eval_ppl": round(math.exp(min(final_eval_loss, 20)), 3),
            "elapsed_sec": round(time.time() - t0, 1),
            "adapter_dir": adapter_dir,
        }
        with open(os.path.join(args.output_dir, f"{args.mode}_summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[BW1000-MP-DDP {args.mode.upper()}] DONE! Summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)

    # Broadcast initial LoRA weights from rank 0 so all 4 replicas start bit-identical
    if world_size > 1:
        with torch.no_grad():
            for p in trainable_params:
                if p.device == dev1:
                    buf = p.data.to(dev0)
                    dist.broadcast(buf, src=0)
                    p.data.copy_(buf)
                    del buf
                else:
                    dist.broadcast(p.data, src=0)
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
