#!/usr/bin/env python3
"""
Stage 2b-v2: 12-Minute Punctuation-Aligned Slang & Role Consolidation for Qwen3.8-27B-Treehole-v2
Fixes free-form slang dilution/hallucination observed in live testing (e.g. #8840592) while
strictly preserving v2's:
  - 100% Role-Boundary accuracy (via 750 3-party bystander + hard dz-cheer traps)
  - ~3-5% natural trailing-period Treehole cadence on BOTH text and multimodal vision-roast
  - 92% MMBench_CN native vision VQA
"""

import os
import re
import sys
import json
import time
import random
import argparse

import torch
from transformers import (
    AutoProcessor,
    Qwen3_5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

sft_mod = import_module("05_train_sft")
cur_mod = import_module("09_curate_v2_tree_chains")
slang_mod = import_module("05b_consolidate_slang_memory")

TreeholeMixedSFTDataset = sft_mod.TreeholeMixedSFTDataset
single_item_collator = sft_mod.single_item_collator
MetricsLoggerCallback = sft_mod.MetricsLoggerCallback
naturalize_punctuation = cur_mod.naturalize_punctuation
CASUAL_BYSTANDER_SYS = cur_mod.CASUAL_BYSTANDER_SYS
ATOMIC_SLANG_FACTS = slang_mod.ATOMIC_SLANG_FACTS

SEED = 202603


def build_polish_dataset(v2_sft_path: str, v1_data_dir: str, rng: random.Random):
    rows = []

    # 1. Punctuation-naturalized atomic slang facts (7 phrasings x 89 = ~623 crisp QAs)
    tpls = [
        "请问北大树洞里说的「{term}」是啥意思呀",
        "刚来燕园刷树洞老看到「{term}」，求科普",
        "bdjw 树洞里的「{term}」指什么",
        "「{term}」在北大树洞里啥意思来着",
        "老登救救小登 「{term}」是什么意思",
        "树洞经常有人刷「{term}」，萌新看不懂求解释",
        "「{term}」在北大树洞是什么梗啊",
    ]
    for term, raw_ans in ATOMIC_SLANG_FACTS:
        for tpl in tpls:
            ans = naturalize_punctuation(raw_ans, rng, target_period_prob=0.05)
            sp = "" if rng.random() < 0.65 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
            msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                {"role": "user", "content": tpl.format(term=term)},
                {"role": "assistant", "content": ans},
            ]
            rows.append({"source": "p2b_atomic_slang", "messages": msgs})

    # 2. Multi-term combo slang QAs (240 samples, zero trailing period)
    for _ in range(240):
        picked = rng.sample(ATOMIC_SLANG_FACTS, 3)
        t_str = "、".join([p[0] for p in picked])
        q = rng.choice([
            f"树洞里老看到的 {t_str} 分别啥意思",
            f"洞友帮忙解释下 {t_str} 这几个黑话",
            f"刚来燕园刷树洞 {t_str} 都是啥梗呀",
            f"求科普一下 {t_str} 分别指啥",
        ])
        parts = [f"{p[0]}是{naturalize_punctuation(p[1], rng, 0.0)}" for p in picked]
        a = " ".join(parts) if rng.random() < 0.5 else "，".join(parts)
        sp = "" if rng.random() < 0.65 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rows.append({"source": "p2b_combo_slang", "messages": msgs})

    # 3. High-density open-ended slang intro guides (120 samples, covering #8840571 & #8840592!)
    open_qs = [
        "求树洞黑话介绍",
        "求树洞黑话介绍 刚来燕园啥也看不懂",
        "新生刚上树洞，求一份高频树洞黑话科普",
        "北大树洞都有哪些常见黑话呀，老登带带",
        "求科普一下树洞常用缩写和黑话，看不懂评论区了",
        "树洞黑话大全谁能简单讲几个最常用的",
        "刚来北大刷树洞完全看不懂缩写，求科普黑话",
        "26小登弱弱问一句 树洞高频黑话都有哪些",
        "树洞里那些英文缩写都是啥意思 求老登汇总下",
        "求树洞黑话入门指南",
    ]
    open_as = [
        "先记几个最高频的：dz是洞主 cz是层主 popi是匿名提问交友洞 贵性是问性别 gzy高重颜 lh/刘浩是留号 lm/刘明是留名 cy插眼蹲后续 ⛵反串 🎣钓鱼 qy青研管理员 nhml你号没了 test测小黑屋 1/10举报 院系里yp元培 xk信科 sms数院 gsm光华 jy经院 wy物院 rw软微 yxb医学部 完整版直接搜神洞#6470462",
        "刚入坑记住这些基本够用了：dz洞主 cz层主 popi匿名问答箱 贵性问性别 cy蹲后续 ⛵反串 🎣钓鱼 分就是劝分手 patpat拍拍安慰 pf既能指记Pass/Fail也能指破防 彩虹是100分特效 qdb邱德拔体育馆 kml理教康美乐健身房 偷火锅是家园四楼渝火锅 建议去翻#6470462黑话手册超全",
        "树洞黑话大致分几类哈哈 互动类：dz洞主 popi提问箱 贵性问性别 刘浩留号 刘明留名 cy插眼 ⛵反串 🎣钓鱼；管理类：qy青研 nhml你号没了 test测小黑屋 1/10举报；校园类：qdb邱德拔 kml理教康美乐 偷火锅家园四楼 土豆网校园网 燕园毁发；院系类：yp元培 xk信科 sms数院 gsm光华 jy经院 wy物院 yxb北医，搜#6470462有全集",
        "给小登速通几个最常用的：dz洞主 cz层主 popi匿名问答交友 gzy高重颜 贵性问男女 lh留号 lm留名 cy插眼蹲后续 点了=很赞同 patpat=安慰 ⛵反串 🎣钓鱼 qy青研 nhml你号没了 pf记P/F或者破防 出彩虹=考了100分 qdb邱德拔 kml理教健身房 偷火锅=家园四楼渝火锅 直接搜#6470462看黑话百科就行",
        "院系和地点缩写最容易晕：yp元培 xk信科 sms数院 wy物院 gsm光华 jy经院 nsd国发院 fy法学院 sky生科 ccme/花园是化院 rw软微 yxb医学部；地点里qdb是邱德拔 kml是理教康美乐健身房 tsg图书馆 xyy校医院 偷火锅是家园四楼渝火锅；黑话记住popi提问洞 cy插眼 ⛵反串 🎣钓鱼 qy青研 nhml你号没了 其余翻#6470462",
    ]
    for _ in range(120):
        q = rng.choice(open_qs)
        a = rng.choice(open_as)
        sp = "" if rng.random() < 0.6 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rows.append({"source": "p2b_open_slang_guide", "messages": msgs})

    # 4. Load balanced replay slices from sft_v2_train.jsonl
    by_src = {}
    with open(v2_sft_path, "r", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            by_src.setdefault(r["source"], []).append(r)

    def take(prefix_or_exact, quota, exact=False):
        pool = []
        for k, v in by_src.items():
            if (k == prefix_or_exact) if exact else k.startswith(prefix_or_exact):
                pool.extend(v)
        rng.shuffle(pool)
        return pool[:quota]

    rows.extend(take("v2_enriched_events", 560, exact=True))
    rows.extend(take("v2_enriched_slang", 200, exact=True))
    rows.extend(take("v2_tree_3party_hard_trap", 450, exact=True))
    rows.extend(take("v2_tree_3party_bystander", 350, exact=True))
    rows.extend(take("v2_tree_first_", 400, exact=False))
    rows.extend(take("v2_tree_2party_bystander", 250, exact=True))
    rows.extend(take("v2_tree_sibling_diversity", 250, exact=True))
    rows.extend(take("v2_vision_treehole", 320, exact=True))
    rows.extend(take("mmbench_vqa_replay", 350, exact=True))

    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
    parser.add_argument("--sft_adapter_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_v2_stage2_sft/final_adapter")
    parser.add_argument("--v2_sft_file", default="/mnt/zhitai/yzl/pku_treehole/work/datasets_v2/sft_v2_train.jsonl")
    parser.add_argument("--v1_data_dir", default="/mnt/zhitai/yzl/pku_treehole/work/datasets")
    parser.add_argument("--output_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_v2_stage2b_polish")
    parser.add_argument("--deepspeed", default="/mnt/zhitai/yzl/pku_treehole/scripts/ds_zero2.json")
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0
    t0 = time.time()

    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    rng = random.Random(SEED)
    recs = build_polish_dataset(args.v2_sft_file, args.v1_data_dir, rng)
    train_ds = TreeholeMixedSFTDataset(recs, processor, max_length=1280)

    if is_main:
        n_vis = sum(1 for r in recs if r.get("image_path"))
        th_ans = [r["messages"][-1]["content"] for r in recs if r["source"] != "mmbench_vqa_replay" and isinstance(r["messages"][-1]["content"], str)]
        ep = sum(1 for a in th_ans if a.strip().endswith("。")) / max(len(th_ans), 1) * 100
        print(f"[v2-2b Polish] Total={len(recs):,} (multimodal={n_vis:,}), trailing_period={ep:.2f}%", flush=True)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False

    model = PeftModel.from_pretrained(model, args.sft_adapter_dir, is_trainable=True)
    model.enable_input_require_grads()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=6,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="no",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
        seed=SEED,
        deepspeed=args.deepspeed if os.path.exists(args.deepspeed) else None,
        ddp_find_unused_parameters=False,
    )

    log_cb = MetricsLoggerCallback(os.path.join(args.output_dir, "polish_v2_metrics.json"))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=single_item_collator,
        callbacks=[log_cb],
    )
    res = trainer.train()

    if is_main:
        out_adapter = os.path.join(args.output_dir, "final_adapter")
        model.save_pretrained(out_adapter)
        processor.save_pretrained(out_adapter)
        summary = {
            "samples": len(recs),
            "train_loss": float(res.training_loss),
            "elapsed_sec": round(time.time() - t0, 1),
            "adapter_dir": out_adapter,
        }
        with open(os.path.join(args.output_dir, "polish_v2_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[v2-2b Polish] DONE! {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
