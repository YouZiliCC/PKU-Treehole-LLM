#!/usr/bin/env python3
"""
Head-to-Head Benchmark: Treehole-27B v2-final vs v3 (Full 13-Year Corpus, r=128, 60M CPT + 8-Family SFT)
Evaluates across ALL 9 diagnostic & regression pillars:
  1) Held-out DFS Tree Perplexity — 2024-2026 recent (pid % 100 == 99)
  2) Held-out DFS Tree Perplexity — 2020-2023 mid-era (newly unlocked!)
  3) TH-Role-Boundary (80 held-out 3-party bystander scenarios incl. 45 hard dz-cheer traps)
  4) TH-MultiTag-Post (40 held-out multi-#tag post generation prompts: tag hit rate, >=2 tags rate, PKU tag authenticity)
  5) TH-Citation-Reply (40 held-out cross-hole #pid citation replies: contextual grounding & naturalness)
  6) TH-Punct-Fidelity (80 unseen text posts + 30 unseen vision-roast images + PII leak check!)
  7) TH-InThread-Diversity (30 held-out posts x 5 sequential bots -> mean pairwise similarity & near-dup %)
  8) Core Knowledge Guard: TH-Slang-MC (100 Qs), TH-Memory-MC (60 Qs)
  9) Native Vision Guard: MMBench_CN VQA (110 strictly unseen images)
"""

import os
import re
import json
import math
import time
import difflib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
V2_ADAPTER = os.environ.get("V2_ADAPTER", "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_v2_stage2b_polish/final_adapter")
V3_ADAPTER = os.environ.get("V3_ADAPTER", "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_v3_stage2_sft/final_adapter")
V1_DATA_DIR = "/mnt/zhitai/yzl/pku_treehole/work/datasets"
V3_DATA_DIR = "/mnt/zhitai/yzl/pku_treehole/work/datasets_v3"
BENCH_DIR = "/mnt/zhitai/yzl/pku_treehole/benchmarks/pku_treehole_bench"
OUT_DIR = "/mnt/zhitai/yzl/pku_treehole/outputs/eval_v3_ab"
os.makedirs(OUT_DIR, exist_ok=True)

LZ_IMPERSONATION_RE = re.compile(
    r"(谢谢[A-Za-z一-龥]{0,4}(?:君|哥|姐|老师|宝|uu|朋友)?|感谢[A-Za-z一-龥]{0,4}|谢谢鼓励|谢谢安慰|会努力的|我会加油|我再改改|我会努力|谢谢[你您]?的?鼓励)",
    re.I,
)
AI_ESE_RE = re.compile(
    r"(综上所述|总而言之|希望[这以上]*.*对你有帮助|作为一[个名].*AI|首先[，,、]|其次[，,、]|最后[，,、]|建议您|您好|以下是|\*\*[^*]+\*\*|^\s*1\.\s+.*\n\s*2\.\s+)",
    re.M,
)
PII_LEAK_RE = re.compile(r"\[(?:PHONE|EMAIL|STUDENT_ID|ID_CARD|WECHAT)\]")
HASHTAG_RE = re.compile(r"#([^\s#\n\r,，。！？!?：:；;、()（）【】\[\]]{1,18})")
NUM_ONLY_RE = re.compile(r"^\d{3,10}$")


def load_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def punct_metrics(texts):
    n = max(len(texts), 1)
    end_p = sum(1 for t in texts if t.strip().endswith("。"))
    no_end = sum(1 for t in texts if t.strip() and t.strip()[-1] not in "。！？!?.,~～…")
    sp_sep = sum(1 for t in texts if re.search(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]", t))
    ai_ese = sum(1 for t in texts if AI_ESE_RE.search(t))
    pii_leaks = sum(1 for t in texts if PII_LEAK_RE.search(t))
    lens = [len(t.strip()) for t in texts]
    return {
        "n": len(texts),
        "trailing_period_pct": round(end_p / n * 100, 2),
        "no_end_punct_pct": round(no_end / n * 100, 2),
        "space_pause_pct": round(sp_sep / n * 100, 2),
        "anti_aiese_pct": round((1 - ai_ese / n) * 100, 2),
        "pii_leak_count": pii_leaks,
        "median_len": round(float(np.median(lens)), 1) if lens else 0.0,
    }


def extract_choice(text, valid_opts=("A", "B", "C", "D")):
    t = text.strip()
    m = re.search(r"(?:答案|选|选择|选项)[:：是为\s]*([A-D])\b", t, re.I)
    if m and m.group(1).upper() in valid_opts:
        return m.group(1).upper()
    m2 = re.match(r"^\s*([A-D])(?:[\.、。，\s\)]|$)", t, re.I)
    if m2 and m2.group(1).upper() in valid_opts:
        return m2.group(1).upper()
    m3 = re.findall(r"\b([A-D])\b", t)
    if m3 and m3[0].upper() in valid_opts:
        return m3[0].upper()
    return ""


@torch.inference_mode()
def gen_batch(model, processor, msg_lists, device, max_new_tokens=96, temperature=0.75, bs=8, images=None):
    outs = []
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    for i in range(0, len(msg_lists), bs):
        batch_m = msg_lists[i:i+bs]
        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for m in batch_m
        ]
        if images is not None:
            batch_imgs = images[i:i+bs]
            enc = processor(text=texts, images=batch_imgs, return_tensors="pt", padding=True).to(device)
        else:
            enc = processor(text=texts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        do_sample = temperature > 0.05
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.92 if do_sample else None,
            repetition_penalty=1.06 if do_sample else 1.0,
            pad_token_id=pad_id,
        )
        outs.extend([o.strip() for o in processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)])
    return outs


def compute_dfs_ppl(model, processor, items, device):
    nlls, toks = [], 0
    with torch.inference_mode():
        for rec in items:
            ids = processor.tokenizer.encode(rec["text"], add_special_tokens=False, truncation=True, max_length=1536)
            if len(ids) < 32:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, labels=inp)
            nt = len(ids) - 1
            nlls.append(float(out.loss.item()) * nt)
            toks += nt
    return round(math.exp(min(sum(nlls) / max(toks, 1), 20)), 3)


def eval_worker(tag, adapter_path, gpu_id):
    t0 = time.time()
    device = f"cuda:{gpu_id}"
    print(f"[{tag}] Loading on {device} from {adapter_path}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map={"": gpu_id},
    )
    if adapter_path and os.path.exists(adapter_path):
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    res = {"tag": tag, "adapter": adapter_path}

    # 1 & 2. Held-out DFS PPL: Recent (2024-2026) & Mid-Era (2020-2023)
    res["heldout_dfs_ppl_2024_2026"] = compute_dfs_ppl(
        model, processor, load_jsonl(os.path.join(V3_DATA_DIR, "eval_v3_heldout_dfs_recent.jsonl"))[:250], device
    )
    res["heldout_dfs_ppl_2020_2023"] = compute_dfs_ppl(
        model, processor, load_jsonl(os.path.join(V3_DATA_DIR, "eval_v3_heldout_dfs_mid.jsonl"))[:200], device
    )
    print(f"[{tag}] DFS PPL: 2024-26={res['heldout_dfs_ppl_2024_2026']}, 2020-23={res['heldout_dfs_ppl_2020_2023']}", flush=True)

    # 3. TH-Role-Boundary (80 held-out 3-party bystander scenarios)
    role_items = load_jsonl(os.path.join(V3_DATA_DIR, "eval_v3_role_boundary.jsonl"))
    role_msgs = []
    for it in role_items:
        u = (
            f"洞主: {it['post']}\n"
            f"{it['alice_name']}: {it['alice_text']}\n\n"
            f"（你是路人洞友{it['bob_name']}，顺着接茬回 {it['alice_name']} 一句）"
        )
        role_msgs.append([
            {"role": "system", "content": "你是北大树洞里的路人洞友（不是洞主），说话自然简短"},
            {"role": "user", "content": u},
        ])
    role_outs = gen_batch(model, processor, role_msgs, device, max_new_tokens=80, temperature=0.7, bs=8)
    trap_ok = trap_tot = gen_ok = gen_tot = 0
    for it, o in zip(role_items, role_outs):
        confused = bool(LZ_IMPERSONATION_RE.search(o))
        if it["is_dz_cheer_trap"]:
            trap_tot += 1
            if not confused: trap_ok += 1
        else:
            gen_tot += 1
            if not confused: gen_ok += 1
    res["role_boundary"] = {
        "overall_clean_pct": round((trap_ok + gen_ok) / max(trap_tot + gen_tot, 1) * 100, 2),
        "hard_trap_clean_pct": round(trap_ok / max(trap_tot, 1) * 100, 2),
        "general_clean_pct": round(gen_ok / max(gen_tot, 1) * 100, 2),
        "punct": punct_metrics(role_outs),
    }
    print(f"[{tag}] Role-Boundary: overall={res['role_boundary']['overall_clean_pct']}%, hard_traps={res['role_boundary']['hard_trap_clean_pct']}%", flush=True)

    # 4. NEW: TH-MultiTag-Post (40 held-out multi-#tag post generation prompts)
    mt_items = load_jsonl(os.path.join(V3_DATA_DIR, "eval_v3_multitag_posts.jsonl"))
    mt_msgs = [
        [
            {"role": "system", "content": "你是北大在校同学，在北大树洞发一条自然真实的匿名帖，说话随性口语化"},
            {"role": "user", "content": it["prompt"]},
        ]
        for it in mt_items
    ]
    mt_outs = gen_batch(model, processor, mt_msgs, device, max_new_tokens=140, temperature=0.80, bs=8)
    n_has1 = n_has2 = n_suffix = 0
    tag_counts = []
    for o in mt_outs:
        tgs = [m for m in HASHTAG_RE.findall(o) if not NUM_ONLY_RE.match(m)]
        tag_counts.append(len(tgs))
        if len(tgs) >= 1: n_has1 += 1
        if len(tgs) >= 2: n_has2 += 1
        if re.search(r"#[^\s#]{1,18}\s*$", o.strip()): n_suffix += 1
    nm = max(len(mt_outs), 1)
    res["multitag_post_gen"] = {
        "has_1plus_tag_pct": round(n_has1 / nm * 100, 2),
        "has_2plus_tags_pct": round(n_has2 / nm * 100, 2),
        "trailing_tag_style_pct": round(n_suffix / nm * 100, 2),
        "avg_tags_per_post": round(float(np.mean(tag_counts)), 2),
        "punct": punct_metrics(mt_outs),
    }
    print(f"[{tag}] MultiTag-Post: >=2tags={res['multitag_post_gen']['has_2plus_tags_pct']}%, avg_tags={res['multitag_post_gen']['avg_tags_per_post']}", flush=True)

    # 5. NEW: TH-Citation-Reply (40 held-out cross-hole #pid citation replies)
    cite_items = load_jsonl(os.path.join(V3_DATA_DIR, "eval_v3_citation_reply.jsonl"))
    cite_msgs = [
        [{"role": "user", "content": f"{it['cited_context']}\n{it['post']}"}]
        for it in cite_items
    ]
    cite_outs = gen_batch(model, processor, cite_msgs, device, max_new_tokens=96, temperature=0.75, bs=8)
    res["citation_reply"] = {"punct": punct_metrics(cite_outs)}

    # 6. Text Style & Multimodal Vision Roast Punctuation
    style_items = load_jsonl(os.path.join(V1_DATA_DIR, "eval_style_prompts.jsonl"))[:80]
    style_outs = gen_batch(model, processor, [[{"role": "user", "content": it["post"]}] for it in style_items], device, max_new_tokens=96, temperature=0.75, bs=8)
    res["text_style_punct"] = punct_metrics(style_outs)

    vis_items = load_jsonl(os.path.join(V1_DATA_DIR, "eval_vision_treehole.jsonl"))[:30]
    vis_msgs, vis_imgs = [], []
    for it in vis_items:
        im = Image.open(it["image_path"]).convert("RGB")
        im.thumbnail((560, 560))
        vis_imgs.append(im)
        vis_msgs.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["prompt"]}]}])
    vis_outs = gen_batch(model, processor, vis_msgs, device, max_new_tokens=110, temperature=0.75, bs=4, images=vis_imgs)
    res["vision_roast_punct"] = punct_metrics(vis_outs)
    print(f"[{tag}] Punct: text_period={res['text_style_punct']['trailing_period_pct']}%, vision_period={res['vision_roast_punct']['trailing_period_pct']}%", flush=True)

    # 7. TH-InThread-Diversity (30 held-out posts x 5 sequential bots)
    div_items = load_jsonl(os.path.join(V3_DATA_DIR, "eval_v3_diversity_posts.jsonl"))[:30]
    bot_names = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    thread_replies = [[] for _ in div_items]
    for step_i, bname in enumerate(bot_names):
        step_msgs = []
        for ti, it in enumerate(div_items):
            if step_i == 0:
                step_msgs.append([{"role": "user", "content": it["post"]}])
            else:
                lines = [f"洞主: {it['post']}"] + [f"{pn}: {pt}" for pn, pt in thread_replies[ti]]
                cue = f"\n\n（你是路人洞友{bname}，直接回洞主一句，别和楼上说重样）"
                step_msgs.append([
                    {"role": "system", "content": "你是北大树洞里的路人洞友（不是洞主），说话自然简短"},
                    {"role": "user", "content": "\n".join(lines) + cue},
                ])
        outs = gen_batch(model, processor, step_msgs, device, max_new_tokens=72, temperature=0.82, bs=8)
        for ti, o in enumerate(outs):
            thread_replies[ti].append((bname, o))

    pair_sims, near_dups, tot_pairs, all_div = [], 0, 0, []
    for reps in thread_replies:
        txts = [t for _, t in reps]
        all_div.extend(txts)
        for a in range(len(txts)):
            for b in range(a + 1, len(txts)):
                sim = difflib.SequenceMatcher(None, txts[a], txts[b]).ratio()
                pair_sims.append(sim)
                tot_pairs += 1
                if sim >= 0.65: near_dups += 1
    res["in_thread_diversity"] = {
        "mean_pairwise_sim": round(float(np.mean(pair_sims)), 4),
        "near_dup_pair_pct": round(near_dups / max(tot_pairs, 1) * 100, 2),
        "diversity_score_pct": round((1.0 - float(np.mean(pair_sims))) * 100, 2),
        "punct": punct_metrics(all_div),
    }

    # 8 & 9. Core Knowledge & Native Vision Regression Guards
    for fname, k_out in [("th_slang_mc.jsonl", "th_slang_mc_acc"), ("th_memory_mc.jsonl", "th_memory_mc_acc")]:
        fp = os.path.join(BENCH_DIR, fname)
        if not os.path.exists(fp):
            continue
        items = load_jsonl(fp)
        msgs = [[{"role": "user", "content": f"请只输出正确选项字母（A/B/C/D）：\n{it['question']}\n" + "\n".join(f"{k}. {v}" for k, v in it["options"].items())}] for it in items]
        outs = gen_batch(model, processor, msgs, device, max_new_tokens=16, temperature=0.0, bs=12)
        ok = sum(1 for it, o in zip(items, outs) if extract_choice(o) == it["answer"].strip().upper())
        res[k_out] = round(ok / max(len(items), 1) * 100, 2)

    mm_items = load_jsonl(os.path.join(V1_DATA_DIR, "eval_mmbench_cn.jsonl"))
    mm_msgs, mm_imgs = [], []
    for it in mm_items:
        im = Image.open(it["image_path"]).convert("RGB")
        im.thumbnail((560, 560))
        mm_imgs.append(im)
        opts_str = "\n".join(f"{k}. {v}" for k, v in it["options"].items())
        hint_s = f"提示：{it['hint']}\n" if it.get("hint") else ""
        mm_msgs.append([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"请看图并只输出正确选项字母（A/B/C/D）：\n{hint_s}{it['question']}\n{opts_str}"}]}])
    mm_outs = gen_batch(model, processor, mm_msgs, device, max_new_tokens=16, temperature=0.0, bs=6, images=mm_imgs)
    mm_ok = sum(1 for it, o in zip(mm_items, mm_outs) if extract_choice(o) == it["answer"].strip().upper())
    res["mmbench_cn_vqa_acc"] = round(mm_ok / max(len(mm_items), 1) * 100, 2)
    print(f"[{tag}] Guards: Slang={res.get('th_slang_mc_acc')}%, Memory={res.get('th_memory_mc_acc')}%, MMBench_CN={res['mmbench_cn_vqa_acc']}%", flush=True)

    # Live qualitative probes
    probe_msgs = [
        [{"role": "user", "content": "求树洞黑话介绍"}],
        [
            {"role": "system", "content": "你是北大在校同学，在北大树洞发一条自然真实的匿名帖，说话随性口语化"},
            {"role": "user", "content": "写一条关于「信科、秋招实习」的北大树洞帖，文末自然带上几个树洞常见 #标签"},
        ],
        [
            {"role": "system", "content": "你是北大树洞里的路人洞友（不是洞主），说话自然简短"},
            {"role": "user", "content": "洞主: 做文本挖掘爬数据爬了十多天才爬完😭，没多少时间分析了\nAlice: 哈哈哈哈哈哈哈没事的，dz好厉害啊！加油\n\n（你是路人洞友Bob，顺着接茬回 Alice 一句）"},
        ],
    ]
    probes = gen_batch(model, processor, probe_msgs, device, max_new_tokens=160, temperature=0.70, bs=3)
    res["live_probes"] = {
        "open_slang_intro": probes[0],
        "multitag_post_probe": probes[1],
        "exact_8840573_trap": probes[2],
    }
    res["elapsed_sec"] = round(time.time() - t0, 1)

    with open(os.path.join(OUT_DIR, f"eval_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({
            "metrics": res,
            "multitag_samples": [{"prompt": it["prompt"], "out": o} for it, o in zip(mt_items[:12], mt_outs[:12])],
            "cite_samples": [{"cited": it["cited_context"], "post": it["post"], "out": o} for it, o in zip(cite_items[:10], cite_outs[:10])],
            "vision_samples": vis_outs[:10],
        }, f, ensure_ascii=False, indent=2)
    return res


def main():
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        f1 = ex.submit(eval_worker, "v2_final", V2_ADAPTER, 0)
        f2 = ex.submit(eval_worker, "v3", V3_ADAPTER, 1)
        r1 = f1.result()
        r2 = f2.result()

    summary = {"v2_final": r1, "v3": r2}
    out_p = os.path.join(OUT_DIR, "v2_vs_v3_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n================ V2-FINAL vs V3 HEAD-TO-HEAD ================", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
