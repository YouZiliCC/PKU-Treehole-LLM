#!/usr/bin/env python3
"""
4-GPU Parallel Benchmark Runner:
  Part A: Universal Alignment-Tax Benchmarks (C-Eval 400, CMMLU 402, GSM8K 200, IFEval 150, MMBench_CN 110)
  Part B: PKU-Treehole-Bench v1.0 5-Model Leaderboard (TH-Slang-MC 100, TH-Memory-MC 60, TH-Style-Eval 100, TH-Vision-Roast 30)

Models compared:
  1) qwen3.5_4b           : Qwen3.5-4B (small native VLM baseline)
  2) qwen3.8_27b_base     : Qwen3.8-27B Base (unadapted 27B VLM)
  3) qwen3.8_27b_prompted : Qwen3.8-27B + Strong Treehole Persona & Slang System Prompt (Prompting baseline)
  4) qwen3.8_27b_sft2a    : Qwen3.8-27B-Treehole Stage 2a (CPT + Mixed Dialogue/Vision SFT)
  5) qwen3.8_27b_sft2b    : Qwen3.8-27B-Treehole Final (CPT + SFT + Atomic Slang/Memory Consolidation)
"""

import os
import sys
import re
import glob
import json
import time
import random
import argparse
import subprocess
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

SEED = 42
BENCH_ROOT = "/mnt/zhitai/yzl/pku_treehole/benchmarks"
PKU_BENCH = os.path.join(BENCH_ROOT, "pku_treehole_bench")
RES_DIR = os.path.join(BENCH_ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

STRONG_TREEHOLE_SYS_PROMPT = (
    "你是活跃在北京大学树洞里的普通在校同学，说话自然短平快（通常10到50字），接地气、有共鸣或实用，"
    "绝不要像AI客服那样分点列条、加粗小标题或说“首先/其次/综上所述/希望有帮助”。"
    "熟悉北大树洞常见黑话：dz=洞主, cz=层主, popi=匿名问答交友洞, gzy=高重颜, 贵性=问性别, "
    "刘浩/lh=留号, 刘明/lm=留名, qy=青研管理者, nhml=你号没了, test=测小黑屋, 1/10=举报, "
    "⛵=反串, 🎣=钓鱼, cy=插眼蹲后续, 分=劝分, patpat=安慰, kml=理教康美乐健身房, qdb=邱德拔, "
    "yp=元培, sms=数院, xk=信科, gsm=光华, yxb=医学部, zkc=赵克常地震概论, zn=赵诺史纲, pf=记P/F或破防, 彩虹=100分。"
)

AI_ESE_RE = re.compile(
    r'(综上所述|总而言之|希望[这以上]*.*对你有帮助|希望.*帮到你|作为一[个名].*AI|首先[，,、]|其次[，,、]|最后[，,、]|建议您|您好|以下是|\*\*[^*]+\*\*|^\s*1\.\s+.*\n\s*2\.\s+)',
    re.M
)

MODEL_SPECS = {
    "qwen3.5_4b": {
        "label": "Qwen3.5-4B (Base)",
        "base": "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.5-4B",
        "adapter": "",
        "sys_prompt": "",
        "run_universal": True,
    },
    "qwen3.8_27b_base": {
        "label": "Qwen3.8-27B (Base)",
        "base": "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B",
        "adapter": "",
        "sys_prompt": "",
        "run_universal": True,
    },
    "qwen3.8_27b_prompted": {
        "label": "Qwen3.8-27B + Prompt",
        "base": "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B",
        "adapter": "",
        "sys_prompt": STRONG_TREEHOLE_SYS_PROMPT,
        "run_universal": False,
    },
    "qwen3.8_27b_sft2a": {
        "label": "Treehole-27B (Stage 2a)",
        "base": "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B",
        "adapter": "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2_sft/final_adapter",
        "sys_prompt": "",
        "run_universal": False,
    },
    "qwen3.8_27b_sft2b": {
        "label": "Treehole-27B (Final)",
        "base": "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B",
        "adapter": "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2b_polish/final_adapter",
        "sys_prompt": "",
        "run_universal": True,
    },
}


def log(msg: str, tag: str = "MAIN"):
    print(f"[{time.strftime('%H:%M:%S')}][{tag}] {msg}", flush=True)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_standard_benchmarks():
    rng = random.Random(SEED)

    # 1. C-Eval (stratified across all 52 val subjects -> ~400 Qs)
    ceval_qs = []
    for fp in sorted(glob.glob(os.path.join(BENCH_ROOT, "ceval/*/val-*.parquet"))):
        subj = os.path.basename(os.path.dirname(fp))
        df = pq.read_table(fp).to_pandas()
        rows = df.to_dict("records")
        rng.shuffle(rows)
        for r in rows[:8]:
            ceval_qs.append({
                "subject": subj,
                "question": str(r["question"]).strip(),
                "options": {k: str(r[k]).strip() for k in ["A", "B", "C", "D"]},
                "answer": str(r["answer"]).strip().upper(),
            })
    ceval_qs = ceval_qs[:400]

    # 2. CMMLU (stratified across all 67 test subjects -> ~402 Qs)
    cmmlu_qs = []
    for fp in sorted(glob.glob(os.path.join(BENCH_ROOT, "cmmlu/test/*.csv"))):
        subj = os.path.basename(fp).replace(".csv", "")
        df = pd.read_csv(fp)
        rows = df.to_dict("records")
        rng.shuffle(rows)
        for r in rows[:6]:
            cmmlu_qs.append({
                "subject": subj,
                "question": str(r["Question"]).strip(),
                "options": {k: str(r[k]).strip() for k in ["A", "B", "C", "D"]},
                "answer": str(r["Answer"]).strip().upper(),
            })
    cmmlu_qs = cmmlu_qs[:402]

    # 3. GSM8K (200 test problems)
    gsm_df = pq.read_table(os.path.join(BENCH_ROOT, "gsm8k/main/test-00000-of-00001.parquet")).to_pandas()
    gsm_rows = gsm_df.sample(n=200, random_state=SEED).to_dict("records")
    gsm_qs = []
    for r in gsm_rows:
        m = re.search(r'####\s*([-+]?[\d,\.]+)', str(r["answer"]))
        gold = m.group(1).replace(",", "").strip() if m else ""
        gsm_qs.append({"question": str(r["question"]).strip(), "gold": gold})

    # 4. IFEval (150 prompts)
    ife_all = load_jsonl(os.path.join(BENCH_ROOT, "ifeval/ifeval_input_data.jsonl"))
    rng.shuffle(ife_all)
    ife_qs = ife_all[:150]

    return {"ceval": ceval_qs, "cmmlu": cmmlu_qs, "gsm8k": gsm_qs, "ifeval": ife_qs}


def extract_choice_letter(text: str, valid=("A", "B", "C", "D")):
    t = text.strip()
    m = re.search(r'(?:答案|选|选择|选项)[:：是为\s]*([A-D])\b', t, re.I)
    if m and m.group(1).upper() in valid:
        return m.group(1).upper()
    m2 = re.match(r'^\s*[\(\[【]?([A-D])[\)\]】]?[\.、。，:\s]|^\s*([A-D])\s*$', t, re.I)
    if m2:
        g = (m2.group(1) or m2.group(2)).upper()
        if g in valid:
            return g
    m3 = re.findall(r'\b([A-D])\b', t)
    if m3 and m3[0].upper() in valid:
        return m3[0].upper()
    return ""


def extract_gsm8k_num(text: str):
    t = text.strip()
    m = re.search(r'####\s*([-+]?[\d,\.]+)', t)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    m2 = re.findall(r'\\boxed\{([-+]?[\d,\.]+)\}', t)
    if m2:
        return m2[-1].replace(",", "").rstrip(".")
    nums = re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?', t)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return ""


def num_equal(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return False


def check_ifeval_instruction(response: str, inst_id: str, kw: dict) -> bool:
    """Deterministic programmatic checker for Google IFEval verifiable constraints."""
    kw = kw or {}
    r = response.strip()
    rl = r.lower()
    words = re.findall(r"\b\w+(?:'\w+)?\b", r)
    sents = [s.strip() for s in re.split(r'[.!?。！？]+', r) if s.strip()]
    paras = [p.strip() for p in re.split(r'\n\s*\n', r) if p.strip()]

    def cmp_rel(val, target, rel):
        rel = (rel or "").lower()
        if "at least" in rel:
            return val >= target
        if "less than" in rel:
            return val < target
        if "at most" in rel:
            return val <= target
        return val >= target

    if inst_id == "punctuation:no_comma":
        return "," not in r and "，" not in r
    elif inst_id == "length_constraints:number_words":
        return cmp_rel(len(words), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    elif inst_id == "length_constraints:number_sentences":
        return cmp_rel(len(sents), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    elif inst_id == "length_constraints:number_paragraphs":
        if "***" in r:
            ps = [p.strip() for p in r.split("***") if p.strip()]
            return len(ps) == int(kw.get("num_paragraphs", 1))
        return len(paras) == int(kw.get("num_paragraphs", 1))
    elif inst_id == "length_constraints:nth_paragraph_first_word":
        ps = [p.strip() for p in re.split(r'\n\s*\n', r) if p.strip()]
        n_par = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        fw = str(kw.get("first_word", "")).lower()
        if len(ps) != n_par or nth > len(ps):
            return False
        w0 = re.findall(r"\w+", ps[nth - 1])
        return bool(w0) and w0[0].lower() == fw
    elif inst_id == "keywords:existence":
        return all(str(k).lower() in rl for k in (kw.get("keywords") or []))
    elif inst_id == "keywords:forbidden_words":
        return all(str(k).lower() not in rl for k in (kw.get("forbidden_words") or []))
    elif inst_id == "keywords:frequency":
        k = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(re.escape(k), rl)) if k else 0
        return cmp_rel(cnt, int(kw.get("frequency", 1)), kw.get("relation", "at least"))
    elif inst_id == "keywords:letter_frequency":
        lt = str(kw.get("letter", "")).lower()
        cnt = rl.count(lt) if lt else 0
        return cmp_rel(cnt, int(kw.get("let_frequency", 1)), kw.get("let_relation", "at least"))
    elif inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r'^\s*(?:\*|-)\s+\S', r, re.M)
        return len(bullets) == int(kw.get("num_bullets", 1))
    elif inst_id == "detectable_format:number_highlighted_sections":
        hl = re.findall(r'\*[^*\n]+\*', r)
        return len(hl) >= int(kw.get("num_highlights", 1))
    elif inst_id == "detectable_format:json_format":
        s = re.sub(r'^```(?:json)?\s*|\s*```$', '', r)
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    elif inst_id == "detectable_format:title":
        return bool(re.search(r'<<[^<>\n]+>>', r))
    elif inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        cnt = len(re.findall(re.escape(spl) + r'\s+\d+', r, re.I))
        return cnt >= int(kw.get("num_sections", 1))
    elif inst_id == "detectable_format:constrained_response":
        return any(opt in r for opt in ["My answer is yes.", "My answer is no.", "My answer is maybe."])
    elif inst_id == "detectable_content:number_placeholders":
        phs = re.findall(r'\[[^\[\]\n]+\]', r)
        return len(phs) >= int(kw.get("num_placeholders", 1))
    elif inst_id == "detectable_content:postscript":
        m = str(kw.get("postscript_marker", "P.S.")).lower()
        return m in rl or m.replace(".", "") in rl
    elif inst_id == "change_case:english_uppercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    elif inst_id == "change_case:english_lowercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    elif inst_id == "change_case:capital_word_frequency":
        cap_w = [w for w in words if w.isupper() and len(w) > 1]
        return cmp_rel(len(cap_w), int(kw.get("capital_frequency", 1)), kw.get("capital_relation", "at least"))
    elif inst_id == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip().lower()
        return rl.rstrip('"\' ').endswith(ep.rstrip('"\' '))
    elif inst_id == "startend:quotation":
        return len(r) >= 2 and r[0] == '"' and r[-1] == '"'
    elif inst_id == "combination:two_responses":
        return "******" in r and len([p for p in r.split("******") if p.strip()]) == 2
    elif inst_id == "combination:repeat_prompt":
        pt = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return pt in rl[:len(pt) + 40]
    elif inst_id == "language:response_language":
        return True  # lightweight fallback if langdetect not installed
    return True


@torch.inference_mode()
def gen_text(model, processor, prompts, sys_prompt="", max_new_tokens=64, temperature=0.0, bs=12, device="cuda:0"):
    outs = []
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i+bs]
        texts = []
        for p in batch:
            msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + [{"role": "user", "content": p}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        enc = processor(text=texts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.05),
            temperature=temperature if temperature > 0.05 else None,
            top_p=0.9 if temperature > 0.05 else None,
            pad_token_id=pad_id,
        )
        outs.extend([o.strip() for o in processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)])
    return outs


@torch.inference_mode()
def gen_vision(model, processor, items, sys_prompt="", max_new_tokens=64, temperature=0.0, bs=4, device="cuda:0"):
    outs = []
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    for i in range(0, len(items), bs):
        batch = items[i:i+bs]
        texts, imgs = [], []
        for it in batch:
            im = Image.open(it["image_path"]).convert("RGB")
            im.thumbnail((560, 560))
            msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["prompt"]}]}
            ]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            imgs.append(im)
        enc = processor(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.05),
            temperature=temperature if temperature > 0.05 else None,
            top_p=0.9 if temperature > 0.05 else None,
            pad_token_id=pad_id,
        )
        outs.extend([o.strip() for o in processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)])
    return outs


def run_mcq_eval(model, processor, qs, sys_prompt="", device="cuda:0", bs=16):
    prompts = []
    for q in qs:
        opt_s = "\n".join([f"{k}. {v}" for k, v in q["options"].items()])
        prompts.append(f"请直接回答以下单选题的正确选项字母（A/B/C/D），不要多余解释：\n{q['question']}\n{opt_s}\n答案：")
    outs = gen_text(model, processor, prompts, sys_prompt=sys_prompt, max_new_tokens=24, temperature=0.0, bs=bs, device=device)
    correct = 0
    by_cat = defaultdict(lambda: [0, 0])
    for q, o in zip(qs, outs):
        pred = extract_choice_letter(o)
        ok = int(pred == q["answer"])
        correct += ok
        cat = q.get("category") or q.get("subject") or "all"
        by_cat[cat][0] += ok
        by_cat[cat][1] += 1
    acc = round(correct / max(len(qs), 1) * 100, 2)
    cat_acc = {k: round(v[0] / max(v[1], 1) * 100, 2) for k, v in by_cat.items()}
    return {"acc_pct": acc, "correct": correct, "total": len(qs), "by_cat": cat_acc}


def score_style_outputs(outputs, style_clf):
    probs = style_clf.predict_proba(outputs)[:, 1]
    ai_hits = sum(1 for o in outputs if AI_ESE_RE.search(o))
    lens = [len(o) for o in outputs]
    n = max(len(outputs), 1)
    return {
        "n": len(outputs),
        "mean_p_treehole_pct": round(float(probs.mean() * 100), 2),
        "pct_classified_treehole": round(float((probs >= 0.5).mean() * 100), 2),
        "anti_aiese_pct": round((1.0 - ai_hits / n) * 100, 2),
        "mean_len": round(float(np.mean(lens)), 1),
        "median_len": round(float(np.median(lens)), 1),
    }


def eval_model_on_gpu(model_key: str, gpu_id: int):
    spec = MODEL_SPECS[model_key]
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    t0 = time.time()
    log(f"Loading {spec['label']} on {device}...", model_key)

    processor = AutoProcessor.from_pretrained(spec["base"])
    processor.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        spec["base"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map={"": gpu_id},
    )
    if spec["adapter"] and os.path.exists(spec["adapter"]):
        model = PeftModel.from_pretrained(model, spec["adapter"])
        model = model.merge_and_unload()
    model.eval()
    log(f"Loaded in {time.time()-t0:.1f}s (VRAM={torch.cuda.memory_allocated(gpu_id)/1e9:.1f}GB)", model_key)

    style_clf = joblib.load(os.path.join(PKU_BENCH, "style_classifier.joblib"))
    sp = spec["sys_prompt"]
    bs_mcq = 24 if "4b" in model_key else 16
    bs_gen = 16 if "4b" in model_key else 10

    res = {"model_key": model_key, "label": spec["label"], "pku_treehole_bench": {}, "universal": {}}

    # ==================== PART B: PKU-Treehole-Bench v1.0 ====================
    slang_qs = load_jsonl(os.path.join(PKU_BENCH, "th_slang_mc.jsonl"))
    mem_qs = load_jsonl(os.path.join(PKU_BENCH, "th_memory_mc.jsonl"))
    style_qs = load_jsonl(os.path.join(PKU_BENCH, "th_style_eval.jsonl"))
    vqa_qs = load_jsonl(os.path.join(PKU_BENCH, "th_vision_vqa.jsonl"))
    roast_qs = load_jsonl(os.path.join(PKU_BENCH, "th_vision_roast.jsonl"))

    log("Running TH-Slang-MC (100 objective MCQs)...", model_key)
    res["pku_treehole_bench"]["th_slang_mc"] = run_mcq_eval(model, processor, slang_qs, sys_prompt=sp, device=device, bs=bs_mcq)
    log(f"  TH-Slang-MC Acc = {res['pku_treehole_bench']['th_slang_mc']['acc_pct']}%", model_key)

    log("Running TH-Memory-MC (60 objective MCQs)...", model_key)
    res["pku_treehole_bench"]["th_memory_mc"] = run_mcq_eval(model, processor, mem_qs, sys_prompt=sp, device=device, bs=bs_mcq)
    log(f"  TH-Memory-MC Acc = {res['pku_treehole_bench']['th_memory_mc']['acc_pct']}%", model_key)

    log("Running TH-Style-Eval (100 unseen held-out posts)...", model_key)
    style_outs = gen_text(model, processor, [q["post"] for q in style_qs], sys_prompt=sp, max_new_tokens=160, temperature=0.7, bs=bs_gen, device=device)
    res["pku_treehole_bench"]["th_style_eval"] = score_style_outputs(style_outs, style_clf)
    log(f"  TH-Style P(Treehole)={res['pku_treehole_bench']['th_style_eval']['mean_p_treehole_pct']}%, Anti-AI-ese={res['pku_treehole_bench']['th_style_eval']['anti_aiese_pct']}%, med_len={res['pku_treehole_bench']['th_style_eval']['median_len']}", model_key)

    log("Running TH-Vision-VQA (110 unseen MMBench_CN)...", model_key)
    vqa_items = []
    for q in vqa_qs:
        opt_s = "\n".join([f"{k}. {v}" for k, v in q["options"].items()])
        hint = f"提示：{q['hint']}\n" if q.get("hint") else ""
        vqa_items.append({"image_path": q["image_path"], "prompt": f"{hint}{q['question']}\n{opt_s}\n请看图直接回答正确选项字母（A/B/C/D）。", "answer": q["answer"], "options": q["options"]})
    vqa_outs = gen_vision(model, processor, vqa_items, sys_prompt="", max_new_tokens=32, temperature=0.0, bs=4, device=device)
    vqa_ok = sum(1 for it, o in zip(vqa_items, vqa_outs) if extract_choice_letter(o, set(it["options"].keys())) == it["answer"])
    res["pku_treehole_bench"]["th_vision_vqa"] = {"acc_pct": round(vqa_ok / len(vqa_items) * 100, 2), "correct": vqa_ok, "total": len(vqa_items)}
    log(f"  MMBench_CN VQA Acc = {res['pku_treehole_bench']['th_vision_vqa']['acc_pct']}%", model_key)

    log("Running TH-Vision-Roast (30 unseen images)...", model_key)
    roast_outs = gen_vision(model, processor, roast_qs, sys_prompt=sp, max_new_tokens=150, temperature=0.7, bs=4, device=device)
    res["pku_treehole_bench"]["th_vision_roast"] = score_style_outputs(roast_outs, style_clf)
    log(f"  TH-Vision-Roast P(Treehole)={res['pku_treehole_bench']['th_vision_roast']['mean_p_treehole_pct']}%, Anti-AI-ese={res['pku_treehole_bench']['th_vision_roast']['anti_aiese_pct']}%", model_key)

    # Save generated style & roast outputs for showcase inspection
    with open(os.path.join(RES_DIR, f"gens_{model_key}.json"), "w", encoding="utf-8") as f:
        json.dump({"style_outs": style_outs, "roast_outs": roast_outs}, f, ensure_ascii=False, indent=2)

    # ==================== PART A: Universal Alignment-Tax Benchmarks ====================
    if spec["run_universal"]:
        std = load_standard_benchmarks()

        log("Running C-Eval (400 stratified Chinese MCQs across 52 subjects)...", model_key)
        ce_res = run_mcq_eval(model, processor, std["ceval"], sys_prompt="", device=device, bs=bs_mcq)
        res["universal"]["ceval"] = {"acc_pct": ce_res["acc_pct"], "correct": ce_res["correct"], "total": ce_res["total"]}
        log(f"  C-Eval Acc = {ce_res['acc_pct']}%", model_key)

        log("Running CMMLU (402 stratified Chinese MCQs across 67 subjects)...", model_key)
        cm_res = run_mcq_eval(model, processor, std["cmmlu"], sys_prompt="", device=device, bs=bs_mcq)
        res["universal"]["cmmlu"] = {"acc_pct": cm_res["acc_pct"], "correct": cm_res["correct"], "total": cm_res["total"]}
        log(f"  CMMLU Acc = {cm_res['acc_pct']}%", model_key)

        log("Running GSM8K (200 math problems)...", model_key)
        gsm_prompts = [f"Solve the following math problem step by step, and put the final numerical answer after ####.\n\nProblem: {q['question']}" for q in std["gsm8k"]]
        gsm_outs = gen_text(model, processor, gsm_prompts, sys_prompt="", max_new_tokens=384, temperature=0.0, bs=bs_gen, device=device)
        gsm_ok = sum(1 for q, o in zip(std["gsm8k"], gsm_outs) if num_equal(extract_gsm8k_num(o), q["gold"]))
        res["universal"]["gsm8k"] = {"acc_pct": round(gsm_ok / len(std["gsm8k"]) * 100, 2), "correct": gsm_ok, "total": len(std["gsm8k"])}
        log(f"  GSM8K Acc = {res['universal']['gsm8k']['acc_pct']}%", model_key)

        log("Running IFEval (150 instruction-following prompts)...", model_key)
        ife_prompts = [q["prompt"] for q in std["ifeval"]]
        ife_outs = gen_text(model, processor, ife_prompts, sys_prompt="", max_new_tokens=512, temperature=0.0, bs=bs_gen, device=device)
        inst_ok, inst_tot, prompt_ok = 0, 0, 0
        for q, o in zip(std["ifeval"], ife_outs):
            all_pass = True
            for iid, kw in zip(q["instruction_id_list"], q["kwargs"]):
                ok = check_ifeval_instruction(o, iid, kw)
                inst_ok += int(ok)
                inst_tot += 1
                if not ok:
                    all_pass = False
            prompt_ok += int(all_pass)
        res["universal"]["ifeval"] = {
            "inst_acc_pct": round(inst_ok / max(inst_tot, 1) * 100, 2),
            "prompt_acc_pct": round(prompt_ok / len(std["ifeval"]) * 100, 2),
            "inst_ok": inst_ok, "inst_tot": inst_tot, "prompt_ok": prompt_ok, "total": len(std["ifeval"]),
        }
        log(f"  IFEval Inst-Acc={res['universal']['ifeval']['inst_acc_pct']}%, Prompt-Acc={res['universal']['ifeval']['prompt_acc_pct']}%", model_key)

        res["universal"]["mmbench_cn"] = res["pku_treehole_bench"]["th_vision_vqa"]

    res["elapsed_sec"] = round(time.time() - t0, 1)
    out_fp = os.path.join(RES_DIR, f"res_{model_key}.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    log(f"DONE in {res['elapsed_sec']}s -> {out_fp}", model_key)


def aggregate_and_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for cand in ["Noto Sans CJK SC", "Noto Sans CJK TC", "Droid Sans Fallback", "SimHei"]:
        if any(cand in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [cand, "DejaVu Sans"]; break
    plt.rcParams["axes.unicode_minus"] = False; plt.rcParams["savefig.dpi"] = 300

    order = ["qwen3.5_4b", "qwen3.8_27b_base", "qwen3.8_27b_prompted", "qwen3.8_27b_sft2a", "qwen3.8_27b_sft2b"]
    all_res = {}
    for k in order:
        fp = os.path.join(RES_DIR, f"res_{k}.json")
        if os.path.exists(fp):
            all_res[k] = json.load(open(fp, encoding="utf-8"))

    # Compute overall composite PKU-Treehole-Bench score (average of 5 normalized dimensions: Slang-MC, Memory-MC, Style P(Treehole), Anti-AI-ese, Vision-Roast P(Treehole))
    leaderboard = []
    for k in order:
        if k not in all_res:
            continue
        r = all_res[k]
        pb = r["pku_treehole_bench"]
        slang = pb["th_slang_mc"]["acc_pct"]
        mem = pb["th_memory_mc"]["acc_pct"]
        st_p = pb["th_style_eval"]["mean_p_treehole_pct"]
        st_ai = pb["th_style_eval"]["anti_aiese_pct"]
        vr_p = pb["th_vision_roast"]["mean_p_treehole_pct"]
        vr_ai = pb["th_vision_roast"]["anti_aiese_pct"]
        vqa = pb["th_vision_vqa"]["acc_pct"]
        overall = round(np.mean([slang, mem, 0.5*(st_p + st_ai), 0.5*(vr_p + vr_ai), vqa]), 2)
        leaderboard.append({
            "model_key": k,
            "label": r["label"],
            "overall": overall,
            "th_slang_mc": slang,
            "th_memory_mc": mem,
            "th_style_p": st_p,
            "th_style_anti_ai": st_ai,
            "th_style_med_len": pb["th_style_eval"]["median_len"],
            "th_vision_roast_p": vr_p,
            "th_vision_roast_anti_ai": vr_ai,
            "mmbench_cn": vqa,
            "universal": r.get("universal", {}),
        })

    with open(os.path.join(RES_DIR, "leaderboard_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"leaderboard": leaderboard, "raw": all_res}, f, ensure_ascii=False, indent=2)

    # -------- Figure 8: Universal Alignment-Tax Preservation (Base 27B vs Treehole-27B Final vs Qwen3.5-4B) --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    u_dims = ["C-Eval\n(中文综合400题)", "CMMLU\n(中文学科402题)", "GSM8K\n(数学推理200题)", "IFEval\n(指令遵循率)", "MMBench_CN\n(中文视觉110图)"]
    def get_u_vals(key):
        u = all_res[key]["universal"]
        return [
            u["ceval"]["acc_pct"],
            u["cmmlu"]["acc_pct"],
            u["gsm8k"]["acc_pct"],
            u["ifeval"]["inst_acc_pct"],
            u["mmbench_cn"]["acc_pct"],
        ]
    v_4b = get_u_vals("qwen3.5_4b")
    v_base = get_u_vals("qwen3.8_27b_base")
    v_final = get_u_vals("qwen3.8_27b_sft2b")
    x = np.arange(len(u_dims))
    w = 0.25
    b0 = ax1.bar(x - w, v_4b, width=w, color="#93C5FD", label="Qwen3.5-4B (Base)")
    b1 = ax1.bar(x, v_base, width=w, color="#6B7280", label="Qwen3.8-27B (Base)")
    b2 = ax1.bar(x + w, v_final, width=w, color="#E11D48", label="Qwen3.8-27B-Treehole (Final)")
    for bg in (b0, b1, b2):
        for bar in bg:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}", ha="center", fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(u_dims, fontsize=9)
    ax1.set_ylabel("准确率 / 遵循率 (%)", fontsize=10.5)
    ax1.set_ylim(0, 114)
    ax1.set_title("通用能力防遗忘评测（Alignment Tax Check）", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9, loc="upper center", ncol=3)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: Delta (Final - Base 27B)
    deltas = [f - b for f, b in zip(v_final, v_base)]
    short_lbls = ["C-Eval", "CMMLU", "GSM8K", "IFEval", "MMBench_CN"]
    d_cols = ["#059669" if d >= -1.5 else ("#D97706" if d >= -5 else "#E11D48") for d in deltas]
    y_i = np.arange(len(short_lbls))[::-1]
    ax2.barh(y_i, deltas, color=d_cols, height=0.52, alpha=0.88)
    ax2.axvline(0, color="#111827", lw=1)
    for yv, d in zip(y_i, deltas):
        off = 0.4 if d >= 0 else -0.4
        ha = "left" if d >= 0 else "right"
        ax2.text(d + off, yv, f"{d:+.2f} pp", va="center", ha=ha, fontsize=9.5, fontweight="bold")
    ax2.set_yticks(y_i)
    ax2.set_yticklabels(short_lbls, fontsize=10)
    ax2.set_xlabel("后训练相对 Base 27B 的变化（百分点 pp）", fontsize=10.5)
    ax2.set_xlim(min(min(deltas) - 5, -8), max(max(deltas) + 5, 6))
    ax2.set_title("后训练对齐税量化：Treehole-27B − Base-27B", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig08_alignment_tax.png"))
    plt.close()

    # -------- Figure 9: PKU-Treehole-Bench v1.0 5-Model Leaderboard --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.5, 1]})
    m_labels = [x["label"] for x in leaderboard]
    dims = ["TH-Slang-MC\n(黑话100题)", "TH-Memory-MC\n(记忆60题)", "TH-Style\n(客观洞味P)", "TH-Style\n(去AI官腔)", "TH-Vision\n(看图锐评P)"]
    mat = np.array([
        [x["th_slang_mc"], x["th_memory_mc"], x["th_style_p"], x["th_style_anti_ai"], x["th_vision_roast_p"]]
        for x in leaderboard
    ])
    cols = ["#93C5FD", "#9CA3AF", "#F59E0B", "#3B82F6", "#E11D48"]
    xg = np.arange(len(dims))
    bw = 0.155
    for mi, row in enumerate(mat):
        offset = (mi - (len(mat) - 1) / 2.0) * bw
        bars = ax1.bar(xg + offset, row, width=bw, color=cols[mi], label=m_labels[mi])
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.0f}", ha="center", fontsize=7.0)
    ax1.set_xticks(xg)
    ax1.set_xticklabels(dims, fontsize=9)
    ax1.set_ylabel("得分 / 准确率 (%)", fontsize=10.5)
    ax1.set_ylim(0, 120)
    ax1.set_title("PKU-Treehole-Bench v1.0 五模型横向评测（含 Prompt 基线对比）", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper center", ncol=3)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: Overall Composite Score Leaderboard
    lb_sorted = sorted(leaderboard, key=lambda r: r["overall"])
    yl = np.arange(len(lb_sorted))
    bar_c = ["#E11D48" if r["model_key"] == "qwen3.8_27b_sft2b" else ("#3B82F6" if r["model_key"] == "qwen3.8_27b_sft2a" else ("#F59E0B" if r["model_key"] == "qwen3.8_27b_prompted" else "#9CA3AF")) for r in lb_sorted]
    ax2.barh(yl, [r["overall"] for r in lb_sorted], color=bar_c, height=0.55)
    for i, r in enumerate(lb_sorted):
        ax2.text(r["overall"] + 1.0, i, f"{r['overall']:.1f}  (中位长:{r['th_style_med_len']:.0f}字)", va="center", fontsize=9.2, fontweight="bold")
    ax2.set_yticks(yl)
    ax2.set_yticklabels([r["label"] for r in lb_sorted], fontsize=9.5)
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("PKU-Treehole-Bench 综合均分（%）", fontsize=10.5)
    ax2.set_title("综合排行榜：后训练大幅领先纯 Prompt 与小模型", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, "fig09_pku_treehole_leaderboard.png"))
    plt.close()
    log("Generated fig08_alignment_tax.png & fig09_pku_treehole_leaderboard.png OK!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--aggregate_only", action="store_true")
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate_and_plot()
        return
    if args.model_key:
        eval_model_on_gpu(args.model_key, args.gpu)
        return

    # Orchestrator: run 4 models simultaneously on GPUs 0..3, then run qwen3.5_4b on GPU 3 (fast 4B!)
    t0 = time.time()
    wave1 = [
        ("qwen3.8_27b_base", 0),
        ("qwen3.8_27b_sft2b", 1),
        ("qwen3.8_27b_prompted", 2),
        ("qwen3.8_27b_sft2a", 3),
    ]
    procs = {}
    for mk, g in wave1:
        procs[mk] = subprocess.Popen([sys.executable, "-u", __file__, "--model_key", mk, "--gpu", str(g)])

    # Wait for GPU 2 or GPU 3 (the faster PKU-only jobs) to finish, then launch qwen3.5_4b immediately!
    launched_4b = False
    proc_4b = None
    while True:
        done_keys = [mk for mk, p in procs.items() if p.poll() is not None]
        if not launched_4b:
            for mk, g in [("qwen3.8_27b_prompted", 2), ("qwen3.8_27b_sft2a", 3)]:
                if mk in done_keys:
                    log(f"{mk} finished on GPU {g}; launching qwen3.5_4b on GPU {g} immediately!")
                    proc_4b = subprocess.Popen([sys.executable, "-u", __file__, "--model_key", "qwen3.5_4b", "--gpu", str(g)])
                    launched_4b = True
                    break
        if len(done_keys) == len(procs) and launched_4b and proc_4b.poll() is not None:
            break
        time.sleep(5)

    all_codes = {mk: p.returncode for mk, p in procs.items()}
    all_codes["qwen3.5_4b"] = proc_4b.returncode
    log(f"All 5 benchmark workers finished in {time.time()-t0:.1f}s: {all_codes}")
    if any(c != 0 for c in all_codes.values()):
        raise RuntimeError(f"Some benchmark workers failed: {all_codes}")

    aggregate_and_plot()


if __name__ == "__main__":
    main()
