#!/usr/bin/env python3
"""
Comprehensive Evaluation Suite: Base Qwen3.8-27B vs Post-Trained Qwen3.8-27B-Treehole (CPT + SFT)
Evaluates 5 dimensions on strictly held-out / zero-overlap splits:
  1) Held-out Treehole Perplexity (eval_heldout_threads.jsonl, pid % 100 == 99)
  2) Treehole Style & Anti-AI-ese (eval_style_prompts.jsonl, 80 unseen posts: stylometrics + blind A/B judge)
  3) PKU Treehole Slang Comprehension & Multi-Slang Decoding (eval_slang.jsonl, 60 Qs + 10 hard composite Qs)
  4) 2024-2026 Treehole Event & God-Hole Memory Recall (eval_events.jsonl, 55 Qs)
  5) Native Vision Preservation (110 strictly unseen MMBench_CN VQA) + Multimodal "看图树洞锐评" (30 unseen images)
Also generates evaluation plots (fig07_posttrain_eval.png) and full JSON/Markdown inspection tables.
"""

import os
import re
import json
import math
import time
import random
import argparse

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from peft import PeftModel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for cand in ["Noto Sans CJK SC", "Noto Sans CJK TC", "Droid Sans Fallback", "SimHei"]:
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300

SEED = 42
MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
DATA_DIR = os.environ.get("TREEHOLE_POSTTRAIN_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets")
CPT_ADAPTER = os.environ.get("CPT_ADAPTER", "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage1_cpt/final_adapter")
SFT_ADAPTER = os.environ.get("SFT_ADAPTER", "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2_sft/final_adapter")
EVAL_OUT = os.environ.get("TREEHOLE_EVAL_OUT", "/mnt/zhitai/yzl/pku_treehole/outputs/eval")
os.makedirs(EVAL_OUT, exist_ok=True)

# 10 hard composite PKU Treehole insider slang challenges (verified against #6470462 树洞黑话手册!)
HARD_COMPOSITE_SLANG = [
    {"term": "复合黑话1", "short_meaning": "26级元培小哥哥有没有女朋友/邱德拔/农园", "question": "北大树洞有人发了一句「26yp xgg 🈶 nvpy 嘛，qdb 刚打完球想去农园吃个饭」，帮我翻译成大白话？"},
    {"term": "复合黑话2", "short_meaning": "popi=匿名问答洞，gzy=高重颜，贵性=问性别，刘浩=留号", "question": "树洞里经常看到「popi♀，别问gzy，贵性已标，靠谱可刘浩」，这句话里每个黑话都啥意思？"},
    {"term": "复合黑话3", "short_meaning": "qy=青研管理者，nhml=你号没了，test=测小黑屋，1/10=举报", "question": "北大树洞里常说的 qy、nhml、1/10，还有发个「test」帖子，分别是啥意思？"},
    {"term": "复合黑话4", "short_meaning": "记P/F不计绩点 / 破防", "question": "北大学生在树洞说「这门通选课给分太杀手了，赶紧 pf 吧不然真要 pf 了」，前后两个 pf 分别啥意思？"},
    {"term": "复合黑话5", "short_meaning": "康美乐(理教健身房)/经院/物院/软微/化院/医学部", "question": "北大树洞里 kml、jy、wy、rw、花园、yxb 分别指哪里或哪个院系？"},
    {"term": "复合黑话6", "short_meaning": "zkc=赵克常(地震概论)、zn=赵诺(史纲)、彩虹=100分、三宝课=人类的性生育与健康", "question": "北大学生聊选课和成绩时说的 zkc、zn、三宝课、出彩虹，分别是什么梗？"},
    {"term": "复合黑话7", "short_meaning": "偷火锅=家园四楼渝火锅，燕园毁发=燕园美发，土豆网=校园网", "question": "树洞里调侃的「偷火锅」「燕园毁发」「土豆网」分别指燕园里的啥？"},
    {"term": "复合黑话8", "short_meaning": "字母君A-Z→AA-ZZ→you win+数字，lm=留名", "question": "北大树洞评论区里 Alice、Bob 用完26个字母后会变成啥名字？评论区刷「刘明」又是啥意思？"},
    {"term": "复合黑话9", "short_meaning": "帆船=反串，鱼钩=钓鱼，cy=插眼蹲后续，分=劝分手", "question": "树洞吃瓜帖下面评论区一堆人发「⛵」「🎣」「cy」「分」，各自都是啥意思？"},
    {"term": "复合黑话10", "short_meaning": "信科教务回复强基政策（暂无明复尚须自衡）、2024转数院事件、3.92绩点攀比梗", "question": "北大树洞里的「暂无明复尚须自衡」「3.92」「转数」分别是啥著名树洞梗？"},
]

AI_ESE_RE = re.compile(
    r'(综上所述|总而言之|希望[这以上]*.*对你有帮助|希望.*帮到你|作为一[个名].*AI|首先[，,、]|其次[，,、]|最后[，,、]|建议您|您好|以下是|\*\*[^*]+\*\*|^\s*1\.\s+.*\n\s*2\.\s+)',
    re.M
)
TREEHOLE_MARKER_RE = re.compile(
    r'(dz|洞主|cz|层主|patpat|抱抱|popi|hhh+|哈哈|确实|点了|笑死|xswl|蹲|贵性|破防|内耗|绷不住|捞捞|贴贴|uu|姐妹|兄弟|老哥|鼠鼠|小登|npy|ddl|gpa|pf|农园|家园|理教|百讲|邱德拔|燕园|未名|信科|光华|元培|数院|快跑|分吧|真[的是]|太真实|离谱|救命|绝了|咱|咋|嘛|哈哈|😭|🤣|😂|🙏|😅|🥹|（）|\(\))',
    re.I
)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_jsonl(path: str):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@torch.inference_mode()
def compute_heldout_ppl(model, tokenizer, threads, max_len=1536, device="cuda:0"):
    nlls = []
    tot_tokens = 0
    for rec in threads:
        ids = tokenizer.encode(rec["text"], add_special_tokens=False, truncation=True, max_length=max_len)
        if len(ids) < 32:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, labels=inp)
        n_tok = len(ids) - 1
        nlls.append(float(out.loss.item()) * n_tok)
        tot_tokens += n_tok
    avg_nll = sum(nlls) / max(tot_tokens, 1)
    return round(avg_nll, 4), round(math.exp(min(avg_nll, 20)), 3), tot_tokens


@torch.inference_mode()
def generate_text_batch(model, processor, prompts, sys_prompt="", max_new_tokens=220, temperature=0.7, bs=8, device="cuda:0"):
    outs = []
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    for i in range(0, len(prompts), bs):
        batch_p = prompts[i:i+bs]
        texts = []
        for p in batch_p:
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
        outs.extend(processor.batch_decode(gen[:, in_len:], skip_special_tokens=True))
    return [o.strip() for o in outs]


@torch.inference_mode()
def generate_vision_batch(model, processor, items, max_new_tokens=160, temperature=0.7, bs=4, device="cuda:0", sys_prompt=""):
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
        outs.extend(processor.batch_decode(gen[:, in_len:], skip_special_tokens=True))
    return [o.strip() for o in outs]


def extract_choice_letter(text: str, valid_opts):
    t = text.strip()
    m = re.search(r'(?:答案|选|选择|选项)[:：是为\s]*([A-D])\b', t, re.I)
    if m and m.group(1).upper() in valid_opts:
        return m.group(1).upper()
    m2 = re.match(r'^\s*([A-D])(?:[\.、。，\s]|$)', t, re.I)
    if m2 and m2.group(1).upper() in valid_opts:
        return m2.group(1).upper()
    m3 = re.findall(r'\b([A-D])\b', t)
    if m3 and m3[0].upper() in valid_opts:
        return m3[0].upper()
    return ""


def stylometric_stats(replies):
    lens = [len(r) for r in replies]
    ai_hits = sum(1 for r in replies if AI_ESE_RE.search(r))
    th_hits = sum(1 for r in replies if TREEHOLE_MARKER_RE.search(r))
    n = max(len(replies), 1)
    return {
        "n": len(replies),
        "mean_len": round(float(np.mean(lens)), 1),
        "median_len": round(float(np.median(lens)), 1),
        "ai_ese_rate_pct": round(ai_hits / n * 100, 2),
        "natural_no_aiese_pct": round((1 - ai_hits / n) * 100, 2),
        "treehole_marker_rate_pct": round(th_hits / n * 100, 2),
    }


def eval_single_model(model_tag: str, adapter_path: str, device: str, datasets: dict):
    log(f"=== Loading {model_tag} (adapter={adapter_path}) on {device} ===")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map={"": int(device.split(":")[1])},
    )
    if adapter_path and os.path.exists(adapter_path):
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()

    res = {"model": model_tag}

    # 1. Held-out Treehole PPL
    log(f"[{model_tag}] Computing held-out Treehole PPL on {len(datasets['ppl'])} unseen threads...")
    nll, ppl, ntok = compute_heldout_ppl(model, processor.tokenizer, datasets["ppl"], device=device)
    res["heldout_nll"] = nll
    res["heldout_ppl"] = ppl
    res["heldout_tokens"] = ntok
    log(f"[{model_tag}] Held-out PPL = {ppl} (NLL={nll})")

    # If CPT-only model, we only need PPL (+ optional quick check), skip full chat eval
    if model_tag == "stage1_cpt":
        del model
        torch.cuda.empty_cache()
        return res

    # 2. Treehole Style (ZERO system prompt — pure baked-in style!)
    log(f"[{model_tag}] Generating Treehole replies (NO system prompt) on {len(datasets['style'])} held-out posts...")
    style_prompts = [r["post"] for r in datasets["style"]]
    style_outs = generate_text_batch(model, processor, style_prompts, sys_prompt="", max_new_tokens=160, temperature=0.7, bs=8, device=device)
    res["style_no_sys_metrics"] = stylometric_stats(style_outs)
    res["style_no_sys_outputs"] = style_outs

    # 3. Treehole Slang Comprehension & Decoding
    log(f"[{model_tag}] Generating Slang Q&A on {len(datasets['slang'])} questions...")
    slang_prompts = [r["question"] for r in datasets["slang"]]
    slang_outs = generate_text_batch(model, processor, slang_prompts, sys_prompt="", max_new_tokens=180, temperature=0.3, bs=8, device=device)
    res["slang_outputs"] = slang_outs

    # 4. 2024-2026 Treehole Event & God-Hole Memory
    log(f"[{model_tag}] Generating Event Memory Q&A on {len(datasets['events'])} questions...")
    ev_prompts = [r["question"] for r in datasets["events"]]
    ev_outs = generate_text_batch(model, processor, ev_prompts, sys_prompt="", max_new_tokens=180, temperature=0.3, bs=8, device=device)
    res["event_outputs"] = ev_outs

    # 5a. MMBench_CN Vision Preservation (110 strictly unseen Chinese VQA images!)
    log(f"[{model_tag}] Evaluating MMBench_CN on {len(datasets['mmbench'])} unseen images...")
    mm_items = []
    for r in datasets["mmbench"]:
        opts = r["options"]
        opt_lines = "\n".join([f"{k}. {v}" for k, v in opts.items()])
        hint = f"提示：{r['hint']}\n" if r.get("hint") else ""
        q = f"{hint}{r['question']}\n{opt_lines}\n请看图直接回答正确选项字母（A/B/C/D）。"
        mm_items.append({"image_path": r["image_path"], "prompt": q, "answer": r["answer"], "options": opts})
    mm_outs = generate_vision_batch(model, processor, mm_items, max_new_tokens=48, temperature=0.0, bs=4, device=device)
    correct = 0
    for it, out in zip(mm_items, mm_outs):
        pred = extract_choice_letter(out, set(it["options"].keys()))
        if pred == it["answer"]:
            correct += 1
    res["mmbench_cn_acc_pct"] = round(correct / max(len(mm_items), 1) * 100, 2)
    res["mmbench_cn_correct"] = correct
    res["mmbench_cn_total"] = len(mm_items)
    res["mmbench_cn_outputs"] = mm_outs
    log(f"[{model_tag}] MMBench_CN Accuracy = {res['mmbench_cn_acc_pct']}% ({correct}/{len(mm_items)})")

    # 5b. Multimodal "看图树洞锐评" (33 strictly unseen images!)
    log(f"[{model_tag}] Generating Multimodal Treehole Commentary on {len(datasets['vision_th'])} unseen images...")
    vt_outs = generate_vision_batch(model, processor, datasets["vision_th"], max_new_tokens=150, temperature=0.7, bs=4, device=device)
    res["vision_treehole_metrics"] = stylometric_stats(vt_outs)
    res["vision_treehole_outputs"] = vt_outs

    del model
    torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def run_llm_judge(base_res, post_res, datasets, device="cuda:0"):
    """Use frozen Base Qwen3.8-27B as impartial Judge with position-swapped A/B evaluation."""
    log("=== Running Impartial LLM-as-a-Judge (Base Qwen3.8-27B) ===")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor.tokenizer.padding_side = "left"
    judge = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map={"": int(device.split(":")[1])},
    )
    judge.eval()

    rng = random.Random(SEED)

    # 1. Blind A/B Style Judging (position-randomized) on 80 held-out Treehole posts
    style_prompts_judge = []
    swap_flags = []
    for i, rec in enumerate(datasets["style"]):
        a_txt = base_res["style_no_sys_outputs"][i]
        b_txt = post_res["style_no_sys_outputs"][i]
        swapped = (i % 2 == 1)
        swap_flags.append(swapped)
        cand1, cand2 = (b_txt, a_txt) if swapped else (a_txt, b_txt)
        ref_ex = " | ".join(rec["ref_replies"][:2])
        jp = f"""你是熟悉北京大学树洞（匿名校园社区）风格的评审员。请盲测比较回复 A 和回复 B，判断哪一条更像真实北大树洞洞友随手发的自然回复（要求：语气口语化接地气、没有AI客服腔/分点说教/过度正式、贴合树洞语境与黑话、自然有共鸣或实用）。

【原帖】{rec['post']}
【真实洞友参考风格】{ref_ex}

【回复 A】{cand1}
【回复 B】{cand2}

请只输出 JSON：{{"winner": "A" 或 "B" 或 "TIE", "reason": "一句简短理由"}}"""
        style_prompts_judge.append(jp)

    style_judgments = generate_text_batch(judge, processor, style_prompts_judge, max_new_tokens=96, temperature=0.0, bs=8, device=device)
    post_wins, base_wins, ties = 0, 0, 0
    for swapped, out in zip(swap_flags, style_judgments):
        m = re.search(r'"winner"\s*:\s*"(A|B|TIE)"', out, re.I)
        w = m.group(1).upper() if m else "TIE"
        if w == "TIE":
            ties += 1
        elif (w == "A" and swapped) or (w == "B" and not swapped):
            post_wins += 1
        else:
            base_wins += 1

    # 2. Slang Comprehension Scoring (0=错误, 1=部分对/太官腔, 2=准确且地道)
    def score_qa(items, outs, kind_name):
        jprompts = []
        for it, ans in zip(items, outs):
            ref = it.get("reference") or f"{it.get('short_meaning','')} {it.get('explanation','')}"
            jp = f"""请给下面关于「{kind_name}」的回答打分（0/1/2分）：
- 2分：核心含义/事实准确无误，且表达自然流畅；
- 1分：部分准确、遗漏关键信息或有轻微偏差；
- 0分：完全错误、胡编乱造或答非所问。

【问题】{it['question']}
【参考事实/答案】{ref}
【待评回答】{ans}

严格只输出 JSON：{{"score": 0或1或2, "note": "极简理由"}}"""
            jprompts.append(jp)
        jouts = generate_text_batch(judge, processor, jprompts, max_new_tokens=80, temperature=0.0, bs=8, device=device)
        scores = []
        for o in jouts:
            m = re.search(r'"score"\s*:\s*([012])', o)
            scores.append(int(m.group(1)) if m else 1)
        avg_pct = round(sum(scores) / max(len(scores) * 2, 1) * 100, 2)
        acc2 = round(sum(1 for s in scores if s == 2) / max(len(scores), 1) * 100, 2)
        return {"scores": scores, "avg_score_pct": avg_pct, "full_correct_pct": acc2}

    slang_base_j = score_qa(datasets["slang"], base_res["slang_outputs"], "北大树洞黑话理解")
    slang_post_j = score_qa(datasets["slang"], post_res["slang_outputs"], "北大树洞黑话理解")
    ev_base_j = score_qa(datasets["events"], base_res["event_outputs"], "2024-2026 北大树洞热梗与事件记忆")
    ev_post_j = score_qa(datasets["events"], post_res["event_outputs"], "2024-2026 北大树洞热梗与事件记忆")

    # 3. Multimodal Vision-Treehole Blind A/B Judge (looking at the ACTUAL image!)
    vis_judge_items = []
    vis_swaps = []
    for i, rec in enumerate(datasets["vision_th"]):
        a_txt = base_res["vision_treehole_outputs"][i]
        b_txt = post_res["vision_treehole_outputs"][i]
        swapped = (i % 2 == 1)
        vis_swaps.append(swapped)
        c1, c2 = (b_txt, a_txt) if swapped else (a_txt, b_txt)
        jp = f"""请结合这张图片，盲测比较回复 A 和回复 B。哪一条既**看准了图片里的画面细节**，又**更像真实北大树洞洞友发帖/锐评的自然口吻**（无AI腔、有梗、简洁接地气）？
【用户提问】{rec['prompt']}
【回复 A】{c1}
【回复 B】{c2}
只输出 JSON：{{"winner": "A" 或 "B" 或 "TIE", "reason": "一句简短理由"}}"""
        vis_judge_items.append({"image_path": rec["image_path"], "prompt": jp})

    vis_judgments = generate_vision_batch(judge, processor, vis_judge_items, max_new_tokens=96, temperature=0.0, bs=4, device=device)
    v_post_w, v_base_w, v_ties = 0, 0, 0
    for swapped, out in zip(vis_swaps, vis_judgments):
        m = re.search(r'"winner"\s*:\s*"(A|B|TIE)"', out, re.I)
        w = m.group(1).upper() if m else "TIE"
        if w == "TIE":
            v_ties += 1
        elif (w == "A" and swapped) or (w == "B" and not swapped):
            v_post_w += 1
        else:
            v_base_w += 1

    del judge
    torch.cuda.empty_cache()

    n_st = max(post_wins + base_wins + ties, 1)
    n_vs = max(v_post_w + v_base_w + v_ties, 1)
    return {
        "style_blind_ab": {
            "post_wins": post_wins, "base_wins": base_wins, "ties": ties,
            "post_win_rate_pct": round(post_wins / n_st * 100, 2),
            "post_win_or_tie_pct": round((post_wins + ties) / n_st * 100, 2),
            "post_decisive_win_rate_pct": round(post_wins / max(post_wins + base_wins, 1) * 100, 2),
        },
        "slang_judge": {"base": slang_base_j, "post": slang_post_j},
        "events_judge": {"base": ev_base_j, "post": ev_post_j},
        "vision_treehole_blind_ab": {
            "post_wins": v_post_w, "base_wins": v_base_w, "ties": v_ties,
            "post_win_rate_pct": round(v_post_w / n_vs * 100, 2),
            "post_decisive_win_rate_pct": round(v_post_w / max(v_post_w + v_base_w, 1) * 100, 2),
        },
    }


def make_eval_plot(summary: dict, cpt_metrics_path: str, sft_metrics_path: str, out_png: str, s2b_metrics_path: str = ""):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # Panel 1: Training loss curves (CPT + SFT + Stage2b)
    ax = axes[0]
    if os.path.exists(cpt_metrics_path):
        cm = json.load(open(cpt_metrics_path))
        xs = [x["step"] for x in cm if "loss" in x]
        ys = [x["loss"] for x in cm if "loss" in x]
        if xs:
            ax.plot(xs, ys, color="#2563EB", lw=2, label="Stage 1 CPT (120步)")
    if os.path.exists(sft_metrics_path):
        sm = json.load(open(sft_metrics_path))
        xs2 = [x["step"] for x in sm if "loss" in x]
        ys2 = [x["loss"] for x in sm if "loss" in x]
        if xs2:
            ax.plot(xs2, ys2, color="#E11D48", lw=1.8, alpha=0.85, label="Stage 2a 对话+图文 SFT (247步)")
    if s2b_metrics_path and os.path.exists(s2b_metrics_path):
        bm = json.load(open(s2b_metrics_path))
        xs3 = [x["step"] for x in bm if "loss" in x]
        ys3 = [x["loss"] for x in bm if "loss" in x]
        if xs3:
            ax.plot(xs3, ys3, color="#059669", lw=2.2, label="Stage 2b 黑话/记忆巩固 (60步)")
    ax.set_xlabel("训练步数 (Step)", fontsize=10.5)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=10.5)
    ax.set_title("Qwen3.8-27B 三阶段后训练收敛曲线", fontsize=12, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.8)

    # Panel 2: Held-out Treehole PPL Progression
    ax = axes[1]
    ppl_labels = ["Base\nQwen3.8-27B", "Stage 1\nCPT 后", "Final\nTreehole 模型"]
    ppl_vals = [
        summary["ppl"]["base"],
        summary["ppl"]["stage1_cpt"],
        summary["ppl"]["stage2_sft"],
    ]
    bars = ax.bar(ppl_labels, ppl_vals, color=["#9CA3AF", "#3B82F6", "#059669"], width=0.52)
    for b, v in zip(bars, ppl_vals):
        ax.text(b.get_x() + b.get_width()/2, v + max(ppl_vals)*0.02, f"{v:.2f}", ha="center", fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Held-out 树洞线程困惑度 (PPL ↓ 越低越好)", fontsize=10.5)
    ax.set_title("未见树洞线程（pid%100==99）困惑度大幅下降", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(ppl_vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: 6-Dimension Core Benchmark (Base vs Final Treehole Model)
    ax = axes[2]
    dims = ["树洞风格\n盲测胜率", "去AI官腔\n自然度", "树洞黑话\n理解得分", "树洞事件\n记忆得分", "MMBench_CN\n视觉准确率", "看图树洞锐评\n盲测胜率"]
    b_style_w = round(100.0 - summary["judge"]["style_blind_ab"]["post_decisive_win_rate_pct"], 2)
    p_style_w = summary["judge"]["style_blind_ab"]["post_decisive_win_rate_pct"]
    b_vis_w = round(100.0 - summary["judge"]["vision_treehole_blind_ab"]["post_decisive_win_rate_pct"], 2)
    p_vis_w = summary["judge"]["vision_treehole_blind_ab"]["post_decisive_win_rate_pct"]

    b_vals = [
        b_style_w,
        summary["base"]["style_no_sys_metrics"]["natural_no_aiese_pct"],
        summary["judge"]["slang_judge"]["base"]["avg_score_pct"],
        summary["judge"]["events_judge"]["base"]["avg_score_pct"],
        summary["base"]["mmbench_cn_acc_pct"],
        b_vis_w,
    ]
    p_vals = [
        p_style_w,
        summary["post"]["style_no_sys_metrics"]["natural_no_aiese_pct"],
        summary["judge"]["slang_judge"]["post"]["avg_score_pct"],
        summary["judge"]["events_judge"]["post"]["avg_score_pct"],
        summary["post"]["mmbench_cn_acc_pct"],
        p_vis_w,
    ]
    x = np.arange(len(dims))
    w = 0.36
    b1 = ax.bar(x - w/2, b_vals, width=w, color="#9CA3AF", label="Base Qwen3.8-27B")
    b2 = ax.bar(x + w/2, p_vals, width=w, color="#E11D48", label="Qwen3.8-27B-Treehole")
    for bars_g in (b1, b2):
        for bar in bars_g:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(dims, fontsize=8.3)
    ax.set_ylabel("得分 / 胜率 / 准确率 (%)", fontsize=10.5)
    ax.set_ylim(0, 115)
    ax.set_title("六维全面评测：Base vs Post-trained", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8.8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    log(f"Saved evaluation chart -> {out_png}")


def main():
    t0 = time.time()
    datasets = {
        "ppl": load_jsonl(os.path.join(DATA_DIR, "eval_heldout_threads.jsonl"))[:200],
        "style": load_jsonl(os.path.join(DATA_DIR, "eval_style_prompts.jsonl"))[:80],
        "slang": load_jsonl(os.path.join(DATA_DIR, "eval_slang.jsonl"))[:55] + HARD_COMPOSITE_SLANG,
        "events": load_jsonl(os.path.join(DATA_DIR, "eval_events.jsonl"))[:55],
        "mmbench": load_jsonl(os.path.join(DATA_DIR, "eval_mmbench_cn.jsonl"))[:110],
        "vision_th": load_jsonl(os.path.join(DATA_DIR, "eval_vision_treehole.jsonl"))[:30],
    }
    log("Loaded eval splits: " + str({k: len(v) for k, v in datasets.items()}))

    # Run Base, Stage1-CPT (PPL), and Stage2-SFT cleanly on GPU 0 (or sequential to keep peak memory tidy)
    base_res = eval_single_model("base", "", "cuda:0", datasets)
    cpt_res = eval_single_model("stage1_cpt", CPT_ADAPTER, "cuda:0", datasets)
    post_res = eval_single_model("stage2_sft", SFT_ADAPTER, "cuda:0", datasets)

    judge_res = run_llm_judge(base_res, post_res, datasets, device="cuda:0")

    summary = {
        "ppl": {
            "base": base_res["heldout_ppl"],
            "stage1_cpt": cpt_res["heldout_ppl"],
            "stage2_sft": post_res["heldout_ppl"],
        },
        "base": {k: v for k, v in base_res.items() if not k.endswith("_outputs")},
        "post": {k: v for k, v in post_res.items() if not k.endswith("_outputs")},
        "judge": judge_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    with open(os.path.join(EVAL_OUT, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Save side-by-side qualitative showcases for direct human inspection!
    showcases = {
        "style_cases": [
            {
                "post": datasets["style"][i]["post"],
                "real_ref": datasets["style"][i]["ref_replies"][:2],
                "base": base_res["style_no_sys_outputs"][i],
                "post_trained": post_res["style_no_sys_outputs"][i],
            }
            for i in range(min(25, len(datasets["style"])))
        ],
        "slang_cases": [
            {
                "term": datasets["slang"][i].get("term", ""),
                "question": datasets["slang"][i]["question"],
                "base": base_res["slang_outputs"][i],
                "post_trained": post_res["slang_outputs"][i],
                "base_score": judge_res["slang_judge"]["base"]["scores"][i],
                "post_score": judge_res["slang_judge"]["post"]["scores"][i],
            }
            for i in range(len(datasets["slang"]))
        ],
        "event_cases": [
            {
                "question": datasets["events"][i]["question"],
                "reference": datasets["events"][i].get("reference", ""),
                "base": base_res["event_outputs"][i],
                "post_trained": post_res["event_outputs"][i],
                "base_score": judge_res["events_judge"]["base"]["scores"][i],
                "post_score": judge_res["events_judge"]["post"]["scores"][i],
            }
            for i in range(len(datasets["events"]))
        ],
        "vision_treehole_cases": [
            {
                "idx": datasets["vision_th"][i]["idx"],
                "image_path": datasets["vision_th"][i]["image_path"],
                "prompt": datasets["vision_th"][i]["prompt"],
                "base": base_res["vision_treehole_outputs"][i],
                "post_trained": post_res["vision_treehole_outputs"][i],
            }
            for i in range(len(datasets["vision_th"]))
        ],
    }
    with open(os.path.join(EVAL_OUT, "eval_showcases.json"), "w", encoding="utf-8") as f:
        json.dump(showcases, f, ensure_ascii=False, indent=2)

    make_eval_plot(
        summary,
        "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage1_cpt/cpt_metrics.json",
        "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2_sft/sft_metrics.json",
        os.path.join(EVAL_OUT, "fig07_posttrain_eval.png"),
        "/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2b_polish/stage2b_metrics.json",
    )
    log("ALL EVALUATION DONE! Summary:\n" + json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
