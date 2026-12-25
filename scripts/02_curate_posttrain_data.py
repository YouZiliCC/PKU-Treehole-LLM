#!/usr/bin/env python3
"""
Curate high-signal PKU Treehole Post-training Datasets (CPT + SFT + Held-out Eval)
Strict leakage-free split: pid % 100 == 99 is reserved exclusively for evaluation.
"""

import os
import re
import json
import time
import glob
import random
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = os.environ.get("TREEHOLE_DATA_DIR", "/mnt/zhitai/yzl/pku_treehole/data")
MINING_DIR = os.environ.get("TREEHOLE_MINING_OUT", "/mnt/zhitai/yzl/pku_treehole/outputs/mining")
OUT_DIR = os.environ.get("TREEHOLE_POSTTRAIN_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets")
os.makedirs(OUT_DIR, exist_ok=True)

TREEHOLE_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Francis", "Grace", "Hans",
    "Isabella", "Jason", "Kate", "Louis", "Margaret", "Nathan", "Olivia",
    "Paul", "Queen", "Richard", "Susan", "Thomas", "Uma", "Vivian",
    "Winnie", "Xander", "Yasmine", "Zach",
]

SYSTEM_PROMPTS = [
    "",  # Empty system prompt (50% weight handled below) so Treehole style triggers naturally!
    "你是北大树洞里的普通在校同学，说话自然接地气，熟悉北大校园日常、树洞黑话和近年的树洞热梗，回复像真人洞友一样简洁自然，不要端着也不要像AI客服。",
    "你是一名活跃在北大树洞的燕园同学，擅长用真实的树洞口吻和洞友聊天、吐槽、接梗或给实用建议。",
]

SPAM_POST_RE = re.compile(
    r'^(捞+|捞一下|捞一捞|test|测试|popi[♀♂男女！!~～]*|给给popi|bookmark|\d+|[？?。.!！~～]+|已出|蹲+)$',
    re.I
)
LOW_INFO_COMMENT_RE = re.compile(
    r'^(蹲+|同问|\+1|1|6+|？+|\?+|。+|\.+|已出|贵性|贵|分|谢谢[！!~～]*|感谢[！!~～]*|确实|是的|可以|有|我也|捞+|cy|插眼|mark|马克|bd|顶|私|留vx|留wx|ddd)$',
    re.I
)
QUOTE_CID_RE = re.compile(r'"cid"\s*:\s*(\d+)')


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pick_system_prompt(rng: random.Random) -> str:
    # 55% empty system prompt so the model speaks Treehole naturally without needing special prompting
    r = rng.random()
    if r < 0.55:
        return ""
    elif r < 0.85:
        return SYSTEM_PROMPTS[1]
    return SYSTEM_PROMPTS[2]


def is_good_post(text: str) -> bool:
    t = text.strip()
    if len(t) < 12 or len(t) > 1200:
        return False
    if SPAM_POST_RE.match(t):
        return False
    # Avoid pure URL / pure digits / garbage
    if t.startswith("http") and len(t) < 60:
        return False
    return True


def is_good_reply(text: str) -> bool:
    t = text.strip()
    if len(t) < 6 or len(t) > 380:
        return False
    if LOW_INFO_COMMENT_RE.match(t):
        return False
    if t.startswith("http") and len(t) < 50:
        return False
    # Filter obvious bot/spam repetition
    if len(set(t)) <= 2 and len(t) >= 5:
        return False
    return True


def format_cpt_thread(post_row: dict, comments: list, max_comments: int = 28, max_chars: int = 2200) -> str:
    date_s = str(post_row["date"])[:10]
    tag = str(post_row.get("tag_names", "") or "").strip()
    pid = int(post_row["pid"])
    header = f"[北大树洞 #{pid} | {date_s}" + (f" | {tag}]" if tag else "]")
    lines = [header, f"洞主: {post_row['text'].strip()}"]
    total_len = len(header) + len(lines[1])

    # Keep chronological order, prioritize substantive replies and LZ replies
    cid_to_name = {}
    name_idx = 0
    selected = []
    for c in comments:
        txt = c["text"].strip()
        if not txt:
            continue
        # Keep non-trivial comments (allow short punchy comments in threads if >=2 chars)
        if len(txt) < 2:
            continue
        selected.append(c)

    if len(selected) > max_comments:
        # Keep first 12 + evenly/longest sampled middle + last 4
        head = selected[:12]
        tail = selected[-4:]
        mid = selected[12:-4]
        mid_sorted = sorted(mid, key=lambda x: (x["is_lz"], min(len(x["text"]), 120)), reverse=True)
        mid_kept = sorted(mid_sorted[:max_comments - 16], key=lambda x: x["cid"])
        selected = head + mid_kept + tail

    for c in selected:
        cid = c["cid"]
        if c["is_lz"]:
            speaker = "洞主"
        else:
            speaker = TREEHOLE_NAMES[name_idx] if name_idx < len(TREEHOLE_NAMES) else f"洞友{name_idx+1}"
            name_idx += 1
        cid_to_name[cid] = speaker
        pcid = c.get("parent_cid", 0)
        if pcid and pcid in cid_to_name:
            prefix = f"{speaker} (Re {cid_to_name[pcid]})"
        else:
            prefix = speaker
        line = f"{prefix}: {c['text'].strip()}"
        if total_len + len(line) > max_chars:
            break
        lines.append(line)
        total_len += len(line) + 1

    return "\n".join(lines)


def main():
    t0 = time.time()
    rng = random.Random(SEED)

    log("Loading posts.parquet...")
    p_cols = ["pid", "date", "text", "type", "likenum", "reply_api", "comments_stored", "tag_names", "is_god_hole"]
    posts = pq.read_table(os.path.join(DATA_DIR, "export/posts.parquet"), columns=p_cols).to_pandas()
    posts["text"] = posts["text"].fillna("").astype(str)
    posts["tag_names"] = posts["tag_names"].fillna("").astype(str)
    posts["date_str"] = posts["date"].astype(str)
    posts["year"] = posts["date_str"].str.slice(0, 4)

    # Load top cited pids from mining if available
    top_cited_pids = set()
    cit_csv = os.path.join(MINING_DIR, "citation_top150.csv")
    if os.path.exists(cit_csv):
        cdf = pd.read_csv(cit_csv)
        top_cited_pids = set(cdf["pid"].astype(int).tolist())
    burst_pids = set()
    burst_json = os.path.join(MINING_DIR, "monthly_bursts.json")
    if os.path.exists(burst_json):
        for mb in json.load(open(burst_json, encoding="utf-8")):
            if mb.get("top_post"):
                burst_pids.add(int(mb["top_post"]["pid"]))
            for tb in mb.get("top_bursts", []):
                if tb.get("rep_post"):
                    burst_pids.add(int(tb["rep_post"]["pid"]))
    log(f"Loaded mining priority anchors: top_cited={len(top_cited_pids)}, burst_rep={len(burst_pids)}")

    # Split strictly by pid % 100 == 99
    is_eval = (posts["pid"] % 100) == 99
    posts_train = posts[~is_eval].copy()
    posts_eval = posts[is_eval].copy()
    log(f"Split posts: train={len(posts_train):,}, heldout_eval={len(posts_eval):,}")

    # ---------------- Select target PIDs for CPT, SFT, and Eval ----------------
    # 1. CPT target PIDs (train split):
    #    - All good god_holes (~9.5k) + all top_cited/burst (~300)
    #    - High-engagement posts (likenum >= 8 or reply_api >= 16) up to 42,000 balanced across 2024/2025/2026
    good_mask_tr = posts_train["text"].map(is_good_post)
    ptr_good = posts_train[good_mask_tr].copy()
    ptr_good["eng"] = ptr_good["likenum"] * 2.0 + ptr_good["reply_api"]

    cpt_priority = ptr_good[
        (ptr_good["is_god_hole"] == 1) |
        (ptr_good["pid"].isin(top_cited_pids)) |
        (ptr_good["pid"].isin(burst_pids))
    ]
    cpt_high = ptr_good[
        (~ptr_good["pid"].isin(set(cpt_priority["pid"]))) &
        ((ptr_good["likenum"] >= 7) | (ptr_good["reply_api"] >= 14))
    ]
    # Balance cpt_high across 2024/2025/2026 (favor 2025-2026 slightly for fresher slang & events!)
    cpt_high_parts = []
    for yr, quota in [("2024", 12000), ("2025", 16000), ("2026", 18000)]:
        sub = cpt_high[cpt_high["year"] == yr].sort_values("eng", ascending=False)
        if len(sub) > quota:
            # Top 40% by engagement + 60% weighted random from next pool for diversity
            n_top = int(quota * 0.4)
            top_part = sub.head(n_top)
            rem = sub.iloc[n_top:min(len(sub), quota * 4)]
            rand_part = rem.sample(n=min(quota - n_top, len(rem)), random_state=SEED)
            sub = pd.concat([top_part, rand_part])
        cpt_high_parts.append(sub)
    cpt_posts_df = pd.concat([cpt_priority] + cpt_high_parts, ignore_index=True).drop_duplicates("pid")
    cpt_pid_set = set(cpt_posts_df["pid"].astype(np.int64).tolist())
    log(f"Selected CPT threads: {len(cpt_pid_set):,} (priority god/cited/burst={len(cpt_priority):,})")

    # 2. SFT dialogue candidate PIDs (train split):
    #    Posts with >= 3 comments, good text, balanced across years + engagement tiers (80,000 candidate threads -> we'll pick best replies & multi-turn chains!)
    sft_cand_pool = ptr_good[ptr_good["comments_stored"] >= 3]
    sft_parts = []
    for yr, quota in [("2024", 22000), ("2025", 28000), ("2026", 30000)]:
        sub = sft_cand_pool[sft_cand_pool["year"] == yr]
        # Prefer threads with >= 4 replies or likenum >= 3
        sub_rich = sub[(sub["reply_api"] >= 4) | (sub["likenum"] >= 3) | (sub["is_god_hole"] == 1)]
        if len(sub_rich) > quota:
            sub_rich = sub_rich.sample(n=quota, random_state=SEED)
        sft_parts.append(sub_rich)
    sft_cand_df = pd.concat(sft_parts, ignore_index=True).drop_duplicates("pid")
    sft_pid_set = set(sft_cand_df["pid"].astype(np.int64).tolist())

    # 3. Held-out Eval target PIDs (pid % 100 == 99):
    pe_good = posts_eval[posts_eval["text"].map(is_good_post)].copy()
    pe_good["eng"] = pe_good["likenum"] * 2.0 + pe_good["reply_api"]
    eval_threads_df = pe_good[pe_good["comments_stored"] >= 3].sort_values("eng", ascending=False).head(1500)
    eval_pid_set = set(eval_threads_df["pid"].astype(np.int64).tolist())
    log(f"Selected SFT candidate threads: {len(sft_pid_set):,}; Held-out eval threads: {len(eval_pid_set):,}")

    # Union of all PIDs whose comments we need to gather in ONE streaming pass!
    needed_pids = cpt_pid_set | sft_pid_set | eval_pid_set
    log(f"Total unique PIDs to gather comments for: {len(needed_pids):,}")

    # Build fast post lookup dict ONLY for needed PIDs
    all_needed_df = posts[posts["pid"].isin(needed_pids)]
    post_info = {}
    for row in all_needed_df[["pid", "date_str", "text", "likenum", "reply_api", "tag_names", "is_god_hole", "year"]].itertuples(index=False):
        post_info[int(row.pid)] = {
            "pid": int(row.pid),
            "date": row.date_str,
            "text": row.text,
            "likenum": int(row.likenum),
            "reply_api": int(row.reply_api),
            "tag_names": row.tag_names,
            "is_god_hole": int(row.is_god_hole),
            "year": row.year,
        }
    del posts, posts_train, posts_eval, ptr_good, all_needed_df

    # ---------------- Single Streaming Pass over 12.08M Comments ----------------
    log("Streaming comments.parquet once to gather comments for selected threads...")
    pf_c = pq.ParquetFile(os.path.join(DATA_DIR, "export/comments.parquet"))
    thread_comments = defaultdict(list)

    for rg in range(pf_c.num_row_groups):
        tbl = pf_c.read_row_group(rg, columns=["cid", "pid", "text", "is_lz", "quote"])
        pids = tbl["pid"].to_pylist()
        cids = tbl["cid"].to_pylist()
        texts = tbl["text"].to_pylist()
        lzs = tbl["is_lz"].to_pylist()
        quotes = tbl["quote"].to_pylist()
        for i in range(len(pids)):
            pid = int(pids[i])
            if pid not in needed_pids:
                continue
            lst = thread_comments[pid]
            if len(lst) >= 60:  # Cap per-thread memory at 60 comments
                continue
            q = quotes[i] or ""
            pcid = 0
            if len(q) > 4:
                m = QUOTE_CID_RE.search(q)
                if m:
                    pcid = int(m.group(1))
            lst.append({
                "cid": int(cids[i]),
                "text": str(texts[i] or ""),
                "is_lz": int(lzs[i] or 0),
                "parent_cid": pcid,
            })
        if (rg + 1) % 10 == 0 or rg == pf_c.num_row_groups - 1:
            log(f"  gathered row_group {rg+1}/{pf_c.num_row_groups} (active threads={len(thread_comments):,})")

    # Sort each thread's comments chronologically by cid
    for pid in thread_comments:
        thread_comments[pid].sort(key=lambda x: x["cid"])

    # ---------------- Build Stage 1 CPT Dataset ----------------
    log("Building Stage 1 CPT dataset (cpt_train.jsonl)...")
    cpt_records = []
    for pid in cpt_pid_set:
        p = post_info.get(pid)
        if not p:
            continue
        comms = thread_comments.get(pid, [])
        if len(comms) < 2 and p["is_god_hole"] == 0 and len(p["text"]) < 80:
            continue
        doc = format_cpt_thread(p, comms, max_comments=28, max_chars=2200)
        if len(doc) < 60:
            continue
        cpt_records.append({
            "pid": pid,
            "year": p["year"],
            "is_god_hole": p["is_god_hole"],
            "text": doc,
        })
        # Upweight top-cited & god-holes lightly (2x) in CPT so campus events & legendary holes stick strongly
        if p["is_god_hole"] == 1 or pid in top_cited_pids or pid in burst_pids:
            cpt_records.append({
                "pid": pid,
                "year": p["year"],
                "is_god_hole": p["is_god_hole"],
                "text": doc,
            })
    rng.shuffle(cpt_records)
    cpt_path = os.path.join(OUT_DIR, "cpt_train.jsonl")
    with open(cpt_path, "w", encoding="utf-8") as f:
        for r in cpt_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cpt_chars = sum(len(r["text"]) for r in cpt_records)
    log(f"Saved CPT train: {len(cpt_records):,} docs (~{cpt_chars/1e6:.2f}M chars) -> {cpt_path}")

    # ---------------- Build Held-out Eval Threads & Style Prompts ----------------
    log("Building held-out evaluation sets (PPL + Style prompts)...")
    eval_ppl_recs = []
    eval_style_recs = []
    for pid in sorted(eval_pid_set):
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or len(comms) < 3:
            continue
        doc = format_cpt_thread(p, comms, max_comments=25, max_chars=2000)
        if len(doc) >= 80:
            eval_ppl_recs.append({"pid": pid, "year": p["year"], "text": doc})
        # Collect good held-out post -> reference replies for style eval
        good_cs = [c["text"].strip() for c in comms if c["is_lz"] == 0 and is_good_reply(c["text"]) and 12 <= len(c["text"].strip()) <= 180]
        if len(good_cs) >= 2 and 20 <= len(p["text"].strip()) <= 260:
            eval_style_recs.append({
                "pid": pid,
                "date": p["date"][:10],
                "tag": p["tag_names"],
                "post": p["text"].strip(),
                "ref_replies": good_cs[:5],
            })

    rng.shuffle(eval_ppl_recs)
    eval_ppl_recs = eval_ppl_recs[:800]
    with open(os.path.join(OUT_DIR, "eval_heldout_threads.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_ppl_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rng.shuffle(eval_style_recs)
    eval_style_recs = eval_style_recs[:150]
    with open(os.path.join(OUT_DIR, "eval_style_prompts.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_style_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Saved held-out eval: PPL threads={len(eval_ppl_recs)}, style prompts={len(eval_style_recs)}")

    # ---------------- Build Stage 2 Real Treehole SFT Dataset ----------------
    log("Building Stage 2 Real Treehole SFT (single-turn, multi-turn quote chains, post-writing)...")

    # Pragmatic categorizer for balanced sampling of replies
    PAT_COMFORT = re.compile(r'(patpat|抱抱|摸摸|加油|辛苦了|心疼|没事|会好的|慢慢来|祝好|popi|贴贴)', re.I)
    PAT_BANTER = re.compile(r'(点了|确实|笑死|xswl|绷不住|真实|典|草|哈哈|🤣|😂|😭|救命|绝了|离谱|逆天|牛逼|nb|卧槽|woc)', re.I)
    PAT_LOVE = re.compile(r'(快跑|快分|分手|别回头|锁死|尊重祝福|npy|恋爱脑|情绪价值|谈恋爱)', re.I)
    PAT_ADVICE = re.compile(r'(建议|推荐|其实|选课|给分|老师|绩点|保研|考研|实习|秋招|春招|导师|论文|面试|课程|往年题|教务|食堂|农园|家园|理教|邱德拔|百讲)')

    single_buckets = defaultdict(list)
    multiturn_sft = []
    post_write_sft = []

    for pid in sft_pid_set:
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or not comms:
            continue
        post_text = p["text"].strip()
        if len(post_text) > 500:
            continue

        # A. Extract authentic multi-turn quote chains (Post -> Non-LZ -> LZ -> Non-LZ)
        cid_map = {c["cid"]: c for c in comms}
        # Find LZ comments quoting a non-LZ comment, then another non-LZ comment quoting that LZ comment
        lz_reply_to_other = {}
        for c in comms:
            if c["is_lz"] == 1 and c["parent_cid"] in cid_map:
                parent = cid_map[c["parent_cid"]]
                if parent["is_lz"] == 0 and is_good_reply(parent["text"]) and len(c["text"].strip()) >= 5:
                    lz_reply_to_other[c["cid"]] = (parent, c)

        chain_built = False
        for c in comms:
            if c["is_lz"] == 0 and c["parent_cid"] in lz_reply_to_other and is_good_reply(c["text"]):
                c1, lz1 = lz_reply_to_other[c["parent_cid"]]
                msgs = []
                sp = pick_system_prompt(rng)
                if sp:
                    msgs.append({"role": "system", "content": sp})
                msgs.append({"role": "user", "content": post_text})
                msgs.append({"role": "assistant", "content": c1["text"].strip()})
                msgs.append({"role": "user", "content": lz1["text"].strip()})
                msgs.append({"role": "assistant", "content": c["text"].strip()})
                # Optionally extend 1 more turn if LZ replies again and another non-LZ answers
                multiturn_sft.append({"source": "treehole_multiturn", "pid": pid, "messages": msgs})
                chain_built = True
                break

        # Also extract 2-turn where model plays LZ responding to commenter! (gives great Treehole voice diversity)
        if not chain_built and lz_reply_to_other and len(multiturn_sft) < 12000:
            c1, lz1 = next(iter(lz_reply_to_other.values()))
            if 10 <= len(lz1["text"].strip()) <= 220 and is_good_reply(lz1["text"]):
                msgs = []
                sp = pick_system_prompt(rng)
                if sp:
                    msgs.append({"role": "system", "content": sp})
                msgs.append({"role": "user", "content": f"【原帖】{post_text}\n\n【洞友回复】{c1['text'].strip()}\n\n如果你是洞主，怎么接着回？"})
                msgs.append({"role": "assistant", "content": lz1["text"].strip()})
                multiturn_sft.append({"source": "treehole_lz_followup", "pid": pid, "messages": msgs})

        # B. Single-turn Post -> High-quality Treehole Reply
        good_non_lz = [c for c in comms if c["is_lz"] == 0 and is_good_reply(c["text"])]
        if good_non_lz:
            # Prefer natural medium-length replies (10..200 chars), pick 1 best reply per thread to maximize topic diversity
            good_non_lz.sort(key=lambda x: (1 if 12 <= len(x["text"].strip()) <= 160 else 0, len(x["text"].strip())), reverse=True)
            chosen = good_non_lz[0]["text"].strip()
            if PAT_COMFORT.search(chosen):
                b = "comfort"
            elif PAT_LOVE.search(chosen):
                b = "love"
            elif PAT_ADVICE.search(chosen) and len(chosen) >= 25:
                b = "advice"
            elif PAT_BANTER.search(chosen):
                b = "banter"
            else:
                b = "general"

            msgs = []
            sp = pick_system_prompt(rng)
            if sp:
                msgs.append({"role": "system", "content": sp})
            msgs.append({"role": "user", "content": post_text})
            msgs.append({"role": "assistant", "content": chosen})
            single_buckets[b].append({"source": f"treehole_reply_{b}", "pid": pid, "messages": msgs})

        # C. Tagged post writing (User asks to draft a Treehole post in a given board/topic)
        tag = p["tag_names"].strip()
        if tag and p["likenum"] >= 5 and 25 <= len(post_text) <= 260 and len(post_write_sft) < 3500:
            first_tag = tag.split(",")[0].split(";")[0].strip()
            prompts = [
                f"模仿北大树洞「{first_tag}」板块的画风，随手写一条真实的树洞帖子。",
                f"帮我写一条北大树洞帖子，标签是 #{first_tag}，口吻要自然像北大学生。",
            ]
            msgs = []
            sp = pick_system_prompt(rng)
            if sp:
                msgs.append({"role": "system", "content": sp})
            msgs.append({"role": "user", "content": rng.choice(prompts)})
            msgs.append({"role": "assistant", "content": post_text})
            post_write_sft.append({"source": "treehole_post_write", "pid": pid, "messages": msgs})

    log("Single-turn buckets available: " + str({k: len(v) for k, v in single_buckets.items()}))
    log(f"Multi-turn available: {len(multiturn_sft):,}; Post-write available: {len(post_write_sft):,}")

    # Balanced sampling across single-turn pragmatic styles (total ~24,000 single-turn + 8,000 multi-turn + 2,000 post-write = 34,000 pure Treehole!)
    quotas = {"comfort": 4200, "banter": 6000, "advice": 6500, "love": 2800, "general": 5500}
    sft_treehole = []
    for k, q in quotas.items():
        lst = single_buckets[k]
        rng.shuffle(lst)
        sft_treehole.extend(lst[:q])

    rng.shuffle(multiturn_sft)
    sft_treehole.extend(multiturn_sft[:8500])

    rng.shuffle(post_write_sft)
    sft_treehole.extend(post_write_sft[:2000])

    # ---------------- General Chinese Replay from COIG-CQIA (~3,000 samples) ----------------
    log("Sampling 3,000 Chinese general replay examples from COIG-CQIA...")
    coig_dir = os.path.join(DATA_DIR, "coig_cqia")
    coig_samples = []
    preferred_subsets = ["douban", "xhs", "ruozhiba", "wiki", "coig_pc", "wikihow", "segmentfault"]
    for sub in preferred_subsets:
        files = glob.glob(os.path.join(coig_dir, sub, "*.jsonl"))
        sub_recs = []
        for fp in files:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    inst = str(obj.get("instruction", "") or "").strip()
                    inp = str(obj.get("input", "") or "").strip()
                    out = str(obj.get("output", "") or "").strip()
                    if not inst or not out or len(out) > 1000 or len(inst) > 600:
                        continue
                    user_txt = f"{inst}\n{inp}".strip() if inp else inst
                    sub_recs.append({
                        "source": f"coig_{sub}",
                        "messages": [
                            {"role": "user", "content": user_txt},
                            {"role": "assistant", "content": out},
                        ],
                    })
        rng.shuffle(sub_recs)
        coig_samples.extend(sub_recs[:500])
    rng.shuffle(coig_samples)
    coig_samples = coig_samples[:3000]
    log(f"Loaded COIG-CQIA replay samples: {len(coig_samples):,}")

    # ---------------- Save Base SFT + Split MMBench_CN cleanly ----------------
    base_sft = sft_treehole + coig_samples
    rng.shuffle(base_sft)
    base_sft_path = os.path.join(OUT_DIR, "sft_base_text.jsonl")
    with open(base_sft_path, "w", encoding="utf-8") as f:
        for r in base_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save curation stats
    src_cnt = Counter(r["source"] for r in base_sft)
    stats = {
        "cpt_docs": len(cpt_records),
        "cpt_chars": cpt_chars,
        "sft_base_text_total": len(base_sft),
        "sft_base_by_source": dict(src_cnt),
        "eval_ppl_threads": len(eval_ppl_recs),
        "eval_style_prompts": len(eval_style_recs),
    }
    with open(os.path.join(OUT_DIR, "curation_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    log(f"ALL BASE CURATION DONE in {time.time()-t0:.1f}s! Stats: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
