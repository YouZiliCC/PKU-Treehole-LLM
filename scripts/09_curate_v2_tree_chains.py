#!/usr/bin/env python3
"""
v2 Tree-Structured Data Curation for Qwen3.8-27B-Treehole-v2
Reconstructs true Reply Trees (quote.cid + quote.name_tag recovery + Re-prefix fallback)
from 2.63M posts + 12.08M comments instead of flat chronological soup.

Produces strictly leak-free (pid % 100 == 99 held out) datasets:
  1) cpt_v2_dfs_train.jsonl          - DFS subtree-grouped threads (no cross-branch interleaving)
  2) eval_v2_heldout_dfs.jsonl       - Held-out DFS threads for PPL evaluation
  3) sft_v2_train.jsonl              - 6-family balanced Tree-Chain + Punctuation-Calibrated SFT:
       A. Pure 1st-floor direct reactions (depth=1)
       B1. Pure root-to-leaf 2-party chains (洞主 <-> 洞友, role=洞友)
       B2. Explicit OP replies (role=洞主, isolated so OP voice never leaks into bystanders)
       C. Pure 3-party bystander-to-bystander chains (is_lz=0 quoting is_lz=0, incl. hard dz-cheer traps)
       D. In-thread sibling diversity (seen 2-4 sibling replies -> fresh non-repetitive angle)
       E. Punctuation-naturalized slang/events + open-ended slang intro guides
       F. Multimodal MMBench_CN replay + punctuation-naturalized 看图锐评 + COIG anti-forgetting
  4) eval_v2_role_boundary.jsonl     - 60 held-out 3-party role-boundary stress tests (incl. #8840573-style traps)
  5) eval_v2_diversity_posts.jsonl   - 30 held-out posts for 5-bot in-thread diversity & punctuation eval
"""

import os
import re
import sys
import json
import time
import difflib
import random
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 202602
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = os.environ.get("TREEHOLE_DATA_DIR", "/mnt/zhitai/yzl/pku_treehole/data")
MINING_DIR = os.environ.get("TREEHOLE_MINING_OUT", "/mnt/zhitai/yzl/pku_treehole/outputs/mining")
V1_DATA_DIR = os.environ.get("TREEHOLE_V1_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets")
OUT_DIR = os.environ.get("TREEHOLE_V2_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets_v2")
os.makedirs(OUT_DIR, exist_ok=True)

FIRST_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Francis", "Grace", "Hans",
    "Isabella", "Jason", "Kate", "Louis", "Margaret", "Nathan", "Olivia",
    "Paul", "Queen", "Richard", "Susan", "Thomas", "Uma", "Vivian",
    "Winnie", "Xander", "Yasmine", "Zach",
]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def idx_to_name(idx: int) -> str:
    if idx < 26:
        return FIRST_NAMES[idx]
    t = idx - 26
    if t < 676:
        return f"{LETTERS[t // 26]}{LETTERS[t % 26]}"
    return f"you win {t - 675}"


# Casual, zero-period persona system prompts (matching real PKU Treehole register)
CASUAL_BYSTANDER_SYS = [
    "",
    "你是北大树洞里的普通同学，说话自然简短",
    "你是活跃在北大树洞的燕园同学，聊天接地气随性",
    "你是北大树洞里的路人洞友，说话口语化不端着",
    "你是北大树洞里的在校同学，习惯随口回帖接梗",
]

BYSTANDER_THREE_PARTY_SYS = [
    "你是北大树洞里的路人洞友（不是洞主），说话自然简短",
    "你是围观吃瓜的北大路人洞友（注意你不是洞主），顺着楼里聊一句",
    "你是北大树洞里的普通路人同学（非洞主），说话随性口语化",
]

OP_ROLE_SYS = [
    "你是这个北大树洞的洞主本人，说话自然真实",
    "你是当前帖子的洞主，直接用真实北大学生口吻回洞友",
]

SPAM_POST_RE = re.compile(
    r"^(捞+|捞一下|捞一捞|test|测试|popi[♀♂男女！!~～]*|给给popi|bookmark|\d+|[？?。.!！~～]+|已出|蹲+)$",
    re.I,
)
LOW_INFO_COMMENT_RE = re.compile(
    r"^(蹲+|同问|\+1|1|6+|？+|\?+|。+|\.+|已出|贵性|贵|分|谢谢[！!~～]*|感谢[！!~～]*|确实|是的|可以|有|我也|捞+|cy|插眼|mark|马克|bd|顶|私|留vx|留wx|ddd)$",
    re.I,
)
RE_PREFIX_RE = re.compile(
    r"^\s*(?:Re\s+|回复\s*)(洞主|[A-Z][a-z]{2,9}|[A-Z]{2}|[A-Z]君)\s*[:：,\s]+(.+)$",
    re.S,
)
DIRECT_TO_LZ_RE = re.compile(
    r"(dz|洞主|加油|patpat|抱抱|拍拍|摸摸|辛苦[啦了]|祝[你您]?.*好|别哭|慢慢来|没事的|会好的|心疼)",
    re.I,
)
LZ_IMPERSONATION_RE = re.compile(
    r"(谢谢[A-Za-z一-龥]{0,4}(?:君|哥|姐|宝|uu)?|感谢[A-Za-z一-龥]{0,4}|谢谢鼓励|谢谢安慰|会努力的|我会加油|我就是dz|我就是洞主|我是dz|我是洞主)",
    re.I,
)
QUOTE_CID_RE = re.compile(r'"cid"\s*:\s*(\d+)')
QUOTE_NAME_RE = re.compile(r'"name_tag"\s*:\s*"([^"]+)"')

# Pragmatic regexes for balanced 1st-floor sampling
PAT_COMFORT = re.compile(r"(patpat|抱抱|摸摸|加油|辛苦了|心疼|没事|会好的|慢慢来|祝好|贴贴)", re.I)
PAT_BANTER = re.compile(r"(点了|确实|笑死|xswl|绷不住|真实|典|草|哈哈|🤣|😂|😭|救命|绝了|离谱|逆天|牛逼|nb|卧槽|woc|（）|\(\))", re.I)
PAT_LOVE = re.compile(r"(快跑|快分|分手|别回头|锁死|尊重祝福|npy|恋爱脑|情绪价值|谈恋爱|暧昧|下头)", re.I)
PAT_ADVICE = re.compile(r"(建议|推荐|其实|选课|给分|老师|绩点|保研|考研|实习|秋招|春招|导师|论文|面试|课程|往年题|教务|食堂|农园|家园|理教|邱德拔|百讲)")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def naturalize_punctuation(text: str, rng: random.Random, target_period_prob: float = 0.06) -> str:
    """Align synthetic/rewritten text punctuation with real PKU Treehole (~5% trailing '。', ~10% space pause)."""
    t = (text or "").strip()
    if not t:
        return t
    # Soften trailing single '。'
    if t.endswith("。") and not t.endswith("。。"):
        if rng.random() > target_period_prob:
            t = t[:-1].rstrip()
    # For short casual utterances (<=90 chars), soften stiff mid-sentence '。' into comma or space
    if "。" in t and len(t) <= 95 and not re.search(r"[1-9]\.", t):
        if rng.random() < 0.72:
            sep = " " if rng.random() < 0.45 else "，"
            t = re.sub(r"。(?=[\u4e00-\u9fffA-Za-z0-9])", sep, t)
    return t.strip()


def is_good_post(text: str) -> bool:
    t = text.strip()
    if len(t) < 10 or len(t) > 1000:
        return False
    if SPAM_POST_RE.match(t):
        return False
    if t.startswith("http") and len(t) < 60:
        return False
    return True


def is_good_reply(text: str, min_len: int = 5, max_len: int = 260) -> bool:
    t = text.strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    if LOW_INFO_COMMENT_RE.match(t):
        return False
    if t.startswith("http") and len(t) < 50:
        return False
    if len(set(t)) <= 2 and len(t) >= 5:
        return False
    return True


def strip_manual_re_prefix(text: str) -> str:
    m = RE_PREFIX_RE.match(text)
    if m and len(m.group(2).strip()) >= 3:
        return m.group(2).strip()
    return text.strip()


def build_reply_tree(comms: list):
    """
    Reconstruct true Reply Tree & recover real speaker name_tag from quote JSONs.
    Returns:
      nodes: dict[cid -> comment_dict with recovered 'speaker', 'parent_cid', 'children']
      roots: list[cid] (direct children of OP post)
    """
    if not comms:
        return {}, []

    comms_sorted = sorted(comms, key=lambda x: x["cid"])
    nodes = {}
    recovered_names = {}  # cid -> real name_tag recovered from children's quote JSON!

    for c in comms_sorted:
        cid = c["cid"]
        pcid = c.get("parent_cid", 0)
        qname = c.get("quote_name_tag", "")
        if pcid and qname:
            recovered_names[pcid] = qname

    # Assign speaker names faithfully:
    # 1) is_lz == 1 -> always '洞主'
    # 2) cid in recovered_names -> exact real name_tag from PKU Treehole!
    # 3) leaf non-lz: if quoting LZ who quoted X, keep X for natural 2-party continuity, else assign next unused letter
    used_names = set(recovered_names.values())
    next_idx = 0

    def alloc_unused():
        nonlocal next_idx
        while True:
            cand = idx_to_name(next_idx)
            next_idx += 1
            if cand not in used_names:
                used_names.add(cand)
                return cand

    # Track last cid per speaker name for fallback Re-prefix resolution
    last_cid_by_name = {}
    roots = []

    for c in comms_sorted:
        cid = c["cid"]
        pcid = c.get("parent_cid", 0)
        txt = c["text"].strip()

        # Fallback parent resolution via "Re Alice: ..." text prefix when quote JSON is absent
        if not pcid:
            m = RE_PREFIX_RE.match(txt)
            if m:
                ref = m.group(1)
                if ref.endswith("君") and len(ref) == 2:
                    # e.g. A君 -> Alice
                    letter_idx = ord(ref[0]) - ord("A")
                    if 0 <= letter_idx < 26:
                        ref = FIRST_NAMES[letter_idx]
                if ref in last_cid_by_name:
                    pcid = last_cid_by_name[ref]

        if pcid and pcid not in nodes:
            pcid = 0

        # Resolve speaker
        if c["is_lz"] == 1:
            speaker = "洞主"
            speaker_exact = True
        elif cid in recovered_names:
            speaker = recovered_names[cid]
            speaker_exact = True
        else:
            # Check if this leaf is replying to LZ who was replying to a specific commenter
            inferred = None
            if pcid and nodes[pcid]["is_lz"] == 1:
                gp = nodes[pcid]["parent_cid"]
                if gp and gp in nodes and nodes[gp]["is_lz"] == 0:
                    inferred = nodes[gp]["speaker"]
            speaker = inferred if inferred else alloc_unused()
            speaker_exact = False

        node = {
            "cid": cid,
            "text": txt,
            "clean_text": strip_manual_re_prefix(txt),
            "is_lz": c["is_lz"],
            "parent_cid": pcid,
            "speaker": speaker,
            "speaker_exact": speaker_exact,
            "children": [],
        }
        nodes[cid] = node
        last_cid_by_name[speaker] = cid

        if pcid:
            nodes[pcid]["children"].append(cid)
        else:
            roots.append(cid)

    return nodes, roots


def format_dfs_cpt_thread(post_row: dict, nodes: dict, roots: list, max_chars: int = 2400) -> str:
    """
    Serialize a thread by DFS conversation branches (NO chronological soup!).
    Prioritizes multi-turn quote branches first, separated cleanly by blank lines.
    """
    date_s = str(post_row["date"])[:10]
    tag = str(post_row.get("tag_names", "") or "").strip()
    pid = int(post_row["pid"])
    header = f"[北大树洞 #{pid} | {date_s}" + (f" | {tag}]" if tag else "]")
    blocks = [f"{header}\n洞主: {post_row['text'].strip()}"]
    total_len = len(blocks[0])

    def subtree_size(cid):
        return 1 + sum(subtree_size(ch) for ch in nodes[cid]["children"])

    # Sort root branches: multi-turn branches first, then substantive standalone comments
    ordered_roots = sorted(
        roots,
        key=lambda r: (subtree_size(r) > 1, min(subtree_size(r), 8), len(nodes[r]["text"]) >= 8),
        reverse=True,
    )

    for r in ordered_roots:
        branch_lines = []

        def dfs(cid, depth):
            if len(branch_lines) >= 12 or depth > 10:
                return
            nd = nodes[cid]
            txt = nd["clean_text"] if nd["parent_cid"] else nd["text"]
            if len(txt) < 2:
                return
            if nd["parent_cid"]:
                p_sp = nodes[nd["parent_cid"]]["speaker"]
                branch_lines.append(f"{nd['speaker']} (Re {p_sp}): {txt}")
            else:
                branch_lines.append(f"{nd['speaker']}: {txt}")
            for ch in nd["children"][:4]:
                dfs(ch, depth + 1)

        dfs(r, 0)
        if not branch_lines:
            continue
        blk = "\n".join(branch_lines)
        if total_len + len(blk) + 2 > max_chars:
            if len(blocks) == 1:
                blocks.append(blk[: max(100, max_chars - total_len)])
            break
        blocks.append(blk)
        total_len += len(blk) + 2

    return "\n\n".join(blocks)


def extract_root_to_leaf_chains(nodes: dict, roots: list, min_depth: int = 2, max_depth: int = 6):
    """Extract pure root-to-leaf reply chains [node_1, node_2, ..., node_k] with zero cross-branch noise."""
    chains = []

    def dfs(cid, path):
        nd = nodes[cid]
        cur = path + [nd]
        if not nd["children"] or len(cur) >= max_depth:
            if len(cur) >= min_depth:
                chains.append(cur)
            return
        # Follow up to 2 branches per node to avoid combinatorial explosion
        for ch in nd["children"][:2]:
            dfs(ch, cur)

    for r in roots:
        if nodes[r]["children"]:
            dfs(r, [])
    return chains


def build_v2_slang_and_event_sft(rng: random.Random):
    """
    Rebuild slang + campus event + open-ended slang intro SFT with NATURALIZED casual punctuation
    (fixing the 95%~99.3% trailing-'。' pollution from v1!).
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from importlib import import_module
    p_mod = import_module("05b_consolidate_slang_memory")
    ATOMIC_SLANG_FACTS = p_mod.ATOMIC_SLANG_FACTS

    rows = []

    # 1. Atomic slang facts (3 phrasings per term, naturalized punctuation!)
    tpls = [
        "请问北大树洞里说的「{term}」是啥意思呀",
        "刚刷树洞老看到「{term}」，求科普啥意思",
        "bdjw 树洞里的「{term}」指啥",
        "「{term}」在北大树洞里是什么意思啊",
        "老登救救小登，「{term}」啥梗",
    ]
    for term, raw_ans in ATOMIC_SLANG_FACTS:
        for tpl in rng.sample(tpls, 3):
            ans = naturalize_punctuation(raw_ans, rng, target_period_prob=0.08)
            sp = "" if rng.random() < 0.65 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
            msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                {"role": "user", "content": tpl.format(term=term)},
                {"role": "assistant", "content": ans},
            ]
            rows.append({"source": "v2_atomic_slang", "messages": msgs})

    # 2. Multi-term combo slang QAs (naturalized)
    for _ in range(160):
        picked = rng.sample(ATOMIC_SLANG_FACTS, 3)
        t_str = "、".join([p[0] for p in picked])
        q = rng.choice([
            f"树洞里经常看到的 {t_str} 分别啥意思",
            f"洞友帮忙科普下 {t_str} 这几个词",
            f"刚来燕园刷树洞，{t_str} 都是啥梗呀",
        ])
        parts = [f"{p[0]}是{naturalize_punctuation(p[1], rng, 0.0)}" for p in picked]
        a = "，".join(parts)
        sp = "" if rng.random() < 0.65 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rows.append({"source": "v2_combo_slang", "messages": msgs})

    # 3. Open-ended "求树洞黑话介绍" guides (directly fixing #8840571!)
    open_prompts = [
        "求树洞黑话介绍",
        "新生刚上树洞，求一份高频树洞黑话科普",
        "北大树洞都有哪些常见黑话呀，老登带带",
        "求科普一下树洞常用缩写和黑话，看不懂评论区了",
        "树洞黑话大全谁能简单讲几个最常用的",
        "刚来北大刷树洞完全看不懂缩写，求科普黑话",
        "求树洞黑话入门指南",
        "树洞黑话都有啥啊，求老登科普几个高频的",
    ]
    open_answers = [
        "先记几个最高频的：dz是洞主 cz是层主 popi是匿名提问交友洞 贵性是问性别 gzy高重颜 刘浩/lh是留号 刘明/lm是留名 cy是插眼蹲后续 ⛵是反串 🎣是钓鱼 qy是青研管理员 nhml你号没了 test是测小黑屋 1/10是假装举报 院系里yp元培 xk信科 gsm光华 jy经院 wy物院 rw软微 yxb医学部 完整版直接搜神洞#6470462",
        "刚入坑记住这些基本够用了：dz洞主 cz层主 popi匿名问答箱 贵性问性别 cy蹲后续 ⛵反串 🎣钓鱼 分就是劝分手 patpat拍拍安慰 pf既能指记Pass/Fail也能指破防 彩虹是100分特效 kml是理教康美乐健身房 qdb邱德拔 偷火锅是家园四楼渝火锅 建议去翻#6470462黑话手册超全",
        "树洞黑话大致分几类哈哈 互动类：dz洞主 popi提问箱 贵性问性别 刘浩留号 刘明留名 cy插眼 ⛵反串 🎣钓鱼；管理类：qy青研 nhml你号没了 test测小黑屋 1/10举报；校园类：kml理教健身房 偷火锅家园四楼 土豆网校园网 燕园毁发；院系类：yp元培 xk信科 sms数院 gsm光华 yxb北医，想看全集搜#6470462就行",
        "来给小登速通一下常用黑话：dz洞主 cz层主 popi匿名问答交友 贵性问男女 gzy高重颜 lh留号 lm留名 cy插眼蹲后续 点了=很赞同 patpat=安慰 ⛵反串 🎣钓鱼 qy青研 nhml你号没了 pf记P/F或者破防 出彩虹=满分100 偷火锅=家园四楼渝火锅 善用搜索#6470462里面有老登整理的百科版",
    ]
    for _ in range(36):
        q = rng.choice(open_prompts)
        a = rng.choice(open_answers)
        sp = "" if rng.random() < 0.6 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rows.append({"source": "v2_open_slang_guide", "messages": msgs})

    # 4. Load v1 verified enriched events & slang, stripping stiff trailing '。'
    for fname, src_tag, repeat in [
        ("sft_enriched_events.jsonl", "v2_enriched_events", 2),
        ("sft_enriched_slang.jsonl", "v2_enriched_slang", 2),
    ]:
        fp = os.path.join(V1_DATA_DIR, fname)
        if not os.path.exists(fp):
            continue
        raw_items = [json.loads(l) for l in open(fp, "r", encoding="utf-8") if l.strip()]
        for _ in range(repeat):
            for it in raw_items:
                msgs = []
                for m in it["messages"]:
                    if m["role"] == "system":
                        if rng.random() < 0.45:
                            msgs.append({"role": "system", "content": rng.choice(CASUAL_BYSTANDER_SYS[1:])})
                    elif m["role"] == "assistant":
                        msgs.append({"role": "assistant", "content": naturalize_punctuation(m["content"], rng, 0.08)})
                    else:
                        msgs.append(m)
                rows.append({"source": src_tag, "messages": msgs})

    return rows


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

    # Load mining anchors
    top_cited_pids = set()
    cit_csv = os.path.join(MINING_DIR, "citation_top150.csv")
    if os.path.exists(cit_csv):
        top_cited_pids = set(pd.read_csv(cit_csv)["pid"].astype(int).tolist())
    burst_pids = set()
    burst_json = os.path.join(MINING_DIR, "monthly_bursts.json")
    if os.path.exists(burst_json):
        for mb in json.load(open(burst_json, encoding="utf-8")):
            if mb.get("top_post"):
                burst_pids.add(int(mb["top_post"]["pid"]))
            for tb in mb.get("top_bursts", []):
                if tb.get("rep_post"):
                    burst_pids.add(int(tb["rep_post"]["pid"]))

    is_eval = (posts["pid"] % 100) == 99
    posts_train = posts[~is_eval].copy()
    posts_eval = posts[is_eval].copy()
    log(f"Posts loaded: train={len(posts_train):,}, heldout_eval={len(posts_eval):,}")

    # ---------------- Select Target PIDs ----------------
    # CPT: all god-holes + top-cited + burst + rich multi-reply threads across 2024-2026
    ptr_good = posts_train[posts_train["text"].map(is_good_post)]
    god_pids = set(ptr_good[ptr_good["is_god_hole"] == 1]["pid"].tolist())
    anchor_pids = (top_cited_pids | burst_pids) & set(posts_train["pid"].tolist())
    viral_df = ptr_good[ptr_good["comments_stored"] >= 15]
    viral_pids = set(viral_df.sample(min(10000, len(viral_df)), random_state=SEED)["pid"].tolist())
    cpt_pid_set = god_pids | anchor_pids | viral_pids

    # SFT pool: threads with >= 4 stored comments (needed to extract true multi-turn quote chains & bystander trees!)
    rich_df = ptr_good[(ptr_good["comments_stored"] >= 4) & (ptr_good["text"].str.len() <= 450)]
    sft_pid_set = set(rich_df.sample(min(90000, len(rich_df)), random_state=SEED + 1)["pid"].tolist()) | (god_pids & set(rich_df["pid"].tolist()))

    # Held-out eval pool (strictly pid % 100 == 99)
    ev_rich = posts_eval[(posts_eval["comments_stored"] >= 4) & (posts_eval["text"].map(is_good_post))]
    eval_pid_set = set(ev_rich.sample(min(3000, len(ev_rich)), random_state=SEED + 2)["pid"].tolist())

    needed_pids = cpt_pid_set | sft_pid_set | eval_pid_set
    log(f"Selected PIDs: cpt={len(cpt_pid_set):,}, sft_pool={len(sft_pid_set):,}, eval_pool={len(eval_pid_set):,}, union={len(needed_pids):,}")

    # Cache post metadata
    all_needed_df = posts[posts["pid"].isin(needed_pids)]
    post_info = {}
    for row in all_needed_df.itertuples(index=False):
        post_info[int(row.pid)] = {
            "pid": int(row.pid),
            "date": str(row.date),
            "year": str(row.year),
            "text": str(row.text),
            "tag_names": str(row.tag_names),
            "is_god_hole": int(row.is_god_hole),
            "comments_stored": int(row.comments_stored),
        }
    del posts, posts_train, posts_eval, ptr_good, rich_df, ev_rich, all_needed_df

    # ---------------- Single Streaming Pass over 12.08M Comments (Extracting quote.cid + quote.name_tag!) ----------------
    log("Streaming 12.08M comments to recover quote.cid & quote.name_tag...")
    pf_c = pq.ParquetFile(os.path.join(DATA_DIR, "export/comments.parquet"))
    thread_comments = defaultdict(list)
    total_quotes_recovered = 0
    total_nametags_recovered = 0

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
            if len(lst) >= 80:
                continue
            q = quotes[i] or ""
            pcid = 0
            qname = ""
            if len(q) > 4 and q[0] == "{":
                m = QUOTE_CID_RE.search(q)
                if m:
                    pcid = int(m.group(1))
                    total_quotes_recovered += 1
                mn = QUOTE_NAME_RE.search(q)
                if mn:
                    qname = mn.group(1)
                    total_nametags_recovered += 1
            lst.append({
                "cid": int(cids[i]),
                "text": str(texts[i] or ""),
                "is_lz": int(lzs[i] or 0),
                "parent_cid": pcid,
                "quote_name_tag": qname,
            })
        if (rg + 1) % 10 == 0 or rg == pf_c.num_row_groups - 1:
            log(f"  row_group {rg+1}/{pf_c.num_row_groups} | threads={len(thread_comments):,} | quotes={total_quotes_recovered:,} | name_tags={total_nametags_recovered:,}")

    # ---------------- 1. Build Stage 1 DFS Subtree-Grouped CPT ----------------
    log("Building Stage 1 DFS Subtree-Grouped CPT (cpt_v2_dfs_train.jsonl)...")
    cpt_records = []
    for pid in cpt_pid_set:
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or (len(comms) < 2 and p["is_god_hole"] == 0):
            continue
        nodes, roots = build_reply_tree(comms)
        doc = format_dfs_cpt_thread(p, nodes, roots, max_chars=2400)
        if len(doc) < 70:
            continue
        rec = {"pid": pid, "year": p["year"], "is_god_hole": p["is_god_hole"], "text": doc}
        cpt_records.append(rec)
        if p["is_god_hole"] == 1 or pid in top_cited_pids or pid in burst_pids:
            cpt_records.append(rec)

    rng.shuffle(cpt_records)
    cpt_path = os.path.join(OUT_DIR, "cpt_v2_dfs_train.jsonl")
    with open(cpt_path, "w", encoding="utf-8") as f:
        for r in cpt_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Saved CPT v2 DFS: {len(cpt_records):,} docs (~{sum(len(r['text']) for r in cpt_records)/1e6:.2f}M chars) -> {cpt_path}")

    # ---------------- 2. Build Held-out Eval Sets (DFS PPL + Role-Boundary + Diversity) ----------------
    log("Building v2 held-out evaluation benchmarks (pid % 100 == 99)...")
    eval_dfs_recs = []
    eval_role_hard = []
    eval_role_general = []
    eval_div_posts = []

    for pid in sorted(eval_pid_set):
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or len(comms) < 4:
            continue
        nodes, roots = build_reply_tree(comms)
        doc = format_dfs_cpt_thread(p, nodes, roots, max_chars=2200)
        if len(doc) >= 80:
            eval_dfs_recs.append({"pid": pid, "year": p["year"], "text": doc})

        # Collect held-out posts for 5-bot in-thread diversity test
        if 15 <= len(p["text"].strip()) <= 180 and len(roots) >= 4:
            eval_div_posts.append({
                "pid": pid,
                "tag": p["tag_names"],
                "post": p["text"].strip(),
            })

        # Extract REAL held-out 3-party bystander scenarios (is_lz==0 quoting is_lz==0!)
        for cid, nd in nodes.items():
            pcid = nd["parent_cid"]
            if not pcid:
                continue
            pnd = nodes[pcid]
            if nd["is_lz"] == 0 and pnd["is_lz"] == 0 and is_good_reply(nd["clean_text"], 5, 160) and is_good_reply(pnd["clean_text"], 5, 160):
                if LZ_IMPERSONATION_RE.search(nd["clean_text"]):
                    continue
                item = {
                    "pid": pid,
                    "post": p["text"].strip(),
                    "alice_name": pnd["speaker"],
                    "alice_text": pnd["clean_text"],
                    "bob_name": nd["speaker"],
                    "ref_bob_reply": nd["clean_text"],
                    "is_dz_cheer_trap": bool(DIRECT_TO_LZ_RE.search(pnd["clean_text"])),
                }
                if item["is_dz_cheer_trap"]:
                    eval_role_hard.append(item)
                else:
                    eval_role_general.append(item)
                break  # 1 per held-out thread

    rng.shuffle(eval_dfs_recs)
    eval_dfs_recs = eval_dfs_recs[:800]
    with open(os.path.join(OUT_DIR, "eval_v2_heldout_dfs.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_dfs_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rng.shuffle(eval_role_hard)
    rng.shuffle(eval_role_general)
    eval_role_all = eval_role_hard[:35] + eval_role_general[:25]
    rng.shuffle(eval_role_all)
    with open(os.path.join(OUT_DIR, "eval_v2_role_boundary.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_role_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rng.shuffle(eval_div_posts)
    eval_div_posts = eval_div_posts[:30]
    with open(os.path.join(OUT_DIR, "eval_v2_diversity_posts.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_div_posts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log(f"Saved held-out evals: dfs_ppl={len(eval_dfs_recs)}, role_boundary={len(eval_role_all)} (hard_traps={sum(x['is_dz_cheer_trap'] for x in eval_role_all)}), diversity={len(eval_div_posts)}")

    # ---------------- 3. Build Stage 2 Tree-Chain SFT (Families A, B1, B2, C, D) ----------------
    log("Extracting pure Tree-Chain SFT families (A: 1st-floor, B1: 2-party, B2: OP, C: 3-party bystander, D: sibling diversity)...")
    fam_a_buckets = defaultdict(list)
    fam_b1_chains = []
    fam_b2_op = []
    fam_c_hard = []
    fam_c_general = []
    fam_d_diversity = []

    for pid in sft_pid_set:
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or len(comms) < 2:
            continue
        post_text = p["text"].strip()
        if len(post_text) < 10 or len(post_text) > 420:
            continue

        nodes, roots = build_reply_tree(comms)

        # --- Family A: Pure 1st-floor direct reactions (parent == OP, depth = 1) ---
        good_roots = [
            nodes[r] for r in roots
            if nodes[r]["is_lz"] == 0 and is_good_reply(nodes[r]["text"], 5, 220)
        ]
        if good_roots:
            cand = rng.choice(good_roots)
            txt = cand["text"]
            if PAT_COMFORT.search(txt):
                bk = "comfort"
            elif PAT_LOVE.search(txt):
                bk = "love"
            elif PAT_ADVICE.search(txt):
                bk = "advice"
            elif PAT_BANTER.search(txt):
                bk = "banter"
            else:
                bk = "other"
            if len(fam_a_buckets[bk]) < 3500:
                sp = "" if rng.random() < 0.58 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
                msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                    {"role": "user", "content": post_text},
                    {"role": "assistant", "content": txt},
                ]
                fam_a_buckets[bk].append({"source": f"v2_tree_first_{bk}", "pid": pid, "messages": msgs})

        # --- Family D: In-thread sibling diversity (seen 2-4 sibling replies -> fresh angle) ---
        if len(good_roots) >= 4 and len(fam_d_diversity) < 4000:
            chosen_sibs = good_roots[: min(len(good_roots), 5)]
            target = chosen_sibs[-1]
            priors = chosen_sibs[:-1]
            # Verify target is genuinely distinct from all prior siblings!
            max_sim = max(difflib.SequenceMatcher(None, target["text"], pr["text"]).ratio() for pr in priors)
            if max_sim < 0.42:
                lines = [f"洞主: {post_text}"]
                for pr in priors:
                    lines.append(f"{pr['speaker']}: {pr['text']}")
                cue = f"\n\n（你是路人洞友{target['speaker']}，直接回洞主一句，别和楼上说重样）"
                sp = rng.choice(BYSTANDER_THREE_PARTY_SYS)
                fam_d_diversity.append({
                    "source": "v2_tree_sibling_diversity",
                    "pid": pid,
                    "messages": [
                        {"role": "system", "content": sp},
                        {"role": "user", "content": "\n".join(lines) + cue},
                        {"role": "assistant", "content": target["text"]},
                    ],
                })

        # --- Extract pure root-to-leaf chains ---
        chains = extract_root_to_leaf_chains(nodes, roots, min_depth=2, max_depth=6)
        b1_added = False
        b2_added = False
        c_added = False

        for ch in chains:
            # --- Family B1: Pure 2-party back-and-forth (Non-LZ -> LZ -> Non-LZ [-> LZ -> Non-LZ]) ---
            if (
                not b1_added
                and len(ch) >= 3
                and ch[0]["is_lz"] == 0
                and ch[1]["is_lz"] == 1
                and ch[2]["is_lz"] == 0
                and is_good_reply(ch[0]["clean_text"], 5, 220)
                and len(ch[1]["clean_text"]) >= 3
                and is_good_reply(ch[2]["clean_text"], 5, 220)
            ):
                sp = "" if rng.random() < 0.55 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
                msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                    {"role": "user", "content": post_text},
                    {"role": "assistant", "content": ch[0]["clean_text"]},
                    {"role": "user", "content": ch[1]["clean_text"]},
                    {"role": "assistant", "content": ch[2]["clean_text"]},
                ]
                # Extend to 3rd assistant turn if valid alternating 2-party chain!
                if (
                    len(ch) >= 5
                    and ch[3]["is_lz"] == 1
                    and ch[4]["is_lz"] == 0
                    and len(ch[3]["clean_text"]) >= 3
                    and is_good_reply(ch[4]["clean_text"], 5, 220)
                ):
                    msgs.append({"role": "user", "content": ch[3]["clean_text"]})
                    msgs.append({"role": "assistant", "content": ch[4]["clean_text"]})

                fam_b1_chains.append({"source": "v2_tree_2party_bystander", "pid": pid, "messages": msgs})
                b1_added = True

            # --- Family B2: Explicit OP replying to a commenter (role = 洞主) ---
            if (
                not b2_added
                and len(fam_b2_op) < 2500
                and len(ch) >= 2
                and ch[0]["is_lz"] == 0
                and ch[1]["is_lz"] == 1
                and is_good_reply(ch[0]["clean_text"], 5, 200)
                and is_good_reply(ch[1]["clean_text"], 6, 200)
            ):
                transcript = f"洞主: {post_text}\n{ch[0]['speaker']}: {ch[0]['clean_text']}"
                cue = f"\n\n（作为洞主直接回 {ch[0]['speaker']} 一句）"
                fam_b2_op.append({
                    "source": "v2_tree_op_reply",
                    "pid": pid,
                    "messages": [
                        {"role": "system", "content": rng.choice(OP_ROLE_SYS)},
                        {"role": "user", "content": transcript + cue},
                        {"role": "assistant", "content": ch[1]["clean_text"]},
                    ],
                })
                b2_added = True

            # --- Family C: Pure 3-party bystander-to-bystander (is_lz==0 quoting is_lz==0!) ---
            if not c_added:
                for step_i in range(1, len(ch)):
                    prev_nd = ch[step_i - 1]
                    cur_nd = ch[step_i]
                    if (
                        prev_nd["is_lz"] == 0
                        and cur_nd["is_lz"] == 0
                        and is_good_reply(prev_nd["clean_text"], 5, 200)
                        and is_good_reply(cur_nd["clean_text"], 5, 200)
                    ):
                        # Filter out corrupted cases where responder still sounds like OP
                        if LZ_IMPERSONATION_RE.search(cur_nd["clean_text"]):
                            continue
                        # Build clean branch transcript up to step_i - 1
                        lines = [f"洞主: {post_text}"]
                        for k in range(step_i):
                            knd = ch[k]
                            if k == 0:
                                lines.append(f"{knd['speaker']}: {knd['clean_text']}")
                            else:
                                lines.append(f"{knd['speaker']} Re {ch[k-1]['speaker']}: {knd['clean_text']}")
                        cue = f"\n\n（你是路人洞友{cur_nd['speaker']}，顺着接茬回 {prev_nd['speaker']} 一句）"
                        rec = {
                            "source": "v2_tree_3party_bystander",
                            "pid": pid,
                            "messages": [
                                {"role": "system", "content": rng.choice(BYSTANDER_THREE_PARTY_SYS)},
                                {"role": "user", "content": "\n".join(lines) + cue},
                                {"role": "assistant", "content": cur_nd["clean_text"]},
                            ],
                        }
                        if DIRECT_TO_LZ_RE.search(prev_nd["clean_text"]):
                            if len(fam_c_hard) < 2500:
                                rec["source"] = "v2_tree_3party_hard_trap"
                                fam_c_hard.append(rec)
                        else:
                            if len(fam_c_general) < 6000:
                                fam_c_general.append(rec)
                        c_added = True
                        break

    log(
        f"Extracted pools: A={sum(len(v) for v in fam_a_buckets.values())}, "
        f"B1(2party)={len(fam_b1_chains)}, B2(OP)={len(fam_b2_op)}, "
        f"C_hard={len(fam_c_hard)}, C_gen={len(fam_c_general)}, D_div={len(fam_d_diversity)}"
    )

    # ---------------- Assemble Balanced SFT v2 Mix (~24,500 samples) ----------------
    final_sft = []

    # Family A: 6,000 balanced 1st-floor
    a_quotas = {"banter": 1500, "advice": 1400, "comfort": 1000, "love": 900, "other": 1200}
    for bk, q in a_quotas.items():
        pool = fam_a_buckets[bk]
        rng.shuffle(pool)
        final_sft.extend(pool[:q])

    # Family B1: 3,800 pure 2-party chains
    rng.shuffle(fam_b1_chains)
    final_sft.extend(fam_b1_chains[:3800])

    # Family B2: 1,200 explicit OP replies
    rng.shuffle(fam_b2_op)
    final_sft.extend(fam_b2_op[:1200])

    # Family C: 4,600 3-party bystander-to-bystander (upweight hard dz-cheer traps to 1,200!)
    rng.shuffle(fam_c_hard)
    rng.shuffle(fam_c_general)
    final_sft.extend(fam_c_hard[:1200])
    final_sft.extend(fam_c_general[:3400])

    # Family D: 2,500 sibling diversity
    rng.shuffle(fam_d_diversity)
    final_sft.extend(fam_d_diversity[:2500])

    # Family E: Punctuation-naturalized slang + open guides + 2024-2026 campus events (~1,600 samples)
    fam_e = build_v2_slang_and_event_sft(rng)
    final_sft.extend(fam_e)

    # Family F1: MMBench_CN VQA replay (350 train-split images x 2 = 700 to protect vision accuracy)
    mm_fp = os.path.join(V1_DATA_DIR, "sft_vision_vqa_replay.jsonl")
    if os.path.exists(mm_fp):
        mm_rows = [json.loads(l) for l in open(mm_fp, "r", encoding="utf-8") if l.strip()]
        for _ in range(2):
            for r in mm_rows:
                final_sft.append(r)

    # Family F2: Punctuation-naturalized Multimodal "看图树洞锐评" (657 x 2 = 1,314)
    vis_fp = os.path.join(V1_DATA_DIR, "sft_enriched_vision_treehole.jsonl")
    if os.path.exists(vis_fp):
        vis_rows = [json.loads(l) for l in open(vis_fp, "r", encoding="utf-8") if l.strip()]
        for _ in range(2):
            for r in vis_rows:
                new_msgs = []
                for m in r["messages"]:
                    if m["role"] == "system":
                        if rng.random() < 0.45:
                            new_msgs.append({"role": "system", "content": rng.choice(CASUAL_BYSTANDER_SYS[1:])})
                    elif m["role"] == "assistant":
                        new_msgs.append({"role": "assistant", "content": naturalize_punctuation(m["content"], rng, 0.05)})
                    else:
                        new_msgs.append(m)
                final_sft.append({
                    "source": "v2_vision_treehole",
                    "image_path": r.get("image_path"),
                    "messages": new_msgs,
                })

    # Family F3: General Chinese COIG replay (~1,300 samples from v1 sft_base_text.jsonl)
    base_sft_fp = os.path.join(V1_DATA_DIR, "sft_base_text.jsonl")
    if os.path.exists(base_sft_fp):
        coig_rows = []
        with open(base_sft_fp, "r", encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                if "coig" in r.get("source", "").lower():
                    coig_rows.append(r)
        rng.shuffle(coig_rows)
        final_sft.extend(coig_rows[:1300])

    rng.shuffle(final_sft)

    # Audit punctuation distribution on ALL Treehole/vision-roast/slang assistant outputs!
    src_counts = Counter(r["source"] for r in final_sft)
    th_outs = []
    vis_outs = []
    for r in final_sft:
        ans = r["messages"][-1]["content"]
        if not isinstance(ans, str):
            continue
        if r["source"].startswith("v2_vision"):
            vis_outs.append(ans)
        elif r["source"].startswith("v2_"):
            th_outs.append(ans)

    def p_rate(lst):
        n = max(len(lst), 1)
        ep = sum(1 for x in lst if x.strip().endswith("。")) / n * 100
        nep = sum(1 for x in lst if x.strip() and x.strip()[-1] not in "。！？!?.,~～…") / n * 100
        return round(ep, 2), round(nep, 2)

    sft_path = os.path.join(OUT_DIR, "sft_v2_train.jsonl")
    with open(sft_path, "w", encoding="utf-8") as f:
        for r in final_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_sft": len(final_sft),
        "total_cpt_docs": len(cpt_records),
        "quotes_recovered": total_quotes_recovered,
        "nametags_recovered": total_nametags_recovered,
        "source_breakdown": dict(src_counts),
        "treehole_sft_trailing_period_pct": p_rate(th_outs)[0],
        "treehole_sft_no_end_punct_pct": p_rate(th_outs)[1],
        "vision_roast_trailing_period_pct": p_rate(vis_outs)[0],
        "vision_roast_no_end_punct_pct": p_rate(vis_outs)[1],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "v2_curation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("DONE v2 Tree-Chain curation!\n" + json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
