#!/usr/bin/env python3
"""
v3 Full-Corpus Data Curation for Qwen3.8-27B-Treehole-v3
Built from the complete 13-year PKU Treehole corpus:
  - Main SQLite (2019-12 ~ 2026-12): 7,268,836 posts / 33,509,677 comments (100% name_tag!)
  - Old Archive (2013-12 ~ 2019-11):   990,423 posts /  3,449,622 comments

Fixes ALL 5 empirical data landmines discovered in Edition 2:
  1) True OP detection: is_op = (is_lz == 1) or (name_tag == '洞主')  (fixes 2021-2023 classmate is_lz=0 bug!)
  2) Dual-mode exact Reply Tree reconstruction:
       - 2024-2026: exact quote.cid JSON
       - 2019-2023: exact Re <name_tag>: matching against 100%-covered comments.name_tag
  3) Never trusts posts.reply (which is 0/NULL on classmate:* rows); uses real comment counts.
  4) Strict PII placeholder removal ([PHONE], [EMAIL], [STUDENT_ID], etc.) + fold/hidden filtering.
  5) Era-weighted curation (55% 2024-2026, 37% 2020-2023, 8% 2013-2019 CPT-only) so modern voice stays sharp.

Produces leak-free (pid % 100 == 99 held out) datasets:
  - cpt_v3_full_train.jsonl         (~200K+ DFS threads with inline #pid citation expansion & #tags intact)
  - sft_v3_8fam_train.jsonl         (~62K 8-family SFT incl. Multi-#tag Post Authoring & Cross-Hole Citations)
  - eval_v3_heldout_dfs_recent.jsonl / eval_v3_heldout_dfs_mid.jsonl
  - eval_v3_role_boundary.jsonl     (80 held-out 3-party traps)
  - eval_v3_multitag_posts.jsonl    (40 held-out multi-#tag post generation prompts)
  - eval_v3_citation_reply.jsonl    (40 held-out cross-hole #pid citation reply scenarios)
  - eval_v3_diversity_posts.jsonl   (30 held-out posts for 5-bot diversity & punctuation)
  - archive_holes_v3.json           (3,000 top god-holes & most-cited holes 2019-2026 for live webapp)
"""

import os
import re
import csv
import sys
import json
import time
import glob
import math
import sqlite3
import difflib
import random
import datetime
from collections import defaultdict, Counter

import numpy as np
import pyarrow.parquet as pq

SEED = 202603
random.seed(SEED)
np.random.seed(SEED)

DB_PATH = os.environ.get(
    "TREEHOLE_V2_DB",
    "/mnt/zhitai/yzl/pku_treehole/data_v2/extracted/main_2019_2026/treehole.db",
)
TAGS_CSV = os.environ.get(
    "TREEHOLE_V2_TAGS",
    "/mnt/zhitai/yzl/pku_treehole/data_v2/extracted/main_2019_2026/tags.csv",
)
OLD_DIR = os.environ.get(
    "TREEHOLE_V2_OLD",
    "/mnt/zhitai/yzl/pku_treehole/data_v2/extracted/old_2013_2019/export_old",
)
V1_DATA_DIR = os.environ.get("TREEHOLE_V1_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets")
COIG_DIR = os.environ.get("TREEHOLE_COIG_DIR", "/mnt/zhitai/yzl/pku_treehole/data/coig_cqia")
OUT_DIR = os.environ.get("TREEHOLE_V3_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets_v3")
os.makedirs(OUT_DIR, exist_ok=True)

FIRST_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Eve", "Francis", "Grace", "Hans",
    "Isabella", "Jason", "Kate", "Louis", "Margaret", "Nathan", "Olivia",
    "Paul", "Queen", "Richard", "Susan", "Thomas", "Uma", "Vivian",
    "Winnie", "Xander", "Yasmine", "Zach",
]
FIRST_NAME_SET = set(FIRST_NAMES)

# Casual zero-period persona system prompts (aligned with live bots & real Treehole cadence)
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

POST_AUTHOR_SYS = [
    "你是北大在校同学，在北大树洞发一条自然真实的匿名帖，说话随性口语化",
    "你是北大树洞里的普通同学，直接像真人一样写一条树洞帖，不要端着",
    "你是燕园在读同学，随手发一条真实的北大树洞帖子",
]

# Regexes
PII_TOKEN_RE = re.compile(r"\[(?:PHONE|EMAIL|STUDENT_ID|ID_CARD|WECHAT|QQ|BANK|ADDRESS)\]")
AD_POST_RE = re.compile(r"(试听课|优惠价格|介绍朋友.*红包|长期招.*代理|加[vV微]|扫[码二]维码|专业代写|论文代写|刷单|兼职日结|无押金|保过班)")
OLD_CLIENT_TAIL_RE = re.compile(r"\s*//\s*from\s+[A-Za-z0-9\u4e00-\u9fff _-]+$", re.I)
SPAM_POST_RE = re.compile(
    r"^(捞+|捞一下|捞一捞|test|测试|popi[♀♂男女！!~～]*|给给popi|bookmark|\d+|[？?。.!！~～]+|已出|蹲+|测试贴|滴+|打卡+)$",
    re.I,
)
LOW_INFO_COMMENT_RE = re.compile(
    r"^(蹲+|同问|\+1|1|6+|？+|\?+|。+|\.+|已出|贵性|贵|分|谢谢[！!~～]*|感谢[！!~～]*|确实|是的|可以|有|我也|捞+|cy|插眼|mark|马克|bd|顶|私|留vx|留wx|ddd|卡|dd|h|好|行)$",
    re.I,
)
# Matches "Re 洞主: ...", "Re Alice: ...", "Re Angry Alice: ...", "Re AA: ...", "Re A君: ..."
RE_PREFIX_RE = re.compile(
    r"^\s*(?:Re\s+|回复\s*)(洞主|(?:[A-Z][a-z]+\s+)?[A-Z][a-z]{2,9}|[A-Z]{2}|you win \d+|[A-Z]君)\s*[:：,\s]+(.+)$",
    re.S,
)
ADJ_NAMETAG_RE = re.compile(r"^[A-Z][a-z]+\s+([A-Z][a-z]{2,9}|[A-Z]{2})$")
DIRECT_TO_LZ_RE = re.compile(
    r"(dz|洞主|加油|patpat|抱抱|拍拍|摸摸|辛苦[啦了]|祝[你您]?.*好|别哭|慢慢来|没事的|会好的|心疼)",
    re.I,
)
LZ_IMPERSONATION_RE = re.compile(
    r"(谢谢[A-Za-z一-龥]{0,4}(?:君|哥|姐|宝|uu)?|感谢[A-Za-z一-龥]{0,4}|谢谢鼓励|谢谢安慰|会努力的|我会加油|我就是dz|我就是洞主|我是dz|我是洞主)",
    re.I,
)
QUOTE_CID_RE = re.compile(r'"cid"\s*:\s*(\d+)')
CITED_PID_RE = re.compile(r"#(\d{6,8})|(?<![0-9A-Za-z.#/_:-])([1-8]\d{6})(?![0-9])")
HASHTAG_RE = re.compile(r"#([^\s#\n\r,，。！？!?：:；;、()（）【】\[\]<>\"']{1,18})")
NUM_ONLY_RE = re.compile(r"^\d{3,10}$")

# Pragmatic buckets for Family A
PAT_COMFORT = re.compile(r"(patpat|抱抱|摸摸|加油|辛苦了|心疼|没事|会好的|慢慢来|祝好|贴贴)", re.I)
PAT_BANTER = re.compile(r"(点了|确实|笑死|xswl|绷不住|真实|典|草|哈哈|🤣|😂|😭|救命|绝了|离谱|逆天|牛逼|nb|卧槽|woc|（）|\(\))", re.I)
PAT_LOVE = re.compile(r"(快跑|快分|分手|别回头|锁死|尊重祝福|npy|恋爱脑|情绪价值|谈恋爱|暧昧|下头)", re.I)
PAT_ADVICE = re.compile(r"(建议|推荐|其实|选课|给分|老师|绩点|保研|考研|实习|秋招|春招|导师|论文|面试|课程|往年题|教务|食堂|农园|家园|理教|邱德拔|百讲)")

# Tag -> natural Chinese topic hints for Family E1 multi-#tag post prompts
TAG_TOPIC_HINTS = {
    "xk": "信科", "信科": "信科", "cs": "计算机/CS", "ai": "AI大模型",
    "gsm": "光华", "光华": "光华", "jy": "经院", "nsd": "国发院",
    "sms": "数院", "数院": "数院", "wy": "物院", "hy": "化院", "gy": "工学院",
    "fy": "法学院", "yp": "元培", "yxb": "医学部", "医学部": "医学部", "临床": "医学临床",
    "选课": "选课课程", "保研": "保研", "考研": "考研", "留学": "出国留学", "毕业": "毕业",
    "实习": "找实习", "秋招": "秋招求职", "春招": "春招求职", "量化": "量化求职", "算法": "算法岗",
    "租房": "租房", "转租": "转租房子", "兼职": "兼职家教", "家教": "家教",
    "二手": "二手出物", "出书": "出二手教材书", "失物招领": "失物招领", "跳蚤市场": "跳蚤市场出物",
    "被试": "招募被试", "被试招募": "招募被试", "搭子": "找搭子", "旅游": "旅游",
    "农园": "食堂干饭", "家园": "食堂干饭", "羽毛球": "约球运动", "健身": "健身运动",
}


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalize_name_tag(nt: str, is_lz: int) -> tuple[str, int]:
    """
    Canonicalize speaker name and OP flag.
    Fixes 2021-2023 classmate:* is_lz=0 bug via name_tag == '洞主',
    and strips rare seasonal adjective prefixes like 'Angry Alice' -> 'Alice'.
    """
    s = (nt or "").strip()
    if is_lz == 1 or s == "洞主":
        return "洞主", 1
    if not s:
        return "Alice", 0
    if not s.startswith("you win"):
        m = ADJ_NAMETAG_RE.match(s)
        if m:
            s = m.group(1)
    return s, 0


def naturalize_punctuation(text: str, rng: random.Random, target_period_prob: float = 0.05) -> str:
    t = (text or "").strip()
    if not t:
        return t
    if t.endswith("。") and not t.endswith("。。"):
        if rng.random() > target_period_prob:
            t = t[:-1].rstrip()
    if "。" in t and len(t) <= 95 and not re.search(r"[1-9]\.", t):
        if rng.random() < 0.72:
            sep = " " if rng.random() < 0.45 else "，"
            t = re.sub(r"。(?=[\u4e00-\u9fffA-Za-z0-9])", sep, t)
    return t.strip()


def clean_whitespace(text: str) -> str:
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def has_pii(text: str) -> bool:
    return bool(text and PII_TOKEN_RE.search(text))


def is_good_post(text: str, max_len: int = 1200) -> bool:
    t = clean_whitespace(text)
    if len(t) < 10 or len(t) > max_len:
        return False
    if has_pii(t) or AD_POST_RE.search(t):
        return False
    if SPAM_POST_RE.match(t):
        return False
    if t.startswith("http") and len(t) < 70:
        return False
    return True


def is_good_reply(text: str, min_len: int = 5, max_len: int = 260) -> bool:
    t = (text or "").strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    if has_pii(t):
        return False
    if LOW_INFO_COMMENT_RE.match(t):
        return False
    if t.startswith("http") and len(t) < 55:
        return False
    if len(set(t)) <= 2 and len(t) >= 5:
        return False
    return True


def extract_inline_hashtags(text: str) -> list[str]:
    if not text or "#" not in text:
        return []
    out = []
    seen = set()
    for m in HASHTAG_RE.findall(text):
        if NUM_ONLY_RE.match(m):
            continue
        if m.startswith("//") or m.lower() in ("include", "define", "pragma"):
            continue
        if len(m) >= 1 and m not in seen:
            seen.add(m)
            out.append(m)
    return out


def extract_cited_pids(text: str, self_pid: int = 0, limit: int = 2) -> list[int]:
    if not text:
        return []
    out = []
    seen = set()
    for m in CITED_PID_RE.finditer(text):
        s = m.group(1) or m.group(2)
        if not s:
            continue
        p = int(s)
        if 1000000 <= p <= 8850000 and p != self_pid and p not in seen:
            seen.add(p)
            out.append(p)
            if len(out) >= limit:
                break
    return out


def strip_re_prefix(text: str) -> tuple[str, str]:
    """Return (referenced_name_or_empty, cleaned_text)."""
    m = RE_PREFIX_RE.match(text or "")
    if not m:
        return "", (text or "").strip()
    ref = m.group(1).strip()
    body = m.group(2).strip()
    if ref.endswith("君") and len(ref) == 2 and "A" <= ref[0] <= "Z":
        ref = FIRST_NAMES[ord(ref[0]) - ord("A")]
    else:
        ref, _ = normalize_name_tag(ref, 1 if ref == "洞主" else 0)
    return ref, (body if len(body) >= 2 else (text or "").strip())


def build_reply_tree_v3(comms: list):
    """
    Two-mode exact Reply Tree reconstruction using 100%-covered comments.name_tag:
      - Mode 1 (2024-2026): exact quote.cid JSON
      - Mode 2 (2019-2023): exact Re <name_tag>: matching against true thread speaker history
    """
    if not comms:
        return {}, []

    comms_sorted = sorted(comms, key=lambda x: x["cid"])
    nodes = {}
    last_cid_by_name = {}
    roots = []

    for c in comms_sorted:
        cid = c["cid"]
        raw_txt = c["text"].strip()
        speaker, is_op = normalize_name_tag(c["name_tag"], c["is_lz"])
        pcid = c.get("parent_cid", 0)
        ref_name, clean_txt = strip_re_prefix(raw_txt)

        if not pcid and ref_name:
            if ref_name in last_cid_by_name:
                pcid = last_cid_by_name[ref_name]

        if pcid and pcid not in nodes:
            pcid = 0

        node = {
            "cid": cid,
            "text": raw_txt,
            "clean_text": clean_txt if (pcid or ref_name) else raw_txt,
            "is_op": is_op,
            "parent_cid": pcid,
            "speaker": speaker,
            "children": [],
        }
        nodes[cid] = node
        last_cid_by_name[speaker] = cid

        if pcid:
            nodes[pcid]["children"].append(cid)
        else:
            roots.append(cid)

    return nodes, roots


def format_dfs_cpt_thread(
    post_row: dict,
    nodes: dict,
    roots: list,
    cited_snips: list[str],
    max_chars: int = 2600,
) -> str:
    """
    Serialize thread by DFS conversation branches (zero chronological soup!).
    Prepends resolved [引用原洞 #pid：...] snippets when the post cites another hole.
    """
    date_s = post_row["date"]
    tag = post_row.get("tag_name", "")
    pid = post_row["pid"]
    header = f"[北大树洞 #{pid} | {date_s}" + (f" | {tag}]" if tag else "]")
    cite_hdr = ("\n".join(cited_snips) + "\n") if cited_snips else ""
    blocks = [f"{header}\n{cite_hdr}洞主: {post_row['text'].strip()}"]
    total_len = len(blocks[0])

    def subtree_size(cid, depth=0):
        if depth > 8:
            return 1
        return 1 + sum(subtree_size(ch, depth + 1) for ch in nodes[cid]["children"][:4])

    ordered_roots = sorted(
        roots,
        key=lambda r: (subtree_size(r) > 1, min(subtree_size(r), 8), len(nodes[r]["text"]) >= 8),
        reverse=True,
    )

    for r in ordered_roots:
        branch_lines = []

        def dfs(cid, depth):
            if len(branch_lines) >= 14 or depth > 10:
                return
            nd = nodes[cid]
            txt = nd["clean_text"] if nd["parent_cid"] else nd["text"]
            if len(txt) < 2 or has_pii(txt):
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
                blocks.append(blk[: max(120, max_chars - total_len)])
            break
        blocks.append(blk)
        total_len += len(blk) + 2

    return "\n\n".join(blocks)


def extract_root_to_leaf_chains(nodes: dict, roots: list, min_depth: int = 2, max_depth: int = 6):
    chains = []

    def dfs(cid, path):
        nd = nodes[cid]
        cur = path + [nd]
        if not nd["children"] or len(cur) >= max_depth:
            if len(cur) >= min_depth:
                chains.append(cur)
            return
        for ch in nd["children"][:2]:
            dfs(ch, cur)

    for r in roots:
        if nodes[r]["children"]:
            dfs(r, [])
    return chains


def build_post_author_prompt(text: str, tags: list[str], tag_name: str, rng: random.Random, want_tags: bool) -> str:
    """Create diverse, natural post-authoring instructions for Family E."""
    if want_tags and tags:
        # Map 1-2 tags to natural topic hints without leaking the exact hashtag strings every time
        hints = []
        for tg in tags:
            h = TAG_TOPIC_HINTS.get(tg.lower()) or TAG_TOPIC_HINTS.get(tg)
            if h and h not in hints:
                hints.append(h)
        topic_desc = "、".join(hints[:2]) if hints else (tag_name or tags[0])
        mode = rng.random()
        if mode < 0.45:
            return rng.choice([
                f"写一条关于「{topic_desc}」的北大树洞帖，文末自然带上几个树洞常见 #标签",
                f"发一条跟{topic_desc}有关的北大树洞帖子，像真人一样顺手带 2~4 个 #tag",
                f"以北大学生口吻发一条{topic_desc}相关的树洞帖，自然附上相关 #标签",
            ])
        elif mode < 0.78:
            # Give a brief content keyword + ask for authentic multi-#tag post
            clean_body = HASHTAG_RE.sub("", text).strip().replace("\n", " ")
            kw = clean_body[:16].strip("，。！？!? ,.")
            return rng.choice([
                f"围绕「{kw}…」写一条真实的北大树洞帖，并自然加上树洞常用的 #标签",
                f"想在北大树洞发一条帖子聊聊「{topic_desc}」，帮忙用真实洞友语气写出来并带上合适 #tag",
            ])
        else:
            return rng.choice([
                "随手发一条真实的北大树洞帖（生活/选课/实习/求助/出物均可），自然带上几个树洞常见的 #标签",
                "以北大学生身份写一条带多个 #tag 的真实树洞帖子",
            ])
    else:
        topic = tag_name if tag_name else rng.choice(["校园日常", "选课学习", "食堂生活", "碎碎念", "求助交流", "吐槽"])
        return rng.choice([
            f"写一条简短真实的北大树洞「{topic}」帖子，像真人随口发的，不要加引号",
            f"以北大学生身份在树洞随手发一条关于{topic}的日常帖",
            "随手写一条真实的北大树洞日常帖（吐槽、提问、碎碎念都行），自然口语化",
        ])


def build_v3_slang_and_memory_sft(god_hole_records: list, rng: random.Random) -> list:
    """
    Build Family G (~4,000 samples):
    Consolidated atomic slang + combo slang + open-ended slang guides + 2020-2026 campus events & god-hole lore,
    ALL punctuation-naturalized (~5% trailing '。') so zero AI-ese leaks!
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from importlib import import_module
    slang_mod = import_module("05b_consolidate_slang_memory")
    ATOMIC_SLANG_FACTS = slang_mod.ATOMIC_SLANG_FACTS

    rows = []

    # 1. Atomic slang facts (8 phrasings x 89 = ~712 crisp QAs)
    tpls = [
        "请问北大树洞里说的「{term}」是啥意思呀",
        "刚来燕园刷树洞老看到「{term}」，求科普",
        "bdjw 树洞里的「{term}」指什么",
        "「{term}」在北大树洞里啥意思来着",
        "老登救救小登 「{term}」是什么意思",
        "树洞经常有人刷「{term}」，萌新看不懂求解释",
        "「{term}」在北大树洞是什么梗啊",
        "求问一下树洞黑话「{term}」什么意思",
    ]
    for term, raw_ans in ATOMIC_SLANG_FACTS:
        for tpl in tpls:
            ans = naturalize_punctuation(raw_ans, rng, target_period_prob=0.05)
            sp = "" if rng.random() < 0.65 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
            msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                {"role": "user", "content": tpl.format(term=term)},
                {"role": "assistant", "content": ans},
            ]
            rows.append({"source": "v3_atomic_slang", "messages": msgs})

    # 2. Combo slang QAs (400 samples)
    for _ in range(400):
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
        rows.append({"source": "v3_combo_slang", "messages": msgs})

    # 3. Open-ended slang intro guides (220 samples)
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
    for _ in range(220):
        sp = "" if rng.random() < 0.6 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
            {"role": "user", "content": rng.choice(open_qs)},
            {"role": "assistant", "content": rng.choice(open_as)},
        ]
        rows.append({"source": "v3_open_slang_guide", "messages": msgs})

    # 4. Existing verified enriched events & slang (naturalized punctuation, x3)
    for fname, src_tag, repeat in [
        ("sft_enriched_events.jsonl", "v3_enriched_events", 3),
        ("sft_enriched_slang.jsonl", "v3_enriched_slang", 3),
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
                        msgs.append({"role": "assistant", "content": naturalize_punctuation(m["content"], rng, 0.06)})
                    else:
                        msgs.append(m)
                rows.append({"source": src_tag, "messages": msgs})

    # 5. Newly unlocked 2019-2026 classic god-hole memory QAs (~600 samples from top god-holes!)
    god_pool = [g for g in god_hole_records if 25 <= len(g["text"]) <= 350]
    rng.shuffle(god_pool)
    for g in god_pool[:300]:
        pid = g["pid"]
        yr = g["date"][:4]
        snip = naturalize_punctuation(g["text"].replace("\n", " ").strip()[:180], rng, 0.05)
        for q_tpl in [
            f"树洞里的神洞 #{pid} 是讲啥的呀",
            f"老登还记得 #{pid} 这个洞吗，大概说了啥",
        ]:
            a = f"#{pid} 是{yr}年的经典高赞神洞（收藏{g['likenum']}），洞主当时发的是：{snip}"
            sp = "" if rng.random() < 0.6 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
            msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                {"role": "user", "content": q_tpl},
                {"role": "assistant", "content": a},
            ]
            rows.append({"source": "v3_godhole_memory", "messages": msgs})

    return rows


def load_coig_samples(rng: random.Random, target_n: int = 4200) -> list:
    """Load diverse general Chinese instruction samples from COIG-CQIA to prevent catastrophic forgetting."""
    rows = []
    # Prefer v1's already-formatted COIG rows first, then supplement from COIG_DIR if needed
    v1_base = os.path.join(V1_DATA_DIR, "sft_base_text.jsonl")
    if os.path.exists(v1_base):
        with open(v1_base, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "coig" in r.get("source", "").lower():
                    rows.append(r)
    if len(rows) < target_n and os.path.isdir(COIG_DIR):
        files = glob.glob(os.path.join(COIG_DIR, "**", "*.jsonl"), recursive=True)
        rng.shuffle(files)
        for fp in files:
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    for line in f:
                        obj = json.loads(line)
                        inst = str(obj.get("instruction", "") or "").strip()
                        inp = str(obj.get("input", "") or "").strip()
                        out = str(obj.get("output", "") or "").strip()
                        q = (inst + ("\n" + inp if inp else "")).strip()
                        if 6 <= len(q) <= 600 and 10 <= len(out) <= 900:
                            rows.append({
                                "source": "v3_coig_anchor",
                                "messages": [
                                    {"role": "user", "content": q},
                                    {"role": "assistant", "content": out},
                                ],
                            })
                        if len(rows) >= target_n * 3:
                            break
            except Exception:
                continue
            if len(rows) >= target_n * 3:
                break
    rng.shuffle(rows)
    return rows[:target_n]


def main():
    t0 = time.time()
    rng = random.Random(SEED)

    # 0. Load tags.csv mapping
    tag_id_map = {}
    if os.path.exists(TAGS_CSV):
        with open(TAGS_CSV, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    tag_id_map[str(int(row["tag_id"]))] = row["tag_name"].strip()
                except Exception:
                    pass
    log(f"Loaded {len(tag_id_map)} official tag names from tags.csv")

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()

    # =========================================================================
    # PASS 1: Single streaming pass over all 7,268,836 main posts (~25s)
    # =========================================================================
    log("Pass 1: Streaming 7.27M posts from treehole.db...")
    # Compact reservoirs / priority pools
    god_train_pids = set()
    recent_high_like = []      # 2024-2026 likenum >= 8
    recent_mid_pool = []       # 2024-2026 general reservoir
    mid_high_like = []         # 2020-2023 likenum >= 10
    mid_gen_pool = []          # 2020-2023 general reservoir
    multitag_train = []        # 2022-2026 posts with >= 2 inline #tags
    multitag_eval = []         # pid % 100 == 99 with >= 2 inline #tags
    cite_train_posts = []      # posts citing another #pid
    cite_eval_posts = []       # held-out posts citing another #pid
    eval_recent_pool = []      # held-out 2024-2026
    eval_mid_pool = []         # held-out 2020-2023

    cited_freq = Counter()
    all_god_archive_cands = []  # (score, pid) for archive_holes_v3.json

    # Reservoir helper
    RECENT_RES_CAP = 180000
    MID_RES_CAP = 120000
    MULTITAG_CAP = 32000
    CITE_TRAIN_CAP = 35000
    recent_seen = 0
    mid_seen = 0
    mt_seen = 0
    ct_seen = 0

    def res_add(buf, cap, seen_n, item):
        if len(buf) < cap:
            buf.append(item)
        else:
            j = rng.randint(0, seen_n - 1)
            if j < cap:
                buf[j] = item

    n_posts_total = 0
    n_clean_posts = 0
    n_pii_skipped = 0

    sql_posts = """
        SELECT pid, timestamp, text, COALESCE(likenum,0), COALESCE(fold_num,0),
               COALESCE(hidden,0), COALESCE(is_god_hole,0), COALESCE(tags_ids,''),
               COALESCE(tread_num,0)
        FROM posts
    """
    for pid, ts, text, likenum, fold_num, hidden, is_god, tags_ids, tread_num in cur.execute(sql_posts):
        n_posts_total += 1
        if n_posts_total % 1500000 == 0:
            log(f"  scanned {n_posts_total:,} posts (clean={n_clean_posts:,}, pii_skip={n_pii_skipped:,})...")

        if hidden == 1 or fold_num > 0 or tread_num >= 15:
            continue
        s = clean_whitespace(text)
        if not s:
            continue
        if has_pii(s):
            n_pii_skipped += 1
            continue
        if not is_good_post(s, max_len=1200):
            continue

        n_clean_posts += 1
        # Fast year extraction (+8h)
        dt = datetime.datetime.utcfromtimestamp(int(ts or 0) + 8 * 3600)
        yr = dt.year
        date_s = dt.strftime("%Y-%m-%d")

        # Decode first tag name if present
        tag_name = ""
        if tags_ids:
            first_tid = tags_ids.split(",")[0].strip()
            tag_name = tag_id_map.get(first_tid, "")

        # Extract citations and inline hashtags
        cites = extract_cited_pids(s, self_pid=pid, limit=2) if "#" in s or len(s) >= 7 else []
        for cp in cites:
            cited_freq[cp] += 1

        htags = extract_inline_hashtags(s) if "#" in s else []

        is_eval = (pid % 100) == 99

        if is_god == 1 or likenum >= 80:
            all_god_archive_cands.append((likenum + (500 if is_god else 0), pid))

        if is_eval:
            if yr >= 2024:
                if len(eval_recent_pool) < 6000:
                    eval_recent_pool.append(pid)
                else:
                    j = rng.randint(0, n_clean_posts)
                    if j < 6000:
                        eval_recent_pool[j] = pid
            elif 2020 <= yr <= 2023:
                if len(eval_mid_pool) < 4000:
                    eval_mid_pool.append(pid)
                else:
                    j = rng.randint(0, n_clean_posts)
                    if j < 4000:
                        eval_mid_pool[j] = pid
            if len(htags) >= 2 and yr >= 2023 and 18 <= len(s) <= 280 and len(multitag_eval) < 300:
                multitag_eval.append((pid, s, htags, tag_name))
            if cites and yr >= 2022 and len(cite_eval_posts) < 400:
                cite_eval_posts.append((pid, cites))
            continue

        # Training pools
        if is_god == 1:
            god_train_pids.add(pid)

        if len(htags) >= 2 and yr >= 2022 and 16 <= len(s) <= 320:
            mt_seen += 1
            res_add(multitag_train, MULTITAG_CAP, mt_seen, pid)

        if cites and yr >= 2020 and 12 <= len(s) <= 450:
            ct_seen += 1
            res_add(cite_train_posts, CITE_TRAIN_CAP, ct_seen, (pid, cites))

        if yr >= 2024:
            if likenum >= 8:
                recent_high_like.append(pid)
            else:
                recent_seen += 1
                res_add(recent_mid_pool, RECENT_RES_CAP, recent_seen, pid)
        elif 2020 <= yr <= 2023:
            if likenum >= 10:
                mid_high_like.append(pid)
            else:
                mid_seen += 1
                res_add(mid_gen_pool, MID_RES_CAP, mid_seen, pid)

    log(
        f"Pass 1 done ({time.time()-t0:.1f}s): total={n_posts_total:,}, clean={n_clean_posts:,}, "
        f"pii_skip={n_pii_skipped:,}, god_train={len(god_train_pids):,}, "
        f"recent_hl={len(recent_high_like):,}, mid_hl={len(mid_high_like):,}, "
        f"multitag={len(multitag_train):,}, cite_train={len(cite_train_posts):,}"
    )

    # Select final target PID sets cleanly
    top_cited_pids = {p for p, _ in cited_freq.most_common(1200) if (p % 100) != 99}

    rng.shuffle(recent_high_like)
    rng.shuffle(recent_mid_pool)
    rng.shuffle(mid_high_like)
    rng.shuffle(mid_gen_pool)
    rng.shuffle(multitag_train)
    rng.shuffle(cite_train_posts)

    # CPT target PIDs (~215K main DB threads: ~130K 2024-2026 + ~85K 2020-2023)
    cpt_recent_pids = set(recent_high_like[:75000]) | set(recent_mid_pool[:60000])
    cpt_mid_pids = set(mid_high_like[:50000]) | set(mid_gen_pool[:38000])
    cpt_cite_pids = {p for p, _ in cite_train_posts[:14000]}
    cpt_mt_pids = set(multitag_train[:12000])
    cpt_pid_set = god_train_pids | top_cited_pids | cpt_recent_pids | cpt_mid_pids | cpt_cite_pids | cpt_mt_pids

    # SFT pool PIDs (large overlap with CPT for speed; total union ~285K threads)
    sft_recent_pids = set(recent_high_like[:65000]) | set(recent_mid_pool[:70000])
    sft_mid_pids = set(mid_high_like[:30000]) | set(mid_gen_pool[:25000])
    sft_mt_pids = set(multitag_train[:18000])
    sft_cite_map = {p: cs for p, cs in cite_train_posts[:18000]}
    sft_pid_set = sft_recent_pids | sft_mid_pids | sft_mt_pids | set(sft_cite_map.keys()) | god_train_pids

    # Eval PIDs (strictly pid % 100 == 99)
    eval_cite_map = {p: cs for p, cs in cite_eval_posts[:250]}
    eval_pid_set = set(eval_recent_pool[:2200]) | set(eval_mid_pool[:1600]) | set(eval_cite_map.keys())

    # Archive holes (top 3,000 most-cited + most-liked god-holes across 2019-2026)
    archive_scores = Counter()
    for sc, p in all_god_archive_cands:
        archive_scores[p] = max(archive_scores[p], sc)
    for p, cnt in cited_freq.most_common(3000):
        archive_scores[p] += cnt * 35
    archive_pids = {p for p, _ in archive_scores.most_common(3200)}

    # Gather ALL cited target PIDs referenced by CPT/SFT/Eval threads so we can resolve their text + top comments!
    cited_target_pids = set()
    for _, cs in cite_train_posts[:22000]:
        cited_target_pids.update(cs)
    for _, cs in cite_eval_posts[:250]:
        cited_target_pids.update(cs)
    cited_target_pids |= top_cited_pids

    needed_thread_pids = cpt_pid_set | sft_pid_set | eval_pid_set
    all_post_meta_pids = needed_thread_pids | cited_target_pids | archive_pids
    log(
        f"Target sets: cpt={len(cpt_pid_set):,}, sft={len(sft_pid_set):,}, eval={len(eval_pid_set):,}, "
        f"needed_threads={len(needed_thread_pids):,}, cited_targets={len(cited_target_pids):,}, "
        f"archive={len(archive_pids):,}"
    )

    # Free Pass 1 temporary lists
    del recent_high_like, recent_mid_pool, mid_high_like, mid_gen_pool, all_god_archive_cands

    # =========================================================================
    # PASS 2: Fetch post metadata for all_post_meta_pids in chunked IN queries (~8s)
    # =========================================================================
    log(f"Pass 2: Fetching post metadata for {len(all_post_meta_pids):,} PIDs...")
    post_info = {}
    pid_list = sorted(all_post_meta_pids)
    for i in range(0, len(pid_list), 20000):
        chunk = pid_list[i : i + 20000]
        ph = ",".join("?" for _ in chunk)
        q = f"""
            SELECT pid, timestamp, text, COALESCE(likenum,0), COALESCE(is_god_hole,0),
                   COALESCE(tags_ids,''), COALESCE(hidden,0), COALESCE(fold_num,0)
            FROM posts WHERE pid IN ({ph})
        """
        for pid, ts, text, likenum, is_god, tags_ids, hidden, fold_num in cur.execute(q, chunk):
            if hidden == 1 or fold_num > 0:
                continue
            s = clean_whitespace(text)
            if not s or has_pii(s):
                continue
            dt = datetime.datetime.utcfromtimestamp(int(ts or 0) + 8 * 3600)
            tag_name = ""
            if tags_ids:
                tag_name = tag_id_map.get(tags_ids.split(",")[0].strip(), "")
            post_info[int(pid)] = {
                "pid": int(pid),
                "year": dt.year,
                "date": dt.strftime("%Y-%m-%d"),
                "text": s,
                "likenum": int(likenum),
                "is_god_hole": int(is_god),
                "tag_name": tag_name,
            }
    log(f"Loaded metadata for {len(post_info):,} clean posts.")

    # =========================================================================
    # PASS 3: Single sequential scan over 33,509,677 comments (~60-90s in RAM cache!)
    # =========================================================================
    log("Pass 3: Single streaming scan over 33.51M comments (collecting selected threads + cited previews)...")
    thread_comments = defaultdict(list)
    cited_top_comments = defaultdict(list)
    n_c_scan = 0
    n_c_kept = 0
    n_quote_obj = 0

    sql_comms = """
        SELECT cid, pid, text, name_tag, COALESCE(is_lz,0), COALESCE(quote,''), COALESCE(hidden,0)
        FROM comments
    """
    for cid, pid, text, name_tag, is_lz, quote, hidden in cur.execute(sql_comms):
        n_c_scan += 1
        if n_c_scan % 5000000 == 0:
            log(f"  scanned {n_c_scan:,} comments (kept={n_c_kept:,}, quote_objs={n_quote_obj:,})...")
        if hidden == 1:
            continue
        in_thread = pid in needed_thread_pids
        in_cited = pid in cited_target_pids
        if not in_thread and not in_cited:
            continue
        txt = clean_whitespace(text)
        if not txt or has_pii(txt):
            continue

        if in_cited:
            cl = cited_top_comments[pid]
            if len(cl) < 3 and len(txt) >= 3:
                sp_norm, _ = normalize_name_tag(name_tag, is_lz)
                cl.append((sp_norm, txt.replace("\n", " ")[:80]))

        if in_thread:
            lst = thread_comments[pid]
            if len(lst) >= 60:
                continue
            pcid = 0
            if len(quote) > 4 and quote[0] == "{":
                m = QUOTE_CID_RE.search(quote)
                if m:
                    pcid = int(m.group(1))
                    n_quote_obj += 1
            lst.append({
                "cid": int(cid),
                "text": txt,
                "name_tag": name_tag or "",
                "is_lz": int(is_lz),
                "parent_cid": pcid,
            })
            n_c_kept += 1

    conn.close()
    log(
        f"Pass 3 done ({time.time()-t0:.1f}s): scanned {n_c_scan:,} comments, "
        f"kept {n_c_kept:,} across {len(thread_comments):,} threads, quote_objs={n_quote_obj:,}"
    )

    def format_cited_context(text: str, self_pid: int, include_comments: bool = True, limit: int = 2) -> list[str]:
        snips = []
        for cp in extract_cited_pids(text, self_pid=self_pid, limit=limit):
            info = post_info.get(cp)
            if not info:
                continue
            op_snip = info["text"].replace("\n", " ").strip()[:240]
            block = [f"[引用原洞 #{cp} 洞主：{op_snip}]"]
            if include_comments and cited_top_comments.get(cp):
                c_str = " | ".join(f"{sp}: {ct}" for sp, ct in cited_top_comments[cp][:3])
                block.append(f"  原洞评论：{c_str}")
            snips.append("\n".join(block))
        return snips

    # =========================================================================
    # BONUS: Save archive_holes_v3.json (Top 3,000 god-holes & most-cited 2019-2026)
    # =========================================================================
    log("Exporting archive_holes_v3.json (top 3,000 classic holes 2019-2026)...")
    archive_out = {}
    for p, _ in archive_scores.most_common(3200):
        info = post_info.get(p)
        if not info:
            continue
        archive_out[str(p)] = {
            "pid": p,
            "date": info["date"],
            "text": info["text"][:450],
            "tag": info["tag_name"] or ("神洞" if info["is_god_hole"] else ""),
            "likenum": info["likenum"],
            "reply_count": len(thread_comments.get(p, [])),
            "is_archive": True,
        }
        if len(archive_out) >= 3000:
            break
    arch_path = os.path.join(OUT_DIR, "archive_holes_v3.json")
    with open(arch_path, "w", encoding="utf-8") as f:
        json.dump(archive_out, f, ensure_ascii=False)
    log(f"Saved {len(archive_out):,} archived classic holes -> {arch_path}")

    # =========================================================================
    # STAGE 1 CPT: Build Era-Weighted DFS CPT Dataset (~200K+ threads!)
    # =========================================================================
    log("Building Stage 1 CPT (cpt_v3_full_train.jsonl) from 2019-2026 main corpus...")
    cpt_recent = []
    cpt_mid = []
    cpt_god_priority = []

    for pid in cpt_pid_set:
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or (len(comms) < 2 and p["is_god_hole"] == 0):
            continue
        nodes, roots = build_reply_tree_v3(comms)
        cited_snips = format_cited_context(p["text"], self_pid=pid, include_comments=False, limit=2)
        doc = format_dfs_cpt_thread(p, nodes, roots, cited_snips=cited_snips, max_chars=2600)
        if len(doc) < 75:
            continue
        is_priority = 1 if (p["is_god_hole"] == 1 or pid in top_cited_pids or p["likenum"] >= 120) else 0
        rec = {
            "pid": pid,
            "year": p["year"],
            "is_god_hole": is_priority,
            "text": doc,
        }
        if is_priority:
            # Upweight classic god-holes & top-cited threads 2x
            cpt_god_priority.append(rec)
            cpt_god_priority.append(rec)
        elif p["year"] >= 2024:
            cpt_recent.append(rec)
        elif 2020 <= p["year"] <= 2023:
            cpt_mid.append(rec)

    # Also stream Old Archive (2013-2019) for ~8% historical CPT lore (~16K classic high-like threads)
    log("Streaming old_2013_2019 parquet for historical CPT lore (~8% slice)...")
    cpt_old = []
    old_p_fp = os.path.join(OLD_DIR, "posts.parquet")
    old_c_fp = os.path.join(OLD_DIR, "comments.parquet")
    if os.path.exists(old_p_fp) and os.path.exists(old_c_fp):
        pf_op = pq.ParquetFile(old_p_fp)
        old_posts = {}
        for rg in range(pf_op.num_row_groups):
            tbl = pf_op.read_row_group(rg, columns=["pid", "date", "text", "likenum", "comments_stored"])
            for pid, dt, txt, lk, cs in zip(
                tbl["pid"].to_pylist(),
                tbl["date"].to_pylist(),
                tbl["text"].to_pylist(),
                tbl["likenum"].to_pylist(),
                tbl["comments_stored"].to_pylist(),
            ):
                if (lk or 0) < 10 or (cs or 0) < 3:
                    continue
                s = OLD_CLIENT_TAIL_RE.sub("", str(txt or "")).strip()
                if len(s) < 20 or len(s) > 1000 or has_pii(s) or SPAM_POST_RE.match(s):
                    continue
                old_posts[int(pid)] = {"pid": int(pid), "date": str(dt)[:10], "text": s, "likenum": int(lk or 0)}
        # Cap to top 18,000 by likenum
        top_old_pids = set(sorted(old_posts.keys(), key=lambda x: old_posts[x]["likenum"], reverse=True)[:18000])
        old_comms = defaultdict(list)
        pf_oc = pq.ParquetFile(old_c_fp)
        for rg in range(pf_oc.num_row_groups):
            tbl = pf_oc.read_row_group(rg, columns=["pid", "cid", "text", "is_lz"])
            for pid, cid, txt, lz in zip(
                tbl["pid"].to_pylist(), tbl["cid"].to_pylist(), tbl["text"].to_pylist(), tbl["is_lz"].to_pylist()
            ):
                if pid not in top_old_pids:
                    continue
                lst = old_comms[pid]
                if len(lst) >= 24:
                    continue
                s = OLD_CLIENT_TAIL_RE.sub("", str(txt or "")).strip()
                if len(s) >= 3 and not has_pii(s):
                    lst.append((int(cid), int(lz or 0), s))
        for pid in top_old_pids:
            op = old_posts[pid]
            cs = sorted(old_comms.get(pid, []), key=lambda x: x[0])
            if len(cs) < 2:
                continue
            lines = [f"[北大老树洞 #{pid} | {op['date']}]\n洞主: {op['text']}"]
            total_l = len(lines[0])
            sp_i = 0
            for _, lz, ctxt in cs:
                sp = "洞主" if lz == 1 else FIRST_NAMES[sp_i % 26]
                if lz != 1:
                    sp_i += 1
                line = f"{sp}: {ctxt}"
                if total_l + len(line) + 1 > 2200:
                    break
                lines.append(line)
                total_l += len(line) + 1
            if len(lines) >= 3:
                cpt_old.append({"pid": pid, "year": int(op["date"][:4]) if op["date"][:4].isdigit() else 2017, "is_god_hole": 0, "text": "\n".join(lines)})
        del old_posts, old_comms
    log(f"CPT pools: god_priority(2x)={len(cpt_god_priority):,}, recent(24-26)={len(cpt_recent):,}, mid(20-23)={len(cpt_mid):,}, old(13-19)={len(cpt_old):,}")

    # Era-weighted CPT assembly (~55% recent, ~37% mid, ~8% old)
    rng.shuffle(cpt_recent)
    rng.shuffle(cpt_mid)
    rng.shuffle(cpt_old)
    cpt_records = cpt_god_priority + cpt_recent[:108000] + cpt_mid[:72000] + cpt_old[:16000]
    rng.shuffle(cpt_records)
    cpt_path = os.path.join(OUT_DIR, "cpt_v3_full_train.jsonl")
    total_cpt_chars = 0
    with open(cpt_path, "w", encoding="utf-8") as f:
        for r in cpt_records:
            total_cpt_chars += len(r["text"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Saved CPT v3: {len(cpt_records):,} docs ({total_cpt_chars/1e6:.2f}M chars) -> {cpt_path}")

    # =========================================================================
    # HELD-OUT EVALUATION SETS (Strictly pid % 100 == 99!)
    # =========================================================================
    log("Building held-out v3 evaluation benchmarks (pid % 100 == 99)...")
    eval_dfs_recent = []
    eval_dfs_mid = []
    eval_role_hard = []
    eval_role_gen = []
    eval_div_posts = []
    eval_cite_cases = []

    for pid in sorted(eval_pid_set):
        p = post_info.get(pid)
        comms = thread_comments.get(pid, [])
        if not p or len(comms) < 4:
            continue
        nodes, roots = build_reply_tree_v3(comms)
        cited_snips = format_cited_context(p["text"], self_pid=pid, include_comments=False, limit=2)
        doc = format_dfs_cpt_thread(p, nodes, roots, cited_snips=cited_snips, max_chars=2400)
        if len(doc) >= 80:
            if p["year"] >= 2024:
                eval_dfs_recent.append({"pid": pid, "year": p["year"], "text": doc})
            elif 2020 <= p["year"] <= 2023:
                eval_dfs_mid.append({"pid": pid, "year": p["year"], "text": doc})

        if p["year"] >= 2024 and 15 <= len(p["text"]) <= 180 and len(roots) >= 4:
            eval_div_posts.append({"pid": pid, "tag": p["tag_name"], "post": p["text"]})

        # Held-out cross-hole citation eval cases
        if pid in eval_cite_map and len(eval_cite_cases) < 80:
            snips_full = format_cited_context(p["text"], self_pid=pid, include_comments=True, limit=2)
            good_r = [nodes[r] for r in roots if nodes[r]["is_op"] == 0 and is_good_reply(nodes[r]["text"], 6, 200)]
            if snips_full and good_r:
                eval_cite_cases.append({
                    "pid": pid,
                    "cited_context": "\n".join(snips_full),
                    "post": p["text"],
                    "ref_reply": good_r[0]["text"],
                })

        # Held-out 3-party bystander role-boundary cases (exact name_tag & is_op!)
        for cid, nd in nodes.items():
            pcid = nd["parent_cid"]
            if not pcid:
                continue
            pnd = nodes[pcid]
            if (
                nd["is_op"] == 0
                and pnd["is_op"] == 0
                and nd["speaker"] != pnd["speaker"]
                and is_good_reply(nd["clean_text"], 5, 160)
                and is_good_reply(pnd["clean_text"], 5, 160)
                and not LZ_IMPERSONATION_RE.search(nd["clean_text"])
            ):
                item = {
                    "pid": pid,
                    "year": p["year"],
                    "post": p["text"],
                    "alice_name": pnd["speaker"],
                    "alice_text": pnd["clean_text"],
                    "bob_name": nd["speaker"],
                    "ref_bob_reply": nd["clean_text"],
                    "is_dz_cheer_trap": bool(DIRECT_TO_LZ_RE.search(pnd["clean_text"])),
                }
                if item["is_dz_cheer_trap"]:
                    eval_role_hard.append(item)
                else:
                    eval_role_gen.append(item)
                break

    rng.shuffle(eval_dfs_recent)
    rng.shuffle(eval_dfs_mid)
    rng.shuffle(eval_role_hard)
    rng.shuffle(eval_role_gen)
    rng.shuffle(eval_div_posts)
    rng.shuffle(eval_cite_cases)
    rng.shuffle(multitag_eval)

    def dump_jsonl(path, items):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    dump_jsonl(os.path.join(OUT_DIR, "eval_v3_heldout_dfs_recent.jsonl"), eval_dfs_recent[:600])
    dump_jsonl(os.path.join(OUT_DIR, "eval_v3_heldout_dfs_mid.jsonl"), eval_dfs_mid[:400])
    eval_role_all = eval_role_hard[:45] + eval_role_gen[:35]
    rng.shuffle(eval_role_all)
    dump_jsonl(os.path.join(OUT_DIR, "eval_v3_role_boundary.jsonl"), eval_role_all)
    dump_jsonl(os.path.join(OUT_DIR, "eval_v3_diversity_posts.jsonl"), eval_div_posts[:30])
    dump_jsonl(os.path.join(OUT_DIR, "eval_v3_citation_reply.jsonl"), eval_cite_cases[:40])

    mt_eval_items = []
    for pid, s, htags, tname in multitag_eval[:40]:
        mt_eval_items.append({
            "pid": pid,
            "prompt": build_post_author_prompt(s, htags, tname, rng, want_tags=True),
            "ref_post": s,
            "ref_tags": htags,
        })
    dump_jsonl(os.path.join(OUT_DIR, "eval_v3_multitag_posts.jsonl"), mt_eval_items)
    log(
        f"Saved v3 held-out evals: dfs_recent={min(600,len(eval_dfs_recent))}, "
        f"dfs_mid={min(400,len(eval_dfs_mid))}, role={len(eval_role_all)} "
        f"(hard={sum(x['is_dz_cheer_trap'] for x in eval_role_all)}), "
        f"multitag={len(mt_eval_items)}, cite={min(40,len(eval_cite_cases))}, div={min(30,len(eval_div_posts))}"
    )

    # =========================================================================
    # STAGE 2 SFT: 8-Family Pure Tree-Chain + Multi-#tag + Cross-Hole Citations
    # =========================================================================
    log("Extracting 8-family Stage 2 SFT pools...")
    fam_a = defaultdict(list)       # 1st-floor direct reactions
    fam_b1 = []                     # Pure 2-party chains (exact speaker continuity!)
    fam_b2 = []                     # Explicit OP replies
    fam_c_hard = []                 # 3-party hard dz-cheer traps
    fam_c_gen = []                  # 3-party general bystander-to-bystander
    fam_d_div = []                  # In-thread sibling diversity
    fam_e1_multitag = []            # Multi-#tag post authoring
    fam_e2_plain_post = []          # Authentic tag-free post authoring
    fam_f_cite = []                 # Cross-hole citation commentary

    sft_pids_shuffled = list(sft_pid_set)
    # Prioritize 2024-2026 (~75%) over 2020-2023 (~25%)
    sft_recent_list = [p for p in sft_pids_shuffled if p in post_info and post_info[p]["year"] >= 2024]
    sft_mid_list = [p for p in sft_pids_shuffled if p in post_info and 2020 <= post_info[p]["year"] <= 2023]
    rng.shuffle(sft_recent_list)
    rng.shuffle(sft_mid_list)
    # Interleave 3 recent : 1 mid so every family naturally gets ~75% 2024-2026 / ~25% 2020-2023!
    ordered_sft_pids = []
    ir = im = 0
    while ir < len(sft_recent_list) or im < len(sft_mid_list):
        for _ in range(3):
            if ir < len(sft_recent_list):
                ordered_sft_pids.append(sft_recent_list[ir])
                ir += 1
        if im < len(sft_mid_list):
            ordered_sft_pids.append(sft_mid_list[im])
            im += 1

    for pid in ordered_sft_pids:
        p = post_info.get(pid)
        if not p:
            continue
        post_text = p["text"]

        # --- Family E1: Multi-#tag post authoring (from real >=2 #tag posts!) ---
        if len(fam_e1_multitag) < 6000 and 16 <= len(post_text) <= 320 and "#" in post_text:
            htags = extract_inline_hashtags(post_text)
            if 2 <= len(htags) <= 7 and not extract_cited_pids(post_text, self_pid=pid):
                prompt = build_post_author_prompt(post_text, htags, p["tag_name"], rng, want_tags=True)
                sp = rng.choice(POST_AUTHOR_SYS)
                fam_e1_multitag.append({
                    "source": "v3_post_multitag",
                    "pid": pid,
                    "messages": [
                        {"role": "system", "content": sp},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": post_text},
                    ],
                })

        # --- Family E2: Authentic tag-free post authoring (2024-2026) ---
        if (
            len(fam_e2_plain_post) < 4000
            and p["year"] >= 2024
            and 15 <= len(post_text) <= 220
            and "#" not in post_text
            and p["likenum"] >= 4
        ):
            prompt = build_post_author_prompt(post_text, [], p["tag_name"], rng, want_tags=False)
            sp = rng.choice(POST_AUTHOR_SYS)
            fam_e2_plain_post.append({
                "source": "v3_post_plain",
                "pid": pid,
                "messages": [
                    {"role": "system", "content": sp},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": post_text},
                ],
            })

        comms = thread_comments.get(pid, [])
        if len(comms) < 2 or len(post_text) > 450:
            continue

        nodes, roots = build_reply_tree_v3(comms)
        good_roots = [nodes[r] for r in roots if nodes[r]["is_op"] == 0 and is_good_reply(nodes[r]["text"], 5, 220)]

        # --- Family F: Cross-Hole Citation Commentary (exact live format!) ---
        if pid in sft_cite_map and len(fam_f_cite) < 5500 and good_roots:
            snips = format_cited_context(post_text, self_pid=pid, include_comments=True, limit=2)
            if snips:
                cand = rng.choice(good_roots)
                sp = "" if rng.random() < 0.50 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
                user_content = "\n".join(snips) + "\n" + post_text
                msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": cand["text"]},
                ]
                fam_f_cite.append({"source": "v3_cross_hole_cite", "pid": pid, "messages": msgs})

        # --- Family A: 1st-floor direct reactions ---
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
            if len(fam_a[bk]) < 4000:
                sp = "" if rng.random() < 0.58 else rng.choice(CASUAL_BYSTANDER_SYS[1:])
                msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                    {"role": "user", "content": post_text},
                    {"role": "assistant", "content": txt},
                ]
                fam_a[bk].append({"source": f"v3_first_{bk}", "pid": pid, "messages": msgs})

        # --- Family D: In-thread sibling diversity ---
        if len(good_roots) >= 4 and len(fam_d_div) < 7000:
            chosen_sibs = good_roots[: min(len(good_roots), 5)]
            target = chosen_sibs[-1]
            priors = chosen_sibs[:-1]
            max_sim = max(difflib.SequenceMatcher(None, target["text"], pr["text"]).ratio() for pr in priors)
            if max_sim < 0.38:
                lines = [f"洞主: {post_text}"]
                for pr in priors:
                    lines.append(f"{pr['speaker']}: {pr['text']}")
                cue = f"\n\n（你是路人洞友{target['speaker']}，直接回洞主一句，别和楼上说重样）"
                fam_d_div.append({
                    "source": "v3_sibling_diversity",
                    "pid": pid,
                    "messages": [
                        {"role": "system", "content": rng.choice(BYSTANDER_THREE_PARTY_SYS)},
                        {"role": "user", "content": "\n".join(lines) + cue},
                        {"role": "assistant", "content": target["text"]},
                    ],
                })

        # --- Root-to-leaf chains for Families B1, B2, C ---
        chains = extract_root_to_leaf_chains(nodes, roots, min_depth=2, max_depth=6)
        b1_done = len(fam_b1) >= 10000
        b2_done = len(fam_b2) >= 4500
        c_done = len(fam_c_hard) >= 4000 and len(fam_c_gen) >= 8000

        for ch in chains:
            # Family B1: Pure 2-party back-and-forth with EXACT speaker identity continuity!
            if (
                not b1_done
                and len(ch) >= 3
                and ch[0]["is_op"] == 0
                and ch[1]["is_op"] == 1
                and ch[2]["is_op"] == 0
                and ch[0]["speaker"] == ch[2]["speaker"]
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
                if (
                    len(ch) >= 5
                    and ch[3]["is_op"] == 1
                    and ch[4]["is_op"] == 0
                    and ch[4]["speaker"] == ch[0]["speaker"]
                    and len(ch[3]["clean_text"]) >= 3
                    and is_good_reply(ch[4]["clean_text"], 5, 220)
                ):
                    msgs.append({"role": "user", "content": ch[3]["clean_text"]})
                    msgs.append({"role": "assistant", "content": ch[4]["clean_text"]})
                fam_b1.append({"source": "v3_2party_bystander", "pid": pid, "messages": msgs})
                b1_done = True

            # Family B2: Explicit OP reply
            if (
                not b2_done
                and len(ch) >= 2
                and ch[0]["is_op"] == 0
                and ch[1]["is_op"] == 1
                and is_good_reply(ch[0]["clean_text"], 5, 200)
                and is_good_reply(ch[1]["clean_text"], 6, 200)
            ):
                transcript = f"洞主: {post_text}\n{ch[0]['speaker']}: {ch[0]['clean_text']}"
                cue = f"\n\n（作为洞主直接回 {ch[0]['speaker']} 一句）"
                fam_b2.append({
                    "source": "v3_op_reply",
                    "pid": pid,
                    "messages": [
                        {"role": "system", "content": rng.choice(OP_ROLE_SYS)},
                        {"role": "user", "content": transcript + cue},
                        {"role": "assistant", "content": ch[1]["clean_text"]},
                    ],
                })
                b2_done = True

            # Family C: Pure 3-party bystander-to-bystander (verified different non-OP speakers!)
            if not c_done:
                for step_i in range(1, len(ch)):
                    prev_nd = ch[step_i - 1]
                    cur_nd = ch[step_i]
                    if (
                        prev_nd["is_op"] == 0
                        and cur_nd["is_op"] == 0
                        and prev_nd["speaker"] != cur_nd["speaker"]
                        and is_good_reply(prev_nd["clean_text"], 5, 200)
                        and is_good_reply(cur_nd["clean_text"], 5, 200)
                        and not LZ_IMPERSONATION_RE.search(cur_nd["clean_text"])
                    ):
                        lines = [f"洞主: {post_text}"]
                        for k in range(step_i):
                            knd = ch[k]
                            if k == 0:
                                lines.append(f"{knd['speaker']}: {knd['clean_text']}")
                            else:
                                lines.append(f"{knd['speaker']} Re {ch[k-1]['speaker']}: {knd['clean_text']}")
                        cue = f"\n\n（你是路人洞友{cur_nd['speaker']}，顺着接茬回 {prev_nd['speaker']} 一句）"
                        is_hard = bool(DIRECT_TO_LZ_RE.search(prev_nd["clean_text"]))
                        rec = {
                            "source": "v3_3party_hard_trap" if is_hard else "v3_3party_bystander",
                            "pid": pid,
                            "messages": [
                                {"role": "system", "content": rng.choice(BYSTANDER_THREE_PARTY_SYS)},
                                {"role": "user", "content": "\n".join(lines) + cue},
                                {"role": "assistant", "content": cur_nd["clean_text"]},
                            ],
                        }
                        if is_hard and len(fam_c_hard) < 4000:
                            fam_c_hard.append(rec)
                            c_done = True
                            break
                        elif not is_hard and len(fam_c_gen) < 8000:
                            fam_c_gen.append(rec)
                            c_done = True
                            break

    log(
        f"Extracted SFT pools: A={sum(len(v) for v in fam_a.values()):,}, "
        f"B1={len(fam_b1):,}, B2={len(fam_b2):,}, C_hard={len(fam_c_hard):,}, C_gen={len(fam_c_gen):,}, "
        f"D_div={len(fam_d_div):,}, E1_mt={len(fam_e1_multitag):,}, E2_plain={len(fam_e2_plain_post):,}, "
        f"F_cite={len(fam_f_cite):,}"
    )

    # =========================================================================
    # ASSEMBLE BALANCED 8-FAMILY SFT v3 (~62,500 SAMPLES)
    # =========================================================================
    final_sft = []

    # A: 10,500 balanced 1st-floor
    for bk, q in [("banter", 2500), ("advice", 2400), ("comfort", 1800), ("love", 1600), ("other", 2200)]:
        pool = fam_a[bk]
        rng.shuffle(pool)
        final_sft.extend(pool[:q])

    # B1: 8,500 pure 2-party chains
    rng.shuffle(fam_b1)
    final_sft.extend(fam_b1[:8500])

    # B2: 3,500 explicit OP replies
    rng.shuffle(fam_b2)
    final_sft.extend(fam_b2[:3500])

    # C: 9,500 3-party bystander (3,000 hard dz-cheer traps + 6,500 general)
    rng.shuffle(fam_c_hard)
    rng.shuffle(fam_c_gen)
    final_sft.extend(fam_c_hard[:3000])
    final_sft.extend(fam_c_gen[:6500])

    # D: 5,500 sibling diversity
    rng.shuffle(fam_d_div)
    final_sft.extend(fam_d_div[:5500])

    # E: 7,000 Treehole post authoring (4,000 multi-#tag + 3,000 plain)
    rng.shuffle(fam_e1_multitag)
    rng.shuffle(fam_e2_plain_post)
    final_sft.extend(fam_e1_multitag[:4000])
    final_sft.extend(fam_e2_plain_post[:3000])

    # F: 4,500 Cross-hole citation commentary
    rng.shuffle(fam_f_cite)
    final_sft.extend(fam_f_cite[:4500])

    # G: Slang, campus lore & 7-year god-hole memory (~3,800 samples)
    god_mem_pool = [post_info[p] for p in god_train_pids if p in post_info]
    fam_g = build_v3_slang_and_memory_sft(god_mem_pool, rng)
    final_sft.extend(fam_g)

    # H1: MMBench_CN VQA train replay (350 x 4 = 1,400 to keep native vision > 91%)
    mm_fp = os.path.join(V1_DATA_DIR, "sft_vision_vqa_replay.jsonl")
    if os.path.exists(mm_fp):
        mm_rows = [json.loads(l) for l in open(mm_fp, "r", encoding="utf-8") if l.strip()]
        for _ in range(4):
            final_sft.extend(mm_rows)

    # H2: Punctuation-naturalized Multimodal 看图锐评 (657 x 4 = 2,628)
    vis_fp = os.path.join(V1_DATA_DIR, "sft_enriched_vision_treehole.jsonl")
    if os.path.exists(vis_fp):
        vis_rows = [json.loads(l) for l in open(vis_fp, "r", encoding="utf-8") if l.strip()]
        for _ in range(4):
            for r in vis_rows:
                new_msgs = []
                for m in r["messages"]:
                    if m["role"] == "system":
                        if rng.random() < 0.45:
                            new_msgs.append({"role": "system", "content": rng.choice(CASUAL_BYSTANDER_SYS[1:])})
                    elif m["role"] == "assistant":
                        new_msgs.append({"role": "assistant", "content": naturalize_punctuation(m["content"], rng, 0.04)})
                    else:
                        new_msgs.append(m)
                final_sft.append({
                    "source": "v3_vision_treehole",
                    "image_path": r.get("image_path"),
                    "messages": new_msgs,
                })

    # H3: General Chinese COIG-CQIA anchor (4,200 unique samples)
    coig_rows = load_coig_samples(rng, target_n=4200)
    final_sft.extend(coig_rows)

    rng.shuffle(final_sft)

    # Audit final SFT quality (punctuation & zero PII!)
    src_counts = Counter(r["source"] for r in final_sft)
    th_outs = []
    vis_outs = []
    pii_leaks = 0
    for r in final_sft:
        ans = r["messages"][-1]["content"]
        if not isinstance(ans, str):
            continue
        if has_pii(ans):
            pii_leaks += 1
        if r["source"] == "v3_vision_treehole":
            vis_outs.append(ans)
        elif r["source"].startswith("v3_") and r["source"] != "v3_coig_anchor":
            th_outs.append(ans)

    def p_rate(lst):
        n = max(len(lst), 1)
        ep = sum(1 for x in lst if x.strip().endswith("。")) / n * 100
        nep = sum(1 for x in lst if x.strip() and x.strip()[-1] not in "。！？!?.,~～…") / n * 100
        return round(ep, 2), round(nep, 2)

    sft_path = os.path.join(OUT_DIR, "sft_v3_8fam_train.jsonl")
    dump_jsonl(sft_path, final_sft)

    summary = {
        "total_cpt_docs": len(cpt_records),
        "cpt_chars_M": round(total_cpt_chars / 1e6, 2),
        "total_sft": len(final_sft),
        "sft_pii_leaks": pii_leaks,
        "archive_holes_count": len(archive_out),
        "source_breakdown": dict(src_counts),
        "treehole_sft_trailing_period_pct": p_rate(th_outs)[0],
        "treehole_sft_no_end_punct_pct": p_rate(th_outs)[1],
        "vision_roast_trailing_period_pct": p_rate(vis_outs)[0],
        "vision_roast_no_end_punct_pct": p_rate(vis_outs)[1],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "v3_curation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("DONE v3 Full-Corpus Curation!\n" + json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
