#!/usr/bin/env python3
"""
PKU Treehole Deep Text Mining Analysis (Full Corpus: 2.63M posts + 12.08M comments + Old Era)
Complements L0-L4 baseline analysis and directly produces structured assets for Post-training:
  - Module A: Corpus overview, god-holes (is_god_hole), and interaction dynamics
  - Module B: Slang / acronym / Chinese PMI+entropy new-word discovery + era slang shift + context bank
  - Module C: Monthly event burst detection (2024-2026) & #pid cross-hole citation network
  - Module D: 12.08M comment dialogue tree structure, response latency & pragmatic style profiling
  - Module E: 6 publication-quality Chinese visualizations (300 DPI)
"""

import os
import re
import gc
import json
import math
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import jieba
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib import font_manager

# ---------------- Configuration ----------------
DATA_DIR = os.environ.get("TREEHOLE_DATA_DIR", "/mnt/zhitai/yzl/pku_treehole/data")
OUT_DIR = os.environ.get("TREEHOLE_MINING_OUT", "/mnt/zhitai/yzl/pku_treehole/outputs/mining")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Configure Chinese font cleanly
for cand in ["Noto Sans CJK SC", "Noto Sans CJK TC", "Droid Sans Fallback", "SimHei", "Microsoft YaHei"]:
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 300

PALETTE = ["#2563EB", "#E11D48", "#059669", "#D97706", "#7C3AED", "#0891B2", "#EA580C", "#4B5563"]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_word_list(path: str, first_col_only: bool = True) -> set:
    if not os.path.exists(path):
        return set()
    res = set()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if first_col_only:
                s = s.split()[0]
            res.add(s)
    return res


# Common English stop/noise words to exclude from acronym slang candidates
COMMON_EN_STOP = {
    "the", "and", "for", "that", "this", "with", "you", "are", "was", "were", "have", "has", "had",
    "not", "but", "all", "can", "from", "they", "will", "one", "out", "about", "what", "when", "who",
    "how", "why", "where", "which", "your", "their", "there", "here", "just", "like", "know", "get",
    "good", "very", "more", "some", "time", "only", "also", "into", "over", "back", "now", "well",
    "even", "way", "new", "want", "because", "any", "these", "give", "day", "most", "use", "make",
    "than", "first", "been", "its", "our", "two", "see", "could", "would", "should", "may", "might",
    "must", "need", "too", "really", "still", "let", "yes", "no", "ok", "okay", "hi", "hello", "hey",
    "bye", "thanks", "thank", "please", "sorry", "love", "life", "work", "school", "student", "people",
    "year", "years", "today", "tomorrow", "night", "morning", "happy", "best", "nice", "great", "much",
    "http", "https", "www", "com", "cn", "edu", "org", "net", "html", "htm", "php", "asp", "jsp",
    "jpg", "jpeg", "png", "gif", "webp", "mp4", "mp3", "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
    "zip", "rar", "txt", "csv", "json", "xml", "url", "api", "app", "web", "ios", "mac", "win", "exe",
    "test", "null", "none", "true", "false", "nan", "err", "error", "http", "from", "utf", "img", "src",
    "re", "to", "in", "on", "at", "of", "by", "as", "is", "it", "be", "or", "an", "if", "do", "so", "up",
    "me", "my", "we", "us", "he", "she", "him", "her", "his", "am", "go", "oh", "ah", "ha", "la", "da",
    "pm", "am", "vs", "etc", "eg", "ie", "no", "id", "ip", "os", "ui", "ux", "pc", "tv", "cd", "ac", "dc",
    "one", "two", "three", "four", "five", "six", "ten", "top", "end", "big", "old", "man", "boy", "girl",
    "post", "page", "link", "code", "file", "data", "list", "line", "name", "type", "text", "view", "open",
    "home", "help", "info", "news", "blog", "wiki", "mail", "chat", "call", "play", "game", "book", "room",
    "food", "wait", "stop", "keep", "take", "come", "look", "feel", "find", "tell", "talk", "read", "write",
    "show", "try", "ask", "put", "run", "set", "add", "buy", "pay", "eat", "hot", "bad", "sad", "mad", "fun",
    "free", "full", "hard", "easy", "high", "low", "long", "fast", "slow", "real", "true", "sure", "fine",
    "cool", "cute", "dear", "miss", "hope", "wish", "hate", "care", "mind", "self", "same", "next", "last",
    "each", "both", "such", "many", "much", "less", "ever", "then", "than", "else", "only", "just", "also",
    "bookmark", "pku", "thu", "mit", "cmu", "stanford", "harvard", "berkeley", "oxford", "cambridge",
    "python", "java", "cpp", "rust", "linux", "windows", "macos", "android", "iphone", "ipad", "apple",
    "google", "github", "wechat", "bilibili", "weibo", "zhihu", "douyin", "tiktok", "youtube", "twitter",
    "reddit", "steam", "switch", "sony", "nike", "adidas", "uniqlo", "starbucks", "kfc", "mcdonald",
    "english", "chinese", "math", "physics", "chemistry", "biology", "history", "music", "movie", "anime",
    "coffee", "tea", "milk", "cake", "beer", "wine", "club", "team", "band", "live", "show", "tour", "trip",
    "hotel", "train", "bus", "car", "bike", "walk", "gym", "swim", "yoga", "dance", "sing", "draw", "photo",
    "video", "audio", "voice", "sound", "light", "dark", "blue", "red", "green", "black", "white", "pink",
    "gold", "star", "moon", "sun", "rain", "snow", "wind", "tree", "park", "lake", "hill", "city", "town",
    "world", "china", "beijing", "shanghai", "hongkong", "japan", "korea", "usa", "uk", "eu",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "email", "phone", "missed", "student", "idcard", "span", "div", "href", "class", "style",
    "share", "index", "detail", "content", "article", "thread", "comment", "reply", "delete", "remove",
    "update", "create", "check", "start", "close", "click", "press", "enter", "shift", "space", "clear",
    "haha", "hahaha", "hahahaha", "hehe", "wow", "yay", "wtf", "lol", "omg", "rip", "fyi", "btw", "imo",
}

# Known PKU Treehole slang glossary seed (for automatic annotation & coverage stats; discovery finds many more!)
KNOWN_PKU_GLOSSARY = {
    "dz": ("洞主", "树洞发帖人（相当于楼主）"),
    "cz": ("层主", "评论区某一楼层的回复者"),
    "re": ("回复", "老/新树洞常用的回复前缀，如 Re Alice"),
    "popi": ("匿名问答洞", "源自Popi匿名提问箱，北大树洞中指开匿名问答互动/交友帖（如popi♀/popi♂/给给popi）"),
    "npy": ("男朋友/女朋友", "拼音首字母缩写（男女朋友通用）"),
    "nvpy": ("女朋友", "拼音缩写"),
    "nanpy": ("男朋友", "拼音缩写"),
    "xgg": ("小哥哥", "对男生的昵称/捞人常用词"),
    "xjj": ("小姐姐", "对女生的昵称/捞人常用词"),
    "pljj": ("漂亮姐姐", "称赞/捞女生常用词"),
    "plgg": ("漂亮哥哥", "称赞/捞男生常用词"),
    "tla": ("谈恋爱", "拼音首字母缩写"),
    "patpat": ("拍拍安慰", "树洞经典安慰用语，表示摸头/拍肩安慰"),
    "qdb": ("邱德拔体育馆", "北大校内体育馆缩写"),
    "yxb": ("医学部", "北京大学医学部（北医）缩写"),
    "xk": ("信科/选课", "信息科学技术学院或选课缩写（依语境）"),
    "eecs": ("信科", "原信息科学技术学院英文缩写"),
    "ics": ("计算机系统导论", "北大信科著名硬核神课 Introduction to Computer Systems"),
    "yp": ("元培学院", "北京大学元培学院缩写"),
    "gsm": ("光华管理学院", "Guanghua School of Management"),
    "nsd": ("国家发展研究院", "National School of Development"),
    "sms": ("数学科学学院", "School of Mathematical Sciences（数院）"),
    "kml": ("康美乐健身房", "位于理教的北大校内健身房简称"),
    "fy": ("法学院", "北京大学法学院简称"),
    "rw": ("软微学院", "北京大学软件与微电子学院简称"),
    "jy": ("经院/家园食堂", "经济学院（或家园食堂）简称"),
    "wy": ("物院/外院", "物理学院或外国语学院简称"),
    "wl": ("万柳公寓/物理", "万柳学区或物理学院缩写"),
    "cc": ("畅春园/畅春新园", "校内宿舍区简称"),
    "ccxy": ("畅春新园", "北大宿舍区缩写"),
    "zgxy": ("中关新园", "北大宿舍区缩写"),
    "tpdate": ("TPDate 校友交友平台", "北大/清华校友圈热门交友匹配小程序"),
    "pf": ("Pass/Fail / 破防", "北大成绩计分方式 P/F（不计绩点）或情绪“破防”"),
    "ddl": ("Deadline 截止日期", "作业/论文/申请截止日期"),
    "gpa": ("平均学分绩点", "选课/保研/出国核心指标"),
    "bhys": ("不好意思", "拼音首字母缩写"),
    "dbq": ("对不起", "拼音首字母缩写"),
    "u1s1": ("有一说一", "谐音缩写"),
    "srds": ("虽然但是", "拼音首字母缩写"),
    "yyds": ("永远的神", "网络热词缩写"),
    "yygq": ("阴阳怪气", "拼音首字母缩写"),
    "dddd": ("懂的都懂", "拼音首字母缩写"),
    "bdjw": ("不懂就问", "拼音首字母缩写"),
    "xhs": ("小红书", "社交平台缩写"),
    "vx": ("微信", "联系方式缩写"),
    "wx": ("微信", "联系方式缩写"),
    "qq": ("QQ", "联系方式"),
    "lxfs": ("联系方式", "捞人/交易常用缩写"),
    "cy": ("插眼", "留言占位以便后续回看（蹲后续）"),
    "emo": ("情绪低落/抑郁", "深夜树洞高频情绪词"),
    "crush": ("短暂心动的对象", "情感帖高频词"),
    "offer": ("录用通知", "求职/申研高频词"),
    "qwq": ("哭泣/卖萌颜文字", "树洞常见可爱语气颜文字"),
    "qaq": ("哭泣颜文字", "表示委屈/难过"),
    "orz": ("跪拜/佩服", "象形颜文字"),
    "nsfw": ("不适于工作场合", "敏感/尺度提示标签"),
    "op": ("原帖主/原神", "依语境指 Original Poster 或游戏"),
    "mbti": ("性格测试类型", "树洞交友/吐槽高频标签（如 INFP/INTJ/ENFP）"),
    "intj": ("MBTI 建筑师型人格", "树洞交友高频词"),
    "infp": ("MBTI 调停者型人格", "树洞交友高频词"),
    "intp": ("MBTI 逻辑学家型人格", "树洞交友高频词"),
    "enfp": ("MBTI 竞选者型人格", "树洞交友高频词"),
    "istj": ("MBTI 物流师型人格", "树洞交友高频词"),
    "entp": ("MBTI 辩论家型人格", "树洞交友高频词"),
    "infj": ("MBTI 提倡者型人格", "树洞交友高频词"),
    "enfj": ("MBTI 主人公型人格", "树洞交友高频词"),
    "gg": ("哥哥/完蛋了", "依语境指男生或考试/面试凉了"),
    "mm": ("妹妹/美眉", "女生简称"),
    "sz": ("思政/素拓/深圳", "依语境"),
    "bj": ("百讲/北京", "百周年纪念讲堂或北京"),
    "tsg": ("图书馆", "北大图书馆缩写"),
    "xyy": ("校医院", "北大校医院缩写"),
    "tyk": ("体育课", "选课高频缩写"),
    "zyx": ("专业选修/自由选", "选课相关缩写"),
    "txk": ("通选课", "北大通识选修课缩写"),
    "gxk": ("公选课", "公共选修课缩写"),
    "sxy": ("双学位", "北大双学位缩写"),
    "fxy": ("法学院", "北京大学法学院缩写"),
    "jgy": ("经院/教工园", "经济学院等缩写"),
    "sgy": ("数院/生科", "院系缩写"),
    "ai": ("人工智能", "2024-2026 树洞爆发第一热词"),
    "llm": ("大语言模型", "科研/实习/求职热词"),
    "vlm": ("视觉语言模型", "科研热词"),
    "rl": ("强化学习", "科研热词"),
    "sft": ("监督微调", "AI 科研/实习热词"),
    "cv": ("计算机视觉/简历", "依语境指方向或简历"),
    "nlp": ("自然语言处理", "科研/求职方向"),
    "rag": ("检索增强生成", "AI 技术词"),
    "agent": ("智能体", "2025-2026 树洞增速最快 AI 词之一"),
    "codex": ("代码 Agent 工具", "2026 树洞编程热词"),
    "claude": ("Claude 大模型", "2025-2026 树洞高热工具词"),
    "deepseek": ("DeepSeek 大模型", "2025-2026 现象级国产大模型热词"),
    "gpt": ("ChatGPT / GPT", "通用 AI 工具词"),
    "cursor": ("Cursor AI 编程工具", "科研/写代码高频词"),
    "phd": ("博士学位", "申博/直博讨论高频词"),
    "ra": ("科研助理 Research Assistant", "科研招募/套磁高频词"),
    "ta": ("助教 Teaching Assistant", "课程/兼职高频词"),
    "pta": ("兼职实习 Part-Time Assistant", "咨询/金融实习高频词"),
    "ibd": ("投行部", "金融求职高频词"),
    "pe": ("私募股权/体育", "金融求职或体育缩写"),
    "vc": ("风险投资", "金融/创投高频词"),
    "mbb": ("麦肯锡/贝恩/波士顿咨询", "顶级咨询求职缩写"),
    "quant": ("量化金融", "北大数院/信科/光华求职高频词"),
    "hft": ("高频交易", "量化求职热词"),
    "sde": ("软件开发工程师", "互联网求职高频词"),
    "pm": ("产品经理/项目经理", "求职高频词"),
    "hr": ("人力资源", "求职面试高频词"),
    "oc": ("Offer Call / 原创角色", "求职口头录用通知或二次元原创角色"),
    "hc": ("Headcount 招聘名额", "秋招/春招高频词"),
    "kpi": ("绩效考核/KPI面", "求职面试高频词"),
    "bg": ("Background 个人背景", "保研/留学/求职定位帖高频词"),
    "rk": ("Rank 专业排名", "保研/绩点排名缩写"),
    "top": ("头部/前几名", "排名/院校缩写"),
    "c9": ("C9 联盟高校", "升学/对比讨论高频词"),
    "diy": ("自己申请留学", "留学申请高频词"),
    "toefl": ("托福", "留学语言考试"),
    "ielts": ("雅思", "留学语言考试"),
    "gre": ("GRE 考试", "留学考试"),
    "pua": ("精神控制/打压", "导师/职场/情感吐槽高频词"),
    "bt": ("变态/BT下载", "依语境"),
    "sb": ("傻逼（粗口吐槽）", "情绪宣泄常见缩写"),
    "tmd": ("他妈的（粗口吐槽）", "情绪宣泄常见缩写"),
    "nm": ("你妈/尼玛（粗口）", "情绪宣泄常见缩写"),
    "nmd": ("尼玛的", "情绪宣泄常见缩写"),
    "woc": ("卧槽", "感叹词缩写"),
    "wc": ("卧槽/厕所", "感叹词缩写"),
    "nb": ("牛逼", "称赞感叹缩写"),
    "awsl": ("啊我死了", "夸可爱/激动的二次元缩写"),
    "xswl": ("笑死我了", "大笑缩写"),
    "nsdd": ("你说得对", "同意/敷衍缩写"),
    "plmm": ("漂亮妹妹", "称赞/捞女生缩写"),
    "giegie": ("哥哥（调侃语气）", "网络玩梗词"),
    "geigei": ("给给（同性恋/gay谐音）", "树洞交友/捞人常见词"),
    "gay": ("男同性恋", "树洞交友常见词"),
    "les": ("女同性恋", "树洞交友常见词"),
    "bi": ("双性恋", "树洞交友常见词"),
    "mtf": ("跨性别女性", "树洞多元群体讨论词"),
    "cos": ("角色扮演 Cosplay", "二次元社团/活动高频词"),
    "cp": ("配对 Couple", "磕CP/二次元/情感高频词"),
    "oc": ("Offer Call / 原创角色", "求职或二次元高频词"),
    "bgm": ("背景音乐", "日常高频词"),
    "live": ("实况/演出", "校园演出/拍照"),
    "vlog": ("视频博客", "日常记录"),
    "citywalk": ("城市漫步", "周末出游高频词"),
    "kpop": ("韩国流行音乐", "追星/社团高频词"),
    "jpop": ("日本流行音乐", "音乐高频词"),
    "acg": ("二次元动漫游戏", "兴趣圈层词"),
    "galgame": ("美少女文字冒险游戏", "二次元高频词"),
    "dota": ("DOTA 游戏", "开黑捞人词"),
    "lol": ("英雄联盟", "开黑捞人词"),
    "csgo": ("CS:GO / CS2", "开黑捞人词"),
    "apex": ("Apex 英雄", "开黑捞人词"),
    "mc": ("我的世界 Minecraft", "游戏词"),
    "egg": ("蛋/彩蛋", "语境相关"),
    "bug": ("程序漏洞/离谱问题", "日常高频词"),
    "buff": ("增益/叠buff", "树洞高频网络语"),
    "debuff": ("减益", "树洞高频网络语"),
    "flag": ("立 Flag", "树洞高频网络语"),
    "cue": ("提到/点名", "树洞高频网络语"),
    "get": ("领会到/get到", "树洞高频网络语"),
    "hold": ("撑住/hold住", "树洞高频网络语"),
    "check": ("核对/检查", "日常高频词"),
    "sense": ("感觉/科研品味", "科研讨论高频词"),
    "idea": ("想法/科研点子", "科研讨论高频词"),
    "paper": ("论文", "科研讨论高频词"),
    "poster": ("海报/学术展板", "科研会议高频词"),
    "pre": ("Presentation 课堂展示", "大学生高频痛点词"),
    "quiz": ("随堂小测", "课程高频词"),
    "lab": ("实验室/实验作业", "信科/理工科高频词"),
    "hw": ("Homework 作业", "课程高频词"),
    "proj": ("Project 课程大作业", "课程高频词"),
    "midterm": ("期中考试", "课程高频词"),
    "final": ("期末考试", "课程高频词"),
    "review": ("审稿/复盘", "科研/求职高频词"),
    "rebuttal": ("论文审稿回复", "顶会投稿高频词"),
    "icml": ("机器学习顶会 ICML", "AI 科研高频词"),
    "neurips": ("神经信息处理顶会 NeurIPS", "AI 科研高频词"),
    "iclr": ("表征学习顶会 ICLR", "AI 科研高频词"),
    "cvpr": ("计算机视觉顶会 CVPR", "AI 科研高频词"),
    "acl": ("自然语言处理顶会 ACL", "AI 科研高频词"),
    "aaai": ("人工智能顶会 AAAI", "AI 科研高频词"),
}


def monroe_log_odds_balanced(c1: Counter, c2: Counter, alpha0: float = 500.0, min_total: int = 30):
    """Balanced-prior Monroe et al. (2008) log-odds ratio with informative Dirichlet prior."""
    vocab = [w for w in (set(c1) | set(c2)) if c1[w] + c2[w] >= min_total]
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0 or not vocab:
        return []
    # Balanced prior: average relative frequency across both groups
    rows = []
    for w in vocab:
        p1 = c1[w] / n1
        p2 = c2[w] / n2
        pw = 0.5 * (p1 + p2)
        aw = max(alpha0 * pw, 0.5)
        y1, y2 = c1[w], c2[w]
        num1 = y1 + aw
        den1 = (n1 + alpha0) - num1
        num2 = y2 + aw
        den2 = (n2 + alpha0) - num2
        if den1 <= 0 or den2 <= 0:
            continue
        delta = math.log(num1 / den1) - math.log(num2 / den2)
        var = 1.0 / num1 + 1.0 / num2
        z = delta / math.sqrt(var)
        rows.append((w, z, delta, y1, y2, p1 * 10000, p2 * 10000))
    rows.sort(key=lambda x: x[1], reverse=True)
    return rows


def main():
    t_start = time.time()
    log("Loading userdict & stopwords...")
    userdict_path = os.path.join(DATA_DIR, "common/userdict.txt")
    stopwords_path = os.path.join(DATA_DIR, "common/stopwords.txt")
    userdict_words = load_word_list(userdict_path)
    stopwords = load_word_list(stopwords_path)
    if os.path.exists(userdict_path):
        jieba.load_userdict(userdict_path)
    # Add extra known PKU slang to jieba for better burst tokenization
    for w in ["万洞助我", "善用搜索", "可小刀", "蹲后续", "东方树叶", "精神状态", "草台班子",
              "补退选", "未名湖", "邱德拔", "康美乐", "家园食堂", "农园", "燕南", "学五", "学一",
              "DeepSeek", "ChatGPT", "Claude", "Agent", "Codex", "Cursor", "TPDate", "MBTI"]:
        jieba.add_word(w, freq=1000)

    # ---------------- Load Posts ----------------
    log("Loading new posts.parquet (2.63M rows)...")
    p_cols = ["pid", "date", "timestamp", "text", "type", "likenum", "reply_api",
              "comments_stored", "tag_names", "is_god_hole", "status", "hidden"]
    posts = pq.read_table(os.path.join(DATA_DIR, "export/posts.parquet"), columns=p_cols).to_pandas()
    posts["text"] = posts["text"].fillna("").astype(str)
    posts["tag_names"] = posts["tag_names"].fillna("").astype(str)
    posts["date_str"] = posts["date"].astype(str)
    posts["ym"] = posts["date_str"].str.slice(0, 7)
    posts["year"] = posts["date_str"].str.slice(0, 4)
    posts["hour"] = pd.to_numeric(posts["date_str"].str.slice(11, 13), errors="coerce").fillna(0).astype(int)
    posts["text_len"] = posts["text"].str.len()
    log(f"Loaded {len(posts):,} new posts ({posts['ym'].min()} ~ {posts['ym'].max()}), god_holes={int(posts['is_god_hole'].sum()):,}")

    log("Loading old posts & comments (2013-2015)...")
    posts_old = pq.read_table(os.path.join(DATA_DIR, "export_old/posts.parquet"), columns=["pid", "date", "text", "reply_api"]).to_pandas()
    posts_old["text"] = posts_old["text"].fillna("").astype(str)
    comments_old = pq.read_table(os.path.join(DATA_DIR, "export_old/comments.parquet"), columns=["cid", "pid", "text"]).to_pandas()
    comments_old["text"] = comments_old["text"].fillna("").astype(str)

    # ============================================================
    # MODULE A: Corpus Overview, God-Holes & Monthly Dynamics
    # ============================================================
    log("=== Module A: Overview & God-hole profiling ===")
    valid_months = sorted([m for m in posts["ym"].unique() if m >= "2024-01" and m <= "2026-12"])
    monthly = posts[posts["ym"].isin(valid_months)].groupby("ym").agg(
        posts=("pid", "count"),
        god_holes=("is_god_hole", "sum"),
        image_posts=("type", lambda s: (s == "image").sum()),
        mean_like=("likenum", "mean"),
        mean_reply=("reply_api", "mean"),
        p95_reply=("reply_api", lambda s: float(np.quantile(s, 0.95))),
        median_len=("text_len", "median"),
    ).reset_index()
    monthly["god_hole_rate_per_10k"] = monthly["god_holes"] / monthly["posts"] * 10000
    monthly["image_rate_pct"] = monthly["image_posts"] / monthly["posts"] * 100
    monthly.to_csv(os.path.join(OUT_DIR, "monthly_overview.csv"), index=False)

    hourly_all = posts.groupby("hour").size()
    hourly_god = posts[posts["is_god_hole"] == 1].groupby("hour").size()
    hourly_df = pd.DataFrame({
        "hour": range(24),
        "all_posts": [int(hourly_all.get(h, 0)) for h in range(24)],
        "god_holes": [int(hourly_god.get(h, 0)) for h in range(24)],
    })
    hourly_df["god_rate_per_10k"] = hourly_df["god_holes"] / hourly_df["all_posts"].clip(lower=1) * 10000
    hourly_df.to_csv(os.path.join(OUT_DIR, "hourly_overview.csv"), index=False)

    god_df = posts[posts["is_god_hole"] == 1].copy()
    god_df["score"] = god_df["likenum"] * 2.0 + god_df["reply_api"]
    god_top = god_df.sort_values("score", ascending=False).head(300)
    god_top[["pid", "date", "likenum", "reply_api", "tag_names", "type", "text"]].to_csv(
        os.path.join(OUT_DIR, "god_holes_top300.csv"), index=False
    )

    overview_stats = {
        "new_posts": int(len(posts)),
        "old_posts": int(len(posts_old)),
        "old_comments": int(len(comments_old)),
        "god_holes": int(len(god_df)),
        "god_hole_rate_per_10k": round(len(god_df) / len(posts) * 10000, 2),
        "god_hole_median_len": float(god_df["text_len"].median()),
        "all_post_median_len": float(posts["text_len"].median()),
        "god_hole_median_like": float(god_df["likenum"].median()),
        "god_hole_median_reply": float(god_df["reply_api"].median()),
        "image_posts": int((posts["type"] == "image").sum()),
        "image_rate_pct": round((posts["type"] == "image").mean() * 100, 2),
        "god_hole_image_rate_pct": round((god_df["type"] == "image").mean() * 100, 2),
    }

    # ============================================================
    # MODULE B1: Acronym & Slang Discovery (Posts + Comments)
    # ============================================================
    log("=== Module B: Slang / Acronym / Chinese PMI+Entropy Discovery ===")
    acro_re = re.compile(r'(?<![a-zA-Z0-9_])([a-zA-Z]{2,9})(?![a-zA-Z0-9_])')
    hole_ref_re = re.compile(r'#(\d{6,7})')
    emoji_re = re.compile(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]')

    post_acro_cnt = Counter()
    post_acro_by_year = {"2024": Counter(), "2025": Counter(), "2026": Counter()}
    post_year_totals = posts["year"].value_counts().to_dict()

    # Also build valid pid set & extract #pid citations from posts
    valid_pids = set(posts["pid"].astype(np.int64).tolist())
    pid_to_ts = dict(zip(posts["pid"].astype(np.int64).tolist(), posts["timestamp"].astype(np.int64).tolist()))
    citation_edges_in = Counter()       # target_pid -> count
    citation_edges_out = Counter()      # source_pid -> count
    citation_lags_hours = []
    citation_pair_sample = []           # (src_pid, dst_pid, from_comment)
    total_post_citations = 0

    # Collect high-engagement context snippets for acronyms
    acro_contexts = defaultdict(list)

    log("Scanning 2.63M posts for acronyms & #pid citations...")
    texts_arr = posts["text"].tolist()
    pids_arr = posts["pid"].astype(np.int64).tolist()
    years_arr = posts["year"].tolist()
    likes_arr = posts["likenum"].astype(np.int32).tolist()
    replies_arr = posts["reply_api"].astype(np.int32).tolist()
    ts_arr = posts["timestamp"].astype(np.int64).tolist()
    dates_arr = posts["date_str"].tolist()

    for idx in range(len(texts_arr)):
        txt = texts_arr[idx]
        if not txt:
            continue
        yr = years_arr[idx]
        # Acronyms
        found = acro_re.findall(txt)
        if found:
            seen_in_doc = set()
            for w in found:
                wl = w.lower()
                if wl in COMMON_EN_STOP or len(wl) < 2:
                    continue
                post_acro_cnt[wl] += 1
                if wl not in seen_in_doc:
                    seen_in_doc.add(wl)
                    if yr in post_acro_by_year:
                        post_acro_by_year[yr][wl] += 1
                    # Keep informative contexts (length 15..220, engagement >= 3)
                    if (likes_arr[idx] >= 3 or replies_arr[idx] >= 5) and 15 <= len(txt) <= 220:
                        if len(acro_contexts[wl]) < 20:
                            acro_contexts[wl].append({
                                "pid": pids_arr[idx],
                                "date": dates_arr[idx][:10],
                                "like": likes_arr[idx],
                                "reply": replies_arr[idx],
                                "text": txt,
                            })
        # Citations #pid
        if "#" in txt:
            refs = hole_ref_re.findall(txt)
            if refs:
                spid = pids_arr[idx]
                sts = ts_arr[idx]
                for r in set(refs):
                    dpid = int(r)
                    if dpid != spid and dpid in valid_pids:
                        citation_edges_in[dpid] += 1
                        citation_edges_out[spid] += 1
                        total_post_citations += 1
                        dts = pid_to_ts.get(dpid, 0)
                        if sts > dts > 0:
                            citation_lags_hours.append((sts - dts) / 3600.0)
                        if len(citation_pair_sample) < 200000:
                            citation_pair_sample.append((spid, dpid))

    log(f"Post scan complete: unique acronym candidates={len(post_acro_cnt):,}, post citations={total_post_citations:,}")

    # ============================================================
    # MODULE D + Comments scan (12.08M comments in streaming chunks!)
    # ============================================================
    log("=== Module D: Streaming 12.08M comments for dialogue trees, pragmatics, acronyms & citations ===")
    pf_c = pq.ParquetFile(os.path.join(DATA_DIR, "export/comments.parquet"))
    quote_cid_re = re.compile(r'"cid"\s*:\s*(\d+)')

    # Pragmatic act patterns (compiled once for speed)
    PRAG_PATTERNS = {
        "安慰共情": re.compile(r'(patpat|pat\s*pat|抱抱|摸摸|加油|辛苦了|心疼|没事的|会好的|慢慢来|祝好|popi|保佑|别难过|不哭|贴贴|拥抱|🫂)', re.I),
        "吃瓜蹲后续": re.compile(r'(^蹲$|蹲一个|蹲蹲|插眼|\bcy\b|细说|前排|吃瓜|🍉|同问|贵性|求后续|蹲后续|马克|mark|收藏|踢我|踢踢)', re.I),
        "共鸣接梗": re.compile(r'(点了|确实|笑死|xswl|绷不住|太真实|好真实|太典|典中典|我也|草$|哈哈哈|hh+|🤣|😂|😭|救命|绝了|离谱|逆天|牛逼|\bnb\b|卧槽|\bwoc\b|^6+$|哈哈)', re.I),
        "劝分情感评": re.compile(r'(^分$|快跑|快分|分手|别回头|下一个更乖|锁死|尊重祝福|祝幸福|npy|恋爱脑|渣男|渣女|谈恋爱|舔狗|绿帽|冷暴力|情绪价值)', re.I),
        "交易事务捞帖": re.compile(r'(已出|出了吗|可小刀|小刀|包邮|自提|私我|私聊|留vx|留wx|lxfs|联系方式|^捞$|捞捞|有偿|出吗|收吗|求购|拼单|拼车)', re.I),
        "认真经验解答": re.compile(r'(建议|推荐|其实|一般来说|可以去|选课|给分|老师|绩点|保研|考研|实习|秋招|春招|导师|论文|面试|薪资|课程|往年题|教务|培养方案|路线|经验)'),
        "提问追问": re.compile(r'(\?|？|请问|为啥|为什么|怎么回事|咋回事|真的吗|真的假的|哪位|哪个|什么意思|啥意思|是不是|有没有)'),
    }

    comment_acro_cnt = Counter()
    total_comments = 0
    total_lz_comments = 0
    total_quoted_comments = 0
    total_comment_citations = 0
    comment_len_buckets = Counter()
    prag_counts = Counter()
    prag_god_counts = Counter()
    prag_non_god_counts = Counter()
    comment_emoji_cnt = 0
    first_reply_latency_sec = []
    seen_first_pid = set()
    god_pid_set = set(god_df["pid"].astype(np.int64).tolist())

    # Track dialogue depth per thread on a 150k-thread sample (every thread with pid % 15 == 0, ~127k threads!)
    sample_edges_by_pid = defaultdict(list)  # pid -> list of (cid, parent_cid, is_lz)

    # Also build tag lookup for tag x pragmatics
    pid_to_first_tag = {}
    for pid_v, t_v in zip(posts["pid"].astype(np.int64).tolist(), posts["tag_names"].tolist()):
        if t_v:
            pid_to_first_tag[pid_v] = t_v.split(",")[0].split(";")[0].strip()
    top_tags_for_prag = ["失物招领", "跳蚤市场", "课程心得", "求职经历", "校园起居", "碎碎念"]
    tag_prag_counts = {t: Counter() for t in top_tags_for_prag}
    tag_comment_totals = Counter()

    for rg in range(pf_c.num_row_groups):
        tbl = pf_c.read_row_group(rg, columns=["cid", "pid", "timestamp", "text", "is_lz", "quote"])
        cids = tbl["cid"].to_pylist()
        pids = tbl["pid"].to_pylist()
        cts = tbl["timestamp"].to_pylist()
        ctexts = tbl["text"].to_pylist()
        clz = tbl["is_lz"].to_pylist()
        cquotes = tbl["quote"].to_pylist()

        for i in range(len(cids)):
            total_comments += 1
            txt = ctexts[i] or ""
            pid = int(pids[i])
            lz = int(clz[i] or 0)
            q = cquotes[i] or ""
            total_lz_comments += lz

            # First reply latency (approximate via earliest seen comment timestamp per pid)
            if pid not in seen_first_pid:
                seen_first_pid.add(pid)
                pts = pid_to_ts.get(pid)
                ts_c = cts[i]
                if pts and ts_c and ts_c >= pts and (ts_c - pts) <= 86400 * 7:
                    if len(first_reply_latency_sec) < 1000000:
                        first_reply_latency_sec.append(ts_c - pts)

            has_quote = len(q) > 4
            if has_quote:
                total_quoted_comments += 1

            # Sampled dialogue tree depth tracking (pid % 20 == 0 -> ~100k threads)
            if pid % 20 == 0:
                parent_cid = 0
                if has_quote:
                    qm = quote_cid_re.search(q)
                    if qm:
                        parent_cid = int(qm.group(1))
                sample_edges_by_pid[pid].append((int(cids[i]), parent_cid, lz))

            # Length buckets
            L = len(txt)
            if L <= 4:
                comment_len_buckets["1-4字"] += 1
            elif L <= 15:
                comment_len_buckets["5-15字"] += 1
            elif L <= 40:
                comment_len_buckets["16-40字"] += 1
            elif L <= 100:
                comment_len_buckets["41-100字"] += 1
            else:
                comment_len_buckets[">100字"] += 1

            if emoji_re.search(txt):
                comment_emoji_cnt += 1

            # Acronyms in comments
            if any("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in txt):
                for w in acro_re.findall(txt):
                    wl = w.lower()
                    if wl not in COMMON_EN_STOP:
                        comment_acro_cnt[wl] += 1

            # Citations in comments
            if "#" in txt:
                refs = hole_ref_re.findall(txt)
                if refs:
                    sts = cts[i] or 0
                    for r in set(refs):
                        dpid = int(r)
                        if dpid != pid and dpid in valid_pids:
                            citation_edges_in[dpid] += 1
                            citation_edges_out[pid] += 1
                            total_comment_citations += 1
                            dts = pid_to_ts.get(dpid, 0)
                            if sts > dts > 0 and len(citation_lags_hours) < 500000:
                                citation_lags_hours.append((sts - dts) / 3600.0)

            # Pragmatics
            is_god = pid in god_pid_set
            ftag = pid_to_first_tag.get(pid)
            if ftag in tag_prag_counts:
                tag_comment_totals[ftag] += 1

            matched_any = False
            for pname, pat in PRAG_PATTERNS.items():
                if pname == "认真经验解答" and L < 35:
                    continue
                if pat.search(txt):
                    prag_counts[pname] += 1
                    if is_god:
                        prag_god_counts[pname] += 1
                    else:
                        prag_non_god_counts[pname] += 1
                    if ftag in tag_prag_counts:
                        tag_prag_counts[ftag][pname] += 1
                    matched_any = True
            if not matched_any and L <= 4:
                prag_counts["极短反应/表情"] += 1
                if is_god:
                    prag_god_counts["极短反应/表情"] += 1
                else:
                    prag_non_god_counts["极短反应/表情"] += 1
                if ftag in tag_prag_counts:
                    tag_prag_counts[ftag]["极短反应/表情"] += 1

        if (rg + 1) % 5 == 0 or rg == pf_c.num_row_groups - 1:
            log(f"  processed comment row_group {rg+1}/{pf_c.num_row_groups} ({total_comments:,} comments)")

    # Compute dialogue tree depths on sampled threads
    log("Computing reply-tree depths on sampled threads...")
    max_depths = []
    chain_turns = []
    lz_backforth_threads = 0
    for pid, nodes in sample_edges_by_pid.items():
        parent_map = {cid: pcid for cid, pcid, _ in nodes}
        lz_map = {cid: lz for cid, _, lz in nodes}
        depth_cache = {}
        t_max = 1
        has_lz_reply_to_other = False
        for cid, pcid, lz in nodes:
            # Iterative depth with cycle guard
            d = 1
            cur = pcid
            visited = {cid}
            while cur and cur in parent_map and cur not in visited and d < 50:
                visited.add(cur)
                if cur in depth_cache:
                    d += depth_cache[cur]
                    break
                d += 1
                cur = parent_map[cur]
            depth_cache[cid] = d
            if d > t_max:
                t_max = d
            if lz == 1 and pcid in lz_map and lz_map[pcid] == 0:
                has_lz_reply_to_other = True
        max_depths.append(t_max)
        chain_turns.append(len(nodes))
        if has_lz_reply_to_other:
            lz_backforth_threads += 1

    depth_counter = Counter([min(d, 10) for d in max_depths])
    god_comments_est = int(posts.loc[posts["is_god_hole"] == 1, "comments_stored"].sum())
    non_god_comments_est = max(total_comments - god_comments_est, 1)

    # Save Acronym Slang table
    all_acros = set(post_acro_cnt.keys()) | set(comment_acro_cnt.keys())
    acro_rows = []
    n24 = max(post_year_totals.get("2024", 1), 1)
    n25 = max(post_year_totals.get("2025", 1), 1)
    n26 = max(post_year_totals.get("2026", 1), 1)
    for w in all_acros:
        pc = post_acro_cnt[w]
        cc = comment_acro_cnt[w]
        tot = pc + cc
        if tot < 300:
            continue
        r24 = post_acro_by_year["2024"][w] / n24 * 10000
        r25 = post_acro_by_year["2025"][w] / n25 * 10000
        r26 = post_acro_by_year["2026"][w] / n26 * 10000
        growth_26_vs_24 = (r26 + 0.05) / (r24 + 0.05)
        gloss = KNOWN_PKU_GLOSSARY.get(w, ("", ""))
        acro_rows.append({
            "term": w,
            "total_cnt": tot,
            "post_cnt": pc,
            "comment_cnt": cc,
            "comment_share": round(cc / tot, 3),
            "rate2024_per10k": round(r24, 2),
            "rate2025_per10k": round(r25, 2),
            "rate2026_per10k": round(r26, 2),
            "growth_26_vs_24": round(growth_26_vs_24, 2),
            "in_teammate_userdict": w in userdict_words,
            "short_meaning": gloss[0],
            "explanation": gloss[1],
        })
    acro_df = pd.DataFrame(acro_rows).sort_values("total_cnt", ascending=False)
    acro_df.to_csv(os.path.join(OUT_DIR, "slang_acronyms.csv"), index=False)
    log(f"Saved {len(acro_df)} high-frequency acronym/English slang terms (in_userdict={int(acro_df['in_teammate_userdict'].sum())}, newly_discovered={int((~acro_df['in_teammate_userdict']).sum())})")

    # Save acronym contexts JSONL for Top 150 known/high-freq terms
    with open(os.path.join(OUT_DIR, "slang_contexts.jsonl"), "w", encoding="utf-8") as f:
        for _, row in acro_df.head(200).iterrows():
            w = row["term"]
            ctxs = sorted(acro_contexts.get(w, []), key=lambda x: x["like"] * 2 + x["reply"], reverse=True)[:12]
            rec = {
                "term": w,
                "total_cnt": int(row["total_cnt"]),
                "short_meaning": row["short_meaning"],
                "explanation": row["explanation"],
                "contexts": ctxs,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ============================================================
    # MODULE B2: Chinese New-Word Discovery (PMI + Left/Right Entropy)
    # ============================================================
    log("=== Module B2: Chinese New-Word Discovery (PMI + Left/Right Entropy) on 600k sampled posts ===")
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(texts_arr), size=min(600000, len(texts_arr)), replace=False)
    cjk_chunk_re = re.compile(r'[\u4e00-\u9fff]{2,}')

    char_cnt = Counter()
    ngram_cnt = Counter()
    left_chars = defaultdict(Counter)
    right_chars = defaultdict(Counter)
    total_chars = 0

    for idx in sample_idx:
        txt = texts_arr[idx]
        for seg in cjk_chunk_re.findall(txt):
            L = len(seg)
            total_chars += L
            for ch in seg:
                char_cnt[ch] += 1
            for n in (2, 3, 4):
                if L < n:
                    continue
                for i in range(L - n + 1):
                    g = seg[i:i+n]
                    ngram_cnt[g] += 1

    # Keep candidates with count >= 120 for entropy pass
    cand_ngrams = {g for g, c in ngram_cnt.items() if c >= 120 and g not in stopwords}
    log(f"Chinese N-gram candidates (freq>=120): {len(cand_ngrams):,}; computing left/right entropy...")

    for idx in sample_idx:
        txt = texts_arr[idx]
        for seg in cjk_chunk_re.findall(txt):
            L = len(seg)
            for n in (2, 3, 4):
                if L < n:
                    continue
                for i in range(L - n + 1):
                    g = seg[i:i+n]
                    if g in cand_ngrams:
                        lc = seg[i-1] if i > 0 else "^"
                        rc = seg[i+n] if i + n < L else "$"
                        left_chars[g][lc] += 1
                        right_chars[g][rc] += 1

    def calc_entropy(cnt: Counter) -> float:
        tot = sum(cnt.values())
        if tot <= 0:
            return 0.0
        return -sum((v / tot) * math.log(v / tot) for v in cnt.values())

    pmi_rows = []
    # Also load jieba default dict words to highlight truly new / campus-specific words
    jieba_std = set(jieba.dt.FREQ.keys()) if hasattr(jieba, "dt") else set()
    for g in cand_ngrams:
        c = ngram_cnt[g]
        # Minimum split PMI (internal cohesion)
        min_pmi = 1e9
        for cut in range(1, len(g)):
            left_p = g[:cut]
            right_p = g[cut:]
            c_left = char_cnt[left_p] if len(left_p) == 1 else ngram_cnt[left_p]
            c_right = char_cnt[right_p] if len(right_p) == 1 else ngram_cnt[right_p]
            if c_left > 0 and c_right > 0:
                pmi = math.log((c * total_chars) / (c_left * c_right) + 1e-12)
                if pmi < min_pmi:
                    min_pmi = pmi
        hl = calc_entropy(left_chars[g])
        hr = calc_entropy(right_chars[g])
        h_min = min(hl, hr)
        if min_pmi >= 3.2 and h_min >= 1.3:
            score = min_pmi * h_min * math.log1p(c)
            pmi_rows.append({
                "term": g,
                "length": len(g),
                "freq_600k": c,
                "pmi": round(min_pmi, 3),
                "left_entropy": round(hl, 3),
                "right_entropy": round(hr, 3),
                "min_entropy": round(h_min, 3),
                "score": round(score, 2),
                "in_teammate_userdict": g in userdict_words,
                "in_jieba_default": g in jieba_std,
            })

    pmi_df = pd.DataFrame(pmi_rows).sort_values("score", ascending=False)
    pmi_df.to_csv(os.path.join(OUT_DIR, "slang_chinese_pmi.csv"), index=False)
    newly_found_cn = pmi_df[(~pmi_df["in_teammate_userdict"]) & (~pmi_df["in_jieba_default"])]
    log(f"Saved {len(pmi_df):,} high-cohesion Chinese terms ({len(newly_found_cn):,} outside both jieba & teammate userdict!)")

    # ============================================================
    # MODULE B3: Era Style & Slang Shift (Old 2013-15 vs New 2023-26)
    # ============================================================
    log("=== Module B3: Era slang & expression shift (2013-15 vs 2023-26) ===")
    old_clean_re = re.compile(r'(//from.*|\(from.*?\)|\[MISSED\])', re.I)
    bracket_re = re.compile(r'\[[^\]]{1,12}\]')
    kaomoji_re = re.compile(r'([（(][^\u4e00-\u9fffA-Za-z0-9]{2,8}[）)]|T_T|>_<|QAQ|QWQ|Orz|orz|233+)', re.I)

    def tokenize_for_era(text_list):
        cnt = Counter()
        emoji_posts = 0
        bracket_posts = 0
        kaomoji_posts = 0
        acronym_posts = 0
        for t in text_list:
            t2 = old_clean_re.sub("", t).strip()
            if not t2:
                continue
            if emoji_re.search(t2):
                emoji_posts += 1
            if bracket_re.search(t2):
                bracket_posts += 1
            if kaomoji_re.search(t2):
                kaomoji_posts += 1
            acros = [w.lower() for w in acro_re.findall(t2) if w.lower() not in COMMON_EN_STOP]
            if acros:
                acronym_posts += 1
            for w in jieba.lcut(t2):
                w = w.strip().lower()
                if len(w) >= 2 and w not in stopwords and not w.isdigit() and w not in COMMON_EN_STOP:
                    cnt[w] += 1
        n = max(len(text_list), 1)
        return cnt, {
            "emoji_pct": round(emoji_posts / n * 100, 2),
            "bracket_pct": round(bracket_posts / n * 100, 2),
            "kaomoji_pct": round(kaomoji_posts / n * 100, 2),
            "acronym_pct": round(acronym_posts / n * 100, 2),
        }

    old_texts_all = posts_old["text"].tolist()
    new_era_sample = posts.sample(n=60000, random_state=42)["text"].tolist()
    cnt_old, style_old = tokenize_for_era(old_texts_all)
    cnt_new, style_new = tokenize_for_era(new_era_sample)
    era_lo = monroe_log_odds_balanced(cnt_new, cnt_old, alpha0=500.0, min_total=30)
    era_top_new = era_lo[:40]
    era_top_old = list(reversed(era_lo[-40:]))
    era_df = pd.DataFrame(
        [(w, z, y1, y2, r1, r2, "new_2024_2026") for w, z, _, y1, y2, r1, r2 in era_top_new] +
        [(w, z, y1, y2, r1, r2, "old_2013_2015") for w, z, _, y1, y2, r1, r2 in era_top_old],
        columns=["term", "z_score", "new_cnt", "old_cnt", "new_rate_10k", "old_rate_10k", "era_side"]
    )
    era_df.to_csv(os.path.join(OUT_DIR, "slang_era_shift.csv"), index=False)

    # ============================================================
    # MODULE C: Monthly Event Burst Detection (2024-01 ~ 2026-12)
    # ============================================================
    log("=== Module C: Monthly event burst detection across 36 months ===")
    # Stratified sample up to 15,000 posts per month (plus ALL god-holes!) for crisp fast burst detection
    burst_counts_by_month = {}
    global_burst_cnt = Counter()
    month_post_records = {}

    for ym in valid_months:
        sub = posts[posts["ym"] == ym]
        sub_god = sub[sub["is_god_hole"] == 1]
        sub_other = sub[sub["is_god_hole"] == 0]
        if len(sub_other) > 12000:
            sub_other = sub_other.sample(n=12000, random_state=42)
        sub_comb = pd.concat([sub_god, sub_other], ignore_index=True)
        mc = Counter()
        for t in sub_comb["text"].tolist():
            seen = set()
            for w in jieba.lcut(t):
                wl = w.strip().lower()
                if len(wl) < 2 or wl in stopwords or wl.isdigit() or wl in COMMON_EN_STOP:
                    continue
                if re.fullmatch(r'[\W_]+', wl):
                    continue
                if wl not in seen:
                    seen.add(wl)
                    mc[wl] += 1
        burst_counts_by_month[ym] = mc
        global_burst_cnt.update(mc)
        # Keep top 500 high-engagement posts per month to attach representative threads to burst words
        sub_top = sub.assign(eng=sub["likenum"] * 2 + sub["reply_api"]).sort_values("eng", ascending=False).head(500)
        month_post_records[ym] = sub_top[["pid", "date", "likenum", "reply_api", "is_god_hole", "tag_names", "text"]].to_dict("records")

    monthly_bursts = []
    for ym in valid_months:
        mc = burst_counts_by_month[ym]
        rest = global_burst_cnt - mc
        lo = monroe_log_odds_balanced(mc, rest, alpha0=800.0, min_total=40)
        # Filter out pure generic calendar/month words like "一月"/"2025"/"今年"
        top_terms = []
        for w, z, delta, y1, y2, r1, r2 in lo:
            if z < 3.5 or y1 < 25:
                continue
            if re.fullmatch(r'(202[3-6]|1?[0-9]月|[一二三四五六七八九十]+月|新年|元旦|除夕|春节|中秋|国庆|圣诞|快乐|放假|开学|期末)', w):
                continue
            # Find top matching post in that month
            rep = None
            for rec in month_post_records[ym]:
                if w in rec["text"].lower():
                    rep = {
                        "pid": int(rec["pid"]),
                        "date": str(rec["date"])[:10],
                        "like": int(rec["likenum"]),
                        "reply": int(rec["reply_api"]),
                        "is_god_hole": int(rec["is_god_hole"]),
                        "text": rec["text"][:180],
                    }
                    break
            top_terms.append({
                "term": w,
                "z": round(z, 2),
                "month_df": int(y1),
                "rep_post": rep,
            })
            if len(top_terms) >= 8:
                break
        monthly_bursts.append({
            "ym": ym,
            "top_bursts": top_terms,
            "top_post": {
                "pid": int(month_post_records[ym][0]["pid"]),
                "like": int(month_post_records[ym][0]["likenum"]),
                "reply": int(month_post_records[ym][0]["reply_api"]),
                "text": month_post_records[ym][0]["text"][:200],
            } if month_post_records[ym] else None,
        })

    with open(os.path.join(OUT_DIR, "monthly_bursts.json"), "w", encoding="utf-8") as f:
        json.dump(monthly_bursts, f, ensure_ascii=False, indent=2)

    # ============================================================
    # MODULE C2: #pid Cross-Hole Citation Network Summary
    # ============================================================
    log("=== Module C2: #pid Cross-hole citation network analysis ===")
    top_cited_pids = citation_edges_in.most_common(150)
    top_cited_set = {p for p, _ in top_cited_pids}
    cited_posts_df = posts[posts["pid"].isin(top_cited_set)].set_index("pid")

    cited_rows = []
    for dpid, cnt in top_cited_pids:
        if dpid in cited_posts_df.index:
            r = cited_posts_df.loc[dpid]
            cited_rows.append({
                "pid": int(dpid),
                "in_citations": int(cnt),
                "date": str(r["date"])[:10],
                "likenum": int(r["likenum"]),
                "reply_api": int(r["reply_api"]),
                "is_god_hole": int(r["is_god_hole"]),
                "tag_names": str(r["tag_names"]),
                "text": str(r["text"])[:300],
            })
    cited_df = pd.DataFrame(cited_rows)
    cited_df.to_csv(os.path.join(OUT_DIR, "citation_top150.csv"), index=False)

    lags_arr = np.array(citation_lags_hours, dtype=np.float64) if citation_lags_hours else np.array([0.0])
    indeg_vals = np.array(list(citation_edges_in.values()), dtype=np.int64)
    citation_stats = {
        "total_citations_from_posts": int(total_post_citations),
        "total_citations_from_comments": int(total_comment_citations),
        "total_valid_citations": int(total_post_citations + total_comment_citations),
        "unique_cited_targets": int(len(citation_edges_in)),
        "unique_citing_sources": int(len(citation_edges_out)),
        "max_indegree": int(indeg_vals.max()) if len(indeg_vals) else 0,
        "targets_cited_ge10": int((indeg_vals >= 10).sum()),
        "targets_cited_ge50": int((indeg_vals >= 50).sum()),
        "citation_lag_hours_quantiles": {
            "p25": round(float(np.quantile(lags_arr, 0.25)), 2),
            "p50": round(float(np.quantile(lags_arr, 0.50)), 2),
            "p75": round(float(np.quantile(lags_arr, 0.75)), 2),
            "p90": round(float(np.quantile(lags_arr, 0.90)), 2),
            "p99": round(float(np.quantile(lags_arr, 0.99)), 2),
        },
        "pct_cited_after_7days": round(float((lags_arr >= 24 * 7).mean() * 100), 2),
        "pct_cited_after_30days": round(float((lags_arr >= 24 * 30).mean() * 100), 2),
    }

    # Comment & Dialogue Stats
    lat_arr = np.array(first_reply_latency_sec, dtype=np.float64) if first_reply_latency_sec else np.array([0.0])
    prag_summary = {}
    for k in list(PRAG_PATTERNS.keys()) + ["极短反应/表情"]:
        prag_summary[k] = {
            "count": int(prag_counts[k]),
            "pct_all": round(prag_counts[k] / max(total_comments, 1) * 100, 2),
            "pct_god_hole": round(prag_god_counts[k] / max(god_comments_est, 1) * 100, 2),
            "pct_normal_post": round(prag_non_god_counts[k] / max(non_god_comments_est, 1) * 100, 2),
        }

    tag_prag_table = {}
    for t in top_tags_for_prag:
        tot_t = max(tag_comment_totals[t], 1)
        tag_prag_table[t] = {
            k: round(tag_prag_counts[t][k] / tot_t * 100, 2)
            for k in list(PRAG_PATTERNS.keys()) + ["极短反应/表情"]
        }

    dialogue_stats = {
        "total_comments": int(total_comments),
        "lz_comment_rate_pct": round(total_lz_comments / max(total_comments, 1) * 100, 2),
        "quote_comment_rate_pct": round(total_quoted_comments / max(total_comments, 1) * 100, 2),
        "emoji_comment_rate_pct": round(comment_emoji_cnt / max(total_comments, 1) * 100, 2),
        "comment_len_buckets": dict(comment_len_buckets),
        "sampled_threads_for_tree": int(len(sample_edges_by_pid)),
        "lz_backforth_thread_pct": round(lz_backforth_threads / max(len(sample_edges_by_pid), 1) * 100, 2),
        "max_reply_depth_distribution": {str(k): int(v) for k, v in sorted(depth_counter.items())},
        "first_reply_latency_sec_quantiles": {
            "p10": round(float(np.quantile(lat_arr, 0.10)), 1),
            "p25": round(float(np.quantile(lat_arr, 0.25)), 1),
            "p50": round(float(np.quantile(lat_arr, 0.50)), 1),
            "p75": round(float(np.quantile(lat_arr, 0.75)), 1),
            "p90": round(float(np.quantile(lat_arr, 0.90)), 1),
        },
        "pct_first_reply_within_1min": round(float((lat_arr <= 60).mean() * 100), 2),
        "pct_first_reply_within_5min": round(float((lat_arr <= 300).mean() * 100), 2),
        "pragmatics": prag_summary,
        "tag_pragmatics_pct": tag_prag_table,
    }

    full_summary = {
        "overview": overview_stats,
        "era_style": {"old_2013_2015": style_old, "new_2023_2026": style_new},
        "slang_counts": {
            "acronyms_ge300": int(len(acro_df)),
            "acronyms_newly_discovered": int((~acro_df["in_teammate_userdict"]).sum()),
            "chinese_pmi_terms": int(len(pmi_df)),
            "chinese_newly_discovered_vs_jieba_userdict": int(len(newly_found_cn)),
        },
        "citation_network": citation_stats,
        "dialogue_and_pragmatics": dialogue_stats,
    }
    with open(os.path.join(OUT_DIR, "deep_mining_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_summary, f, ensure_ascii=False, indent=2)

    # ============================================================
    # MODULE E: 6 Publication-Quality Chinese Figures
    # ============================================================
    log("=== Module E: Generating 6 publication-quality Chinese visualizations ===")

    # Fig 1: Monthly Volume, God-Hole Rate & Hourly Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(monthly))
    bars = ax1.bar(x, monthly["posts"] / 10000.0, color="#93C5FD", alpha=0.85, label="月发帖量（万帖）")
    ax1.set_ylabel("月发帖量（万帖）", color="#1D4ED8", fontsize=11)
    ax1.set_xticks(x[::3])
    ax1.set_xticklabels(monthly["ym"].iloc[::3], rotation=35, ha="right", fontsize=9)
    ax1.set_title("2024–2026 北大树洞月度帖量与神洞率趋势", fontsize=12.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1b = ax1.twinx()
    ax1b.plot(x, monthly["god_hole_rate_per_10k"], color="#E11D48", marker="o", ms=4.5, lw=2, label="神洞率（每万帖）")
    ax1b.set_ylabel("神洞率（每万帖）", color="#E11D48", fontsize=11)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=9)

    ax2.plot(hourly_df["hour"], hourly_df["all_posts"] / hourly_df["all_posts"].sum() * 100,
             color="#2563EB", lw=2.2, marker="s", ms=4, label="全部帖子占比(%)")
    ax2.plot(hourly_df["hour"], hourly_df["god_holes"] / hourly_df["god_holes"].sum() * 100,
             color="#E11D48", lw=2.2, marker="o", ms=4, label="神洞占比(%)")
    ax2.axvspan(0, 5, color="#FDE68A", alpha=0.25, label="深夜时段(0–5h)")
    ax2.set_xticks(range(0, 24, 3))
    ax2.set_xlabel("发帖小时（北京时间）", fontsize=11)
    ax2.set_ylabel("日内分布占比 (%)", fontsize=11)
    ax2.set_title("全部帖子 vs 神洞（9,767条）24小时节律对比", fontsize=12.5, fontweight="bold")
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig01_corpus_overview_godholes.png"))
    plt.close()

    # Fig 2: Slang Landscape (Top Acronyms Frequency vs 2026/2024 Growth + Top Chinese PMI New Words)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))
    # Left: bubble/scatter for curated + discovered high-freq acronyms
    sub_a = acro_df[acro_df["term"].isin(KNOWN_PKU_GLOSSARY.keys()) | (acro_df["total_cnt"] >= 6000)].head(42).copy()
    sub_a["log_cnt"] = np.log10(sub_a["total_cnt"])
    sub_a["log_growth"] = np.log2(sub_a["growth_26_vs_24"].clip(0.15, 25))
    colors = ["#059669" if g > 0.35 else ("#E11D48" if g < -0.35 else "#2563EB") for g in sub_a["log_growth"]]
    ax1.scatter(sub_a["log_cnt"], sub_a["log_growth"], s=sub_a["comment_share"]*240 + 40,
                c=colors, alpha=0.78, edgecolors="white", lw=0.8)
    ax1.axhline(0, color="#6B7280", linestyle="--", lw=1)
    for _, r in sub_a.head(32).iterrows():
        lbl = f"{r['term']}" + (f"({r['short_meaning'].split('/')[0]})" if r["short_meaning"] and len(r["short_meaning"].split('/')[0]) <= 4 else "")
        ax1.annotate(lbl, (r["log_cnt"], r["log_growth"]), fontsize=7.8,
                     xytext=(3, 2), textcoords="offset points", alpha=0.92)
    ax1.set_xlabel("全语料总出现频次（log10）", fontsize=11)
    ax1.set_ylabel("2026 vs 2024 相对增速（log2 倍数）", fontsize=11)
    ax1.set_title("北大树洞高频缩写/黑话全景图（气泡大小=评论区占比）", fontsize=12, fontweight="bold")
    ax1.grid(linestyle="--", alpha=0.3)

    # Right: Top 20 newly discovered Chinese PMI+Entropy terms
    top_cn = newly_found_cn.head(20).iloc[::-1]
    ax2.barh(top_cn["term"], top_cn["score"], color="#7C3AED", alpha=0.85)
    for i, (_, r) in enumerate(top_cn.iterrows()):
        ax2.text(r["score"] + 1, i, f"频次:{int(r['freq_600k'])} | PMI:{r['pmi']:.1f}", va="center", fontsize=8.5, color="#374151")
    ax2.set_xlabel("综合成词得分（PMI × 左右熵 × log频次）", fontsize=11)
    ax2.set_title("PMI + 左右熵自动发现的中文新词/树洞短语 Top 20\n（均未收录于 jieba 默认词典与原 userdict）", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, top_cn["score"].max() * 1.38 if len(top_cn) else 10)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig02_slang_landscape.png"))
    plt.close()

    # Fig 3: 2024-2026 Monthly Event Burst Timeline
    fig, ax = plt.subplots(figsize=(15.5, 8.5))
    ys = np.arange(len(monthly_bursts))[::-1]
    for y_pos, mb in zip(ys, monthly_bursts):
        ym = mb["ym"]
        yr_color = "#2563EB" if ym.startswith("2024") else ("#059669" if ym.startswith("2025") else "#E11D48")
        terms = mb["top_bursts"][:5]
        z_max = terms[0]["z"] if terms else 0
        ax.barh(y_pos, min(z_max, 50), height=0.65, color=yr_color, alpha=0.78)
        kw_str = "  ·  ".join([f"{t['term']}({t['z']:.1f})" for t in terms])
        ax.text(min(z_max, 50) + 0.8, y_pos, kw_str, va="center", fontsize=8.3, color="#111827")
    ax.set_yticks(ys)
    ax.set_yticklabels([mb["ym"] for mb in monthly_bursts], fontsize=8.5)
    ax.set_xlabel("当月头号爆发热词 Monroe Log-Odds Z-score（标注该月 Top 5 爆发词）", fontsize=11)
    ax.set_title("2024–2026 北大树洞 36 个月爆发热词与校园事件编年轴", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 92)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig03_event_burst_timeline.png"))
    plt.close()

    # Fig 4: #pid Citation Network (In-degree power law + Citation memory lag + Top cited posts)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    deg_cnt = Counter(indeg_vals.tolist())
    ks = sorted(deg_cnt.keys())
    vs = [deg_cnt[k] for k in ks]
    ax1.loglog(ks, vs, "o", color="#2563EB", alpha=0.7, ms=4.5)
    ax1.set_xlabel("帖子被全网 #pid 引用次数（入度 k，对数坐标）", fontsize=11)
    ax1.set_ylabel("帖子数量（对数坐标）", fontsize=11)
    ax1.set_title(f"#pid 跨洞引用网络入度幂律分布\n（有效引用 {citation_stats['total_valid_citations']:,} 次，覆盖 {citation_stats['unique_cited_targets']:,} 个被引用洞）",
                  fontsize=11.5, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)

    # Citation lag histogram (log10 hours)
    pos_lags = lags_arr[lags_arr > 0.01]
    ax2.hist(np.log10(pos_lags), bins=45, color="#059669", alpha=0.82, edgecolor="white")
    for label_t, hr in [("1小时", 1), ("1天", 24), ("7天", 168), ("30天", 720), ("1年", 8760)]:
        ax2.axvline(math.log10(hr), color="#E11D48", linestyle="--", lw=1.2)
        ax2.text(math.log10(hr) + 0.06, ax2.get_ylim()[1] * 0.88, label_t, color="#B91C1C", fontsize=9, rotation=90, va="top")
    ax2.set_xlabel("引用时间滞后（log10 小时）", fontsize=11)
    ax2.set_ylabel("引用边频次", fontsize=11)
    ax2.set_title(f"树洞“集体记忆”跨度分布\n（中位滞后 {citation_stats['citation_lag_hours_quantiles']['p50']:.1f}h，超过30天仍被引用占 {citation_stats['pct_cited_after_30days']:.1f}%）",
                  fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig04_citation_network.png"))
    plt.close()

    # Fig 5: 12.08M Comment Pragmatics & Dialogue Depth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    p_labels = list(prag_summary.keys())
    y_idx = np.arange(len(p_labels))
    w_bar = 0.36
    vals_all = [prag_summary[k]["pct_normal_post"] for k in p_labels]
    vals_god = [prag_summary[k]["pct_god_hole"] for k in p_labels]
    ax1.barh(y_idx - w_bar/2, vals_all, height=w_bar, color="#3B82F6", label="普通帖评论 (%)")
    ax1.barh(y_idx + w_bar/2, vals_god, height=w_bar, color="#E11D48", label="神洞评论 (%)")
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(p_labels, fontsize=10)
    ax1.set_xlabel("评论命中率（%，可多标签）", fontsize=11)
    ax1.set_title("1,208 万条评论区“树洞语用风格”画像：普通帖 vs 神洞", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Right: Tag x Pragmatic heatmap
    hm_data = np.array([[tag_prag_table[t][k] for k in p_labels] for t in top_tags_for_prag])
    im = ax2.imshow(hm_data, cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(range(len(p_labels)))
    ax2.set_xticklabels(p_labels, rotation=32, ha="right", fontsize=8.8)
    ax2.set_yticks(range(len(top_tags_for_prag)))
    ax2.set_yticklabels(top_tags_for_prag, fontsize=10)
    for i in range(len(top_tags_for_prag)):
        for j in range(len(p_labels)):
            val = hm_data[i, j]
            ax2.text(j, i, f"{val:.1f}%", ha="center", va="center",
                     fontsize=8, color="white" if val > hm_data.max() * 0.55 else "#111827")
    ax2.set_title("不同官方板块标签下的评论语用风格热力图", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="命中率 (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig05_comment_pragmatics.png"))
    plt.close()

    # Fig 6: Era Slang Shift (2013-15 vs 2023-26)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    top_n = era_df[era_df["era_side"] == "new_2024_2026"].head(15)
    top_o = era_df[era_df["era_side"] == "old_2013_2015"].head(15)
    comb = pd.concat([top_o.iloc[::-1], top_n.iloc[::-1]], ignore_index=True)
    bar_colors = ["#9CA3AF" if z < 0 else "#2563EB" for z in comb["z_score"]]
    ax1.barh(comb["term"], comb["z_score"], color=bar_colors, alpha=0.88)
    ax1.axvline(0, color="#111827", lw=1)
    ax1.set_xlabel("平衡先验 Monroe Log-Odds Z-score（负=2013–15 老树洞特征，正=2024–26 新树洞特征）", fontsize=10)
    ax1.set_title("十年前后北大树洞标志性黑话与话语变迁 Top 15", fontsize=12, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    metrics = ["Emoji 表情帖", "括号令牌 [哭]", "颜文字/233", "英文/拼音缩写"]
    old_vals = [style_old["emoji_pct"], style_old["bracket_pct"], style_old["kaomoji_pct"], style_old["acronym_pct"]]
    new_vals = [style_new["emoji_pct"], style_new["bracket_pct"], style_new["kaomoji_pct"], style_new["acronym_pct"]]
    xm = np.arange(len(metrics))
    ax2.bar(xm - 0.18, old_vals, width=0.36, color="#9CA3AF", label="老树洞 (2013–15)")
    ax2.bar(xm + 0.18, new_vals, width=0.36, color="#2563EB", label="新树洞 (2023–26)")
    for i, (ov, nv) in enumerate(zip(old_vals, new_vals)):
        ax2.text(i - 0.18, ov + 0.6, f"{ov:.1f}%", ha="center", fontsize=8.5)
        ax2.text(i + 0.18, nv + 0.6, f"{nv:.1f}%", ha="center", fontsize=8.5)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=9.5)
    ax2.set_ylabel("帖子覆盖率 (%)", fontsize=11)
    ax2.set_title("十年表达载体与符号风格迁移", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig06_era_style_shift.png"))
    plt.close()

    log(f"ALL DEEP TEXT MINING DONE in {time.time() - t_start:.1f}s! Outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
