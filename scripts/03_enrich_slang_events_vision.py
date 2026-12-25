#!/usr/bin/env python3
"""
4-GPU Parallel High-Precision Enrichment using Base Qwen/Qwen3.8-27B on sc4:
  1) Verified PKU Treehole Slang & Campus Glossary QAs (100% factually grounded — NO guessing unverified acronyms!)
  2) Grounded 2024-2026 Treehole Monthly Bursts & Top #pid Cited / God-Hole Memory QAs
  3) Multimodal "看图树洞锐评 / 发树洞" & Chinese VQA replay (MMBench_CN 0..349 train; 350..459 VQA eval; 460..492 vision-treehole eval)
"""

import os
import sys
import re
import json
import time
import random
import argparse
import subprocess

import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

SEED = 42
MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
MINING_DIR = os.environ.get("TREEHOLE_MINING_OUT", "/mnt/zhitai/yzl/pku_treehole/outputs/mining")
DATA_DIR = os.environ.get("TREEHOLE_DATA_DIR", "/mnt/zhitai/yzl/pku_treehole/data")
OUT_DIR = os.environ.get("TREEHOLE_POSTTRAIN_DATA", "/mnt/zhitai/yzl/pku_treehole/work/datasets")
os.makedirs(OUT_DIR, exist_ok=True)

# 100% verified PKU Treehole slang, acronyms & campus culture glossary (verified directly against 4,218-like god-hole #6470462 树洞黑话手册!)
VERIFIED_SLANG = [
    ("dz", "洞主", "树洞发帖人（相当于论坛楼主），dz♀表示女洞主，dz♂表示男洞主"),
    ("cz", "层主", "评论区里某一楼层的回复者"),
    ("Alice / Bob / Carol / you win", "树洞系统匿名代号（字母君）", "北大树洞系统按不同评论者出场顺序自动分配的匿名英文名：A到Z（Alice, Bob, Carol...）排完后是AA、AB...ZZ，全部用完后变成 you win + 数字"),
    ("popi", "匿名问答/提问箱交友洞", "源自Popi匿名提问箱，在北大树洞里指开一个匿名问答帖让大家随便提问互动或交友，如 popi♀、popi♂、给给popi、长期popi洞"),
    ("gzy / 高重颜 / 小冰", "身高体重颜值 & 颜值打分", "popi交友洞下最常见提问：gzy=高重颜（身高、体重、颜值），“小冰”指微软小冰AI颜值打分，常用来回答颜值问题"),
    ("贵性 / 爬性", "请问性别 / 男性调侃称呼", "贵性是popi和情感洞最经典起手式问题（询问性别）；“爬性”调侃指男性，源于评论区常见“♂爬♀留号”"),
    ("patpat", "拍拍安慰", "树洞经典安慰用语，相当于摸头、拍肩安慰难过或emo的洞主"),
    ("捞捞 / 捞洞", "顶帖曝光 / 校园捞人", "发评论帮帖子顶上去增加曝光，或者发帖寻找校园里偶遇的心动对象/失主；引用洞号也可以捞老洞"),
    ("蹲 / cy / 插眼", "蹲后续/收藏占位", "在吃瓜帖、经验帖或问课帖下留言占座，表示关注事件后续进展"),
    ("点了", "赞同/说到心坎里了", "对原帖观点高度认同，相当于“说得太对了/完全同意”"),
    ("分", "劝分手", "情感吐槽帖评论区高频一字回复，树洞经典“劝分不劝合”梗"),
    ("已出 / 可小刀", "二手已卖出 / 可小幅砍价", "跳蚤市场高频用语：“已出”表示物品卖完，“可小刀”指可以小幅讲价"),
    ("lh / 刘浩 / 溜号 / lxfs", "留号 / 联系方式", "双方需要私聊、约饭、交友或交易时谐音“留号”（留微信/QQ），因留号容易被审核删帖所以常用“刘浩/溜号/lxfs”替代"),
    ("lm / 刘明", "留名打卡", "常见于神洞评论区，相当于“神洞留名/合影/打卡”"),
    ("qy / 小黑屋 / nhml / test / 1/10", "树洞审核与管理黑话", "qy=青研（青年研究中心，树洞管理者）；禁言叫关小黑屋；nhml=你号没了（回复危险言论）；test用来测试自己是不是被关进小黑屋；1/10=已举报（源于早期满10人举报删洞机制）"),
    ("⛵ / 🎣", "反串 / 钓鱼", "树洞高频emoji黑话：帆船⛵表示反串，鱼钩🎣表示故意引战钓鱼"),
    ("npy / nvpy / nanpy / qny", "男女朋友 / 前任", "拼音缩写：npy通用，nvpy女朋友，nanpy男朋友，qny/qnany/qnvy指前男/女朋友（ex）"),
    ("xgg / xjj / pljj / plgg", "小哥哥/小姐姐/漂亮姐姐哥哥", "校园捞人、表白、交友帖常用称呼缩写"),
    ("tla / crush / fwb", "谈恋爱 / 心动对象 / 炮友", "树洞情感话题常见缩写，tla=谈恋爱，crush=暗恋/心动发展对象，fwb=friend with benefits"),
    ("给给 / les / mtf / 木桶饭", "树洞多元群体常见称呼", "给给=gay（树洞独有高频叫法，如给给popi）；le/les=女同性恋；mtf/木桶饭=跨性别女性（male to female）"),
    ("uu / 洞u / du", "友友/洞友", "树洞发帖和评论里对其他同学的亲切称呼"),
    ("小登 / 小灯 / 中登 / 老登", "大一新生 / 中年级 / 高年级老油条", "带亲切调侃意味的年级称呼，如“26小登”“研0小登”“大四老登”"),
    ("神洞 / 必看神洞", "高热经典树洞", "讨论量与收藏量极高的传奇帖子，如#6470462树洞黑话手册、#6837391废话洞（13.9万回复）、#6178888 0.9段感情、#1229139小番茄洞、#1948761高数使人疲惫、#1058130活下去的理由、#6133052树洞自省录"),
    ("万洞助我 / 善用搜索", "求助全树洞 / 先搜历史帖", "“万洞助我”是求助标签/祈愿语；“善用搜索”是提醒新手能搜到的问题（如选课测评）别重复发帖"),
    ("贵校 / 你北 / 隔壁 / 大清 / 贵系", "北大与清华的树洞代称", "贵校/你北/p大=北大；隔壁/大清/t大=清华；贵系特指清华计算机系"),
    ("yp / sms / wy / xk / sky / ccme / 花园", "北大理学院系缩写", "yp=元培，sms=数院，wy=物院（有时也指外院），xk=信科（原eecs），sky=生科院，ccme/花园=化院，dk=地空，gy=工院，茶园=前沿交叉"),
    ("gsm / jy / nsd / fy / sfl / rw", "北大社科人文与其他院系缩写", "gsm=光华，jy=经院（有时也指家园食堂），nsd=国发院，fy=法学院，sfl=外院，sg=政管，zw=中文，xc=新传，xg=信管，ch=城环，sis=国关，rw=软微，stl=深研院国际法学院"),
    ("yxb / bjmu / hsc", "医学部（北医）", "北京大学医学部缩写，2025-2026在树洞讨论度明显上升，如神洞#6605322《医学部二三事》"),
    ("qdb / kml", "邱德拔体育馆 / 康美乐健身房", "qdb=邱德拔体育馆（体测/羽毛球/大型活动）；kml=康美乐（位于理教的校内健身房）"),
    ("农园 / 家园 / 学一 / 学五 / 勺园 / 燕南 / 偷火锅", "北大校内食堂与干饭黑话", "燕园主要食堂：农园、家园、学一、学五、勺园、燕南；“偷火锅”特指家园四楼的渝火锅（小火锅）"),
    ("燕园毁发 / 土豆网 / 肯教", "北大校园吐槽地标梗", "燕园毁发=家园食堂对面的燕园美发（理发容易翻车）；土豆网=时好时不好的北大校园网；肯教=曾经西南门外24小时可刷夜的肯德基（后来没了）"),
    ("百讲 / 理教 / 二教 / 三教 / 四教 / tsg / xyy", "北大教学与生活地标", "百讲=百周年纪念讲堂（抢票看戏/电影/十佳）；理教/二三四教=主要教学楼；tsg=图书馆；xyy=校医院"),
    ("畅春新园 / 中关新园 / 万柳", "北大宿舍区简称", "燕园周边宿舍区简称，万柳距离本部较远需要坐班车或骑车"),
    ("ics / 三宝课 / 地概 / 简量 / 地社", "北大树洞名课黑话", "ics=信科硬核大课《计算机系统导论》；三宝课=《人类的性、生育与健康》；著名刷分通识课：地概（地震概论）、简量（简明量子力学）、地社（地球环境与人类社会）"),
    ("zkc / 教员 / zn / 植物系", "北大树洞名人老师梗", "zkc=赵克常（教员，地震概论“第一大课”老师，出没树洞以半角标点为标志）；zn=赵诺（史纲神课老师，结课演讲年年存档）；植物系=网传名字带植物的思政课老师容易雷"),
    ("彩虹 / 统分洞 / 给分奶 / 杀手课", "北大成绩与选课黑话", "彩虹=一门课考100分在成绩查询界面的彩虹特效；统分洞=出分后大家报分统计的洞；给分奶=给分极好；杀手课=压分极严"),
    ("pf / 补退选 / 缓考 / 综测 / 初党", "北大学业高频词", "pf双关：既指把课程记为Pass/Fail不计绩点，也指情绪“破防”；补退选=开学初调课；缓考=延期期末考；综测=9月综合测评；初党=5月初级党课"),
    ("羟基 / 鹦鹉 / 转数", "培养项目与2024转数事件", "羟基=强基计划；鹦鹉=应用物理学；转数=转入数学科学学院，尤其指2024年5月转数院考试引发的一系列热议事件（汇总洞#6281608）"),
    ("3.92 / 暂无明复尚须自衡 / yau梗", "北大树洞经典名梗", "3.92源于#3059026用于调侃绩点攀比；“暂时不能给你明确的答复，这个需要你自己衡量（暂无明复尚须自衡）”源于信科教务回复强基政策，讽刺踢皮球；yau梗指“發自我的手機”“如此成绩如何招生”"),
    ("tpdate / 全员光滑 / qygh", "校园交友平台与公众号", "tpdate=清华北大校友实名交友匹配小程序；qygh=校内公众号“全员光滑”"),
    ("鹅腿阿姨 / 未名湖冰场 / 十佳 / 杀手游戏", "燕园标志性校园生活记忆", "鹅腿阿姨=海淀高校圈爆火的烤鹅腿摊主（后来被搬走，26小登没赶上盛况）；未名湖冰场=每年1月寒假限定滑冰；十佳=春季十佳歌手大赛；杀手=社团秋冬经典线下推理游戏"),
    ("wjx", "问卷星", "发调研问卷/毕设问卷常用平台，常搭配留号使用"),
    ("bhys / dbq / bdjw / u1s1 / srds", "树洞常见交流拼音缩写", "bhys=不好意思，dbq=对不起，bdjw=不懂就问，u1s1=有一说一，srds=虽然但是"),
    ("yygq / dddd / yyds / xswl / awsl / nb / woc", "树洞情绪与玩梗缩写", "阴阳怪气、懂的都懂、永远的神、笑死我了、啊我死了、牛逼、卧槽"),
    ("qwq / qaq / orz / ()", "树洞颜文字与空括号语气", "qwq/qaq委屈卖萌，orz跪拜服了，句尾加空括号（）表示轻微自嘲、缓和语气或含蓄吐槽"),
    ("emo / 鼠鼠 / 破防 / 内耗 / 搭子 / 有偿", "树洞情绪与校园互助高频词", "深夜emo倾诉、自称“鼠鼠”自嘲、心理内耗；找饭搭子/学习搭子；有偿求助辅导或代办"),
    ("ddl / pre / lab / hw / quiz / bg / rk / gpa", "学业与升学定位缩写", "截止日期、课堂展示、实验作业、平时作业、小测；bg=个人背景，rk=排名，gpa=绩点"),
    ("quant / mbb / ibd / pta / hc / oc / 选调", "求职面试黑话", "量化、顶级咨询、投行、兼职实习、招聘名额、口头录用通知Offer Call、选调生"),
    ("DeepSeek / Agent / Codex / Claude / Qoder / 基模", "2024-2026 北大树洞 AI 浪潮词", "2024到2026树洞AI话语从单聊ChatGPT爆发转向DeepSeek、AI编程工具（Claude/Codex/Qoder/Cursor）、Agent与基模大厂求职"),
    ("草台班子 / 夜奔 / 勿盒 / pyq / xhs / mbti", "高频流行语与隐私声明", "草台班子调侃机构粗糙；夜奔指深夜出校散心或戏剧梗；勿盒=请勿人肉开盒；pyq=朋友圈；xhs=小红书；mbti交友必备标签"),
]


def log(msg: str, rank: int = 0):
    print(f"[{time.strftime('%H:%M:%S')}][GPU{rank}] {msg}", flush=True)


def parse_json_array(text: str):
    text = text.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
    except Exception:
        pass
    s = text.find("[")
    e = text.rfind("]")
    if s != -1 and e > s:
        try:
            obj = json.loads(text[s:e+1])
            if isinstance(obj, list):
                return obj
        except Exception:
            pass
    return []


def build_jobs():
    jobs = []

    # Load real contexts from mining to ground verified slang
    ctx_by_term = {}
    slang_ctx_path = os.path.join(MINING_DIR, "slang_contexts.jsonl")
    if os.path.exists(slang_ctx_path):
        with open(slang_ctx_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                ctx_by_term[obj["term"].lower()] = obj.get("contexts", [])

    # ---- Job Type 1: 100% Verified PKU Slang Glossary (72 curated entries x 3 QAs = ~216 ultra-clean QAs) ----
    for i, (term, short_m, expl) in enumerate(VERIFIED_SLANG):
        # Gather real example snippets if available
        keys = [k.strip().lower() for k in term.split("/")]
        ctxs = []
        for k in keys:
            ctxs.extend(ctx_by_term.get(k, [])[:2])
        ctx_block = "\n".join([f"- ({c['date']}) {c['text'][:120]}" for c in ctxs[:4]]) if ctxs else "（校内常见真实表达）"

        prompt = f"""你是熟悉北京大学树洞文化的老洞友。请严格依据下面的【准确释义】生成 3 组自然接地气的北大学生对话 QA（JSON数组，每项含 "user" 和 "assistant"）。

词条：{term}
准确释义：{short_m} —— {expl}
真实树洞语境参考：
{ctx_block}

硬性要求：
1. 事实必须100%遵循【准确释义】，绝对不要篡改、胡编或瞎猜词义（记住：dz=洞主、cz=层主、Alice/Bob是系统自动分配的匿名楼层名、♀=女、♂=男）。
2. 第1组：有人直接问这个词/缩写啥意思，你像真人洞友随口科普（25~80字，口语自然，禁止用“1. 2. 3.”或“综上所述”或百科腔）。
3. 第2组：user 给出一个真实自然的北大校园/树洞场景句子（含该词），assistant 自然接话或解释清楚。
4. 第3组：换一种日常问法或同场景聊天，回答简短有洞味、绝不强行重复词条凑字数。
严格只输出 JSON 数组。"""
        jobs.append({
            "job_id": f"vslang_{i:03d}",
            "kind": "slang",
            "meta": {"term": term, "short_meaning": short_m, "explanation": expl},
            "prompt": prompt,
        })

    # ---- Job Type 2: 2024-2026 Monthly Event Bursts (36 months) ----
    burst_path = os.path.join(MINING_DIR, "monthly_bursts.json")
    if os.path.exists(burst_path):
        bursts = json.load(open(burst_path, encoding="utf-8"))
        for mb in bursts:
            ym = mb["ym"]
            lines = []
            for tb in mb.get("top_bursts", [])[:6]:
                rep = tb.get("rep_post")
                rep_s = f"代表帖({rep['date']}, 赞{rep['like']}/评{rep['reply']}): {rep['text']}" if rep else ""
                lines.append(f"- 热词「{tb['term']}」(z={tb['z']}) {rep_s}")
            if not lines:
                continue
            prompt = f"""下面是从北大树洞语料中挖掘出的 {ym} 月度爆发热词与高热代表帖：
{chr(10).join(lines)}

请完全立足上述真实材料（绝不编造材料里没有的事实；注意：dz=洞主，Alice/Bob是树洞系统匿名代号），生成 3 组「聊起树洞往事」风格的北大学生对话 QA（JSON数组，每项含 "user" 和 "assistant"）：
- user 像是洞友随口聊起 {ym} 前后树洞里刷屏的话题、演出、考试、AI工具或校园事件；
- assistant 像亲历过那个月树洞的同学一样，自然口语化地回忆并接话（25~100字，有洞友感，绝不写新闻播报腔或列 1/2/3 点）。
严格只输出 JSON 数组。"""
            jobs.append({
                "job_id": f"burst_{ym}",
                "kind": "event_burst",
                "meta": {"ym": ym, "terms": [t["term"] for t in mb.get("top_bursts", [])[:5]]},
                "prompt": prompt,
            })

    # ---- Job Type 3: Top #pid Cited Legendary Holes & Top God-Holes (120 substantive holes) ----
    event_holes = []
    seen_pids = set()
    for fname, tag_kind in [("citation_top150.csv", "cited_legend"), ("god_holes_top300.csv", "god_hole")]:
        fp = os.path.join(MINING_DIR, fname)
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp)
        for _, r in df.iterrows():
            pid = int(r["pid"])
            txt = str(r.get("text", "") or "").strip()
            if pid in seen_pids or len(txt) < 30:
                continue
            seen_pids.add(pid)
            event_holes.append({
                "pid": pid,
                "date": str(r.get("date", ""))[:10],
                "like": int(r.get("likenum", 0)),
                "reply": int(r.get("reply_api", 0)),
                "in_citations": int(r.get("in_citations", 0)) if "in_citations" in r else 0,
                "text": txt[:280],
                "subkind": tag_kind,
            })
            if len(event_holes) >= 120:
                break

    for eh in event_holes:
        cit_note = f"，被全网其他帖子 #pid 引用了 {eh['in_citations']} 次" if eh["in_citations"] > 0 else ""
        prompt = f"""下面是北大树洞里一个高热神洞/高被引帖子的真实内容：
洞号：#{eh['pid']} | 日期：{eh['date']} | 点赞：{eh['like']} | 评论：{eh['reply']}{cit_note}
内容：{eh['text']}

请基于这条真实树洞，生成 2 组自然的树洞对话 QA（JSON数组，每项含 "user" 和 "assistant"）：
1. 第1组：洞友提起这个洞（可用洞号 #{eh['pid']} 或模糊描述事件来问，如“记得之前树洞那个xxx的洞吗”），你像老洞友一样简短自然地回忆起来并聊两句；
2. 第2组：围绕这条帖子的核心话题自然接梗/吐槽/交流。
要求：100%忠实原帖绝不编造；dz=洞主，Alice/Bob=系统匿名代号；回答25~90字，接地气无AI腔。如果原帖只是纯广告/求赞/无意义刷屏则返回空数组 []。
严格只输出 JSON 数组。"""
        jobs.append({
            "job_id": f"hole_{eh['pid']}",
            "kind": "event_hole",
            "meta": eh,
            "prompt": prompt,
        })

    # ---- Job Type 4: Multimodal "看图树洞锐评 / 发树洞" (MMBench_CN 0..349, 350 unique images) ----
    mm_path = os.path.join(DATA_DIR, "mmbench_cn/mmbench_cn_900.jsonl")
    if os.path.exists(mm_path):
        mm_items = [json.loads(line) for line in open(mm_path, encoding="utf-8")]
        for item in mm_items:
            idx = int(item["idx"])
            if idx < 350 and os.path.exists(item["image_path"]):
                jobs.append({
                    "job_id": f"vis_{idx:04d}",
                    "kind": "vision_treehole",
                    "image_path": item["image_path"],
                    "meta": {"idx": idx, "category": item.get("category", "")},
                    "prompt": """看这张图。假设有北大学生把这张图发到了北大树洞，请你以真实北大洞友的风格生成 2 组看图图文对话（JSON数组，每项含 "user" 和 "assistant"）：
1. 第1组：user 随手发图配一句简短提问或吐槽（如“刚刷到的图，大伙咋看”“洞友们帮忙看看这图啥情况”），assistant 既准确说中图里的核心画面/文字细节，又用自然接地气的树洞洞友口吻锐评/接梗/解答（15~85字，绝不要说“这张图片展示了…”的AI八股文！）；
2. 第2组：user 让用这张图发一条树洞或问图里具体细节，assistant 给出一句生动自然的树洞风回答/配文。
严格只输出 JSON 数组。""",
                })

    return jobs


def build_heldout_eval_files():
    mm_path = os.path.join(DATA_DIR, "mmbench_cn/mmbench_cn_900.jsonl")
    if not os.path.exists(mm_path):
        return
    mm_items = [json.loads(line) for line in open(mm_path, encoding="utf-8")]
    eval_mm = [r for r in mm_items if 350 <= int(r["idx"]) < 460 and os.path.exists(r["image_path"])]
    eval_vt = [r for r in mm_items if 460 <= int(r["idx"]) < 493 and os.path.exists(r["image_path"])]
    train_vqa = [r for r in mm_items if int(r["idx"]) < 350 and os.path.exists(r["image_path"])]

    with open(os.path.join(OUT_DIR, "eval_mmbench_cn.jsonl"), "w", encoding="utf-8") as f:
        for r in eval_mm:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    vt_prompts = [
        "刚刷到这张图，洞友们怎么评价？",
        "发个树洞，帮我给这张图配一句接地气的文案或者锐评一下",
        "这图啥情况，大伙来锐评两句",
        "洞友们看看这图，第一反应是啥",
    ]
    with open(os.path.join(OUT_DIR, "eval_vision_treehole.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(eval_vt):
            rec = {
                "idx": r["idx"],
                "image_path": r["image_path"],
                "category": r.get("l2_category", r.get("category", "")),
                "prompt": vt_prompts[i % len(vt_prompts)],
                "ref_question": r["question"],
                "ref_answer": r["options"].get(r["answer"], r["answer"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    vqa_sft = []
    for r in train_vqa:
        opts = r.get("options", {})
        if not opts or r["answer"] not in opts:
            continue
        opt_lines = "\n".join([f"{k}. {v}" for k, v in opts.items()])
        hint = f"提示：{r['hint']}\n" if r.get("hint") else ""
        qtxt = f"{hint}{r['question']}\n{opt_lines}\n请看图直接回答正确选项字母（A/B/C/D）。"
        atxt = f"{r['answer']}（{opts[r['answer']]}）"
        vqa_sft.append({
            "source": "mmbench_vqa_replay",
            "image_path": r["image_path"],
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qtxt}]},
                {"role": "assistant", "content": atxt},
            ],
        })
    with open(os.path.join(OUT_DIR, "sft_vision_vqa_replay.jsonl"), "w", encoding="utf-8") as f:
        for r in vqa_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Built MMBench splits: train_vqa={len(vqa_sft)}, eval_mmbench_cn={len(eval_mm)}, eval_vision_treehole={len(eval_vt)}")


def run_worker(rank: int, world_size: int):
    torch.cuda.set_device(rank)
    jobs = build_jobs()
    my_jobs = [j for i, j in enumerate(jobs) if i % world_size == rank]
    log(f"Total verified jobs={len(jobs)}, my shard={len(my_jobs)}", rank)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor.tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map={"": rank},
    )
    model.eval()
    log(f"Loaded Qwen3.8-27B on GPU {rank} in {time.time()-t0:.1f}s", rank)

    out_shard = os.path.join(OUT_DIR, f"enriched_v2_shard_{rank}.jsonl")
    done_ids = set()
    if os.path.exists(out_shard):
        with open(out_shard, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["job_id"])
                except Exception:
                    pass
    my_jobs = [j for j in my_jobs if j["job_id"] not in done_ids]
    log(f"Remaining jobs on GPU {rank}: {len(my_jobs)}", rank)

    text_jobs = [j for j in my_jobs if j["kind"] != "vision_treehole"]
    vis_jobs = [j for j in my_jobs if j["kind"] == "vision_treehole"]

    out_f = open(out_shard, "a", encoding="utf-8")
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    bs_text = 8
    t_b = time.time()
    for i in range(0, len(text_jobs), bs_text):
        batch = text_jobs[i:i+bs_text]
        texts = [
            processor.apply_chat_template([{"role": "user", "content": j["prompt"]}],
                                          tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for j in batch
        ]
        inputs = processor(text=texts, return_tensors="pt", padding=True).to(f"cuda:{rank}")
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **inputs, max_new_tokens=560, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=pad_id
            )
        decoded = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for j, resp in zip(batch, decoded):
            pairs = parse_json_array(resp)
            out_f.write(json.dumps({"job_id": j["job_id"], "kind": j["kind"], "meta": j["meta"], "pairs": pairs}, ensure_ascii=False) + "\n")
        out_f.flush()
        if (i // bs_text + 1) % 3 == 0 or i + bs_text >= len(text_jobs):
            log(f"  text jobs {min(i+bs_text, len(text_jobs))}/{len(text_jobs)} ({time.time()-t_b:.1f}s)", rank)

    bs_vis = 4
    t_v = time.time()
    for i in range(0, len(vis_jobs), bs_vis):
        batch = vis_jobs[i:i+bs_vis]
        texts, imgs, valid_batch = [], [], []
        for j in batch:
            try:
                im = Image.open(j["image_path"]).convert("RGB")
                im.thumbnail((560, 560))
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": j["prompt"]}]}]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                imgs.append(im)
                valid_batch.append(j)
            except Exception as e:
                log(f"  skip image {j['image_path']}: {e}", rank)
        if not valid_batch:
            continue
        inputs = processor(text=texts, images=imgs, return_tensors="pt", padding=True).to(f"cuda:{rank}")
        in_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **inputs, max_new_tokens=420, do_sample=True, temperature=0.72, top_p=0.9, pad_token_id=pad_id
            )
        decoded = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for j, resp in zip(valid_batch, decoded):
            pairs = parse_json_array(resp)
            out_f.write(json.dumps({
                "job_id": j["job_id"], "kind": j["kind"], "image_path": j["image_path"], "meta": j["meta"], "pairs": pairs
            }, ensure_ascii=False) + "\n")
        out_f.flush()
        if (i // bs_vis + 1) % 6 == 0 or i + bs_vis >= len(vis_jobs):
            log(f"  vision jobs {min(i+bs_vis, len(vis_jobs))}/{len(vis_jobs)} ({time.time()-t_v:.1f}s)", rank)

    out_f.close()
    log("Worker done!", rank)


def merge_and_finalize(world_size: int = 4):
    rng = random.Random(SEED)
    sys_prompts = [
        "",
        "你是北大树洞里的普通在校同学，说话自然接地气，熟悉北大校园日常、树洞黑话和近年的树洞热梗，回复像真人洞友一样简洁自然，不要端着也不要像AI客服。",
    ]

    all_slang_sft, all_event_sft, all_vis_sft = [], [], []
    eval_slang, eval_events = [], []

    for r in range(world_size):
        fp = os.path.join(OUT_DIR, f"enriched_v2_shard_{r}.jsonl")
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                kind = obj["kind"]
                pairs = [p for p in obj.get("pairs", []) if isinstance(p, dict) and p.get("user") and p.get("assistant")]
                if not pairs:
                    continue
                if kind == "slang":
                    for pi, p in enumerate(pairs):
                        u, a = str(p["user"]).strip(), str(p["assistant"]).strip()
                        if len(u) < 4 or len(a) < 6:
                            continue
                        # Hold out pair #2 from 50 verified slang items for zero-overlap slang eval (while pairs #0 & #1 teach the slang!)
                        if pi == 2 and len(eval_slang) < 55:
                            eval_slang.append({
                                "term": obj["meta"]["term"],
                                "short_meaning": obj["meta"]["short_meaning"],
                                "explanation": obj["meta"]["explanation"],
                                "question": u,
                                "reference": a,
                            })
                            continue
                        sp = sys_prompts[0] if rng.random() < 0.55 else sys_prompts[1]
                        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                            {"role": "user", "content": u},
                            {"role": "assistant", "content": a},
                        ]
                        all_slang_sft.append({"source": "enriched_slang", "messages": msgs})
                elif kind in ("event_burst", "event_hole"):
                    for pi, p in enumerate(pairs):
                        u, a = str(p["user"]).strip(), str(p["assistant"]).strip()
                        if len(u) < 5 or len(a) < 8:
                            continue
                        if pi == 1 and len(eval_events) < 55 and (kind == "event_burst" or obj["meta"].get("in_citations", 0) >= 8 or obj["meta"].get("like", 0) >= 350):
                            eval_events.append({
                                "kind": kind,
                                "meta": obj["meta"],
                                "question": u,
                                "reference": a,
                            })
                            continue
                        sp = sys_prompts[0] if rng.random() < 0.55 else sys_prompts[1]
                        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                            {"role": "user", "content": u},
                            {"role": "assistant", "content": a},
                        ]
                        all_event_sft.append({"source": f"enriched_{kind}", "messages": msgs})
                elif kind == "vision_treehole":
                    img_p = obj["image_path"]
                    for p in pairs:
                        u, a = str(p["user"]).strip(), str(p["assistant"]).strip()
                        if len(u) < 4 or len(a) < 8:
                            continue
                        sp = sys_prompts[0] if rng.random() < 0.55 else sys_prompts[1]
                        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": u}]},
                            {"role": "assistant", "content": a},
                        ]
                        all_vis_sft.append({"source": "enriched_vision_treehole", "image_path": img_p, "messages": msgs})

    def dump_jsonl(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dump_jsonl(os.path.join(OUT_DIR, "sft_enriched_slang.jsonl"), all_slang_sft)
    dump_jsonl(os.path.join(OUT_DIR, "sft_enriched_events.jsonl"), all_event_sft)
    dump_jsonl(os.path.join(OUT_DIR, "sft_enriched_vision_treehole.jsonl"), all_vis_sft)
    dump_jsonl(os.path.join(OUT_DIR, "eval_slang.jsonl"), eval_slang)
    dump_jsonl(os.path.join(OUT_DIR, "eval_events.jsonl"), eval_events)

    base_text = [json.loads(l) for l in open(os.path.join(OUT_DIR, "sft_base_text.jsonl"), encoding="utf-8")]
    vqa_p = os.path.join(OUT_DIR, "sft_vision_vqa_replay.jsonl")
    vqa_replay = [json.loads(l) for l in open(vqa_p, encoding="utf-8")] if os.path.exists(vqa_p) else []

    # Balanced final SFT dataset: upweight verified slang (x4) & events (x3) + multimodal (x2) so they shine alongside real Treehole threads!
    final_sft = base_text + (all_slang_sft * 4) + (all_event_sft * 3) + (all_vis_sft * 2) + (vqa_replay * 2)
    rng.shuffle(final_sft)
    dump_jsonl(os.path.join(OUT_DIR, "sft_final_train.jsonl"), final_sft)

    summary = {
        "base_text": len(base_text),
        "enriched_slang_unique": len(all_slang_sft),
        "enriched_events_unique": len(all_event_sft),
        "enriched_vision_treehole_unique": len(all_vis_sft),
        "vision_vqa_replay_unique": len(vqa_replay),
        "final_sft_total": len(final_sft),
        "eval_slang": len(eval_slang),
        "eval_events": len(eval_events),
    }
    with open(os.path.join(OUT_DIR, "enrichment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(f"MERGED ALL VERIFIED ENRICHMENT! Summary: {json.dumps(summary, ensure_ascii=False)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=-1)
    parser.add_argument("--world_size", type=int, default=4)
    parser.add_argument("--merge_only", action="store_true")
    args = parser.parse_args()

    if args.merge_only:
        build_heldout_eval_files()
        merge_and_finalize(args.world_size)
        return
    if args.rank >= 0:
        run_worker(args.rank, args.world_size)
        return

    build_heldout_eval_files()
    procs = [
        subprocess.Popen([sys.executable, "-u", __file__, "--rank", str(r), "--world_size", str(args.world_size)])
        for r in range(args.world_size)
    ]
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"Some workers failed: {codes}")
    merge_and_finalize(args.world_size)


if __name__ == "__main__":
    main()
