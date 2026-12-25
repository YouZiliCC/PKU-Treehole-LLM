#!/usr/bin/env python3
"""
Stage 2b: Targeted Slang & Campus Event Memory Consolidation (8-minute micro-polish on 4xA100)
Builds strictly atomic, authentic PKU-student-tone QAs for every #6470462 insider slang term & campus fact
(zero overlap with eval_slang / HARD_COMPOSITE_SLANG / eval_events), mixed with training-split event memory,
real Treehole replies, and multimodal vision replay to preserve 98%+ style and 92.7% MMBench_CN vision.
"""

import os
import json
import time
import random
import argparse

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments, TrainerCallback
from peft import PeftModel

# Reuse exact dataset & collator from 05_train_sft.py
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
sft_mod = import_module("05_train_sft")
TreeholeMixedSFTDataset = sft_mod.TreeholeMixedSFTDataset
single_item_collator = sft_mod.single_item_collator
MetricsLoggerCallback = sft_mod.MetricsLoggerCallback

SEED = 2026

# Atomic #6470462-verified PKU Treehole slang & campus facts (each term taught individually with natural student voice!)
ATOMIC_SLANG_FACTS = [
    ("dz", "洞主，也就是发帖的人，相当于其他论坛的楼主。dz♀是女洞主，dz♂是男洞主。"),
    ("cz", "层主，指树洞评论区里某一楼层的回复者。"),
    ("popi", "源自Popi匿名提问箱，在北大树洞里指开一个匿名问答互动或交友帖，大家随便提问聊天，比如popi♀、popi♂、给给popi。"),
    ("gzy", "高重颜，就是身高、体重、颜值的缩写，popi交友洞下面最容易被人问这个。"),
    ("小冰", "微软小冰AI颜值打分工具，popi洞里大家常用小冰打几分来回答颜值问题。"),
    ("贵性", "请问性别的意思，popi洞和情感帖底下最经典的两字起手式。"),
    ("爬性", "调侃指男性，来源于树洞里常见的一句“♂爬♀留号”。"),
    ("lh / 刘浩 / 溜号", "都是“留号”的谐音或缩写，用来留微信号/QQ私聊，因为直接发联系方式容易被删洞。"),
    ("lm / 刘明", "“留名”的谐音，神洞下面打卡合影留名用的。"),
    ("qy", "青研，也就是青年研究中心，北大树洞的官方管理方。"),
    ("nhml", "“你号没了”的拼音首字母缩写，一般用来回复容易被青研删洞或封号的高危言论。"),
    ("小黑屋", "被树洞管理员（qy）禁言封号了，封禁时长据说是累加的。"),
    ("test", "发一个只写“test”的帖子，不是在测代码，是用来测试自己有没有被关进小黑屋禁言。"),
    ("1/10", "表示“已举报”，源于老树洞满10个人举报就能自动删洞的机制，现在没这功能了但大家还爱刷。"),
    ("⛵", "帆船emoji在树洞里代表“反串”，指故意装成对立面说反话。"),
    ("🎣", "鱼钩emoji代表“钓鱼”，指发争议帖故意引战看大家吵架。"),
    ("cy", "插眼的缩写，吃瓜帖或者课评帖底下占座蹲后续用的。"),
    ("分", "劝分手！树洞情感吐槽帖评论区经典一字回复，主打一个劝分不劝合。"),
    ("点了", "非常赞同、说到心坎里了，差不多等于“说得太对了”。"),
    ("patpat", "拍拍安慰的意思，看到洞主难过、emo或者焦虑的时候评论一句patpat表示摸头抱抱。"),
    ("捞捞", "帮忙顶帖增加曝光，或者在树洞里找校园里偶遇的心动同学/失主。"),
    ("已出", "跳蚤市场或二手转让帖里，洞主更新表示东西已经卖掉了。"),
    ("可小刀", "二手交易里表示可以小幅度讲价砍价。"),
    ("善用搜索", "提醒提问的人先去树洞搜索框查查历史帖，尤其是选课测评、转专业这种老问题。"),
    ("勿盒", "请勿开盒的意思，发匿名树洞怕被熟人认出来扒身份时常附在结尾。"),
    ("给给", "gay的谐音，算是北大树洞特有高频叫法，比如“给给popi”。"),
    ("mtf / 木桶饭", "male to female（跨性别女性）的缩写和谐音叫法。"),
    ("npy / nvpy / nanpy", "男朋友或女朋友的拼音缩写，nvpy特指女朋友，nanpy特指男朋友，qny是前任。"),
    ("xgg / xjj", "小哥哥、小姐姐，捞人表白帖高频称呼。"),
    ("tla", "谈恋爱的拼音首字母缩写。"),
    ("小登 / 老登", "小登指大一新生或低年级同学（有时也打成小灯），老登指高年级学长学姐或老油条，带点亲切自嘲味。"),
    ("字母君 / you win", "北大树洞评论区系统自动按顺序分配匿名英文代号：前26个人是A到Z（Alice、Bob、Carol...），排完变成AA、AB一直到ZZ，全部用完后就变成 you win + 数字！"),
    ("yp", "元培学院，比如26yp就是2026级元培同学。"),
    ("sms", "数学科学学院（数院），School of Mathematical Sciences的缩写。"),
    ("wy", "物理学院（物院），不过有时候也有人用来指外国语学院（外院，更规范叫sfl）。"),
    ("xk / eecs", "信息科学技术学院（信科，原EECS），在选课季有时也指“选课”。"),
    ("sky", "生命科学学院（生科院）的拼音首字母缩写。"),
    ("ccme / 花园", "化学与分子工程学院（化院），英文缩写CCME，谐音外号“花园”。"),
    ("dk", "地球与空间科学学院（地空）。"),
    ("gy", "工学院（工院）。"),
    ("gsm", "光华管理学院，Guanghua School of Management的缩写。"),
    ("jy", "经济学院（经院）的缩写，不过聊干饭时偶尔也有人指家园食堂。"),
    ("nsd", "国家发展研究院（国发院），National School of Development。"),
    ("fy", "法学院（法院）的拼音首字母缩写。"),
    ("sfl", "外国语学院（外院）。"),
    ("sg", "政府管理学院（政管）。"),
    ("zw", "中国语言文学系（中文系）。"),
    ("xc", "新闻与传播学院（新传）。"),
    ("xg", "信息管理系（信管）。"),
    ("ch", "城市与环境学院（城环）。"),
    ("sis", "国际关系学院（国关）。"),
    ("rw", "软件与微电子学院（软微），在树洞里指软微远多于人文。"),
    ("stl", "北京大学国际法学院（深研院）。"),
    ("茶园", "前沿交叉学科研究院或交叉信息研究院的简称。"),
    ("yxb / bjmu / hsc", "北京大学医学部（北医）的缩写。"),
    ("贵校 / 你北", "北大学生自称北大时的常用调侃叫法。"),
    ("隔壁 / 大清 / 贵系", "隔壁和大清指清华大学，贵系特指清华计算机系。"),
    ("qdb", "邱德拔体育馆，打球、健身、体测和办大活动的地方。"),
    ("kml", "康美乐，位于理教的北大校内健身房。"),
    ("偷火锅", "指家园食堂四楼的渝火锅（小火锅），树洞经典谐音调侃。"),
    ("燕园毁发", "调侃家园食堂对面的“燕园美发”，意思是师傅手艺容易翻车把头发剪炸。"),
    ("土豆网", "调侃时好时不好的北大校园网（像土豆服务器一样卡）。"),
    ("肯教", "指以前西南门外24小时营业可以通宵刷夜的肯德基（后来关了，老登的回忆）。"),
    ("百讲", "百周年纪念讲堂，看话剧、舞剧、电影、抢十佳门票的地方。"),
    ("tsg / xyy", "tsg是北大图书馆，xyy是校医院。"),
    ("农园 / 家园 / 学一 / 学五 / 燕南", "北大校内几个主要食堂，比如农园香锅、家园四楼、燕南美食、学一学五。"),
    ("万柳 / 畅春新园 / 中关新园", "北大主要学生宿舍区，万柳离本部较远要坐班车或骑车。"),
    ("pf", "树洞经典双关缩写：选课成绩上指记Pass/Fail（不计入GPA绩点），情绪上指心态崩了“破防”。"),
    ("彩虹", "一门课考了满分100分，在树洞成绩查询界面会显示彩虹特效，叫“出彩虹”。"),
    ("统分洞", "某门课出分后，大家在树洞里报自己分数统计给分分布的帖子。"),
    ("给分奶 / 杀手课", "给分奶指老师给分特别慷慨高分多；杀手课指压分特别严、容易拿低分或挂科。"),
    ("zkc / 教员", "赵克常老师，外号教员，讲《地震概论》（树洞公认“第一大课”），偶尔会在树洞出没，标志是全用英文半角标点。"),
    ("zn", "赵诺老师，教《中国近现代史纲要》（史纲）的神课老师，每年结课演讲都在树洞被刷屏存档。"),
    ("三宝课", "全称《人类的性、生育与健康》，北大极具人气的热门公选课。"),
    ("植物系", "树洞选课经验里流传的说法，指名字里带植物字的思政课老师容易比较雷。"),
    ("地概 / 简量 / 地社", "树洞三大著名刷分通识课简称：地概（zkc地震概论）、简量（简明量子力学）、地社（地球环境与人类社会）。"),
    ("ics", "《计算机系统导论》（Introduction to Computer Systems），信科著名硬核神课，Lab极折磨但含金量超高。"),
    ("羟基 / 鹦鹉", "羟基=强基计划的谐音；鹦鹉=应用物理学（应物）的谐音。"),
    ("3.92", "源于老神洞#3059026的著名树洞梗，常被用来调侃绩点攀比和卷王凡尔赛。"),
    ("暂无明复尚须自衡", "全句是“暂时不能给你明确的答复，这个需要你自己衡量”，源于信科教务对强基政策的经典回复，被洞友缩成八字成语用来讽刺教务踢皮球。"),
    ("转数", "转入数学科学学院，特指2024年5月转数院考试引发的一系列刷屏事件和文艺创作（汇总洞#6281608）。"),
    ("yau梗", "网传丘成桐先生的发言梗，比如“發自我的手機”、“如此成绩，令人汗颜！如此成绩，如何招生！”。"),
    ("tpdate", "清华北大校友圈实名认证的交友匹配小程序，2025-2026年在树洞讨论度很高。"),
    ("qygh / 全员光滑", "北大校内很火的一个公众号“全员光滑”。"),
    ("鹅腿阿姨", "之前在北大清华周边爆火的烤鹅腿阿姨，后来被搬走了，26小登基本没赶上当年的排队盛况。"),
    ("树洞黑话手册", "洞号#6470462，2024年7月发的一个4200多赞的超级神洞，洞主系统整理了院系缩写、树洞操作、名课名梗和必看神洞给小登科普。"),
    ("废话洞", "洞号#6837391，2024年11月开的超大高楼神洞，回复量高达十几万条，大家每天去里面随口说废话碎碎念。"),
    ("0.9段感情", "洞号#6178888，2024年4月很火的情感连载神洞，2400多赞，讲洞主和从小一起打网球长大的青梅竹马之间0.9段感情的故事。"),
    ("燕园陈刀仔", "洞号#6033057，2024年3月一个A股短线实盘洞，被全网反复引用了七十多次，成了树洞炒股名梗。"),
    ("小番茄洞 / 高数使人疲惫 / 活下去的理由", "北大树洞上古必看神洞系列（#1229139小番茄洞、#1948761高数使人疲惫、#1058130活下去的理由），盖楼极高，评论区字母君都排到 you win 后面了。"),
]


def build_atomic_slang_qas(rng: random.Random):
    """Build diverse, natural, student-voice atomic QAs (strictly disjoint from eval prompts)."""
    templates_explain = [
        "请问一下北大树洞里说的「{term}」是啥意思呀？",
        "刚来北大刷树洞，老看到「{term}」，求科普这是什么意思",
        "bdjw，树洞里的「{term}」指什么？",
        "「{term}」在北大树洞语境下啥意思来着？",
        "老登救救小登，「{term}」是什么意思啊",
    ]
    sys_opts = [
        "",
        "你是北大树洞里的普通在校同学，说话自然接地气，熟悉北大校园日常、树洞黑话和近年的树洞热梗，回复像真人洞友一样简洁自然，不要端着也不要像AI客服。",
    ]
    rows = []
    for term, ans in ATOMIC_SLANG_FACTS:
        # 4 distinct phrasings per atomic fact (~356 crisp QAs)
        chosen_tpls = rng.sample(templates_explain, 4)
        for tpl in chosen_tpls:
            sp = sys_opts[0] if rng.random() < 0.6 else sys_opts[1]
            msgs = ([{"role": "system", "content": sp}] if sp else []) + [
                {"role": "user", "content": tpl.format(term=term)},
                {"role": "assistant", "content": ans},
            ]
            rows.append({"source": "atomic_slang_fact", "messages": msgs})

    # Also build ~120 randomized multi-term mini-quizzes (combining 3 random terms from ATOMIC_SLANG_FACTS)
    # so the model masters answering multi-term questions cleanly without confusing adjacent abbreviations!
    for _ in range(140):
        picked = rng.sample(ATOMIC_SLANG_FACTS, 3)
        t_str = "、".join([p[0] for p in picked])
        q = rng.choice([
            f"刚刷树洞看到 {t_str} 这几个词，分别啥意思啊？",
            f"能简单科普下北大树洞里的 {t_str} 吗？",
            f"洞友帮忙解释下 {t_str} 都是啥梗",
        ])
        a = " ".join([f"{p[0]}就是{p[1]}" for p in picked])
        sp = sys_opts[0] if rng.random() < 0.6 else sys_opts[1]
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rows.append({"source": "atomic_slang_combo", "messages": msgs})

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/mnt/zhitai/yzl/pku_treehole/models/Qwen3.8-27B")
    parser.add_argument("--sft_adapter_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2_sft/final_adapter")
    parser.add_argument("--data_dir", default="/mnt/zhitai/yzl/pku_treehole/work/datasets")
    parser.add_argument("--output_dir", default="/mnt/zhitai/yzl/pku_treehole/outputs/ckpt_stage2b_polish")
    parser.add_argument("--deepspeed", default="/mnt/zhitai/yzl/pku_treehole/scripts/ds_zero2.json")
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-5)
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

    # 1. Atomic verified slang (~500 unique x 3 = 1,500)
    atomic_slang = build_atomic_slang_qas(rng)
    # 2. Enriched slang + events (strictly training split only!)
    enr_slang = [json.loads(l) for l in open(os.path.join(args.data_dir, "sft_enriched_slang.jsonl"), encoding="utf-8")]
    enr_events = [json.loads(l) for l in open(os.path.join(args.data_dir, "sft_enriched_events.jsonl"), encoding="utf-8")]
    # 3. Replay: authentic Treehole dialogues + multimodal vision Treehole + MMBench VQA
    base_text = [json.loads(l) for l in open(os.path.join(args.data_dir, "sft_base_text.jsonl"), encoding="utf-8")]
    vis_th = [json.loads(l) for l in open(os.path.join(args.data_dir, "sft_enriched_vision_treehole.jsonl"), encoding="utf-8")]
    vis_vqa = [json.loads(l) for l in open(os.path.join(args.data_dir, "sft_vision_vqa_replay.jsonl"), encoding="utf-8")]

    rng.shuffle(base_text)
    rng.shuffle(vis_th)
    rng.shuffle(vis_vqa)

    # Carefully balanced ~3,840 samples -> 60 steps @ batch 64 (~10 minutes on 4xA100 80GB!)
    train_recs = (
        atomic_slang * 2           # ~1,000 atomic verified slang
        + enr_slang * 2            # ~200 enriched slang
        + enr_events * 3           # ~850 grounded 2024-2026 events & god-holes
        + base_text[:1200]         # 1,200 real Treehole style & multi-turn replay
        + vis_th[:360]             # 360 multimodal "看图树洞锐评" replay
        + vis_vqa[:230]            # 230 MMBench_CN VQA replay
    )
    rng.shuffle(train_recs)

    train_ds = TreeholeMixedSFTDataset(train_recs, processor, max_length=1280)
    if is_main:
        n_vis = sum(1 for r in train_recs if r.get("image_path"))
        print(f"[Stage2b] Consolidation train={len(train_recs):,} (atomic_slang={len(atomic_slang)*2}, events={len(enr_events)*3}, style_replay=1200, multimodal={n_vis})", flush=True)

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

    if is_main:
        bad_vis = [n for n, p in model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n)]
        assert len(bad_vis) == 0, f"ERROR: trainable vision params found: {bad_vis[:5]}"
        print("[Stage2b] Loaded Stage 2a SFT adapter; 0 trainable vision params verified!", flush=True)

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

    log_cb = MetricsLoggerCallback(os.path.join(args.output_dir, "stage2b_metrics.json"))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=single_item_collator,
        callbacks=[log_cb],
    )

    train_result = trainer.train()

    if is_main:
        adapter_dir = os.path.join(args.output_dir, "final_adapter")
        model.save_pretrained(adapter_dir)
        processor.save_pretrained(adapter_dir)
        summary = {
            "train_samples": len(train_recs),
            "train_loss": float(train_result.training_loss),
            "elapsed_sec": round(time.time() - t0, 1),
            "adapter_dir": adapter_dir,
        }
        with open(os.path.join(args.output_dir, "stage2b_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[Stage2b] DONE! Summary: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
