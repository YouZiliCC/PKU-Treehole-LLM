"""
Multi-Bot Orchestrator & Real-Time Event Broadcaster for PKU Treehole Web Service.
Calls our Qwen3.8-27B-Treehole inference server (running on sc1) over local tunnel.
"""

import os
import io
import re
import time
import json
import base64
import difflib
import random
import asyncio
import logging
from typing import Dict, Set, List, Optional, Any

import httpx
from PIL import Image

from db import TreeholeDB
from bots import BOTS, BOT_BY_ID, BotPersona, select_bots_for_post
from naming import speaker_name_for_index

log = logging.getLogger("treehole-orch")

LLM_BASE_URL = os.environ.get("TREEHOLE_LLM_URL", "http://127.0.0.1:8010")
LLM_API_KEY = os.environ.get("TREEHOLE_LLM_KEY", "change-me-in-env")
UPLOAD_DIR = os.environ.get(
    "TREEHOLE_UPLOAD_DIR",
    "/home/yzl/scratch/text_mining_treehole/webapp/data/uploads",
)

# Available authentic PKU Treehole tags
TREEHOLE_TAGS = [
    "碎碎念",
    "课程心得",
    "校园起居",
    "求职经历",
    "情感",
    "万洞助我",
    "跳蚤市场",
    "失物招领",
    "吃瓜",
    "看图锐评",
]


# Comments that clearly cheer/comfort/question OP directly — bystanders shouldn't auto-Re them
DIRECT_TO_LZ_RE = re.compile(
    r"(dz|洞主|加油|patpat|抱抱|拍拍|摸摸|辛苦[啦了]|祝[你您]?.*好|别哭|慢慢来|没事的|会好的)",
    re.I,
)
# Replies where a bystander accidentally role-plays as OP ("谢谢A君", "我会努力的")
LZ_IMPERSONATION_RE = re.compile(
    r"(谢谢[A-Za-z一-龥]{0,4}(?:君|哥|姐|老师|宝|uu|朋友)?|感谢[A-Za-z一-龥]{0,4}|会努力的|我会加油|我再改改|我再去看看|谢谢鼓励|谢谢安慰|谢谢提醒)",
    re.I,
)


CITED_PID_RE = re.compile(r"#(\d{5,8})|(?<![0-9A-Za-z.#/_:-])(\d{7})(?![0-9])")


def extract_cited_pids(text: str, self_pid: int = 0, limit: int = 2) -> List[int]:
    if not text:
        return []
    found = []
    for m in CITED_PID_RE.finditer(text):
        s = m.group(1) or m.group(2)
        if not s:
            continue
        p = int(s)
        if p != self_pid and p not in found:
            found.append(p)
            if len(found) >= limit:
                break
    return found


class EventHub:
    """Lightweight asyncio fan-out broadcaster for Server-Sent Events (SSE), supporting per-user targeted events."""

    def __init__(self):
        self._subs: Dict[asyncio.Queue, Optional[int]] = {}

    def subscribe(self, user_id: Optional[int] = None) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=120)
        self._subs[q] = user_id
        return q

    def unsubscribe(self, q: asyncio.Queue):
        self._subs.pop(q, None)

    async def publish(self, event: str, data: Dict[str, Any]):
        payload = {"event": event, "data": data, "ts": time.time()}
        dead = []
        for q in list(self._subs.keys()):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subs.pop(q, None)

    async def publish_to_user(self, user_id: int, event: str, data: Dict[str, Any]):
        payload = {"event": event, "data": data, "ts": time.time()}
        dead = []
        for q, uid in list(self._subs.items()):
            if uid != user_id:
                continue
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subs.pop(q, None)


class BotOrchestrator:
    def __init__(self, db: TreeholeDB, hub: EventHub, archive_holes: Optional[Dict[int, Dict[str, Any]]] = None):
        self.db = db
        self.hub = hub
        self.archive_holes = archive_holes or {}
        self._typing_per_pid: Dict[int, int] = {}
        self._active_tasks: Set[asyncio.Task] = set()
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=8.0), trust_env=False)
        self._ambient_task: Optional[asyncio.Task] = None

    async def _resolve_cited_context(self, text: str, self_pid: int, limit: int = 3) -> tuple[str, Optional[str]]:
        """
        Resolve cited #pid or bare 7-digit hole numbers into rich context snippets
        (OP text + top replies) AND fallback image_url so our VLM bots actually see
        the cited hole's text, discussion, and picture!
        """
        pids = extract_cited_pids(text, self_pid=self_pid, limit=limit)
        if not pids:
            return "", None
        snippets = []
        fallback_img: Optional[str] = None
        for p in pids:
            live_hole = await self.db.get_hole(p)
            if live_hole:
                op_txt = (live_hole.get("text") or "").replace("\n", " ").strip()[:280]
                if not op_txt and live_hole.get("image_url"):
                    op_txt = "[图片树洞]"
                if live_hole.get("image_url") and not fallback_img:
                    fallback_img = live_hole["image_url"]
                parts = [f"[引用原洞 #{p} 洞主：{op_txt}]"]
                # Include up to 3 brief comments from the cited hole so bots understand the thread vibe!
                c_list = live_hole.get("comments") or []
                if c_list:
                    preview_c = []
                    for c in c_list[:3]:
                        ct = (c.get("text") or "").replace("\n", " ").strip()[:80]
                        if ct:
                            preview_c.append(f"{c['speaker_name']}: {ct}")
                    if preview_c:
                        parts.append("  原洞评论：" + " | ".join(preview_c))
                snippets.append("\n".join(parts))
            else:
                arch = self.archive_holes.get(p)
                if arch and arch.get("text"):
                    t = arch["text"].replace("\n", " ").strip()[:280]
                    snippets.append(f"[引用历史神洞 #{p}：{t}]")
        return ("\n".join(snippets) + "\n") if snippets else "", fallback_img

    async def close(self):
        if self._ambient_task:
            self._ambient_task.cancel()
        for t in list(self._active_tasks):
            t.cancel()
        await self._http.aclose()

    def get_typing_count(self, pid: int) -> int:
        return self._typing_per_pid.get(pid, 0)

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)
        return task

    async def _set_typing(self, pid: int, delta: int):
        cur = max(0, self._typing_per_pid.get(pid, 0) + delta)
        if cur == 0:
            self._typing_per_pid.pop(pid, None)
        else:
            self._typing_per_pid[pid] = cur
        await self.hub.publish("typing", {"pid": pid, "count": cur})

    def _load_image_b64(self, image_url: str) -> Optional[str]:
        if not image_url:
            return None
        fname = os.path.basename(image_url)
        fpath = os.path.join(UPLOAD_DIR, fname)
        if not os.path.exists(fpath):
            return None
        try:
            im = Image.open(fpath).convert("RGB")
            im.thumbnail((672, 672))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as e:
            log.warning("Failed reading image %s: %s", fpath, e)
            return None

    async def check_llm_health(self) -> Dict[str, Any]:
        try:
            r = await self._http.get(f"{LLM_BASE_URL}/health", timeout=4.0)
            if r.status_code == 200:
                return r.json()
            return {"status": "error", "http_status": r.status_code}
        except Exception as e:
            return {"status": "offline", "error": str(e)}

    async def _call_llm(
        self,
        system: str,
        messages: List[Dict[str, str]],
        image_b64: Optional[str] = None,
        temperature: float = 0.84,
        max_new_tokens: int = 128,
    ) -> Optional[str]:
        headers = {"X-Treehole-Key": LLM_API_KEY}
        payload = {
            "system": system,
            "messages": messages,
            "image_b64": image_b64,
            "temperature": temperature,
            "top_p": 0.92,
            "repetition_penalty": 1.08,
            "max_new_tokens": max_new_tokens,
        }
        try:
            r = await self._http.post(
                f"{LLM_BASE_URL}/v1/generate",
                json=payload,
                headers=headers,
            )
            if r.status_code == 200:
                data = r.json()
                return (data.get("text") or "").strip()
            log.warning("LLM HTTP %d: %s", r.status_code, r.text[:200])
            return None
        except Exception as e:
            log.warning("LLM call error: %s", e)
            return None

    def _clean_bot_reply(self, raw: str) -> str:
        t = (raw or "").strip()
        # Strip accidental Re Alice: prefix since UI displays quote card separately
        t = re.sub(r"^(?:Re\s+[A-Za-z0-9\u4e00-\u9fa5 ]+\s*[:：]\s*)", "", t, flags=re.I).strip()
        t = re.sub(r"^(?:洞主|Alice|Bob|Carol|Dave|Eve|Francis|Grace|Hans|Isabella|Jason|Kate|Louis|Margaret|Nathan|Olivia|Paul|Queen|Richard|Susan|Thomas|Uma|Vivian|Winnie|Xander|Yasmine|Zach)\s*[:：]\s*", "", t).strip()
        # Keep crisp Treehole length (max 240 chars)
        if len(t) > 240:
            t = t[:240].rsplit("。", 1)[0] or t[:240]
        # Naturalize stiff trailing full-width '。' to match real PKU Treehole corpus (~4.6% trailing '。')
        if t.endswith("。") and not t.endswith("。。"):
            # Keep trailing '。' only ~6% of the time (authentic natural variance)
            if random.random() < 0.94:
                t = t[:-1].rstrip()
        # For short casual replies (<=65 chars), soften stiff mid-sentence '。' into space or comma most of the time
        if "。" in t and len(t) <= 65 and not re.search(r"[1-9]\.", t):
            if random.random() < 0.78:
                sep = " " if random.random() < 0.55 else "，"
                t = re.sub(r"。(?=[\u4e00-\u9fffA-Za-z0-9])", sep, t)
        return t.strip()

    async def generate_bot_comment(
        self,
        pid: int,
        bot: BotPersona,
        quote_comment: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        hole = await self.db.get_hole(pid)
        if not hole:
            return None

        comments = hole.get("comments", [])
        tag = hole.get("tag", "")
        has_img = bool(hole.get("image_url"))
        img_b64 = self._load_image_b64(hole["image_url"]) if has_img else None

        # Figure out what anonymous name this bot already has or will get in this thread
        bot_key = f"bot:{bot.id}"
        existing_speaker = None
        if hole["author_key"] == bot_key:
            existing_speaker = "洞主"
        else:
            for c in comments:
                if c["author_key"] == bot_key:
                    existing_speaker = c["speaker_name"]
                    break
        if existing_speaker is None:
            unique_non_lz = {c["author_key"] for c in comments if not c["is_lz"]}
            existing_speaker = speaker_name_for_index(len(unique_non_lz))

        # Ultra-light persona prompt WITHOUT formal '。' or lecturing meta-rules so the model
        # stays in its native 4%-period Treehole voice learned during SFT!
        system_prompt = f"{bot.style_prompt}，直接像树洞真人一样随口回一句，别端着也别刻意加句号"

        # Resolve cited #pid / bare 7-digit hole numbers across post, quoted floor, AND recent comments!
        recent_for_cite = comments[-4:]
        cite_parts = [hole.get("text") or ""]
        if quote_comment and quote_comment.get("text"):
            cite_parts.append(quote_comment["text"])
        for rc in recent_for_cite:
            if rc.get("text"):
                cite_parts.append(rc["text"])
        cited_ctx, cited_img_url = await self._resolve_cited_context("\n".join(cite_parts), self_pid=pid, limit=3)

        # If current hole has no image of its own but cites an image hole, let our VLM see the cited image!
        if not img_b64 and cited_img_url:
            img_b64 = self._load_image_b64(cited_img_url)

        # Build natural context prompt
        if not comments or (not quote_comment and not cited_ctx and random.random() < 0.45):
            # Direct post -> reply format: matches 98.75%-win-rate / 4%-period SFT format best!
            post_body = hole["text"] or "洞友们看看这张图咋评价"
            messages = [{"role": "user", "content": cited_ctx + post_body}]
        elif quote_comment and quote_comment.get("is_lz") and existing_speaker != "洞主":
            # Multi-turn authentic dialogue matching Stage 2 SFT multi-turn chains!
            messages = [{"role": "user", "content": cited_ctx + (hole["text"] or "看看这图")}]
            # Include this bot's previous turn if present
            prev_mine = [c for c in comments if c["author_key"] == bot_key and c["cid"] < quote_comment["cid"]]
            if prev_mine:
                messages.append({"role": "assistant", "content": prev_mine[-1]["text"]})
                messages.append({"role": "user", "content": quote_comment["text"]})
            else:
                messages.append({"role": "user", "content": f"洞主补充：{quote_comment['text']}"})
        else:
            # Compact thread context matching CPT format, keeping cue casual & unpunctuated
            recent = list(comments[-8:])
            # Guarantee quote_comment (and its parent if any) are ALWAYS visible even in 20+ floor threads!
            if quote_comment:
                recent_cids = {c["cid"] for c in recent}
                extra_ctx = []
                if quote_comment.get("quote_cid") and quote_comment["quote_cid"] not in recent_cids:
                    parent_c = next((c for c in comments if c["cid"] == quote_comment["quote_cid"]), None)
                    if parent_c:
                        extra_ctx.append(parent_c)
                if quote_comment["cid"] not in recent_cids:
                    extra_ctx.append(quote_comment)
                if extra_ctx:
                    recent = extra_ctx + recent

            lines = []
            if cited_ctx:
                lines.append(cited_ctx.strip())
            lines.append(f"洞主: {hole['text'] or '[图片]'}")
            for c in recent:
                if c.get("quote_speaker"):
                    lines.append(f"{c['speaker_name']} Re {c['quote_speaker']}: {c['text']}")
                else:
                    lines.append(f"{c['speaker_name']}: {c['text']}")
            transcript = "\n".join(lines)

            if existing_speaker == "洞主":
                cue = f"\n\n（作为洞主直接回 {quote_comment['speaker_name']} 一句）" if quote_comment else "\n\n（作为洞主补充回一句）"
            elif quote_comment:
                cue = f"\n\n（你是路人洞友{existing_speaker}，顺着接茬回 {quote_comment['speaker_name']} 一句，别和楼上说重样）"
            else:
                cue = f"\n\n（你是路人洞友{existing_speaker}，直接回洞主一句，别和楼上说重样）"
            messages = [{"role": "user", "content": transcript + cue}]

        existing_texts = [c["text"].strip() for c in comments]

        def _is_too_similar(cand: str) -> bool:
            for prev in existing_texts:
                if cand == prev:
                    return True
                if len(cand) >= 8 and difflib.SequenceMatcher(None, cand, prev).ratio() >= 0.72:
                    return True
            return False

        def _is_role_confused(cand: str) -> bool:
            # Prevent bystander bots from thanking Alice/Bob on behalf of 洞主
            if existing_speaker != "洞主" and quote_comment and not quote_comment.get("is_lz"):
                if LZ_IMPERSONATION_RE.search(cand):
                    return True
            return False

        reply_text = ""
        for attempt in range(3):
            temp = min(1.08, bot.temperature + attempt * 0.10)
            raw = await self._call_llm(
                system=system_prompt,
                messages=messages,
                image_b64=img_b64 if (len(comments) < 6 or not quote_comment or cited_img_url) else None,
                temperature=temp,
                max_new_tokens=bot.max_tokens,
            )
            cleaned = self._clean_bot_reply(raw or "")
            if cleaned and len(cleaned) >= 2 and not _is_too_similar(cleaned) and not _is_role_confused(cleaned):
                reply_text = cleaned
                break

        if not reply_text:
            return None

        comment = await self.db.add_comment(
            pid=pid,
            text=reply_text,
            author_key=bot_key,
            author_type="bot",
            bot_id=bot.id,
            quote_cid=quote_comment["cid"] if quote_comment else None,
        )
        if comment:
            await self.hub.publish("new_comment", {"pid": pid, "comment": comment})
            await self._notify_reply_targets(hole, comment, quote_comment)
        return comment

    async def _notify_reply_targets(
        self,
        hole: Dict[str, Any],
        comment: Dict[str, Any],
        quote_comment: Optional[Dict[str, Any]],
    ):
        """Send real-time reply notifications to human OP and/or quoted human commenter."""
        notified: Set[int] = set()
        speaker = comment.get("speaker_name") or "洞友"
        snippet = (comment.get("text") or "").replace("\n", " ").strip()[:120]

        def _parse_uid(ak: str) -> Optional[int]:
            if ak and ak.startswith("user:"):
                s = ak.split(":", 1)[1]
                return int(s) if s.isdigit() else None
            return None

        actor_uid = _parse_uid(comment.get("author_key", ""))
        if quote_comment:
            q_uid = _parse_uid(quote_comment.get("author_key", ""))
            if q_uid and q_uid != actor_uid:
                n = await self.db.create_notification(
                    user_id=q_uid,
                    ntype="reply",
                    title=f"[{speaker}] 在 #{hole['pid']} 回复了你的评论",
                    body=snippet,
                    pid=hole["pid"],
                    cid=comment["cid"],
                )
                unread = await self.db.count_unread_notifications(q_uid)
                await self.hub.publish_to_user(q_uid, "notification", {"item": n, "unread_count": unread})
                notified.add(q_uid)

        op_uid = _parse_uid(hole.get("author_key", ""))
        if op_uid and op_uid != actor_uid and op_uid not in notified:
            n = await self.db.create_notification(
                user_id=op_uid,
                ntype="reply",
                title=f"[{speaker}] 回复了你的树洞 #{hole['pid']}",
                body=snippet,
                pid=hole["pid"],
                cid=comment["cid"],
            )
            unread = await self.db.count_unread_notifications(op_uid)
            await self.hub.publish_to_user(op_uid, "notification", {"item": n, "unread_count": unread})

    def schedule_replies_for_new_hole(self, hole: Dict[str, Any], min_bots: int = 3, max_bots: int = 5):
        """When a human (or bot) posts a new hole, orchestrate a lively staggered multi-bot wave."""
        self._spawn(self._run_new_hole_wave(hole, min_bots=min_bots, max_bots=max_bots))

    async def _run_new_hole_wave(self, hole: Dict[str, Any], min_bots: int = 3, max_bots: int = 5):
        pid = hole["pid"]
        n_bots = random.randint(min_bots, max_bots)
        exclude = {hole["bot_id"]} if hole.get("bot_id") else set()
        cited_ctx, cited_img = await self._resolve_cited_context(hole.get("text", ""), self_pid=pid, limit=2)
        chosen = select_bots_for_post(
            post_text=f"{hole.get('text', '')}\n{cited_ctx}",
            tag=hole.get("tag", ""),
            has_image=bool(hole.get("image_url") or cited_img),
            count=n_bots,
            exclude_ids=exclude,
        )
        await self._run_reply_wave(pid, chosen, initial_delay=0.6, wave_gap=(2.2, 5.5))

    def schedule_replies_for_human_comment(
        self,
        pid: int,
        human_comment: Dict[str, Any],
        quoted_comment: Optional[Dict[str, Any]] = None,
    ):
        """When a human comments (or quotes a bot), respond organically!"""
        self._spawn(self._handle_human_comment(pid, human_comment, quoted_comment))

    def schedule_summon_bots(self, pid: int, count: int = 2):
        """User explicitly taps '摇洞友' to invite fresh bots into a thread."""
        self._spawn(self._run_summon(pid, count))

    async def _run_summon(self, pid: int, count: int):
        hole = await self.db.get_hole(pid)
        if not hole:
            return
        existing_bots = {c["bot_id"] for c in hole.get("comments", []) if c.get("bot_id")}
        if hole.get("bot_id"):
            existing_bots.add(hole["bot_id"])
        # Prefer fresh bots not yet in this hole; fall back to any bot
        pool_exclude = existing_bots if len(BOTS) - len(existing_bots) >= count else set()
        chosen = select_bots_for_post(
            post_text=hole.get("text", ""),
            tag=hole.get("tag", ""),
            has_image=bool(hole.get("image_url")),
            count=count,
            exclude_ids=pool_exclude,
        )
        await self._run_reply_wave(pid, chosen, initial_delay=0.3, wave_gap=(1.5, 3.5))

    async def _handle_human_comment(
        self,
        pid: int,
        human_comment: Dict[str, Any],
        quoted_comment: Optional[Dict[str, Any]],
    ):
        hole = await self.db.get_hole(pid)
        if not hole:
            return

        plan: List[tuple[BotPersona, Optional[Dict[str, Any]]]] = []
        used_bot_ids: Set[str] = set()

        # 1. If human quoted a bot, that exact bot replies back!
        if quoted_comment and quoted_comment.get("author_type") == "bot" and quoted_comment.get("bot_id") in BOT_BY_ID:
            b = BOT_BY_ID[quoted_comment["bot_id"]]
            plan.append((b, human_comment))
            used_bot_ids.add(b.id)
        # 2. Else if the hole OP is a bot, ~65% chance OP replies back to human!
        elif hole.get("author_type") == "bot" and hole.get("bot_id") in BOT_BY_ID and random.random() < 0.65:
            b = BOT_BY_ID[hole["bot_id"]]
            plan.append((b, human_comment))
            used_bot_ids.add(b.id)

        # 3. Also bring in 1-2 other bots (mix of existing thread participants & newcomers)
        extra_n = random.choices([1, 2], weights=[0.6, 0.4], k=1)[0]
        cited_ctx, cited_img = await self._resolve_cited_context(
            f"{hole.get('text', '')}\n{human_comment.get('text', '')}", self_pid=pid, limit=2
        )
        extras = select_bots_for_post(
            post_text=f"{hole.get('text', '')} {human_comment.get('text', '')} {cited_ctx}",
            tag=hole.get("tag", ""),
            has_image=bool(hole.get("image_url") or cited_img),
            count=extra_n,
            exclude_ids=used_bot_ids,
        )
        for eb in extras:
            # 70% chance to quote the human's fresh comment
            qtarget = human_comment if random.random() < 0.70 else None
            plan.append((eb, qtarget))

        await self._set_typing(pid, 1)
        try:
            for idx, (bot, qtarget) in enumerate(plan):
                delay = random.uniform(0.6, 1.8) if idx == 0 else random.uniform(2.5, 5.5)
                await asyncio.sleep(delay)
                await self.generate_bot_comment(pid, bot, quote_comment=qtarget)
        finally:
            await self._set_typing(pid, -1)

    async def _run_reply_wave(
        self,
        pid: int,
        bots: List[BotPersona],
        initial_delay: float = 0.8,
        wave_gap: tuple[float, float] = (2.0, 5.0),
    ):
        if not bots:
            return
        await self._set_typing(pid, 1)
        try:
            for idx, bot in enumerate(bots):
                await asyncio.sleep(initial_delay if idx == 0 else random.uniform(*wave_gap))
                hole = await self.db.get_hole(pid)
                if not hole:
                    break
                comments = hole.get("comments", [])
                qtarget = None
                if comments and idx >= 1 and random.random() < bot.quote_prob:
                    # Only auto-quote comments suitable for bystander interaction:
                    # skip short comments that directly cheer/comfort OP (otherwise bystander may slip into OP voice)
                    cands = [
                        c for c in comments[-4:]
                        if c.get("bot_id") != bot.id
                        and (c.get("is_lz") or not DIRECT_TO_LZ_RE.search(c.get("text", "")))
                    ]
                    if cands:
                        qtarget = random.choice(cands)
                await self.generate_bot_comment(pid, bot, quote_comment=qtarget)
        finally:
            await self._set_typing(pid, -1)

    def start_ambient_loop(self, interval_sec: int = 900, max_auto_holes: int = 40):
        """Optionally have a random bot post a fresh campus thread every ~15 min so the feed stays alive."""
        if interval_sec <= 0:
            return
        self._ambient_task = asyncio.create_task(self._ambient_worker(interval_sec, max_auto_holes))

    async def _ambient_worker(self, interval_sec: int, max_auto_holes: int):
        # (tag, prompt, realistic probability of appending inline #xxx tags)
        prompts = [
            ("碎碎念", "写一条简短真实的北大树洞日常碎碎念（15~55字），比如吐槽天气、熬夜、赶ddl、食堂、发呆，不要加引号：", 0.08),
            ("校园起居", "写一条简短真实的北大校园生活树洞帖（15~55字），关于农园/家园/理教/图书馆/宿舍/校园网/万柳之一，不要加引号：", 0.15),
            ("课程心得", "写一条简短真实的北大选课或课程吐槽/求助树洞帖（15~55字），不要加引号：", 0.30),
            ("求职经历", "写一条简短真实的北大实习/保研/秋招求助或交流树洞帖（15~55字），不要加引号：", 0.30),
            ("吃瓜", "写一条简短真实的北大树洞有趣见闻或轻量吐槽帖（15~55字），不要加引号：", 0.08),
        ]
        # Give a brief startup warmup (~2-4 min) before the first ambient post, then run every interval_sec
        first_round = True
        while True:
            wait_s = random.uniform(90, 180) if first_round else random.uniform(interval_sec * 0.75, interval_sec * 1.25)
            first_round = False
            await asyncio.sleep(wait_s)
            try:
                if max_auto_holes > 0 and await self.db.count_holes() >= max_auto_holes:
                    continue
                health = await self.check_llm_health()
                if health.get("status") != "ok":
                    continue
                bot = random.choice(BOTS)
                tag, p, tag_prob = random.choice(prompts)
                # Topic-weighted authentic PKU Treehole multi-#tag rate (~18% overall)
                if random.random() < tag_prob:
                    p = p.rstrip("：") + "，并在文末另起一行自然附上 2~4 个树洞常见 #标签（如 #xk #选课 #实习 #农园 #yxb #sms 等，贴合内容）："
                sys_p = f"{bot.style_prompt} 直接写一条像真人在北大树洞发的帖子，不要带引号或说明文字"
                txt = await self._call_llm(sys_p, [{"role": "user", "content": p}], temperature=0.92, max_new_tokens=110)
                txt = self._clean_bot_reply(txt or "")
                if not txt or len(txt) < 8:
                    continue
                hole = await self.db.create_hole(
                    text=txt,
                    tag=tag,
                    image_url="",
                    author_key=f"bot:{bot.id}",
                    author_type="bot",
                    bot_id=bot.id,
                    initial_likes=random.randint(0, 3),
                )
                await self.hub.publish("new_hole", {"hole": hole})
                self.schedule_replies_for_new_hole(hole, min_bots=2, max_bots=4)
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning("Ambient loop error: %s", e)
