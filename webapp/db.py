"""
Async SQLite database layer for PKU Treehole 20-Bot Web Service.
Guarantees exact per-hole speaker persistence (洞主 / Alice..Zach / AA..ZZ / you win N).
"""

import os
import time
import aiosqlite
from typing import Optional, List, Dict, Any, Tuple
from naming import speaker_name_for_index

START_PID = 8840562  # Continues right after our 2.63M corpus max pid #8840561!

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS holes (
    pid INTEGER PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    text TEXT NOT NULL,
    tag TEXT NOT NULL DEFAULT '',
    image_url TEXT NOT NULL DEFAULT '',
    author_key TEXT NOT NULL,
    author_type TEXT NOT NULL DEFAULT 'human', -- 'human' | 'bot'
    bot_id TEXT NOT NULL DEFAULT '',
    likenum INTEGER NOT NULL DEFAULT 0,
    reply_count INTEGER NOT NULL DEFAULT 0,
    is_pinned INTEGER NOT NULL DEFAULT 0,
    is_hot INTEGER NOT NULL DEFAULT 0,
    hot_marked_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS hole_speakers (
    pid INTEGER NOT NULL,
    author_key TEXT NOT NULL,
    speaker_name TEXT NOT NULL,
    speaker_index INTEGER NOT NULL, -- -1 for 洞主, 0..N for Alice..
    author_type TEXT NOT NULL DEFAULT 'human',
    bot_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (pid, author_key),
    FOREIGN KEY (pid) REFERENCES holes(pid) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS comments (
    cid INTEGER PRIMARY KEY AUTOINCREMENT,
    pid INTEGER NOT NULL,
    floor_no INTEGER NOT NULL,
    created_at REAL NOT NULL,
    text TEXT NOT NULL,
    author_key TEXT NOT NULL,
    author_type TEXT NOT NULL DEFAULT 'human',
    bot_id TEXT NOT NULL DEFAULT '',
    speaker_name TEXT NOT NULL,
    is_lz INTEGER NOT NULL DEFAULT 0,
    quote_cid INTEGER,
    quote_speaker TEXT NOT NULL DEFAULT '',
    quote_text TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (pid) REFERENCES holes(pid) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS stars (
    session_id TEXT NOT NULL,
    pid INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (session_id, pid),
    FOREIGN KEY (pid) REFERENCES holes(pid) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    username_lower TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user', -- 'admin' | 'user'
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reporter_id INTEGER NOT NULL,
    target_type TEXT NOT NULL, -- 'hole' | 'comment'
    pid INTEGER NOT NULL,
    cid INTEGER,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open', -- 'open' | 'resolved'
    created_at REAL NOT NULL,
    FOREIGN KEY (reporter_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    ntype TEXT NOT NULL, -- 'reply' | 'admin_delete' | 'report'
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    pid INTEGER,
    cid INTEGER,
    is_read INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_holes_updated ON holes(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_holes_created ON holes(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_comments_pid ON comments(pid, cid ASC);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON user_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_notif_user ON notifications(user_id, is_read, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_target ON reports(reporter_id, target_type, pid, cid);
"""


class TreeholeDB:
    def __init__(self, db_path: str):
        self.db_path = db_path

    async def init(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            async with db.execute("PRAGMA table_info(holes)") as cur:
                cols = {r[1] for r in await cur.fetchall()}
            if "is_hot" not in cols:
                await db.execute("ALTER TABLE holes ADD COLUMN is_hot INTEGER NOT NULL DEFAULT 0")
            if "hot_marked_at" not in cols:
                await db.execute("ALTER TABLE holes ADD COLUMN hot_marked_at REAL NOT NULL DEFAULT 0")
            await db.commit()

    async def count_holes(self) -> int:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT COUNT(*) FROM holes") as cur:
                row = await cur.fetchone()
                return int(row[0]) if row else 0

    async def create_hole(
        self,
        text: str,
        tag: str,
        image_url: str,
        author_key: str,
        author_type: str = "human",
        bot_id: str = "",
        created_at: Optional[float] = None,
        initial_likes: int = 0,
        is_pinned: int = 0,
    ) -> Dict[str, Any]:
        now = created_at if created_at is not None else time.time()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT MAX(pid) AS m FROM holes") as cur:
                row = await cur.fetchone()
                next_pid = (int(row["m"]) + 1) if (row and row["m"] is not None) else START_PID

            await db.execute(
                """
                INSERT INTO holes(pid, created_at, updated_at, text, tag, image_url, author_key, author_type, bot_id, likenum, reply_count, is_pinned)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (next_pid, now, now, text.strip(), tag.strip(), image_url, author_key, author_type, bot_id, initial_likes, is_pinned),
            )
            await db.execute(
                """
                INSERT INTO hole_speakers(pid, author_key, speaker_name, speaker_index, author_type, bot_id)
                VALUES (?, ?, '洞主', -1, ?, ?)
                """,
                (next_pid, author_key, author_type, bot_id),
            )
            await db.commit()
            return await self.get_hole(next_pid)

    async def _resolve_speaker(
        self,
        db: aiosqlite.Connection,
        pid: int,
        author_key: str,
        author_type: str,
        bot_id: str,
    ) -> Tuple[str, int]:
        """Return (speaker_name, is_lz) preserving exact PKU Treehole per-hole identity."""
        async with db.execute(
            "SELECT speaker_name, speaker_index FROM hole_speakers WHERE pid=? AND author_key=?",
            (pid, author_key),
        ) as cur:
            row = await cur.fetchone()
            if row:
                return row["speaker_name"], (1 if row["speaker_index"] == -1 else 0)

        # Assign next sequential index (0=Alice, 1=Bob, ..., 25=Zach, 26=AA, ...)
        async with db.execute(
            "SELECT MAX(speaker_index) AS m FROM hole_speakers WHERE pid=? AND speaker_index >= 0",
            (pid,),
        ) as cur:
            row = await cur.fetchone()
            next_idx = (int(row["m"]) + 1) if (row and row["m"] is not None) else 0

        name = speaker_name_for_index(next_idx)
        await db.execute(
            """
            INSERT INTO hole_speakers(pid, author_key, speaker_name, speaker_index, author_type, bot_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (pid, author_key, name, next_idx, author_type, bot_id),
        )
        return name, 0

    async def add_comment(
        self,
        pid: int,
        text: str,
        author_key: str,
        author_type: str = "human",
        bot_id: str = "",
        quote_cid: Optional[int] = None,
        created_at: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        now = created_at if created_at is not None else time.time()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT pid FROM holes WHERE pid=?", (pid,)) as cur:
                if not await cur.fetchone():
                    return None

            speaker_name, is_lz = await self._resolve_speaker(db, pid, author_key, author_type, bot_id)

            quote_speaker = ""
            quote_text = ""
            if quote_cid:
                async with db.execute(
                    "SELECT speaker_name, text FROM comments WHERE cid=? AND pid=?",
                    (quote_cid, pid),
                ) as cur:
                    qrow = await cur.fetchone()
                    if qrow:
                        quote_speaker = qrow["speaker_name"]
                        qt = qrow["text"].replace("\n", " ").strip()
                        quote_text = qt[:60] + ("…" if len(qt) > 60 else "")
                    else:
                        quote_cid = None

            async with db.execute("SELECT COUNT(*) AS cnt FROM comments WHERE pid=?", (pid,)) as cur:
                row = await cur.fetchone()
                floor_no = int(row["cnt"]) + 1

            cur = await db.execute(
                """
                INSERT INTO comments(pid, floor_no, created_at, text, author_key, author_type, bot_id, speaker_name, is_lz, quote_cid, quote_speaker, quote_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, floor_no, now, text.strip(), author_key, author_type, bot_id, speaker_name, is_lz, quote_cid, quote_speaker, quote_text),
            )
            cid = cur.lastrowid

            await db.execute(
                "UPDATE holes SET reply_count = reply_count + 1, updated_at = MAX(updated_at, ?) WHERE pid = ?",
                (now, pid),
            )
            await db.commit()

            async with db.execute("SELECT * FROM comments WHERE cid=?", (cid,)) as cur2:
                return dict(await cur2.fetchone())

    async def get_hole(self, pid: int, session_id: str = "", author_key: str = "") -> Optional[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM holes WHERE pid=?", (pid,)) as cur:
                row = await cur.fetchone()
                if not row:
                    return None
                hole = dict(row)

            starred = False
            if session_id:
                async with db.execute(
                    "SELECT 1 FROM stars WHERE session_id=? AND pid=?", (session_id, pid)
                ) as cur:
                    starred = (await cur.fetchone()) is not None

            async with db.execute(
                "SELECT * FROM comments WHERE pid=? ORDER BY cid ASC", (pid,)
            ) as cur:
                comments = []
                for r in await cur.fetchall():
                    c = dict(r)
                    c["is_mine"] = bool(author_key and c["author_key"] == author_key)
                    comments.append(c)

            hole["starred"] = starred
            hole["is_mine"] = bool(author_key and hole["author_key"] == author_key)
            hole["comments"] = comments
            return hole

    async def list_holes(
        self,
        sort: str = "latest",
        tag: str = "",
        q: str = "",
        session_id: str = "",
        author_key: str = "",
        only_starred: bool = False,
        only_image: bool = False,
        limit: int = 40,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        where = ["1=1"]
        params: List[Any] = []

        if tag and tag != "全部":
            where.append("h.tag = ?")
            params.append(tag)
        if only_image:
            where.append("h.image_url != ''")
        if only_starred and session_id:
            where.append("EXISTS (SELECT 1 FROM stars s WHERE s.pid = h.pid AND s.session_id = ?)")
            params.append(session_id)
        if q:
            qs = q.strip()
            pid_num = qs.lstrip("#")
            if pid_num.isdigit():
                where.append("(h.pid = ? OR h.text LIKE ?)")
                params.extend([int(pid_num), f"%{qs}%"])
            else:
                where.append(
                    "(h.text LIKE ? OR h.tag LIKE ? OR EXISTS (SELECT 1 FROM comments c WHERE c.pid = h.pid AND c.text LIKE ?))"
                )
                params.extend([f"%{qs}%", f"%{qs}%", f"%{qs}%"])

        if sort == "hot":
            order_by = "h.is_pinned DESC, h.is_hot DESC, (h.reply_count * 2 + h.likenum) DESC, h.hot_marked_at DESC, h.updated_at DESC"
        elif sort == "active":
            order_by = "h.is_pinned DESC, h.updated_at DESC"
        else:
            order_by = "h.is_pinned DESC, h.pid DESC"

        sql = f"""
            SELECT h.*
            FROM holes h
            WHERE {' AND '.join(where)}
            ORDER BY {order_by}
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(sql, params) as cur:
                holes = [dict(r) for r in await cur.fetchall()]

            if not holes:
                return []

            pids = [h["pid"] for h in holes]
            placeholders = ",".join("?" for _ in pids)

            starred_set = set()
            if session_id:
                async with db.execute(
                    f"SELECT pid FROM stars WHERE session_id=? AND pid IN ({placeholders})",
                    [session_id] + pids,
                ) as cur:
                    starred_set = {r["pid"] for r in await cur.fetchall()}

            # Fetch top 2 preview comments per hole
            preview_map: Dict[int, List[Dict[str, Any]]] = {p: [] for p in pids}
            async with db.execute(
                f"""
                SELECT * FROM (
                    SELECT c.*, ROW_NUMBER() OVER (PARTITION BY c.pid ORDER BY c.cid ASC) AS rn
                    FROM comments c
                    WHERE c.pid IN ({placeholders})
                ) WHERE rn <= 2
                ORDER BY pid, cid ASC
                """,
                pids,
            ) as cur:
                for r in await cur.fetchall():
                    d = dict(r)
                    d.pop("rn", None)
                    preview_map[d["pid"]].append(d)

            for h in holes:
                h["starred"] = h["pid"] in starred_set
                h["is_mine"] = bool(author_key and h["author_key"] == author_key)
                h["preview_comments"] = preview_map.get(h["pid"], [])
            return holes

    async def toggle_star(self, pid: int, session_id: str) -> Dict[str, Any]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT 1 FROM stars WHERE session_id=? AND pid=?", (session_id, pid)
            ) as cur:
                exists = (await cur.fetchone()) is not None

            if exists:
                await db.execute("DELETE FROM stars WHERE session_id=? AND pid=?", (session_id, pid))
                await db.execute("UPDATE holes SET likenum = MAX(0, likenum - 1) WHERE pid=?", (pid,))
                starred = False
            else:
                await db.execute(
                    "INSERT OR IGNORE INTO stars(session_id, pid, created_at) VALUES (?, ?, ?)",
                    (session_id, pid, time.time()),
                )
                await db.execute("UPDATE holes SET likenum = likenum + 1 WHERE pid=?", (pid,))
                starred = True
            await db.commit()

            async with db.execute("SELECT likenum FROM holes WHERE pid=?", (pid,)) as cur:
                row = await cur.fetchone()
                likenum = int(row["likenum"]) if row else 0
            return {"pid": pid, "starred": starred, "likenum": likenum}

    async def toggle_hot(self, pid: int) -> Optional[Dict[str, Any]]:
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT is_hot FROM holes WHERE pid=?", (pid,)) as cur:
                row = await cur.fetchone()
                if not row:
                    return None
                new_hot = 0 if int(row["is_hot"] or 0) else 1
            await db.execute(
                "UPDATE holes SET is_hot=?, hot_marked_at=? WHERE pid=?",
                (new_hot, now if new_hot else 0.0, pid),
            )
            await db.commit()
            return {"pid": pid, "is_hot": new_hot}

    async def get_holes_brief(self, pids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Batch fetch lightweight hole summaries for inline citation cards."""
        clean = [int(p) for p in dict.fromkeys(pids) if isinstance(p, int) or str(p).isdigit()][:30]
        if not clean:
            return {}
        placeholders = ",".join("?" for _ in clean)
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                f"""
                SELECT pid, created_at, text, tag, image_url, likenum, reply_count
                FROM holes
                WHERE pid IN ({placeholders})
                """,
                clean,
            ) as cur:
                rows = await cur.fetchall()
        out: Dict[int, Dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            d["is_archive"] = False
            out[int(d["pid"])] = d
        return out

    async def get_comment(self, cid: int) -> Optional[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM comments WHERE cid=?", (cid,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def get_hole_speaker_bots(self, pid: int) -> List[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM hole_speakers WHERE pid=? AND author_type='bot'", (pid,)
            ) as cur:
                return [dict(r) for r in await cur.fetchall()]

    # ==================== Auth & User Management ====================
    async def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM users WHERE username_lower=?", (username.strip().lower(),)
            ) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM users WHERE id=?", (user_id,)) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def create_user(self, username: str, password_hash: str, role: str = "user") -> Dict[str, Any]:
        now = time.time()
        uname = username.strip()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                INSERT INTO users(username, username_lower, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (uname, uname.lower(), password_hash, role, now),
            )
            uid = cur.lastrowid
            await db.commit()
            async with db.execute("SELECT * FROM users WHERE id=?", (uid,)) as cur2:
                return dict(await cur2.fetchone())

    async def update_user_password(self, user_id: int, new_password_hash: str):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("UPDATE users SET password_hash=? WHERE id=?", (new_password_hash, user_id))
            await db.commit()

    async def ensure_admin_role(self, user_id: int):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("UPDATE users SET role='admin' WHERE id=?", (user_id,))
            await db.commit()

    async def create_session(self, token_hash: str, user_id: int, ttl_sec: int):
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR REPLACE INTO user_sessions(token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token_hash, user_id, now, now + ttl_sec),
            )
            await db.commit()

    async def get_user_by_session(self, token_hash: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT u.id, u.username, u.role, u.created_at, s.expires_at
                FROM user_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (token_hash, now),
            ) as cur:
                row = await cur.fetchone()
                return dict(row) if row else None

    async def delete_session(self, token_hash: str):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM user_sessions WHERE token_hash=?", (token_hash,))
            await db.commit()

    # ==================== Moderation, Reports & Notifications ====================
    async def get_admin_user_ids(self) -> List[int]:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT id FROM users WHERE role='admin'") as cur:
                return [int(r[0]) for r in await cur.fetchall()]

    async def delete_hole(self, pid: int) -> Optional[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA foreign_keys=ON")
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT pid, text, image_url, author_key, author_type FROM holes WHERE pid=?", (pid,)
            ) as cur:
                row = await cur.fetchone()
                if not row:
                    return None
                info = dict(row)
            await db.execute("DELETE FROM holes WHERE pid=?", (pid,))
            await db.commit()
            return info

    async def delete_comment(self, cid: int) -> Optional[Dict[str, Any]]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT cid, pid, floor_no, speaker_name, text, author_key, author_type FROM comments WHERE cid=?",
                (cid,),
            ) as cur:
                row = await cur.fetchone()
                if not row:
                    return None
                info = dict(row)
            pid = int(info["pid"])
            await db.execute("DELETE FROM comments WHERE cid=?", (cid,))
            await db.execute(
                "UPDATE holes SET reply_count = (SELECT COUNT(*) FROM comments WHERE pid = ?) WHERE pid = ?",
                (pid, pid),
            )
            await db.commit()
            async with db.execute("SELECT reply_count FROM holes WHERE pid=?", (pid,)) as cur2:
                r2 = await cur2.fetchone()
                info["reply_count"] = int(r2["reply_count"]) if r2 else 0
            return info

    async def create_report(
        self, reporter_id: int, target_type: str, pid: int, cid: Optional[int], reason: str
    ) -> Optional[Dict[str, Any]]:
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if cid is None:
                async with db.execute(
                    "SELECT id FROM reports WHERE reporter_id=? AND target_type=? AND pid=? AND cid IS NULL",
                    (reporter_id, target_type, pid),
                ) as cur:
                    if await cur.fetchone():
                        return None
            else:
                async with db.execute(
                    "SELECT id FROM reports WHERE reporter_id=? AND target_type=? AND pid=? AND cid=?",
                    (reporter_id, target_type, pid, cid),
                ) as cur:
                    if await cur.fetchone():
                        return None

            cur = await db.execute(
                """
                INSERT INTO reports(reporter_id, target_type, pid, cid, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'open', ?)
                """,
                (reporter_id, target_type, pid, cid, reason.strip(), now),
            )
            rid = cur.lastrowid
            await db.commit()
            async with db.execute("SELECT * FROM reports WHERE id=?", (rid,)) as cur2:
                return dict(await cur2.fetchone())

    async def create_notification(
        self,
        user_id: int,
        ntype: str,
        title: str,
        body: str = "",
        pid: Optional[int] = None,
        cid: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                INSERT INTO notifications(user_id, ntype, title, body, pid, cid, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (user_id, ntype, title, body[:240], pid, cid, now),
            )
            nid = cur.lastrowid
            await db.commit()
            async with db.execute("SELECT * FROM notifications WHERE id=?", (nid,)) as cur2:
                return dict(await cur2.fetchone())

    async def list_notifications(self, user_id: int, limit: int = 50) -> Tuple[List[Dict[str, Any]], int]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM notifications WHERE user_id=? ORDER BY created_at DESC, id DESC LIMIT ?",
                (user_id, limit),
            ) as cur:
                items = [dict(r) for r in await cur.fetchall()]
            async with db.execute(
                "SELECT COUNT(*) FROM notifications WHERE user_id=? AND is_read=0", (user_id,)
            ) as cur2:
                row = await cur2.fetchone()
                unread = int(row[0]) if row else 0
            return items, unread

    async def count_unread_notifications(self, user_id: int) -> int:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT COUNT(*) FROM notifications WHERE user_id=? AND is_read=0", (user_id,)
            ) as cur:
                row = await cur.fetchone()
                return int(row[0]) if row else 0

    async def mark_notifications_read(self, user_id: int, nid: Optional[int] = None):
        async with aiosqlite.connect(self.db_path) as db:
            if nid is not None:
                await db.execute(
                    "UPDATE notifications SET is_read=1 WHERE user_id=? AND id=?", (user_id, nid)
                )
            else:
                await db.execute("UPDATE notifications SET is_read=1 WHERE user_id=?", (user_id,))
            await db.commit()
