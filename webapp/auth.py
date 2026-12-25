"""
Lightweight, dependency-free authentication helpers (scrypt password hashing + SHA-256 session tokens).
"""

import os
import re
import hmac
import time
import hashlib
import secrets
from collections import defaultdict
from typing import Dict, List

USERNAME_RE = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fa5]{2,24}$")
SESSION_TTL_SEC = 30 * 24 * 3600  # 30 days
SESSION_COOKIE_NAME = "dbth_session"


def validate_username(username: str) -> str:
    u = (username or "").strip()
    if not USERNAME_RE.match(u):
        raise ValueError("用户名需为 2~24 位中英文、数字或下划线")
    return u


def validate_password(password: str) -> str:
    p = password or ""
    if len(p) < 6 or len(p) > 128:
        raise ValueError("密码长度需在 6~128 位之间")
    return p


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=len(expected))
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


def generate_session_token() -> tuple[str, str]:
    """Return (raw_token_for_cookie, sha256_hash_for_db)."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_token(raw)


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class SimpleRateLimiter:
    """In-memory sliding-window limiter for register/login endpoints."""

    def __init__(self, max_hits: int, window_sec: int):
        self.max_hits = max_hits
        self.window_sec = window_sec
        self._hits: Dict[str, List[float]] = defaultdict(list)

    def allow(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self.window_sec
        arr = [t for t in self._hits[key] if t > cutoff]
        if len(arr) >= self.max_hits:
            self._hits[key] = arr
            return False
        arr.append(now)
        self._hits[key] = arr
        return True
