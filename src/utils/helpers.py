"""
ASKG Utilities — config loading, logging, hashing, rate limiting
"""

import os
import json
import hashlib
import logging
import time
import asyncio
import yaml
from pathlib import Path
from typing import Any, Optional
from functools import wraps
from datetime import datetime, timezone


# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data" / "state"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── Logger ───────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


log = get_logger("askg.utils")


# ── Config Loader ────────────────────────────────────────────────────────────
_config_cache: dict[str, Any] = {}

def load_config(filename: str) -> dict:
    """Load and cache a YAML config file. Resolves env-var references."""
    if filename in _config_cache:
        return _config_cache[filename]
    path = CONFIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)
    _config_cache[filename] = config
    log.debug("Loaded config: %s", filename)
    return config


def get_env(key: str, default: Optional[str] = None, required: bool = False) -> Optional[str]:
    """Safely read an environment variable."""
    value = os.environ.get(key, default)
    if required and not value:
        raise EnvironmentError(f"Required environment variable not set: {key}")
    return value


def get_env_list(key_envs: list[str]) -> list[str]:
    """Read multiple env var names and return their non-empty values."""
    values = []
    for env_name in key_envs:
        val = os.environ.get(env_name, "").strip()
        if val:
            values.append(val)
    return values


# ── Content Hashing ──────────────────────────────────────────────────────────
def content_hash(text: str) -> str:
    """SHA-256 hash of text content for deduplication."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def url_hash(url: str) -> str:
    """MD5 hash of a URL (shorter, for quick lookups)."""
    return hashlib.md5(url.encode("utf-8")).hexdigest()


# ── Seen-Hashes State ────────────────────────────────────────────────────────
_SEEN_FILE = DATA_DIR / "seen_hashes.json"

def _load_seen() -> dict:
    if _SEEN_FILE.exists():
        try:
            return json.loads(_SEEN_FILE.read_text())
        except Exception:
            return {}
    return {}

def _save_seen(data: dict) -> None:
    _SEEN_FILE.write_text(json.dumps(data, indent=2))

def is_seen(hash_val: str) -> bool:
    return hash_val in _load_seen()

def mark_seen(hash_val: str, metadata: dict | None = None) -> None:
    data = _load_seen()
    data[hash_val] = {
        "seen_at": utc_now(),
        **(metadata or {})
    }
    _save_seen(data)

def mark_seen_batch(items: list[tuple[str, dict]]) -> None:
    """Mark many hashes at once (efficient)."""
    data = _load_seen()
    now = utc_now()
    for hash_val, meta in items:
        data[hash_val] = {"seen_at": now, **(meta or {})}
    _save_seen(data)


# ── Timestamps ───────────────────────────────────────────────────────────────
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def unix_now() -> int:
    return int(time.time())


# ── Rate Limiter ─────────────────────────────────────────────────────────────
class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, calls_per_minute: int):
        self.interval = 60.0 / max(calls_per_minute, 1)
        self._last_call = 0.0
        self._lock: Optional[asyncio.Lock] = None  # Created lazily inside a running loop

    def wait(self) -> None:
        """Synchronous wait."""
        now = time.monotonic()
        delta = self.interval - (now - self._last_call)
        if delta > 0:
            time.sleep(delta)
        self._last_call = time.monotonic()

    async def async_wait(self) -> None:
        """Async wait."""
        now = time.monotonic()
        delta = self.interval - (now - self._last_call)
        if delta > 0:
            await asyncio.sleep(delta)
        self._last_call = time.monotonic()


# ── Retry Decorator ──────────────────────────────────────────────────────────
def retry(max_attempts: int = 3, delay: float = 2.0, backoff: float = 2.0,
          exceptions: tuple = (Exception,)):
    """Decorator: retry on specified exceptions with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 0
            current_delay = delay
            while attempt < max_attempts:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempt += 1
                    if attempt >= max_attempts:
                        raise
                    log.warning("Retry %d/%d for %s: %s", attempt, max_attempts,
                                func.__name__, e)
                    time.sleep(current_delay)
                    current_delay *= backoff
        return wrapper
    return decorator


def async_retry(max_attempts: int = 3, delay: float = 2.0, backoff: float = 2.0,
                exceptions: tuple = (Exception,)):
    """Async version of retry decorator."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            attempt = 0
            current_delay = delay
            while attempt < max_attempts:
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    attempt += 1
                    if attempt >= max_attempts:
                        raise
                    log.warning("Async retry %d/%d for %s: %s", attempt,
                                max_attempts, func.__name__, e)
                    await asyncio.sleep(current_delay)
                    current_delay *= backoff
        return wrapper
    return decorator


# ── JSON helpers ─────────────────────────────────────────────────────────────
def safe_json_loads(text: str) -> Optional[dict]:
    """Parse JSON, stripping markdown fences if present."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract first JSON object
        import re
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return None


# ── Text Chunking ────────────────────────────────────────────────────────────
def chunk_text(text: str, max_chars: int = 12000, overlap: int = 500) -> list[str]:
    """Split long text into overlapping chunks for LLM processing."""
    if len(text) <= max_chars:
        return [text]
    if overlap >= max_chars:
        overlap = max_chars // 4  # Guard against bad config causing no progress

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + max_chars, text_len)

        # Try to break at a paragraph boundary (only meaningful if not the final chunk)
        if end < text_len:
            newline_pos = text.rfind("\n\n", start, end)
            if newline_pos > start + max_chars // 2:
                end = newline_pos

        chunks.append(text[start:end])

        if end >= text_len:
            break  # Reached the end — stop, otherwise we'd loop forever re-adding the tail

        next_start = end - overlap
        # Always make forward progress, even if overlap is large or boundary snapped back
        start = next_start if next_start > start else start + 1

    return chunks


# ── Pending Queue (for failed LLM items) ─────────────────────────────────────
_QUEUE_FILE = DATA_DIR / "pending_queue.json"

def enqueue_pending(item: dict) -> None:
    """Add an item to the pending retry queue."""
    queue = []
    if _QUEUE_FILE.exists():
        try:
            queue = json.loads(_QUEUE_FILE.read_text())
        except Exception:
            queue = []
    item["queued_at"] = utc_now()
    queue.append(item)
    _QUEUE_FILE.write_text(json.dumps(queue, indent=2))

def drain_pending_queue() -> list[dict]:
    """Read and clear the pending queue."""
    if not _QUEUE_FILE.exists():
        return []
    try:
        queue = json.loads(_QUEUE_FILE.read_text())
        _QUEUE_FILE.write_text("[]")
        return queue
    except Exception:
        return []


# ── Source Health Tracking ────────────────────────────────────────────────────
_HEALTH_FILE = DATA_DIR / "source_health.json"

def update_source_health(source_name: str, success: bool, error: str = "") -> None:
    health = {}
    if _HEALTH_FILE.exists():
        try:
            health = json.loads(_HEALTH_FILE.read_text())
        except Exception:
            health = {}
    if source_name not in health:
        health[source_name] = {"successes": 0, "failures": 0, "last_error": ""}
    if success:
        health[source_name]["successes"] += 1
        health[source_name]["last_success"] = utc_now()
    else:
        health[source_name]["failures"] += 1
        health[source_name]["last_error"] = error
        health[source_name]["last_failure"] = utc_now()
    _HEALTH_FILE.write_text(json.dumps(health, indent=2))

def get_unhealthy_sources(failure_threshold: int = 5) -> list[str]:
    if not _HEALTH_FILE.exists():
        return []
    try:
        health = json.loads(_HEALTH_FILE.read_text())
        return [s for s, v in health.items() if v.get("failures", 0) >= failure_threshold]
    except Exception:
        return []
