"""
ASKG G4F Provider Adapter
──────────────────────────
Bridges ASKG's unified LLM router with the G4F LLMRouter.

Key features from G4F that are wired in:
 • Auto-rotating model queue (priority-scored, failure-penalised)
 • ProxyRotator — on every 429, marks the current proxy bad and
   switches to the next validated free proxy before retrying
 • Fake-success detection (filters out error pages that came back HTTP 200)
 • Daily model cache from g4f-working repo (no stale model lists)
 • JSON-strict retry with re-prompt on non-JSON response
 • Stateless per-call (history reset each call — pipeline-safe)

This module is loaded as a ProviderClient plug-in when g4f_router is
enabled in llm_providers.yaml. The main ASKG router treats it like any
other provider and calls .call() — the G4F internals handle everything.
"""

import os
import sys
import threading
import json
import time
from pathlib import Path
from typing import Optional

# Add the llm subdir to sys.path so g4f_router can import fetch_models
# and proxy_rotator from the same directory (they use relative imports)
_LLM_DIR = Path(__file__).parent
if str(_LLM_DIR) not in sys.path:
    sys.path.insert(0, str(_LLM_DIR))

from src.utils.helpers import get_logger, safe_json_loads

log = get_logger("askg.llm.g4f_adapter")


class G4FProviderClient:
    """
    ASKG provider wrapper around the G4F LLMRouter.

    Implements the same .call() interface as ProviderClient in router.py
    so the main LLMRouter can include G4F as just another provider in
    its failover chain — no special-casing required.
    """

    def __init__(self, cfg: dict):
        self.name = "g4f_router"
        self.enabled = cfg.get("enabled", False)
        self.models = cfg.get("models", {
            "fast": "gpt-4o-mini",
            "quality": "gpt-4o",
            "fallback": "gpt-3.5-turbo",
        })
        self.supports_json_mode = True   # handled internally via re-prompt

        # G4F LLMRouter is heavy to init (fetches + validates models).
        # We lazy-init on first call using a lock.
        self._router = None
        self._proxy_rotator = None
        self._init_lock = threading.Lock()
        self._init_failed = False
        self._init_error = ""

        # Rate-limit / request tracking
        self._last_call = 0.0
        self._call_interval = 1.0   # 1 req/s to be polite

        # Config overrides
        self._rate_limit_delay = cfg.get("rate_limit", {}).get("delay_seconds", 1.5)
        self._timeout = cfg.get("timeout", 30)
        self._verbose = cfg.get("verbose", False)  # silent by default in pipeline
        self._rotate_on_ratelimit = cfg.get("rotate_on_ratelimit", True)

    # ── Lazy initialisation ───────────────────────────────────────────────────

    def _ensure_router(self) -> bool:
        """Lazy-init the G4F LLMRouter + ProxyRotator. Returns True on success."""
        if self._router is not None:
            return True
        if self._init_failed:
            return False

        with self._init_lock:
            if self._router is not None:
                return True
            if self._init_failed:
                return False

            try:
                log.info("Initialising G4F LLMRouter (fetching working model list)…")

                # Import here so missing g4f doesn't break the whole app
                from g4f_router import LLMRouter as G4FRouter

                # Try to set up proxy rotation
                try:
                    from proxy_rotator import ProxyRotator
                    self._proxy_rotator = ProxyRotator(
                        verbose=self._verbose,
                        use_cache=True,         # seed from today's cache fast
                    )
                    # Patch requests globally BEFORE creating the router
                    # so g4f's internal HTTP goes through rotating proxies
                    self._proxy_rotator.patch_requests()
                    log.info("G4F ProxyRotator active — IP rotation enabled on 429")
                except Exception as pe:
                    log.warning("G4F ProxyRotator unavailable: %s — running direct", pe)
                    self._proxy_rotator = None

                self._router = G4FRouter(
                    rate_limit_delay=self._rate_limit_delay,
                    timeout=self._timeout,
                    verbose=self._verbose,
                    rotate_on_ratelimit=self._rotate_on_ratelimit,
                    proxy_rotator=self._proxy_rotator,
                )

                log.info(
                    "G4F LLMRouter ready: %d priority-sorted models",
                    len(self._router.models)
                )
                return True

            except ImportError as e:
                self._init_failed = True
                self._init_error = f"g4f not installed: {e}"
                log.error("G4F provider unavailable — install with: pip install g4f")
                return False

            except Exception as e:
                self._init_failed = True
                self._init_error = str(e)
                log.error("G4F LLMRouter init failed: %s", e)
                return False

    # ── Interface compatible with ProviderClient.call() ───────────────────────

    def call(
        self,
        messages: list[dict],
        model: str,            # model hint — G4F uses its own priority queue
        max_tokens: int = 2048,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> Optional[object]:
        """
        Call G4F with the given messages.
        Returns an LLMResponse-like object or None on failure.
        """
        if not self.enabled:
            return None

        if not self._ensure_router():
            log.debug("G4F skipped — init failed: %s", self._init_error)
            return None

        # Throttle
        now = time.monotonic()
        wait = self._call_interval - (now - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

        # Extract system + user from messages (G4F uses chat format)
        system_prompt = None
        user_prompt = ""
        for msg in messages:
            role = msg.get("role", "")
            if role == "system":
                system_prompt = msg["content"]
            elif role == "user":
                user_prompt = msg["content"]

        if not user_prompt:
            log.warning("G4F call with no user message")
            return None

        # Add JSON instruction if JSON mode requested
        if json_mode:
            json_suffix = (
                "\n\nIMPORTANT: Your entire response must be ONLY valid JSON. "
                "No markdown fences, no explanation, no preamble. "
                "Start with { or [ and end with } or ]."
            )
            user_prompt = user_prompt + json_suffix

        # Reset history to keep calls stateless across pipeline
        self._router.reset_history()

        try:
            log.debug("G4F call starting…")
            reply = self._router.chat(user_prompt, system_prompt=system_prompt)

            if not reply or not reply.strip():
                log.warning("G4F returned empty response")
                return None

            last = self._router.last_used or {}
            provider = last.get("provider", "g4f")
            used_model = last.get("model", "unknown")

            log.info("G4F ✓ provider=%s model=%s", provider, used_model)
            return _G4FResponse(
                text=reply.strip(),
                provider=f"g4f/{provider}",
                model=used_model,
            )

        except RuntimeError as e:
            # G4F raises RuntimeError when all its models fail
            log.warning("G4F all models failed: %s", str(e)[:200])
            self._handle_proxy_event(str(e))
            return None

        except Exception as e:
            log.warning("G4F unexpected error: %s", str(e)[:200])
            return None

    def get_model(self, tier: str) -> str:
        """Return model name for given tier (used by ASKG router for logging)."""
        return self.models.get(tier, "g4f-auto")

    @property
    def key_pool(self):
        """Stub — G4F doesn't use API keys, but ASKG router checks this."""
        return _NoKeyPool()

    # ── Proxy event handling ──────────────────────────────────────────────────

    def _handle_proxy_event(self, error_msg: str) -> None:
        """If a 429 triggered and proxy rotator is active, rotate now."""
        if self._proxy_rotator is None:
            return
        msg_lower = error_msg.lower()
        if any(k in msg_lower for k in ("429", "rate limit", "too many requests", "quota")):
            current = getattr(self._proxy_rotator, "_active_proxy", None)
            if current:
                self._proxy_rotator.mark_bad(current, reason="429 from G4F pipeline")
            new_proxy = self._proxy_rotator.get_proxy()
            if new_proxy:
                log.info("G4F proxy rotated to: %s (pool: %d)",
                         new_proxy, self._proxy_rotator.pool_size())
            else:
                log.warning("G4F proxy pool empty — next request will be direct")

    # ── Proxy status ──────────────────────────────────────────────────────────

    def proxy_status(self) -> str:
        if self._proxy_rotator is None:
            return "Proxy rotation: not active"
        return self._proxy_rotator.status()

    def proxy_pool_size(self) -> int:
        if self._proxy_rotator is None:
            return 0
        return self._proxy_rotator.pool_size()

    # ── Model stats ───────────────────────────────────────────────────────────

    def model_stats(self) -> dict:
        """Return G4F per-model win/fail stats for monitoring."""
        if self._router is None:
            return {}
        stats = {}
        for key, st in self._router.get_stats().items():
            stats[key] = {
                "successes": st.successes,
                "failures": st.failures,
                "success_rate": round(st.success_rate, 3),
                "avg_time_s": round(st.avg_time, 2),
            }
        return stats


# ── Thin response object ──────────────────────────────────────────────────────

class _G4FResponse:
    """Minimal LLMResponse-compatible object returned by G4FProviderClient."""

    def __init__(self, text: str, provider: str, model: str):
        self.text = text
        self.provider = provider
        self.model = model
        self.raw = {}
        self._json: Optional[dict] = None

    def as_json(self) -> Optional[dict]:
        if self._json is not None:
            return self._json
        self._json = safe_json_loads(self.text)
        return self._json


class _NoKeyPool:
    """Stub key pool — G4F needs no API keys."""
    keys = []
    def has_keys(self): return True
    def next_key(self): return None
    def mark_rate_limited(self, *a, **k): pass
    def mark_invalid(self, *a, **k): pass


# ── Singleton ──────────────────────────────────────────────────────────────────

_g4f_client: Optional[G4FProviderClient] = None

def get_g4f_client(cfg: dict = None) -> G4FProviderClient:
    """Get or create the singleton G4F client."""
    global _g4f_client
    if _g4f_client is None:
        if cfg is None:
            # Load from config file
            from src.utils.helpers import load_config
            llm_cfg = load_config("llm_providers.yaml")
            for p in llm_cfg.get("providers", []):
                if p["name"] == "g4f_router":
                    cfg = p
                    break
            else:
                cfg = {"enabled": False}
        _g4f_client = G4FProviderClient(cfg)
    return _g4f_client
