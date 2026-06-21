"""
llm_router.py
─────────────────────────────────────────────────────────────────────────────
G4F LLM Router – resilient, auto-fallback LLM interface for gpt4free.

Architecture
  User input + optional system prompt
      ↓
  LLMRouter.chat()
      ↓  loads & scores models from fetch_models.py
  Priority-sorted model queue  [A(95) → B(85) → C(75) → …]
      ↓  try each in sequence
  g4f.client.Client  (provider + model + full conversation history)
      ↓  on success → append to global history, record stats, return response
      ↓  on any error → classify error → rate-limit delay → next model in queue
      ↓  session failures accumulate a penalty (-10 pts/fail, capped -50)
      ↓  models are never permanently removed – they may recover

Usage (library):
    from llm_router import LLMRouter
    router = LLMRouter()
    print(router.chat("Hello, who are you?"))

Usage (CLI):
    python llm_router.py
    python llm_router.py --system "You are a pirate. Respond only in pirate speak."
    python llm_router.py --query "What is 2+2?"
    python llm_router.py --list-models
    python llm_router.py --delay 2.5 --timeout 45
    python llm_router.py --refresh
    python llm_router.py --save-history chat.json
    python llm_router.py --load-history chat.json
"""

import time
import sys
import json
import argparse
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

import g4f
from g4f.client import Client

from datetime import date

from fetch_models import fetch_text_models

# ── Optional proxy rotation ──────────────────────────────────────
# Import silently; if proxy_rotator isn't present the router works
# normally (direct connections only).
try:
    from proxy_rotator import ProxyRotator as _ProxyRotator
    _PROXY_ROTATOR_AVAILABLE = True
except ImportError:
    _PROXY_ROTATOR_AVAILABLE = False

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.prompt import Prompt
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

console = Console(stderr=False)
err_console = Console(stderr=True)

# ─────────────────────────────────────────────────────────────────
# Persistent failure cache
# ─────────────────────────────────────────────────────────────────

_FAILURE_CACHE_FILE = Path(__file__).parent / ".failure_cache.json"


def _load_failure_cache() -> dict[str, int]:
    """
    Load today's failure counts from disk.
    Returns empty dict if file is missing, corrupt, or from a previous day.
    """
    try:
        with open(_FAILURE_CACHE_FILE) as f:
            data = json.load(f)
        if data.get("date") == str(date.today()):
            return data.get("failures", {})
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass
    return {}


def _save_failure_cache(failures: dict[str, int]) -> None:
    """Write the current failure counts to disk, tagged with today's date."""
    try:
        with open(_FAILURE_CACHE_FILE, "w") as f:
            json.dump({"date": str(date.today()), "failures": failures}, f)
    except OSError:
        pass


# ─────────────────────────────────────────────────────────────────
# Priority scoring
# ─────────────────────────────────────────────────────────────────

# (keyword_in_model_name_lower, score) – first match wins
# Higher score = tried first.  Designed to prefer capable frontier models.
_PRIORITY_RULES: list[tuple[str, int]] = [
    # Tier S  – frontier / most capable
    ("claude-opus",         95),
    ("claude-3-5",          93),
    ("claude-3-7",          93),
    ("gpt-4o",              92),
    ("gpt-4.1",             91),
    ("gemini-1.5-pro",      90),
    ("gemini-pro",          88),
    ("gpt-4",               87),
    ("deepseek-v3",         86),
    ("deepseek-r",          85),
    # Tier A  – strong mid-range
    ("claude-3",            83),
    ("command-a",           82),
    ("command-r-plus",      80),
    ("llama-3.3",           79),
    ("llama-3.1",           78),
    ("qwen-3",              77),
    ("mistral-large",       76),
    ("grok-3",              75),
    # Tier B  – reliable but less powerful
    ("gpt-4o-mini",         70),
    ("claude-haiku",        69),
    ("command-r",           67),
    ("gemini-flash",        65),
    ("gemini-1.5-flash",    65),
    ("llama-3",             63),
    ("mistral",             60),
    ("qwen",                58),
    # Tier C  – lightweight / older
    ("gpt-3.5",             50),
    ("gemma",               45),
    ("phi",                 42),
    # Tier D  – catch-all for anything else
    ("openai",              38),
    ("grok",                36),
    ("deepseek",            35),
    ("claude",              35),
    ("gemini",              35),
]

_DEFAULT_SCORE = 30

_RELIABLE_PROVIDERS = {
    "Blackbox", "ApiAirforce", "HuggingSpace", "DeepInfra",
    "PollinationsAI", "CohereForAI_C4AI_Command",
}

# Meta-providers that wrap all others randomly — unreliable, tried last.
_DEPRIORITIZED_PROVIDERS = {"AnyProvider"}
_DEPRIORITIZED_PENALTY = 40


def score_model(provider: str, model: str) -> int:
    """Return a priority score for a (provider, model) pair. Higher = tried sooner."""
    if provider in _DEPRIORITIZED_PROVIDERS:
        return max(1, _DEFAULT_SCORE - _DEPRIORITIZED_PENALTY)
    model_lower = model.lower()
    base = _DEFAULT_SCORE
    for keyword, pts in _PRIORITY_RULES:
        if keyword in model_lower:
            base = pts
            break
    bonus = 2 if provider in _RELIABLE_PROVIDERS else 0
    return base + bonus


def score_label(score: int) -> str:
    """Return a human-readable tier label for a score."""
    if score >= 88:
        return "S"
    if score >= 74:
        return "A"
    if score >= 57:
        return "B"
    if score >= 42:
        return "C"
    return "D"


# ─────────────────────────────────────────────────────────────────
# Error classification
# ─────────────────────────────────────────────────────────────────

def classify_error(err: Exception) -> tuple[str, str]:
    """
    Returns (category, rich_colour) for display.
    Categories: 'auth', 'rate_limit', 'timeout', 'empty', 'other'
    """
    msg = str(err).lower()
    if any(k in msg for k in ("401", "403", "unauthorized", "forbidden",
                               "authentication", "api key", "access denied")):
        return "auth", "red"
    if any(k in msg for k in ("429", "rate limit", "too many requests",
                               "quota", "limit exceeded")):
        return "rate_limit", "yellow"
    if any(k in msg for k in ("timeout", "timed out", "time out")):
        return "timeout", "yellow"
    if "empty" in msg:
        return "empty", "dim yellow"
    if any(k in msg for k in ("503", "502", "overloaded", "unavailable",
                               "connection", "eof", "reset", "aborted",
                               "network", "ssl")):
        return "transient", "yellow"
    return "other", "dim red"


# ─────────────────────────────────────────────────────────────────
# Fake success detection
# ─────────────────────────────────────────────────────────────────

_FAKE_SUCCESS_PATTERNS = [
    "requires api_key",
    "requires api key",
    "add a \"api_key\"",
    "add a 'api_key'",
    "api key is required",
    "must be enabled in your dashboard",
    "enable it in your dashboard",
    "go to https://panel.",
    "panel.api.airforce",
    "requires 3 requests",
    "requires authentication",
    "please authenticate",
    "you need to log in",
    "sign in to continue",
    "access denied",
    "discord.gg/airforce",
    "this model is not available",
    "model not available",
    "this endpoint requires",
    "unauthorized access",
]


def is_fake_success(text: str) -> bool:
    """
    Return True if the response text is actually an error/auth message
    disguised as a successful response.
    """
    low = text.lower().strip()
    return any(pattern in low for pattern in _FAKE_SUCCESS_PATTERNS)


# ─────────────────────────────────────────────────────────────────
# Per-model stats
# ─────────────────────────────────────────────────────────────────

@dataclass
class ModelStats:
    successes: int = 0
    failures: int = 0
    total_time: float = 0.0
    last_error: str = ""

    @property
    def attempts(self) -> int:
        return self.successes + self.failures

    @property
    def avg_time(self) -> float:
        return self.total_time / self.successes if self.successes else 0.0

    @property
    def success_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0


# ─────────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────────

class LLMRouter:
    """
    Resilient LLM interface over g4f.

    Parameters
    ----------
    rate_limit_delay : float
        Seconds to sleep between consecutive model attempts.
    timeout : int
        Per-model call timeout in seconds.
    refresh_models : bool
        If True, always fetch fresh models ignoring the daily cache.
    verbose : bool
        Print routing decisions to stderr using rich formatting.
    """

    def __init__(
        self,
        rate_limit_delay: float = 1.5,
        timeout: int = 30,
        refresh_models: bool = False,
        verbose: bool = True,
        proxy_rotator: Optional[object] = None,
        rotate_on_ratelimit: bool = True,
    ):
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        self.verbose = verbose

        # ── Proxy rotation ───────────────────────────────────────────
        # Accept an externally-created ProxyRotator, or auto-create one
        # when rotate_on_ratelimit=True and the module is available.
        self._proxy_rotator = proxy_rotator
        self._rotate_on_ratelimit = rotate_on_ratelimit
        if proxy_rotator is None and rotate_on_ratelimit and _PROXY_ROTATOR_AVAILABLE:
            try:
                self._proxy_rotator = _ProxyRotator(verbose=verbose)
                self._proxy_rotator.patch_requests()
                self._log(
                    "[green]IP rotation enabled — "
                    "rate-limit errors will trigger an automatic proxy switch.[/green]"
                )
            except Exception as exc:
                self._log(f"[yellow]Proxy rotator init failed ({exc}); proceeding without rotation.[/yellow]")
                self._proxy_rotator = None

        # Global conversation history – persists across .chat() calls
        self.history: list[dict] = []

        # Failure counts – seeded from today's on-disk cache so penalties
        # carry over across separate runs within the same day.
        self._session_failures: dict[str, int] = _load_failure_cache()

        # Per-model statistics
        self._stats: dict[str, ModelStats] = {}

        # Track the last successfully used model
        self.last_used: Optional[dict] = None

        if self._session_failures:
            penalised = sum(1 for v in self._session_failures.values() if v >= 2)
            self._log(
                f"[yellow]Loaded today's failure cache: "
                f"{len(self._session_failures)} model(s) have prior failures, "
                f"{penalised} already deprioritised (≥2 fails).[/yellow]"
            )

        self._log("Fetching working models…")
        raw = fetch_text_models(use_cache=not refresh_models)
        self.models = self._sort_models(raw)
        self._log(
            f"Loaded [bold]{len(self.models)}[/bold] unique text models, "
            "sorted by priority."
        )

    # ──────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────

    def chat(
        self,
        user_input: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Send a user message and return the assistant reply.

        The full conversation history is sent with each request so every model
        gets the same context.  System prompt is only applied if provided and
        there is no system message already in history.

        On failure, switches to the next-best model automatically.
        Raises RuntimeError if ALL models fail.
        """
        messages = self._build_messages(user_input, system_prompt)
        queue = self._current_queue()
        last_error: Optional[Exception] = None

        for i, entry in enumerate(queue):
            provider_name = entry["provider"]
            model_name    = entry["model"]
            key           = f"{provider_name}|{model_name}"
            sc            = score_model(provider_name, model_name) - (
                min(self._session_failures.get(key, 0) * 30, 90)
            )
            label         = score_label(sc)
            attempt_label = (
                f"[{i + 1}/{len(queue)}] "
                f"[bold cyan]{provider_name}[/bold cyan]"
                f"[dim]/[/dim][cyan]{model_name}[/cyan] "
                f"[dim](tier {label}, score {sc})[/dim]"
            )

            self._log(f"  Trying {attempt_label}…")
            t_start = time.monotonic()

            try:
                reply = self._call_model(provider_name, model_name, messages)

                if not reply or not reply.strip():
                    raise ValueError("Empty response received")

                if is_fake_success(reply):
                    raise ValueError(
                        f"Provider returned an auth/error message: "
                        f"{reply.strip()[:120]}"
                    )

                elapsed = time.monotonic() - t_start

                # ✅ Success – commit to history, update stats
                self.history.append({"role": "user",      "content": user_input})
                self.history.append({"role": "assistant", "content": reply.strip()})

                stats = self._stats.setdefault(key, ModelStats())
                stats.successes += 1
                stats.total_time += elapsed
                self.last_used = entry

                self._log(
                    f"  [green]✓ Response from "
                    f"[bold]{provider_name}[/bold]/{model_name} "
                    f"({elapsed:.1f}s)[/green]"
                )
                return reply.strip()

            except Exception as exc:
                elapsed = time.monotonic() - t_start
                self._session_failures[key] = (
                    self._session_failures.get(key, 0) + 1
                )
                # Persist immediately so the next run inherits today's penalties
                _save_failure_cache(self._session_failures)
                cat, colour = classify_error(exc)

                stats = self._stats.setdefault(key, ModelStats())
                stats.failures += 1
                stats.last_error = f"[{cat}] {str(exc)[:120]}"

                self._log(
                    f"  [{colour}]✗ [{cat}] "
                    f"{provider_name}/{model_name} "
                    f"— {str(exc)[:100]}[/{colour}]"
                )
                last_error = exc

                # ── Proxy rotation on 429 / rate-limit ──────────────────────
                # When a provider returns a rate-limit error, the current IP
                # is likely the one that's throttled.  Rotating to a new proxy
                # before the next attempt gives us a fresh identity without
                # waiting for a cooldown window.
                if cat == "rate_limit" and self._proxy_rotator is not None:
                    current_proxy = getattr(self._proxy_rotator, "_active_proxy", None)
                    if current_proxy:
                        self._proxy_rotator.mark_bad(
                            current_proxy, reason="429 rate-limit"
                        )
                    new_proxy = self._proxy_rotator.get_proxy()
                    if new_proxy:
                        # Update the session proxy on the rotator so that the
                        # next requests.Session created by g4f picks it up.
                        proxy_url = f"http://{new_proxy}"
                        import requests as _req
                        _original_init = getattr(
                            self._proxy_rotator, "_original_session_init", None
                        )
                        rotator_ref = self._proxy_rotator

                        def _new_patched_init(session_self, *args, **kwargs):
                            if _original_init:
                                _original_init(session_self, *args, **kwargs)
                            else:
                                _req.Session.__class__.__init__(session_self)
                            proxy = rotator_ref.get_proxy()
                            if proxy:
                                p = f"http://{proxy}"
                                session_self.proxies.update({"http": p, "https": p})

                        _req.Session.__init__ = _new_patched_init  # type: ignore[method-assign]
                        self._log(
                            f"  [cyan]↻ Rate-limited — rotated to new proxy "
                            f"{new_proxy} (pool: "
                            f"{self._proxy_rotator.pool_size()})[/cyan]"
                        )
                    else:
                        self._log(
                            "  [yellow]↻ Rate-limited — proxy pool empty, "
                            "retrying direct.[/yellow]"
                        )

                if i < len(queue) - 1:
                    time.sleep(self.rate_limit_delay)

        raise RuntimeError(
            f"All {len(queue)} models failed. Last error: {last_error}"
        )

    def reset_history(self) -> None:
        """Clear the global conversation history."""
        self.history = []
        self._log("[yellow]Conversation history cleared.[/yellow]")

    def reset_session_failures(self) -> None:
        """Forget all session-level failure counts and clear the on-disk cache."""
        self._session_failures = {}
        _save_failure_cache({})
        self._log("[yellow]Session failure counts reset (disk cache cleared).[/yellow]")

    def save_history(self, path: str) -> None:
        """Save the current conversation history to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        self._log(f"[green]History saved to {path}[/green]")

    def load_history(self, path: str) -> None:
        """Load conversation history from a JSON file."""
        with open(path, encoding="utf-8") as f:
            self.history = json.load(f)
        self._log(
            f"[green]Loaded {len(self.history)} history entries from {path}[/green]"
        )

    def list_models(self) -> list[dict]:
        """Return the live priority-sorted model list (with session penalties applied)."""
        return self._current_queue()

    def get_stats(self) -> dict[str, ModelStats]:
        """Return per-model stats accumulated this session."""
        return self._stats

    # ──────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────

    def _call_model(
        self, provider_name: str, model_name: str, messages: list[dict]
    ) -> str:
        provider_cls = getattr(g4f.Provider, provider_name, None)
        client = Client()
        kwargs: dict = {
            "model":    model_name,
            "messages": messages,
            "timeout":  self.timeout,
        }
        if provider_cls is not None:
            kwargs["provider"] = provider_cls

        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    def _build_messages(
        self, user_input: str, system_prompt: Optional[str]
    ) -> list[dict]:
        msgs: list[dict] = []
        history_has_system = any(m["role"] == "system" for m in self.history)
        if system_prompt and not history_has_system:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(self.history)
        msgs.append({"role": "user", "content": user_input})
        return msgs

    def _sort_models(self, raw: list[dict]) -> list[dict]:
        """Sort by score descending, deduplicating by model name (keep first occurrence)."""
        seen_models: set[str] = set()
        unique: list[dict] = []
        for entry in raw:
            key = entry["model"].lower()
            if key not in seen_models:
                seen_models.add(key)
                unique.append(entry)
        return sorted(
            unique,
            key=lambda e: score_model(e["provider"], e["model"]),
            reverse=True,
        )

    def _current_queue(self) -> list[dict]:
        """
        Re-sort each call so that session failures push models toward the back.
        Penalty: -30 pts per failure, capped at -90.
        After 2 failures a model drops below almost everything.
        Failures persist across runs (today only) — never permanently removed.
        """
        def sort_key(e: dict) -> tuple[int, int]:
            base    = score_model(e["provider"], e["model"])
            fails   = self._session_failures.get(
                f"{e['provider']}|{e['model']}", 0
            )
            penalty = min(fails * 30, 90)
            return (-(base - penalty), fails)

        return sorted(self.models, key=sort_key)

    def _log(self, msg: str) -> None:
        if self.verbose:
            err_console.print(f"[dim]\\[Router][/dim] {msg}")


# ─────────────────────────────────────────────────────────────────
# Rich CLI helpers
# ─────────────────────────────────────────────────────────────────

def _print_models_table(router: LLMRouter, limit: int = 0) -> None:
    queue = router.list_models()
    if limit:
        queue = queue[:limit]

    table = Table(
        title=f"Priority-sorted model queue ({len(router.list_models())} total)",
        border_style="cyan",
        show_lines=False,
    )
    table.add_column("#",        style="dim",        width=4)
    table.add_column("Tier",     style="bold",        width=6)
    table.add_column("Score",    style="bold cyan",   width=7)
    table.add_column("Provider", style="bold",        min_width=28)
    table.add_column("Model",    style="cyan",        min_width=25)
    table.add_column("Fails",    style="dim red",     width=6)
    table.add_column("Wins",     style="dim green",   width=6)

    for i, entry in enumerate(queue, 1):
        key  = f"{entry['provider']}|{entry['model']}"
        base = score_model(entry["provider"], entry["model"])
        fail = router._session_failures.get(key, 0)
        pena = min(fail * 30, 90)
        sc   = base - pena
        tier = score_label(sc)
        st   = router._stats.get(key, ModelStats())

        tier_colour = {
            "S": "bold magenta", "A": "bold green",
            "B": "yellow", "C": "dim", "D": "dim red",
        }.get(tier, "dim")

        table.add_row(
            str(i),
            f"[{tier_colour}]{tier}[/{tier_colour}]",
            str(sc),
            entry["provider"],
            entry["model"],
            str(fail) if fail else "",
            str(st.successes) if st.successes else "",
        )

    console.print(table)


def _print_status(router: LLMRouter) -> None:
    turns = sum(1 for m in router.history if m["role"] == "user")
    sys_msg = next((m for m in router.history if m["role"] == "system"), None)

    total_succ = sum(s.successes for s in router._stats.values())
    total_fail = sum(s.failures  for s in router._stats.values())

    lines = [
        f"[bold]History turns:[/bold]   {turns}",
        f"[bold]Session calls:[/bold]   {total_succ} ok, {total_fail} failed",
    ]

    if sys_msg:
        preview = sys_msg["content"][:60]
        if len(sys_msg["content"]) > 60:
            preview += "…"
        lines.append(f"[bold]System prompt:[/bold]  [dim]{preview}[/dim]")

    if router.last_used:
        p, m = router.last_used["provider"], router.last_used["model"]
        key  = f"{p}|{m}"
        st   = router._stats.get(key, ModelStats())
        sc   = score_model(p, m) - min(
            router._session_failures.get(key, 0) * 10, 50
        )
        lines.append(
            f"[bold]Last model:[/bold]    [cyan]{p}[/cyan]/[cyan]{m}[/cyan] "
            f"[dim](score {sc}, avg {st.avg_time:.1f}s, "
            f"{st.successes} win / {st.failures} fail)[/dim]"
        )

    top = router.list_models()[0]
    tp, tm = top["provider"], top["model"]
    tsc = score_model(tp, tm) - min(
        router._session_failures.get(f"{tp}|{tm}", 0) * 10, 50
    )
    lines.append(
        f"[bold]Top queued:[/bold]    [green]{tp}[/green]/[green]{tm}[/green] "
        f"[dim](score {tsc})[/dim]"
    )

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold]Router Status[/bold]",
            border_style="cyan",
        )
    )


def _print_stats_table(router: LLMRouter) -> None:
    stats = {k: v for k, v in router._stats.items() if v.attempts > 0}
    if not stats:
        console.print("[dim]No model activity recorded this session.[/dim]")
        return

    table = Table(
        title="Session Model Statistics",
        border_style="cyan",
        show_lines=False,
    )
    table.add_column("Provider / Model", min_width=45)
    table.add_column("Wins",    style="green",    width=6)
    table.add_column("Fails",   style="red",      width=6)
    table.add_column("Rate",    style="cyan",     width=7)
    table.add_column("Avg(s)",  style="dim cyan", width=7)
    table.add_column("Last Error", style="dim red", min_width=30)

    for key, st in sorted(
        stats.items(), key=lambda kv: kv[1].successes, reverse=True
    ):
        rate = f"{st.success_rate * 100:.0f}%"
        avg  = f"{st.avg_time:.1f}" if st.successes else "—"
        table.add_row(
            key.replace("|", "  /  "),
            str(st.successes),
            str(st.failures),
            rate,
            avg,
            st.last_error[:60] if st.last_error else "",
        )

    console.print(table)


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

BANNER = Panel(
    "[bold cyan]G4F LLM Router[/bold cyan]\n"
    "[dim]Resilient auto-fallback LLM interface for gpt4free[/dim]",
    border_style="cyan",
    padding=(0, 2),
)

HELP_TEXT = (
    "\n[dim]Commands:[/dim]\n"
    "  [cyan]/reset[/cyan]    — clear history + session failure counts\n"
    "  [cyan]/models[/cyan]   — show top-15 models in priority queue\n"
    "  [cyan]/models all[/cyan] — show full queue\n"
    "  [cyan]/status[/cyan]   — session overview\n"
    "  [cyan]/stats[/cyan]    — per-model win/fail stats\n"
    "  [cyan]/proxy[/cyan]    — show IP rotation pool status\n"
    "  [cyan]/save PATH[/cyan] — save conversation to file\n"
    "  [cyan]/load PATH[/cyan] — load conversation from file\n"
    "  [cyan]/quit[/cyan]     — exit\n"
)


def _run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="G4F LLM Router – resilient fallback chat interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python llm_router.py
  python llm_router.py --system "You are a helpful pirate."
  python llm_router.py --query "What is the speed of light?"
  python llm_router.py --delay 2 --timeout 45
  python llm_router.py --list-models
  python llm_router.py --refresh
  python llm_router.py --no-proxy          # disable IP rotation
  python llm_router.py --proxy-status      # show proxy pool and exit
  python llm_router.py --save-history chat.json
  python llm_router.py --load-history chat.json --system "Resume assistant"
        """,
    )
    parser.add_argument(
        "--system", "-s",
        type=str, default=None, metavar="PROMPT",
        help="Optional system prompt injected at the start of the conversation.",
    )
    parser.add_argument(
        "--query", "-q",
        type=str, default=None, metavar="TEXT",
        help="One-shot query: send TEXT, print response, and exit.",
    )
    parser.add_argument(
        "--delay", "-d",
        type=float, default=1.5, metavar="SECONDS",
        help="Seconds to wait between model-switch attempts (default: 1.5).",
    )
    parser.add_argument(
        "--timeout", "-t",
        type=int, default=30, metavar="SECONDS",
        help="Per-model call timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--refresh", "-r",
        action="store_true",
        help="Force-refresh the model list, ignoring the daily cache.",
    )
    parser.add_argument(
        "--list-models", "-l",
        action="store_true",
        help="Print the priority-sorted model list and exit.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress routing log messages.",
    )
    parser.add_argument(
        "--save-history",
        type=str, default=None, metavar="FILE",
        help="Save conversation history to this JSON file on exit.",
    )
    parser.add_argument(
        "--load-history",
        type=str, default=None, metavar="FILE",
        help="Load conversation history from this JSON file on startup.",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Disable automatic IP rotation (use direct connections only).",
    )
    parser.add_argument(
        "--proxy-status",
        action="store_true",
        help="Show proxy pool status and exit (requires proxy_rotator module).",
    )
    args = parser.parse_args()

    console.print(BANNER)

    # ── Proxy status shortcut ──
    if args.proxy_status:
        if not _PROXY_ROTATOR_AVAILABLE:
            console.print("[red]proxy_rotator.py not found — cannot show proxy status.[/red]")
            sys.exit(1)
        rp = _ProxyRotator(verbose=True)
        console.print("[dim]Waiting for proxy pool to populate…[/dim]")
        import time as _time
        for _ in range(40):
            if not rp._refreshing:
                break
            _time.sleep(0.5)
        console.print(f"\n[bold]{rp.status()}[/bold]\n")
        with rp._lock:
            pool_snap = list(rp._pool[:30])
        console.print(f"[dim]Showing up to 30 proxies:[/dim]")
        for i, px in enumerate(pool_snap, 1):
            console.print(f"  {i:>3}. {px}")
        return

    router = LLMRouter(
        rate_limit_delay=args.delay,
        timeout=args.timeout,
        refresh_models=args.refresh,
        verbose=not args.quiet,
        rotate_on_ratelimit=not args.no_proxy,
    )

    if args.load_history:
        try:
            router.load_history(args.load_history)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            console.print(f"[red]Could not load history: {e}[/red]")

    # ── List and exit ──
    if args.list_models:
        _print_models_table(router)
        return

    # ── One-shot query ──
    if args.query:
        console.print(f"\n[bold]Query:[/bold] {args.query}\n")
        try:
            reply = router.chat(args.query, system_prompt=args.system)
            console.print(
                Panel(reply, title="[bold green]Response[/bold green]",
                      border_style="green")
            )
        except RuntimeError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
        if args.save_history:
            router.save_history(args.save_history)
        return

    # ── Interactive mode ──
    console.print(HELP_TEXT)

    if args.system:
        short = args.system[:70] + ("…" if len(args.system) > 70 else "")
        console.print(f"[dim]System prompt: {short}[/dim]\n")

    system = args.system

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Goodbye.[/yellow]")
            break

        stripped = user_input.strip()
        if not stripped:
            continue

        low = stripped.lower()

        # ── Commands ──
        if low in ("/quit", "/exit", "/q"):
            console.print("[yellow]Goodbye.[/yellow]")
            break

        if low in ("/reset", "/clear"):
            router.reset_history()
            router.reset_session_failures()
            console.print("[yellow]History and session failure counts cleared.[/yellow]\n")
            system = args.system
            continue

        if low.startswith("/models"):
            parts = stripped.split()
            show_all = len(parts) > 1 and parts[1].lower() == "all"
            _print_models_table(router, limit=0 if show_all else 15)
            continue

        if low == "/status":
            _print_status(router)
            continue

        if low == "/stats":
            _print_stats_table(router)
            continue

        if low == "/proxy":
            rp = getattr(router, "_proxy_rotator", None)
            if rp is None:
                console.print(
                    "[yellow]IP rotation is not active "
                    "(proxy_rotator unavailable or --no-proxy used).[/yellow]"
                )
            else:
                console.print(
                    Panel(
                        rp.status(),
                        title="[bold cyan]Proxy Rotator[/bold cyan]",
                        border_style="cyan",
                    )
                )
                with rp._lock:
                    pool_snap = list(rp._pool[:20])
                if pool_snap:
                    console.print("[dim]Active pool (up to 20):[/dim]")
                    for px in pool_snap:
                        st = rp._stats.get(px)
                        hits = st.hits if st else 0
                        console.print(f"  [cyan]{px}[/cyan] [dim](hits: {hits})[/dim]")
            continue

        if low.startswith("/save "):
            path = stripped[6:].strip()
            try:
                router.save_history(path)
                console.print(f"[green]Saved to {path}[/green]")
            except OSError as e:
                console.print(f"[red]Save failed: {e}[/red]")
            continue

        if low.startswith("/load "):
            path = stripped[6:].strip()
            try:
                router.load_history(path)
                console.print(f"[green]Loaded from {path}[/green]")
            except (FileNotFoundError, json.JSONDecodeError) as e:
                console.print(f"[red]Load failed: {e}[/red]")
            continue

        # ── Normal message ──
        console.print()
        try:
            reply = router.chat(stripped, system_prompt=system)
            # System prompt is only valid for the first turn
            system = None
            console.print(
                Panel(reply, title="[bold green]Assistant[/bold green]",
                      border_style="green")
            )
        except RuntimeError as exc:
            console.print(f"[red]All models failed: {exc}[/red]")
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
            break

        console.print()

    if args.save_history:
        router.save_history(args.save_history)


if __name__ == "__main__":
    _run_cli()
