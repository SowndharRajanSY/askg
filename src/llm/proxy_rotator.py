"""
proxy_rotator.py
─────────────────────────────────────────────────────────────────────────────
Free IP Rotation for G4F LLM Router
Solves 429 / rate-limit errors by rotating outgoing HTTP proxies.

Architecture
  ProxyRotator.get_proxy()
      ↓  returns a validated "host:port" string (or None = direct)
  ProxyRotator.mark_bad(proxy)
      ↓  removes from working pool; triggers async replenishment
  ProxyRotator.patch_requests()
      ↓  monkey-patches `requests.Session` so ALL outbound HTTP(S)
         (including g4f's internal requests) goes through the active proxy

Sources used (all free, no sign-up):
  1. TheSpeedX/PROXY-List  – 3 000+ HTTP proxies, updated hourly
  2. ShiftyTR/Proxy-List   – ~40 validated HTTP proxies
  3. clarketm/proxy-list   – 400 curated HTTP proxies

Usage (standalone):
    from proxy_rotator import ProxyRotator
    rp = ProxyRotator()
    rp.patch_requests()   # all requests now go through rotating proxies
    print(rp.status())

Usage (with LLMRouter):
    from proxy_rotator import ProxyRotator
    from llm_router import LLMRouter

    rp = ProxyRotator(verbose=True)
    rp.patch_requests()   # <-- call BEFORE creating LLMRouter
    router = LLMRouter()
    print(router.chat("Hello!"))
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import date, datetime

import requests
import urllib.request

# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────

# Public GitHub-hosted proxy lists (raw text, one "host:port" per line)
PROXY_SOURCES: list[str] = [
    "https://raw.githubusercontent.com/TheSpeedX/PROXY-List/master/http.txt",
    "https://raw.githubusercontent.com/ShiftyTR/Proxy-List/master/http.txt",
    "https://raw.githubusercontent.com/clarketm/proxy-list/master/proxy-list-raw.txt",
    "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/http.txt",
    "https://raw.githubusercontent.com/proxifly/free-proxy-list/main/proxies/protocols/http/data.txt",
]

# Quick TCP-reachability timeout (socket ping, not full HTTP)
TCP_TIMEOUT: float = 3.0

# Full HTTP validation timeout (proxy must respond to a real request)
HTTP_TIMEOUT: float = 8.0

# URL used to validate proxies (lightweight, returns IP JSON)
VALIDATE_URL: str = "http://httpbin.org/ip"

# Minimum pool size before replenishment is triggered
MIN_POOL_SIZE: int = 5

# How many proxies to validate in parallel during initial load
VALIDATE_WORKERS: int = 40

# How many proxies to validate in parallel during background refresh
REFRESH_WORKERS: int = 20

# Daily proxy cache file (next to this script)
_CACHE_FILE = Path(__file__).parent / ".proxy_cache.json"

# ─────────────────────────────────────────────────────────────────
# ANSI helpers
# ─────────────────────────────────────────────────────────────────

RESET  = "\033[0m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
DIM    = "\033[2m"


def _c(text: str, *codes: str) -> str:
    return "".join(codes) + str(text) + RESET


# ─────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────

def _load_proxy_cache() -> list[str]:
    """Load today's validated proxy list from disk, or [] if stale/missing."""
    try:
        with open(_CACHE_FILE) as f:
            data = json.load(f)
        if data.get("date") == str(date.today()):
            proxies = data.get("proxies", [])
            if proxies:
                return proxies
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass
    return []


def _save_proxy_cache(proxies: list[str]) -> None:
    """Persist validated proxies to disk, tagged with today's date."""
    try:
        with open(_CACHE_FILE, "w") as f:
            json.dump({"date": str(date.today()), "proxies": proxies}, f)
    except OSError:
        pass


# ─────────────────────────────────────────────────────────────────
# Fetch raw proxy lists
# ─────────────────────────────────────────────────────────────────

def _fetch_raw_proxies(timeout: float = 15.0) -> list[str]:
    """
    Download all proxy sources in parallel and return a deduplicated list
    of "host:port" strings.
    """
    def _get(url: str) -> list[str]:
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return [
                line.strip()
                for line in r.text.splitlines()
                if ":" in line.strip() and not line.startswith("#")
            ]
        except Exception:
            return []

    all_proxies: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PROXY_SOURCES)) as ex:
        for chunk in ex.map(_get, PROXY_SOURCES):
            all_proxies.update(chunk)

    return list(all_proxies)


# ─────────────────────────────────────────────────────────────────
# Proxy validation
# ─────────────────────────────────────────────────────────────────

def _tcp_reachable(proxy: str, timeout: float = TCP_TIMEOUT) -> bool:
    """Fast TCP port-open check before spending time on a full HTTP test."""
    try:
        host, port_str = proxy.rsplit(":", 1)
        port = int(port_str)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _http_validate(proxy: str, timeout: float = HTTP_TIMEOUT) -> bool:
    """
    Actually route an HTTP request through the proxy.
    Returns True only when we get a 200 response.
    """
    try:
        proxies = {"http": f"http://{proxy}", "https": f"http://{proxy}"}
        r = requests.get(VALIDATE_URL, proxies=proxies, timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def _validate_proxy(proxy: str) -> Optional[str]:
    """Return the proxy string if it passes both checks, else None."""
    if not _tcp_reachable(proxy):
        return None
    if not _http_validate(proxy):
        return None
    return proxy


def validate_proxies(
    candidates: list[str],
    max_workers: int = VALIDATE_WORKERS,
    target: int = 0,
    verbose: bool = True,
) -> list[str]:
    """
    Validate *candidates* in parallel, returning working proxies.
    If *target* > 0, stop early once that many are found.
    """
    working: list[str] = []
    lock = threading.Lock()
    stop_event = threading.Event()

    def _check(proxy: str) -> Optional[str]:
        if stop_event.is_set():
            return None
        result = _validate_proxy(proxy)
        if result and target:
            with lock:
                working.append(result)
                if len(working) >= target:
                    stop_event.set()
        return result

    random.shuffle(candidates)
    checked = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for result in ex.map(_check, candidates):
            checked += 1
            if result and not target:
                working.append(result)
            if verbose and checked % 100 == 0:
                print(
                    _c(
                        f"  [Proxy] Checked {checked}/{len(candidates)} "
                        f"→ {len(working)} working",
                        DIM,
                    ),
                    file=sys.stderr,
                )
            if target and stop_event.is_set():
                break

    return working


# ─────────────────────────────────────────────────────────────────
# ProxyRotator
# ─────────────────────────────────────────────────────────────────

@dataclass
class ProxyStats:
    hits:    int = 0   # requests successfully routed through this proxy
    misses:  int = 0   # 429s or errors seen while using this proxy
    banned:  bool = False


class ProxyRotator:
    """
    Maintains a pool of validated free HTTP proxies and rotates them
    on every call to get_proxy().  Automatically replenishes the pool
    in the background when it falls below MIN_POOL_SIZE.

    Parameters
    ----------
    min_pool  : int   – trigger a refresh when fewer than this many proxies remain
    workers   : int   – parallel threads for validation
    verbose   : bool  – print status to stderr
    use_cache : bool  – seed pool from today's on-disk cache (avoids cold start)
    """

    def __init__(
        self,
        min_pool: int = MIN_POOL_SIZE,
        workers:  int = VALIDATE_WORKERS,
        verbose:  bool = True,
        use_cache: bool = True,
    ) -> None:
        self._min_pool   = min_pool
        self._workers    = workers
        self._verbose    = verbose
        self._lock       = threading.Lock()
        self._pool:  list[str]            = []
        self._stats: dict[str, ProxyStats] = {}
        self._refreshing = False
        self._active_proxy: Optional[str] = None
        self._original_session_init = None  # for patch_requests

        # Seed from cache first (fast start)
        if use_cache:
            cached = _load_proxy_cache()
            if cached:
                self._pool = cached.copy()
                self._log(
                    f"[green]Loaded {len(self._pool)} proxies from today's cache.[/green]"
                )

        # Kick off background validation regardless (top up or refresh)
        self._async_refresh()

    # ──────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────

    def get_proxy(self) -> Optional[str]:
        """
        Return a proxy string "host:port", or None if the pool is empty
        (caller should proceed without a proxy in that case).
        """
        with self._lock:
            if not self._pool:
                return None
            # Rotate: pop from front, push to back
            proxy = self._pool.pop(0)
            self._pool.append(proxy)
            self._active_proxy = proxy
            self._stats.setdefault(proxy, ProxyStats()).hits += 1

        if len(self._pool) < self._min_pool and not self._refreshing:
            self._async_refresh()

        return proxy

    def mark_bad(self, proxy: str, reason: str = "") -> None:
        """
        Remove *proxy* from the pool (it triggered a 429 or connection error).
        The pool will replenish automatically.
        """
        with self._lock:
            if proxy in self._pool:
                self._pool.remove(proxy)
            st = self._stats.setdefault(proxy, ProxyStats())
            st.misses += 1
            st.banned = True

        self._log(
            f"[yellow]Proxy {proxy} marked bad "
            f"({'rate-limited' if '429' in reason else reason or 'error'}). "
            f"Pool: {len(self._pool)}[/yellow]"
        )

        if len(self._pool) < self._min_pool and not self._refreshing:
            self._async_refresh()

    def mark_good(self, proxy: str) -> None:
        """Call this after a successful request to track hit counts."""
        with self._lock:
            self._stats.setdefault(proxy, ProxyStats()).hits += 1

    def patch_requests(self) -> None:
        """
        Monkey-patch requests.Session so that every outbound HTTP/HTTPS
        request automatically goes through the currently rotating proxy.

        This affects ALL code in the same Python process — including g4f's
        internal requests — without any changes to those libraries.

        Call this ONCE before creating your LLMRouter instance.
        """
        rotator = self  # closure reference

        OriginalSession = requests.Session
        self._original_session_init = OriginalSession.__init__

        original_init = OriginalSession.__init__

        def patched_init(session_self, *args, **kwargs):
            original_init(session_self, *args, **kwargs)
            proxy = rotator.get_proxy()
            if proxy:
                proxy_url = f"http://{proxy}"
                session_self.proxies.update(
                    {"http": proxy_url, "https": proxy_url}
                )

        requests.Session.__init__ = patched_init  # type: ignore[method-assign]
        self._log(
            "[green]requests.Session patched — all HTTP(S) now routes "
            "through rotating proxies.[/green]"
        )

    def unpatch_requests(self) -> None:
        """Restore the original requests.Session (undo patch_requests)."""
        if self._original_session_init is not None:
            requests.Session.__init__ = self._original_session_init  # type: ignore[method-assign]
            self._original_session_init = None
            self._log("[yellow]requests.Session unpatched — direct connections restored.[/yellow]")

    def pool_size(self) -> int:
        """Current number of available proxies."""
        with self._lock:
            return len(self._pool)

    def status(self) -> str:
        """Human-readable status line."""
        with self._lock:
            total = len(self._stats)
            good  = sum(1 for s in self._stats.values() if not s.banned)
            hits  = sum(s.hits  for s in self._stats.values())
            bans  = sum(s.misses for s in self._stats.values())
            pool  = len(self._pool)
        return (
            f"ProxyRotator | pool={pool}  seen={total}  "
            f"hits={hits}  rate-limited={bans}  "
            f"{'refreshing…' if self._refreshing else 'idle'}"
        )

    def get_stats(self) -> dict[str, ProxyStats]:
        return dict(self._stats)

    # ──────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────

    def _async_refresh(self) -> None:
        """Launch background thread to fetch + validate new proxies."""
        if self._refreshing:
            return
        self._refreshing = True
        t = threading.Thread(target=self._refresh_pool, daemon=True)
        t.start()

    def _refresh_pool(self) -> None:
        try:
            self._log("[dim]Fetching fresh proxy list from public sources…[/dim]")
            raw = _fetch_raw_proxies()
            self._log(f"[dim]Fetched {len(raw)} raw proxies. Validating…[/dim]")

            # Filter out already-known bad ones
            with self._lock:
                banned = {p for p, s in self._stats.items() if s.banned}
                existing = set(self._pool)
            candidates = [p for p in raw if p not in banned and p not in existing]

            target = max(30, self._min_pool * 6)
            valid  = validate_proxies(
                candidates,
                max_workers=self._workers,
                target=target,
                verbose=self._verbose,
            )

            with self._lock:
                # Merge: keep existing good ones, append new ones
                merged = list(dict.fromkeys(self._pool + valid))
                self._pool = merged

            _save_proxy_cache(self._pool)
            self._log(
                _c(
                    f"[Proxy] Pool refreshed: {len(self._pool)} proxies ready.",
                    GREEN,
                )
            )
        except Exception as exc:
            self._log(f"[red]Proxy refresh failed: {exc}[/red]")
        finally:
            self._refreshing = False

    def _log(self, msg: str) -> None:
        if self._verbose:
            # Strip simple rich tags for stderr output
            import re
            clean = re.sub(r"\[/?[a-z_ ]+\]", "", msg)
            print(f"\033[2m[Proxy]\033[0m {clean}", file=sys.stderr)


# ─────────────────────────────────────────────────────────────────
# Convenience: build a patched LLMRouter with IP rotation
# ─────────────────────────────────────────────────────────────────

def make_rotating_router(**router_kwargs):
    """
    Helper that:
      1. Creates a ProxyRotator and validates an initial proxy pool
      2. Patches requests.Session globally
      3. Returns (rotator, LLMRouter) — ready to use

    Example
    -------
        rotator, router = make_rotating_router(verbose=True)
        print(router.chat("Hello!"))
        print(rotator.status())
    """
    from llm_router import LLMRouter

    rotator = ProxyRotator(verbose=router_kwargs.get("verbose", True))

    # Wait a moment so the background refresh has time to populate the pool
    waited = 0.0
    while rotator.pool_size() == 0 and waited < 20.0:
        time.sleep(0.5)
        waited += 0.5

    if rotator.pool_size() == 0:
        print(
            _c(
                "Warning: no validated proxies yet — proceeding without proxy "
                "(background refresh still running).",
                YELLOW,
            ),
            file=sys.stderr,
        )
    else:
        rotator.patch_requests()

    router = LLMRouter(**router_kwargs)
    return rotator, router


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="G4F Proxy Rotator — fetch, validate, and display free proxies"
    )
    parser.add_argument("--count", "-n", type=int, default=20,
                        help="Number of working proxies to find (default: 20)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore today's cache and force a fresh fetch")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress progress output")
    parser.add_argument("--test", "-t", type=str, default=None,
                        help="Test a specific proxy (host:port)")
    args = parser.parse_args()

    if args.test:
        print(f"Testing proxy: {args.test}")
        ok = _validate_proxy(args.test)
        print("✓ Working!" if ok else "✗ Not working.")
        sys.exit(0 if ok else 1)

    rp = ProxyRotator(
        min_pool=args.count,
        verbose=not args.quiet,
        use_cache=not args.no_cache,
    )

    # Wait for the background refresh to complete
    print("Waiting for proxy pool to be ready…", file=sys.stderr)
    max_wait = 60
    for _ in range(max_wait * 2):
        if not rp._refreshing or rp.pool_size() >= args.count:
            break
        time.sleep(0.5)

    print(f"\n{rp.status()}\n")
    with rp._lock:
        proxies = rp._pool[:args.count]

    print(f"{'#':<4} {'Proxy':<25} {'Hits':>5} {'Bans':>5}")
    print("─" * 44)
    for i, proxy in enumerate(proxies, 1):
        st = rp._stats.get(proxy, ProxyStats())
        print(f"{i:<4} {proxy:<25} {st.hits:>5} {st.misses:>5}")
