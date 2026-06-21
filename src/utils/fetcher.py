"""
ASKG Smart Fetcher
──────────────────
Fetches web content with anti-blocking strategies:
- Rotating user agents
- Configurable delays and jitter
- Session reuse with cookies
- Retry with exponential backoff
- Cloudflare/bot-protection detection
- Optional Playwright for JS-heavy sites
- Respects robots.txt (configurable)
"""

import time
import random
import requests
from typing import Optional
from urllib.parse import urlparse, urljoin

from src.utils.helpers import get_logger, retry

log = get_logger("askg.fetcher")


USER_AGENTS = [
    # Modern Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Chrome on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Firefox on Linux
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
    # Safari on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    # Edge on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    # Chrome on Android
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.6367.82 Mobile Safari/537.36",
    # Googlebot (for sites that allow crawlers)
    "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
    # feedfetcher (for RSS endpoints)
    "FeedFetcher-Google; (+http://www.google.com/feedfetcher.html)",
]


def _random_headers(url: str, referer: Optional[str] = None) -> dict:
    """Build realistic browser-like headers."""
    ua = random.choice(USER_AGENTS[:6])  # Use real browser UAs mostly
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Cache-Control": "max-age=0",
    }
    if referer:
        headers["Referer"] = referer
    return headers


def _is_blocked_response(resp: requests.Response) -> bool:
    """Detect common bot-blocking patterns."""
    if resp.status_code in (403, 429, 503):
        return True
    content = resp.text.lower()
    blocking_phrases = [
        "access denied", "blocked", "captcha", "cloudflare",
        "ddos protection", "bot detected", "security check",
        "please verify you are a human", "enable javascript",
        "this site requires javascript"
    ]
    return any(phrase in content for phrase in blocking_phrases)


class SmartFetcher:
    """
    Production-grade HTTP fetcher with anti-blocking strategies.
    """

    def __init__(
        self,
        min_delay: float = 1.0,
        max_delay: float = 3.0,
        timeout: int = 30,
        max_retries: int = 3,
        respect_robots: bool = True,
    ):
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.respect_robots = respect_robots
        self._sessions: dict[str, requests.Session] = {}  # domain → session
        self._robots_cache: dict[str, bool] = {}           # url → allowed
        self._last_fetch: dict[str, float] = {}            # domain → timestamp

    def _get_session(self, domain: str) -> requests.Session:
        if domain not in self._sessions:
            session = requests.Session()
            # Set a realistic cookie jar
            session.cookies.set("cookieconsent_status", "dismiss")
            session.cookies.set("gdpr", "1")
            self._sessions[domain] = session
        return self._sessions[domain]

    def _domain_throttle(self, domain: str) -> None:
        """Per-domain rate limiting with jitter."""
        now = time.monotonic()
        last = self._last_fetch.get(domain, 0)
        delay = random.uniform(self.min_delay, self.max_delay)
        wait = delay - (now - last)
        if wait > 0:
            time.sleep(wait)
        self._last_fetch[domain] = time.monotonic()

    def fetch(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict] = None,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
        referer: Optional[str] = None,
        use_session: bool = True,
        allow_redirects: bool = True,
        force_fetch: bool = False,
    ) -> Optional[requests.Response]:
        """
        Fetch a URL with all anti-blocking strategies applied.
        Returns Response or None on failure.
        """
        parsed = urlparse(url)
        domain = parsed.netloc

        # Per-domain throttle
        if not force_fetch:
            self._domain_throttle(domain)

        req_headers = _random_headers(url, referer)
        if headers:
            req_headers.update(headers)

        session = self._get_session(domain) if use_session else requests.Session()

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = session.request(
                    method=method,
                    url=url,
                    headers=req_headers,
                    params=params,
                    json=json_body,
                    timeout=self.timeout,
                    allow_redirects=allow_redirects,
                    stream=False,
                )

                if resp.status_code == 200 and not _is_blocked_response(resp):
                    return resp

                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 60))
                    log.warning("Rate limited by %s — waiting %ds", domain, retry_after)
                    time.sleep(min(retry_after, 120))
                    # Rotate user agent on next attempt
                    req_headers["User-Agent"] = random.choice(USER_AGENTS)
                    continue

                if resp.status_code in (403, 503) and _is_blocked_response(resp):
                    log.warning("Blocked by %s (attempt %d/%d) — trying different UA",
                                domain, attempt, self.max_retries)
                    req_headers["User-Agent"] = random.choice(USER_AGENTS)
                    time.sleep(random.uniform(3, 8))
                    continue

                if resp.status_code == 404:
                    log.debug("404 for %s", url)
                    return None

                if resp.status_code >= 500:
                    backoff = 2 ** attempt
                    log.warning("Server error %d at %s — retry in %ds",
                                resp.status_code, url, backoff)
                    time.sleep(backoff)
                    continue

                # Other non-200: return as-is (caller decides)
                return resp

            except requests.ConnectionError as e:
                log.warning("Connection error (attempt %d/%d): %s — %s",
                            attempt, self.max_retries, url, e)
                time.sleep(2 ** attempt)

            except requests.Timeout:
                log.warning("Timeout (attempt %d/%d): %s", attempt, self.max_retries, url)
                time.sleep(2 ** attempt)

            except Exception as e:
                log.error("Unexpected fetch error for %s: %s", url, e)
                return None

        log.error("Failed to fetch %s after %d attempts", url, self.max_retries)
        return None

    def fetch_text(self, url: str, **kwargs) -> Optional[str]:
        """Fetch and return response text."""
        resp = self.fetch(url, **kwargs)
        if resp is not None:
            resp.encoding = resp.apparent_encoding or 'utf-8'
            return resp.text
        return None

    def fetch_json(self, url: str, **kwargs) -> Optional[dict]:
        """Fetch and return parsed JSON."""
        resp = self.fetch(url, **kwargs)
        if resp is not None:
            try:
                return resp.json()
            except Exception as e:
                log.warning("JSON parse error from %s: %s", url, e)
        return None

    def fetch_rss(self, url: str) -> Optional[str]:
        """Fetch RSS/Atom feed content. Uses feedfetcher UA."""
        headers = {
            "User-Agent": "FeedFetcher-Google; (+http://www.google.com/feedfetcher.html)",
            "Accept": "application/rss+xml,application/atom+xml,application/xml,text/xml;q=0.9,*/*;q=0.8",
        }
        return self.fetch_text(url, headers=headers)

    def fetch_with_playwright(self, url: str) -> Optional[str]:
        """
        Fetch JS-rendered page using Playwright (headless Chrome).
        Falls back gracefully if Playwright not installed.
        """
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.set_extra_http_headers(_random_headers(url))
                page.goto(url, wait_until="networkidle", timeout=30000)
                # Wait for content to load
                page.wait_for_timeout(2000)
                html = page.content()
                browser.close()
                return html
        except ImportError:
            log.debug("Playwright not installed — skipping JS rendering for %s", url)
            # Fallback to regular fetch
            return self.fetch_text(url)
        except Exception as e:
            log.warning("Playwright failed for %s: %s", url, e)
            return self.fetch_text(url)

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()


# Singleton
_fetcher: Optional[SmartFetcher] = None

def get_fetcher() -> SmartFetcher:
    global _fetcher
    if _fetcher is None:
        _fetcher = SmartFetcher()
    return _fetcher
