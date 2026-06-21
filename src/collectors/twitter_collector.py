"""
ASKG Twitter / Nitter Collector
─────────────────────────────────
Collects security intel from Twitter/X via public Nitter instances.
No API key needed — uses Nitter's RSS feed endpoints.
Multiple Nitter instances with automatic failover.
Collects from:
  - Security researcher accounts
  - Security hashtags
"""

import time
import random
from typing import Iterator, Optional
from datetime import datetime, timezone, timedelta

from src.utils.helpers import (
    get_logger, load_config, is_seen,
    mark_seen_batch, update_source_health, url_hash
)
from src.utils.fetcher import get_fetcher
from src.extractors.content import RawContent

log = get_logger("askg.collectors.twitter")


class NitterCollector:
    """
    Collects tweets via public Nitter instances (RSS feeds).
    Rotates through instances when one is unavailable.
    """

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.twitter_cfg = cfg.get("twitter", {})
        self.fetcher = get_fetcher()
        self.instances: list[str] = self.twitter_cfg.get("nitter_instances", [
            "https://nitter.net",
            "https://nitter.privacydev.net",
            "https://nitter.poast.org",
            "https://nitter.woodland.cafe",
        ])
        self.accounts: list[str] = self.twitter_cfg.get("accounts", [])
        self.hashtags: list[str] = self.twitter_cfg.get("hashtags", [])
        self._working_instance: Optional[str] = None
        self._instance_failures: dict[str, int] = {}

    # ── Instance management ───────────────────────────────────────────────────

    def _get_working_instance(self) -> Optional[str]:
        """Find a working Nitter instance by testing them."""
        # Try cached instance first
        if self._working_instance:
            if self._test_instance(self._working_instance):
                return self._working_instance
            else:
                log.warning("Cached Nitter instance down: %s", self._working_instance)
                self._working_instance = None

        # Shuffle to distribute load across instances
        shuffled = self.instances.copy()
        random.shuffle(shuffled)

        for instance in shuffled:
            failures = self._instance_failures.get(instance, 0)
            if failures >= 3:
                log.debug("Skipping instance with %d failures: %s", failures, instance)
                continue
            if self._test_instance(instance):
                self._working_instance = instance
                log.info("Using Nitter instance: %s", instance)
                return instance

        log.warning("No working Nitter instance found")
        return None

    def _test_instance(self, instance: str) -> bool:
        """Quick health check for a Nitter instance."""
        try:
            resp = self.fetcher.fetch(
                f"{instance}/x",
                method="GET",
                use_session=False,
            )
            if resp and resp.status_code in (200, 301, 302, 404):
                return True
            return False
        except Exception:
            return False

    def _mark_instance_failed(self, instance: str) -> None:
        self._instance_failures[instance] = self._instance_failures.get(instance, 0) + 1
        if self._working_instance == instance:
            self._working_instance = None

    # ── RSS fetching ──────────────────────────────────────────────────────────

    def _fetch_rss(self, path: str) -> Optional[str]:
        """Fetch RSS from Nitter instance with fallback to other instances."""
        instance = self._get_working_instance()
        if not instance:
            return None

        url = f"{instance}{path}"
        content = self.fetcher.fetch_rss(url)
        if content and len(content) > 500:
            return content

        # Primary failed — try others
        self._mark_instance_failed(instance)
        for alt_instance in self.instances:
            if alt_instance == instance:
                continue
            alt_url = f"{alt_instance}{path}"
            content = self.fetcher.fetch_rss(alt_url)
            if content and len(content) > 500:
                self._working_instance = alt_instance
                return content
            time.sleep(1)

        return None

    # ── Collection ────────────────────────────────────────────────────────────

    def collect(self, max_per_source: int = 20) -> Iterator[RawContent]:
        """Collect from all configured accounts and hashtags."""
        if not self.twitter_cfg.get("enabled", True):
            log.info("Twitter/Nitter collector disabled")
            return

        log.info("Starting Nitter collection: %d accounts, %d hashtags",
                 len(self.accounts), len(self.hashtags))

        # Collect from accounts
        for account in self.accounts:
            try:
                count = 0
                for item in self._collect_account(account, max_per_source):
                    yield item
                    count += 1
                update_source_health(f"Twitter/@{account}", success=True)
                log.info("Twitter/@%s: %d new tweets", account, count)
            except Exception as e:
                log.warning("Twitter/@%s failed: %s", account, e)
                update_source_health(f"Twitter/@{account}", success=False, error=str(e))
            time.sleep(2)

        # Collect from hashtags
        for tag in self.hashtags:
            try:
                count = 0
                for item in self._collect_hashtag(tag, max_per_source):
                    yield item
                    count += 1
                update_source_health(f"Twitter/#{tag}", success=True)
                log.info("Twitter/#%s: %d new tweets", tag, count)
            except Exception as e:
                log.warning("Twitter/#%s failed: %s", tag, e)
            time.sleep(2)

    def _collect_account(self, username: str, max_items: int) -> Iterator[RawContent]:
        """Collect tweets from a single account via RSS."""
        rss_content = self._fetch_rss(f"/{username}/rss")
        if not rss_content:
            log.debug("No RSS for @%s", username)
            return

        yield from self._parse_tweet_rss(
            rss_content=rss_content,
            source_label=f"@{username}",
            tags=["twitter", username, "security"],
            max_items=max_items,
        )

    def _collect_hashtag(self, hashtag: str, max_items: int) -> Iterator[RawContent]:
        """Collect tweets for a hashtag via RSS."""
        rss_content = self._fetch_rss(f"/search/rss?q=%23{hashtag}")
        if not rss_content:
            return
        yield from self._parse_tweet_rss(
            rss_content=rss_content,
            source_label=f"#{hashtag}",
            tags=["twitter", hashtag, "security"],
            max_items=max_items,
        )

    def _parse_tweet_rss(
        self,
        rss_content: str,
        source_label: str,
        tags: list[str],
        max_items: int,
    ) -> Iterator[RawContent]:
        """Parse a Nitter RSS feed and yield RawContent items."""
        try:
            import feedparser
        except ImportError:
            log.error("feedparser needed for Nitter RSS parsing")
            return

        feed = feedparser.parse(rss_content)
        if not feed.entries:
            log.debug("No entries in RSS for %s", source_label)
            return

        new_items = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)

        for entry in feed.entries[:max_items]:
            tweet_url = getattr(entry, "link", "") or ""
            if not tweet_url:
                continue

            # Normalise URL (Nitter → Twitter)
            canonical_url = tweet_url.replace(
                self._working_instance or "", "https://twitter.com"
            )

            u_hash = url_hash(canonical_url)
            if is_seen(u_hash):
                continue

            # Filter old tweets
            pub_parsed = getattr(entry, "published_parsed", None)
            if pub_parsed:
                pub_dt = datetime(*pub_parsed[:6], tzinfo=timezone.utc)
                if pub_dt < cutoff:
                    continue
                pub_date = pub_dt.isoformat()
            else:
                pub_date = ""

            title   = getattr(entry, "title", "") or ""
            summary = getattr(entry, "summary", "") or ""
            author  = getattr(entry, "author", source_label)

            # Skip retweets and very short tweets (< 50 chars, likely noise)
            text_body = summary or title
            if len(text_body.strip()) < 50:
                continue

            # Build content block
            content = f"""Tweet by {author} ({source_label})
Posted: {pub_date}
URL: {canonical_url}

{title}

{summary}
"""
            raw = RawContent(
                url=canonical_url,
                html=content,
                title=f"[Twitter/{source_label}] {title[:120]}",
                author=author,
                published_date=pub_date,
                source_name=f"Twitter/{source_label}",
                tags=tags + ["tweet"],
                category="community",
                content_type="tweet",
            )
            new_items.append((u_hash, {"url": canonical_url, "source": source_label}))
            yield raw

        if new_items:
            mark_seen_batch(new_items)


def collect_twitter() -> Iterator[RawContent]:
    return NitterCollector().collect()
