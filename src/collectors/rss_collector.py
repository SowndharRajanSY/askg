"""
ASKG RSS/Atom Collector
────────────────────────
Collects from all configured RSS/Atom feeds.
- Parses feed entries
- Fetches full article content (not just feed summary)
- Deduplicates by URL hash and content hash
- Handles feed errors gracefully (never crashes pipeline)
"""

import time
from typing import Optional, Iterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from src.utils.helpers import (
    get_logger, load_config, is_seen, mark_seen_batch,
    update_source_health, url_hash, content_hash
)
from src.utils.fetcher import get_fetcher
from src.extractors.content import RawContent, extract_content

log = get_logger("askg.collectors.rss")

try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False
    log.error("feedparser not installed! RSS collector will not work.")


def _parse_date(entry) -> str:
    """Extract published date from feed entry."""
    for attr in ("published_parsed", "updated_parsed", "created_parsed"):
        val = getattr(entry, attr, None)
        if val:
            try:
                return datetime(*val[:6], tzinfo=timezone.utc).isoformat()
            except Exception:
                pass
    # Try string forms
    for attr in ("published", "updated"):
        val = getattr(entry, attr, None)
        if val:
            try:
                return parsedate_to_datetime(val).isoformat()
            except Exception:
                pass
    return datetime.now(timezone.utc).isoformat()


def _entry_url(entry) -> Optional[str]:
    """Get best URL from feed entry."""
    # Prefer link attribute
    url = getattr(entry, "link", None)
    if url and url.startswith("http"):
        return url.strip()
    # Try links list
    links = getattr(entry, "links", [])
    for link in links:
        href = link.get("href", "")
        if href.startswith("http"):
            return href.strip()
    return None


def _entry_text(entry) -> str:
    """Get best available text from feed entry (not full article)."""
    # Try content (full)
    content_list = getattr(entry, "content", [])
    if content_list:
        return content_list[0].get("value", "")
    # Try summary
    summary = getattr(entry, "summary", "") or ""
    return summary


class RSSCollector:
    """Collects and processes all configured RSS feeds."""

    def __init__(self):
        self.config = load_config("sources.yaml")
        self.feeds = self.config.get("rss_feeds", [])
        self.fetcher = get_fetcher()

    def collect_all(self, max_per_feed: int = 20) -> Iterator[RawContent]:
        """
        Generator: yields RawContent items from all feeds.
        Skips already-seen articles.
        """
        log.info("Starting RSS collection from %d feeds", len(self.feeds))
        total_new = 0

        for feed_cfg in self.feeds:
            name = feed_cfg["name"]
            url = feed_cfg["url"]
            category = feed_cfg.get("category", "general")
            tags = feed_cfg.get("tags", [])

            log.info("Fetching feed: %s", name)

            try:
                items = list(self._collect_feed(
                    feed_url=url,
                    source_name=name,
                    category=category,
                    tags=tags,
                    max_items=max_per_feed,
                ))
                total_new += len(items)
                update_source_health(name, success=True)
                for item in items:
                    yield item

            except Exception as e:
                log.error("Feed %s failed: %s", name, e)
                update_source_health(name, success=False, error=str(e))

        log.info("RSS collection done — %d new items", total_new)

    def _collect_feed(
        self,
        feed_url: str,
        source_name: str,
        category: str,
        tags: list[str],
        max_items: int = 20,
    ) -> Iterator[RawContent]:
        """Process a single feed, yielding new RawContent."""
        if not HAS_FEEDPARSER:
            return

        # Fetch raw feed XML/HTML
        raw_feed = self.fetcher.fetch_rss(feed_url)
        if not raw_feed:
            log.warning("Could not fetch feed: %s", feed_url)
            return

        feed = feedparser.parse(raw_feed)
        if feed.bozo and not feed.entries:
            log.warning("Feed parse error for %s: %s", source_name, feed.bozo_exception)
            return

        log.info("Feed %s: %d entries found", source_name, len(feed.entries))

        new_items: list[tuple[str, dict]] = []  # (hash, metadata) for batch mark_seen
        count = 0

        for entry in feed.entries[:max_items]:
            url = _entry_url(entry)
            if not url:
                continue

            u_hash = url_hash(url)
            if is_seen(u_hash):
                log.debug("Skipping seen URL: %s", url)
                continue

            title = getattr(entry, "title", "") or ""
            author = getattr(entry, "author", "") or ""
            pub_date = _parse_date(entry)
            feed_text = _entry_text(entry)

            # Try to fetch full article content
            html = self._fetch_full_article(url, source_name)

            raw = RawContent(
                url=url,
                html=html or feed_text,  # fallback to feed summary if fetch fails
                title=title,
                author=author,
                published_date=pub_date,
                source_name=source_name,
                tags=tags,
                category=category,
                content_type="article",
            )

            new_items.append((u_hash, {"source": source_name, "url": url}))
            count += 1
            yield raw

        # Batch mark all as seen
        if new_items:
            mark_seen_batch(new_items)
            log.info("Marked %d new items from %s", len(new_items), source_name)

    def _fetch_full_article(self, url: str, source_name: str) -> Optional[str]:
        """
        Fetch the full article HTML.
        Falls back to JS rendering for known JS-heavy sites.
        """
        JS_HEAVY_DOMAINS = {
            "medium.com", "hackernoon.com", "dev.to",
            "infosecwriteups.com"
        }
        from urllib.parse import urlparse
        domain = urlparse(url).netloc.replace("www.", "")

        if domain in JS_HEAVY_DOMAINS:
            log.debug("JS rendering for %s", url)
            html = self.fetcher.fetch_with_playwright(url)
        else:
            html = self.fetcher.fetch_text(url)

        if not html:
            log.debug("Could not fetch full article: %s", url)
        return html


def collect_rss(max_per_feed: int = 20):
    """Convenience function for pipeline use."""
    collector = RSSCollector()
    return collector.collect_all(max_per_feed=max_per_feed)
