"""
ASKG Multi-Source Collectors
──────────────────────────────
Collectors for:
- HackerOne Hacktivity (public bug reports)
- Reddit (security subreddits)
- NVD/CVE feed
- ArXiv security papers
- YouTube channel RSS feeds
"""

import time
import json
from typing import Optional, Iterator
from datetime import datetime, timezone, timedelta

from src.utils.helpers import (
    get_logger, load_config, get_env, is_seen,
    mark_seen_batch, update_source_health, url_hash, get_env_list
)
from src.utils.fetcher import get_fetcher
from src.extractors.content import RawContent

log = get_logger("askg.collectors.multi")


# ──────────────────────────────────────────────────────────────────────────────
# HackerOne Collector
# ──────────────────────────────────────────────────────────────────────────────

class HackerOneCollector:
    """Collects public disclosed reports from HackerOne Hacktivity."""

    GRAPHQL_QUERY = """
    query HacktivityPageQuery($cursor: String) {
      hacktivity_items(
        first: 25
        after: $cursor
        order_by: {field: popular, direction: DESC}
        where: {disclosed: {_eq: true}}
      ) {
        pageInfo { hasNextPage endCursor }
        edges {
          node {
            ... on HacktivityItem {
              id
              report {
                title
                url
                severity_rating
                created_at
                disclosed_at
                vulnerability_information
                weakness { name external_id }
                severity { rating score }
                reporter { username }
                team { name handle }
              }
            }
          }
        }
      }
    }
    """

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.h1_cfg = cfg.get("hackerone", {})
        self.fetcher = get_fetcher()
        self.fetch_limit = self.h1_cfg.get("fetch_limit", 50)

    def collect(self) -> Iterator[RawContent]:
        if not self.h1_cfg.get("enabled", False):
            return

        log.info("Collecting HackerOne Hacktivity")
        cursor = None
        collected = 0
        new_items = []

        while collected < self.fetch_limit:
            variables = {"cursor": cursor} if cursor else {}
            resp = self.fetcher.fetch(
                "https://hackerone.com/graphql",
                method="POST",
                headers={"Content-Type": "application/json"},
                json_body={"query": self.GRAPHQL_QUERY, "variables": variables}
            )
            if not resp or resp.status_code != 200:
                log.warning("HackerOne GraphQL request failed")
                break

            try:
                data = resp.json()
            except Exception:
                break

            hacktivity = data.get("data", {}).get("hacktivity_items", {})
            edges = hacktivity.get("edges", [])

            for edge in edges:
                node = edge.get("node", {})
                report = node.get("report", {})
                if not report:
                    continue

                url = report.get("url", "")
                if not url or not url.startswith("http"):
                    url = f"https://hackerone.com/reports/{node.get('id', '')}"

                u_hash = url_hash(url)
                if is_seen(u_hash):
                    continue

                weakness = report.get("weakness") or {}
                severity = report.get("severity") or {}
                team = report.get("team") or {}
                vuln_info = report.get("vulnerability_information", "") or ""

                content = f"""Bug Bounty Report: {report.get('title', '')}
Platform: HackerOne
Program: {team.get('name', '')} (@{team.get('handle', '')})
Severity: {severity.get('rating', 'N/A')} (CVSS: {severity.get('score', 'N/A')})
Weakness: {weakness.get('name', 'N/A')} ({weakness.get('external_id', '')})
Reporter: {report.get('reporter', {}).get('username', 'anonymous')}
Disclosed: {report.get('disclosed_at', '')}

Vulnerability Details:
{vuln_info[:5000]}
"""
                raw = RawContent(
                    url=url,
                    html=content,
                    title=f"[H1] {report.get('title', 'Untitled Report')}",
                    author=report.get("reporter", {}).get("username", ""),
                    published_date=report.get("disclosed_at", ""),
                    source_name="HackerOne",
                    tags=["bug-bounty", "hackerone", "writeup",
                          weakness.get("name", "").lower().replace(" ", "-")],
                    category="bugbounty",
                    content_type="writeup",
                )
                new_items.append((u_hash, {"url": url}))
                collected += 1
                yield raw

            page_info = hacktivity.get("pageInfo", {})
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
            time.sleep(1.5)

        if new_items:
            mark_seen_batch(new_items)
        update_source_health("HackerOne", success=True)
        log.info("HackerOne collected %d items", collected)


# ──────────────────────────────────────────────────────────────────────────────
# Reddit Collector
# ──────────────────────────────────────────────────────────────────────────────

class RedditCollector:
    """Collects from security subreddits using public JSON API."""

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.reddit_cfg = cfg.get("reddit", {})
        self.fetcher = get_fetcher()
        self.subreddits = self.reddit_cfg.get("subreddits", [])
        self.min_score = self.reddit_cfg.get("min_score", 10)
        self.fetch_limit = self.reddit_cfg.get("fetch_limit", 25)

    def collect(self) -> Iterator[RawContent]:
        if not self.reddit_cfg.get("enabled", True):
            return

        log.info("Collecting Reddit from %d subreddits", len(self.subreddits))

        for sub_cfg in self.subreddits:
            sub = sub_cfg["name"]
            category = sub_cfg.get("category", "community")
            log.info("Reddit r/%s", sub)

            try:
                yield from self._collect_subreddit(sub, category)
                update_source_health(f"Reddit/{sub}", success=True)
            except Exception as e:
                log.warning("Reddit r/%s failed: %s", sub, e)
                update_source_health(f"Reddit/{sub}", success=False, error=str(e))

    def _collect_subreddit(self, subreddit: str, category: str) -> Iterator[RawContent]:
        url = f"https://www.reddit.com/r/{subreddit}/hot.json"
        headers = {"User-Agent": "ASKG/1.0 (security knowledge collector)"}
        resp = self.fetcher.fetch(url, headers=headers, params={"limit": self.fetch_limit})

        if not resp or resp.status_code != 200:
            log.warning("Could not fetch r/%s", subreddit)
            return

        try:
            data = resp.json()
        except Exception:
            return

        posts = data.get("data", {}).get("children", [])
        new_items = []

        for post_wrapper in posts:
            post = post_wrapper.get("data", {})
            score = post.get("score", 0)
            if score < self.min_score:
                continue

            is_self = post.get("is_self", False)
            post_url = post.get("url", "")
            reddit_url = f"https://www.reddit.com{post.get('permalink', '')}"
            title = post.get("title", "")

            # Use the linked URL for external articles, reddit URL for self-posts
            content_url = reddit_url if is_self else post_url

            u_hash = url_hash(content_url)
            if is_seen(u_hash):
                continue

            selftext = post.get("selftext", "") or ""

            # For external links, try to fetch the article
            external_html = ""
            if not is_self and post_url.startswith("http") and "reddit.com" not in post_url:
                external_html = self.fetcher.fetch_text(post_url) or ""

            content = f"""Reddit Post (r/{subreddit}):
Title: {title}
Score: {score} | Comments: {post.get('num_comments', 0)}
Author: u/{post.get('author', '[deleted]')}
Posted: {datetime.fromtimestamp(post.get('created_utc', 0), tz=timezone.utc).isoformat()}
Link: {post_url}

{selftext}

{f'[Full Article Content:]' if external_html else ''}
{external_html[:3000] if external_html else ''}
"""
            raw = RawContent(
                url=content_url,
                html=content,
                title=f"[Reddit r/{subreddit}] {title}",
                author=post.get("author", ""),
                published_date=datetime.fromtimestamp(
                    post.get("created_utc", 0), tz=timezone.utc
                ).isoformat(),
                source_name=f"Reddit/r/{subreddit}",
                tags=["reddit", subreddit, category],
                category=category,
                content_type="community-post",
            )
            new_items.append((u_hash, {"url": content_url}))
            yield raw
            time.sleep(0.5)

        if new_items:
            mark_seen_batch(new_items)


# ──────────────────────────────────────────────────────────────────────────────
# NVD / CVE Collector
# ──────────────────────────────────────────────────────────────────────────────

class NVDCollector:
    """Collects recent CVEs from NIST NVD API v2."""

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.nvd_cfg = cfg.get("nvd", {})
        self.api_key = get_env("NVD_API_KEY")  # Optional
        self.fetcher = get_fetcher()

    def collect(self, days_back: int = None) -> Iterator[RawContent]:
        if not self.nvd_cfg.get("enabled", True):
            return

        days_back = days_back or self.nvd_cfg.get("days_back", 3)
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=days_back)
        start_str = start.strftime("%Y-%m-%dT%H:%M:%S.000")
        end_str = now.strftime("%Y-%m-%dT%H:%M:%S.000")

        log.info("Collecting NVD CVEs from last %d days", days_back)

        headers = {}
        if self.api_key:
            headers["apiKey"] = self.api_key

        params = {
            "pubStartDate": start_str,
            "pubEndDate": end_str,
            "resultsPerPage": 100,
        }

        resp = self.fetcher.fetch(
            self.nvd_cfg.get("api_url", "https://services.nvd.nist.gov/rest/json/cves/2.0"),
            headers=headers,
            params=params,
        )

        if not resp or resp.status_code != 200:
            log.warning("NVD API failed: %s", resp.status_code if resp else "no response")
            update_source_health("NVD", success=False, error="API request failed")
            return

        try:
            data = resp.json()
        except Exception:
            return

        vulnerabilities = data.get("vulnerabilities", [])
        log.info("NVD returned %d CVEs", len(vulnerabilities))
        new_items = []

        for vuln in vulnerabilities:
            cve = vuln.get("cve", {})
            cve_id = cve.get("id", "")
            url = f"https://nvd.nist.gov/vuln/detail/{cve_id}"
            u_hash = url_hash(url)
            if is_seen(u_hash):
                continue

            # Extract description
            descs = cve.get("descriptions", [])
            description = next((d["value"] for d in descs if d["lang"] == "en"), "")

            # Extract CVSS
            metrics = cve.get("metrics", {})
            cvss_v3 = metrics.get("cvssMetricV31", [{}])[0] if metrics.get("cvssMetricV31") else {}
            cvss_data = cvss_v3.get("cvssData", {})
            base_score = cvss_data.get("baseScore", "N/A")
            severity = cvss_data.get("baseSeverity", "N/A")
            vector_string = cvss_data.get("vectorString", "")

            # References
            refs = [r["url"] for r in cve.get("references", [])]
            refs_text = "\n".join(refs[:10])

            content = f"""CVE Advisory: {cve_id}
Severity: {severity} (CVSS: {base_score})
Vector: {vector_string}
Published: {cve.get('published', '')}
Modified: {cve.get('lastModified', '')}

Description:
{description}

References:
{refs_text}
"""
            raw = RawContent(
                url=url,
                html=content,
                title=f"[CVE] {cve_id} — {description[:80]}",
                published_date=cve.get("published", ""),
                source_name="NVD",
                tags=["cve", "advisory", "vulnerability", severity.lower()],
                category="vulnerability",
                content_type="advisory",
            )
            new_items.append((u_hash, {"url": url}))
            yield raw

        if new_items:
            mark_seen_batch(new_items)
        update_source_health("NVD", success=True)


# ──────────────────────────────────────────────────────────────────────────────
# ArXiv Security Papers Collector
# ──────────────────────────────────────────────────────────────────────────────

class ArXivCollector:
    """Collects security research papers from ArXiv."""

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.arxiv_cfg = cfg.get("arxiv", {})
        self.fetcher = get_fetcher()

    def collect(self) -> Iterator[RawContent]:
        if not self.arxiv_cfg.get("enabled", True):
            return

        categories = self.arxiv_cfg.get("categories", ["cs.CR"])
        max_results = self.arxiv_cfg.get("max_results", 30)
        days_back = self.arxiv_cfg.get("days_back", 7)
        cat_query = "+OR+".join(f"cat:{c}" for c in categories)

        log.info("Collecting ArXiv papers for categories: %s", categories)

        params = {
            "search_query": cat_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = self.fetcher.fetch(
            "https://export.arxiv.org/api/query",
            params=params
        )
        if not resp or resp.status_code != 200:
            log.warning("ArXiv API failed")
            return

        try:
            import feedparser
            feed = feedparser.parse(resp.text)
        except ImportError:
            log.error("feedparser needed for ArXiv")
            return

        new_items = []
        for entry in feed.entries[:max_results]:
            url = entry.get("id", "")
            if not url:
                continue

            u_hash = url_hash(url)
            if is_seen(u_hash):
                continue

            authors = ", ".join(a.get("name", "") for a in entry.get("authors", []))
            summary = entry.get("summary", "")
            categories_list = [tag.get("term", "") for tag in entry.get("tags", [])]

            content = f"""Research Paper: {entry.get('title', '')}
Authors: {authors}
Categories: {', '.join(categories_list)}
Published: {entry.get('published', '')}
ArXiv URL: {url}

Abstract:
{summary}
"""
            raw = RawContent(
                url=url,
                html=content,
                title=f"[ArXiv] {entry.get('title', 'Untitled')}",
                author=authors,
                published_date=entry.get("published", ""),
                source_name="ArXiv",
                tags=["research", "paper", "academic"] + categories_list,
                category="research",
                content_type="research-paper",
            )
            new_items.append((u_hash, {"url": url}))
            yield raw

        if new_items:
            mark_seen_batch(new_items)
        update_source_health("ArXiv", success=True)


# ──────────────────────────────────────────────────────────────────────────────
# YouTube RSS Collector (no API key needed)
# ──────────────────────────────────────────────────────────────────────────────

class YouTubeCollector:
    """Collects YouTube video info via channel RSS. No API key needed."""

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.yt_cfg = cfg.get("youtube", {})
        self.fetcher = get_fetcher()
        self.channels = self.yt_cfg.get("channels", [])
        self.max_age_days = self.yt_cfg.get("max_age_days", 30)

    def collect(self) -> Iterator[RawContent]:
        if not self.yt_cfg.get("enabled", True):
            return

        template = self.yt_cfg.get(
            "channel_rss_template",
            "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
        )
        log.info("Collecting YouTube from %d channels", len(self.channels))
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.max_age_days)

        try:
            import feedparser
        except ImportError:
            log.error("feedparser needed for YouTube RSS")
            return

        for ch in self.channels:
            ch_id = ch["channel_id"]
            ch_name = ch["name"]
            tags = ch.get("tags", ["youtube", "video"])
            feed_url = template.format(channel_id=ch_id)

            log.info("YouTube channel: %s", ch_name)
            raw_feed = self.fetcher.fetch_rss(feed_url)
            if not raw_feed:
                update_source_health(f"YouTube/{ch_name}", success=False, error="RSS fetch failed")
                continue

            feed = feedparser.parse(raw_feed)
            new_items = []

            for entry in feed.entries[:10]:  # Max 10 per channel per run
                url = getattr(entry, "link", "")
                if not url:
                    continue

                # Parse publish date and filter by age
                pub_date = ""
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    pub_dt = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                    pub_date = pub_dt.isoformat()
                    if pub_dt < cutoff:
                        continue  # Too old

                u_hash = url_hash(url)
                if is_seen(u_hash):
                    continue

                title = getattr(entry, "title", "")
                description = getattr(entry, "summary", "") or ""

                content = f"""YouTube Video: {title}
Channel: {ch_name}
URL: {url}
Published: {pub_date}

Description:
{description}

[Transcript will be extracted in weekly deep scan if enabled]
"""
                raw = RawContent(
                    url=url,
                    html=content,
                    title=f"[YouTube/{ch_name}] {title}",
                    published_date=pub_date,
                    source_name=f"YouTube/{ch_name}",
                    tags=tags + ["youtube", "video"],
                    category="video",
                    content_type="video",
                )
                new_items.append((u_hash, {"url": url}))
                yield raw

            if new_items:
                mark_seen_batch(new_items)
            update_source_health(f"YouTube/{ch_name}", success=True)
            time.sleep(1)


# ──────────────────────────────────────────────────────────────────────────────
# Convenience functions
# ──────────────────────────────────────────────────────────────────────────────

def collect_hackerone() -> Iterator[RawContent]:
    return HackerOneCollector().collect()

def collect_reddit() -> Iterator[RawContent]:
    return RedditCollector().collect()

def collect_nvd() -> Iterator[RawContent]:
    return NVDCollector().collect()

def collect_arxiv() -> Iterator[RawContent]:
    return ArXivCollector().collect()

def collect_youtube() -> Iterator[RawContent]:
    return YouTubeCollector().collect()
