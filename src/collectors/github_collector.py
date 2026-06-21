"""
ASKG GitHub Collector
─────────────────────
- Trending security repositories (by topic)
- GitHub Security Advisories (GHSA)
- New releases from watched organizations
- README and description extraction
"""

import time
from typing import Optional, Iterator

from src.utils.helpers import (
    get_logger, load_config, get_env, is_seen,
    mark_seen_batch, update_source_health, url_hash
)
from src.utils.fetcher import get_fetcher
from src.extractors.content import RawContent

log = get_logger("askg.collectors.github")

GITHUB_API = "https://api.github.com"


class GitHubCollector:

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.gh_cfg = cfg.get("github", {})
        self.token = get_env("GITHUB_TOKEN")  # Auto-set in Actions
        self.fetcher = get_fetcher()

    def _headers(self) -> dict:
        h = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "ASKG-SecurityKnowledgeGraph/1.0",
        }
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _api_get(self, endpoint: str, params: dict = None) -> Optional[dict | list]:
        url = f"{GITHUB_API}{endpoint}"
        resp = self.fetcher.fetch(url, headers=self._headers(), params=params or {})
        if resp and resp.status_code == 200:
            return resp.json()
        if resp:
            log.warning("GitHub API %s: HTTP %d", endpoint, resp.status_code)
        return None

    def collect_trending_repos(self, max_per_topic: int = 10) -> Iterator[RawContent]:
        """Collect trending security repos by topic."""
        topics = self.gh_cfg.get("topics", [])
        log.info("Collecting GitHub trending: %d topics", len(topics))

        seen_repos: set[str] = set()
        new_items = []

        for topic in topics:
            log.info("GitHub topic: %s", topic)
            data = self._api_get(
                "/search/repositories",
                params={
                    "q": f"topic:{topic}",
                    "sort": "updated",
                    "order": "desc",
                    "per_page": max_per_topic
                }
            )
            if not data:
                continue

            for repo in data.get("items", []):
                repo_url = repo["html_url"]
                if repo_url in seen_repos:
                    continue
                seen_repos.add(repo_url)

                u_hash = url_hash(repo_url)
                if is_seen(u_hash):
                    continue

                # Build content from repo metadata + README
                readme_text = self._fetch_readme(repo["full_name"])
                description = repo.get("description") or ""
                topics_str = ", ".join(repo.get("topics", []))

                content = f"""Repository: {repo['full_name']}
Stars: {repo.get('stargazers_count', 0)}
Description: {description}
Topics: {topics_str}
Language: {repo.get('language', 'Unknown')}
Last Updated: {repo.get('updated_at', '')}
URL: {repo_url}

README:
{readme_text or 'No README available.'}
"""
                raw = RawContent(
                    url=repo_url,
                    html=content,
                    title=f"[GitHub] {repo['full_name']} — {description[:80]}",
                    author=repo.get("owner", {}).get("login", ""),
                    published_date=repo.get("pushed_at", ""),
                    source_name="GitHub",
                    tags=repo.get("topics", []) + ["github", "tool"],
                    category="tools",
                    content_type="tool-release",
                )
                new_items.append((u_hash, {"source": "GitHub", "url": repo_url}))
                yield raw

            time.sleep(1)  # GitHub API rate limit

        if new_items:
            mark_seen_batch(new_items)
        update_source_health("GitHub-Topics", success=True)

    def _fetch_readme(self, full_name: str) -> Optional[str]:
        """Fetch README content from a repo."""
        data = self._api_get(f"/repos/{full_name}/readme")
        if not data:
            return None
        import base64
        content = data.get("content", "")
        encoding = data.get("encoding", "base64")
        if encoding == "base64":
            try:
                return base64.b64decode(content).decode("utf-8", errors="replace")
            except Exception:
                pass
        return None

    def collect_advisories(self, days_back: int = 3) -> Iterator[RawContent]:
        """Collect GitHub Security Advisories (GHSA)."""
        log.info("Collecting GitHub Security Advisories")
        # GitHub uses GraphQL for advisories
        query = """
        query {
          securityAdvisories(first: 50, orderBy: {field: PUBLISHED_AT, direction: DESC}) {
            nodes {
              ghsaId
              summary
              description
              severity
              publishedAt
              references { url }
              vulnerabilities(first: 5) {
                nodes {
                  package { name ecosystem }
                  vulnerableVersionRange
                  firstPatchedVersion { identifier }
                }
              }
            }
          }
        }
        """
        headers = self._headers()
        headers["Content-Type"] = "application/json"
        resp = self.fetcher.fetch(
            "https://api.github.com/graphql",
            method="POST",
            headers=headers,
            json_body={"query": query}
        )
        if not resp or resp.status_code != 200:
            log.warning("GitHub Advisories GraphQL failed")
            return

        data = resp.json()
        advisories = data.get("data", {}).get("securityAdvisories", {}).get("nodes", [])
        log.info("Got %d advisories", len(advisories))

        new_items = []
        for adv in advisories:
            ghsa_id = adv.get("ghsaId", "")
            url = f"https://github.com/advisories/{ghsa_id}"
            u_hash = url_hash(url)
            if is_seen(u_hash):
                continue

            refs = [r["url"] for r in adv.get("references", [])]
            vulns = adv.get("vulnerabilities", {}).get("nodes", [])
            vuln_text = "\n".join(
                f"- {v['package']['name']} ({v['package']['ecosystem']}): "
                f"{v.get('vulnerableVersionRange', 'unknown range')}"
                for v in vulns
            )

            content = f"""Security Advisory: {ghsa_id}
Severity: {adv.get('severity', 'UNKNOWN')}
Published: {adv.get('publishedAt', '')}

Summary: {adv.get('summary', '')}

Description:
{adv.get('description', '')}

Affected Packages:
{vuln_text}

References:
{chr(10).join(refs)}
"""
            raw = RawContent(
                url=url,
                html=content,
                title=f"[GHSA] {ghsa_id}: {adv.get('summary', '')[:80]}",
                published_date=adv.get("publishedAt", ""),
                source_name="GitHub Advisories",
                tags=["advisory", "cve", "vulnerability", "github"],
                category="vulnerability",
                content_type="advisory",
            )
            new_items.append((u_hash, {"source": "GitHub-Advisory", "url": url}))
            yield raw

        if new_items:
            mark_seen_batch(new_items)
        update_source_health("GitHub-Advisories", success=True)

    def collect_watched_org_releases(self) -> Iterator[RawContent]:
        """Collect new releases from watched organizations."""
        orgs = self.gh_cfg.get("watched_orgs", [])
        log.info("Collecting releases from %d watched orgs", len(orgs))
        new_items = []

        for org in orgs:
            data = self._api_get(f"/orgs/{org}/repos", params={"type": "public", "per_page": 20})
            if not data:
                continue
            for repo in data:
                repo_name = repo["full_name"]
                releases_data = self._api_get(f"/repos/{repo_name}/releases", params={"per_page": 3})
                if not releases_data:
                    continue
                for release in releases_data:
                    release_url = release["html_url"]
                    u_hash = url_hash(release_url)
                    if is_seen(u_hash):
                        continue
                    content = f"""Tool Release: {repo_name}
Version: {release.get('tag_name', '')}
Published: {release.get('published_at', '')}
Author: {release.get('author', {}).get('login', '')}

Release Notes:
{release.get('body', 'No release notes.')}
"""
                    raw = RawContent(
                        url=release_url,
                        html=content,
                        title=f"[Release] {repo_name} {release.get('tag_name', '')}",
                        published_date=release.get("published_at", ""),
                        source_name=f"GitHub/{org}",
                        tags=["tool", "release", "github", org.lower()],
                        category="tools",
                        content_type="tool-release",
                    )
                    new_items.append((u_hash, {"url": release_url}))
                    yield raw
            time.sleep(0.5)

        if new_items:
            mark_seen_batch(new_items)
        update_source_health("GitHub-OrgReleases", success=True)


def collect_github() -> Iterator[RawContent]:
    """Collect all GitHub sources."""
    collector = GitHubCollector()
    yield from collector.collect_trending_repos()
    yield from collector.collect_advisories()
    yield from collector.collect_watched_org_releases()
