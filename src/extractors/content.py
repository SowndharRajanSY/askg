"""
ASKG Content Extractor
────────────────────────
Converts raw HTML / text into clean, normalized content ready for LLM processing.
Uses multiple extraction backends with fallback for maximum coverage.
"""

import re
import hashlib
import unicodedata
from typing import Optional
from urllib.parse import urlparse
from datetime import datetime

from src.utils.helpers import get_logger, content_hash, url_hash

log = get_logger("askg.extractors")


# Try importing each extractor library (graceful fallback if not installed)
try:
    import trafilatura
    HAS_TRAFILATURA = True
except ImportError:
    HAS_TRAFILATURA = False
    log.warning("trafilatura not installed — will use fallback extractor")

try:
    from readability import Document
    HAS_READABILITY = True
except ImportError:
    HAS_READABILITY = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False
    log.warning("beautifulsoup4 not installed")

try:
    import html2text
    HAS_HTML2TEXT = True
except ImportError:
    HAS_HTML2TEXT = False


class RawContent:
    """Normalized representation of raw fetched content."""

    def __init__(
        self,
        url: str,
        html: str = "",
        title: str = "",
        author: str = "",
        published_date: str = "",
        source_name: str = "",
        tags: list[str] = None,
        category: str = "",
        content_type: str = "article",
    ):
        self.url = url
        self.html = html
        self.title = title
        self.author = author
        self.published_date = published_date
        self.source_name = source_name
        self.tags = tags or []
        self.category = category
        self.content_type = content_type
        self.url_hash = url_hash(url)


class CleanContent:
    """Fully extracted, cleaned content ready for LLM."""

    def __init__(
        self,
        url: str,
        url_hash: str,
        title: str,
        clean_text: str,
        summary: str,
        author: str,
        published_date: str,
        source_name: str,
        tags: list[str],
        category: str,
        content_type: str,
        word_count: int,
        content_hash_val: str,
        extraction_method: str,
    ):
        self.url = url
        self.url_hash = url_hash
        self.title = title
        self.clean_text = clean_text
        self.summary = summary  # first ~500 chars
        self.author = author
        self.published_date = published_date
        self.source_name = source_name
        self.tags = tags
        self.category = category
        self.content_type = content_type
        self.word_count = word_count
        self.content_hash = content_hash_val
        self.extraction_method = extraction_method

    def to_dict(self) -> dict:
        return self.__dict__

    def is_valid(self) -> bool:
        """Check if extracted content is meaningful."""
        return (
            len(self.clean_text) >= 200   # At least 200 chars of content
            and self.word_count >= 30     # At least 30 words
            and len(self.title) >= 5      # Has a real title
        )


class ContentExtractor:
    """
    Multi-strategy content extractor.
    Tries methods in order of quality, falls back gracefully.
    """

    # Security-specific noise patterns to clean
    _NOISE_PATTERNS = [
        r'Subscribe to our newsletter.*?(?=\n\n|\Z)',
        r'Share this article.*?(?=\n\n|\Z)',
        r'Follow us on.*?(?=\n\n|\Z)',
        r'Related [Pp]osts?:.*?(?=\n\n|\Z)',
        r'Tags?:[\s\S]{0,200}(?=\n\n|\Z)',
        r'Posted in.*?(?=\n|\Z)',
        r'Leave a (Reply|Comment).*?(?=\n\n|\Z)',
        r'This site uses Akismet.*?(?=\n\n|\Z)',
        r'Copyright ©.*?(?=\n|\Z)',
        r'\[.*?advertisement.*?\]',
        r'ADVERTISEMENT',
        r'Ad Disclosure.*?(?=\n|\Z)',
    ]
    _NOISE_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _NOISE_PATTERNS]

    def extract(self, raw: RawContent) -> Optional[CleanContent]:
        """
        Main extraction pipeline. Tries multiple strategies.
        Returns CleanContent or None if extraction fails.
        """
        if not raw.html and not raw.url:
            return None

        clean_text, method = self._extract_text(raw.html, raw.url)

        if not clean_text or len(clean_text) < 100:
            log.warning("Extraction too short for %s (method=%s)", raw.url, method)
            return None

        clean_text = self._post_process(clean_text)
        title = raw.title or self._extract_title_from_html(raw.html)
        word_count = len(clean_text.split())
        c_hash = content_hash(clean_text)
        summary = self._make_summary(clean_text)

        return CleanContent(
            url=raw.url,
            url_hash=raw.url_hash,
            title=self._clean_title(title),
            clean_text=clean_text,
            summary=summary,
            author=raw.author or "",
            published_date=raw.published_date or "",
            source_name=raw.source_name,
            tags=raw.tags,
            category=raw.category,
            content_type=raw.content_type,
            word_count=word_count,
            content_hash_val=c_hash,
            extraction_method=method,
        )

    def _extract_text(self, html: str, url: str) -> tuple[str, str]:
        """Try multiple extraction methods, return (text, method_name)."""

        # Strategy 1: Trafilatura (best for articles)
        if HAS_TRAFILATURA and html:
            try:
                text = trafilatura.extract(
                    html,
                    url=url,
                    include_comments=False,
                    include_tables=True,
                    no_fallback=False,
                    favor_precision=False,
                    favor_recall=True,         # get more content
                    include_formatting=False,
                )
                if text and len(text) >= 200:
                    return text, "trafilatura"
            except Exception as e:
                log.debug("Trafilatura failed: %s", e)

        # Strategy 2: Readability + BeautifulSoup
        if HAS_READABILITY and HAS_BS4 and html:
            try:
                doc = Document(html)
                readable_html = doc.summary()
                soup = BeautifulSoup(readable_html, "html.parser")
                text = soup.get_text(separator="\n", strip=True)
                text = self._clean_whitespace(text)
                if text and len(text) >= 200:
                    return text, "readability+bs4"
            except Exception as e:
                log.debug("Readability failed: %s", e)

        # Strategy 3: html2text (markdown-preserving)
        if HAS_HTML2TEXT and html:
            try:
                h = html2text.HTML2Text()
                h.ignore_links = False
                h.ignore_images = True
                h.body_width = 0  # no line wrap
                h.ignore_emphasis = False
                text = h.handle(html)
                text = self._clean_whitespace(text)
                if text and len(text) >= 200:
                    return text, "html2text"
            except Exception as e:
                log.debug("html2text failed: %s", e)

        # Strategy 4: Raw BeautifulSoup
        if HAS_BS4 and html:
            try:
                soup = BeautifulSoup(html, "html.parser")
                # Remove script, style, nav, footer, aside
                for tag in soup(["script", "style", "nav", "footer", "aside",
                                  "header", "noscript", "iframe", "form"]):
                    tag.decompose()
                # Try to find main content areas
                main = (
                    soup.find("article") or
                    soup.find("main") or
                    soup.find(id=re.compile(r'content|post|article|body', re.I)) or
                    soup.find(class_=re.compile(r'content|post|article|entry|body', re.I)) or
                    soup.body
                )
                if main:
                    text = main.get_text(separator="\n", strip=True)
                    text = self._clean_whitespace(text)
                    if text and len(text) >= 200:
                        return text, "beautifulsoup"
            except Exception as e:
                log.debug("BeautifulSoup fallback failed: %s", e)

        # Strategy 5: Absolute last resort — strip all tags with regex
        if html:
            text = re.sub(r'<[^>]+>', ' ', html)
            text = self._clean_whitespace(text)
            if text and len(text) >= 100:
                return text, "regex_strip"

        return "", "failed"

    def _post_process(self, text: str) -> str:
        """Clean up extracted text."""
        # Remove noise patterns
        for pattern in self._NOISE_RE:
            text = pattern.sub("", text)

        # Normalize unicode
        text = unicodedata.normalize("NFKC", text)

        # Fix encoding artifacts
        text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2013", "-").replace("\u2014", "--").replace("\u00a0", " ")

        return self._clean_whitespace(text)

    def _clean_whitespace(self, text: str) -> str:
        # Collapse multiple blank lines to max 2
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Remove lines that are just whitespace
        lines = [ln for ln in text.split('\n') if ln.strip()]
        text = '\n'.join(lines)
        return text.strip()

    def _extract_title_from_html(self, html: str) -> str:
        if not html:
            return ""
        if HAS_BS4:
            try:
                soup = BeautifulSoup(html, "html.parser")
                # Try h1 first, then title tag
                h1 = soup.find("h1")
                if h1:
                    return h1.get_text(strip=True)
                title = soup.find("title")
                if title:
                    return title.get_text(strip=True)
            except Exception:
                pass
        # Regex fallback
        match = re.search(r'<title[^>]*>(.*?)</title>', html, re.IGNORECASE | re.DOTALL)
        if match:
            return re.sub(r'<[^>]+>', '', match.group(1)).strip()
        return ""

    def _clean_title(self, title: str) -> str:
        if not title:
            return "Untitled"
        # Remove site suffix (e.g., "Article Title | Blog Name")
        for sep in [' | ', ' – ', ' - ', ' :: ', ' » ']:
            if sep in title:
                title = title.split(sep)[0]
        return title.strip()

    def _make_summary(self, text: str, max_chars: int = 600) -> str:
        """Extract first meaningful paragraph as summary."""
        paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
        if paragraphs:
            summary = paragraphs[0]
            if len(summary) > max_chars:
                summary = summary[:max_chars] + "…"
            return summary
        return text[:max_chars] + ("…" if len(text) > max_chars else "")


# ── Extractor for specific content types ──────────────────────────────────────

class PasteExtractor:
    """Extract code and commands from paste-like content."""

    CODE_BLOCK_RE = re.compile(r'```[\w]*\n(.*?)```', re.DOTALL)
    COMMAND_RE = re.compile(r'(?:^|\n)\s*[$#>]\s+(.+)', re.MULTILINE)

    def extract_code_blocks(self, text: str) -> list[dict]:
        blocks = []
        for match in self.CODE_BLOCK_RE.finditer(text):
            code = match.group(1).strip()
            if code:
                blocks.append({"type": "code_block", "content": code})
        return blocks

    def extract_commands(self, text: str) -> list[str]:
        commands = []
        for match in self.COMMAND_RE.finditer(text):
            cmd = match.group(1).strip()
            if len(cmd) > 3 and not cmd.startswith("#"):
                commands.append(cmd)
        return commands


class CVEExtractor:
    """Extract CVE IDs and related info from text."""

    CVE_RE = re.compile(r'CVE-\d{4}-\d{4,7}', re.IGNORECASE)
    CVSS_RE = re.compile(r'CVSS[v\s]*(?:score[:\s]*)?(\d+\.?\d*)', re.IGNORECASE)
    SEVERITY_RE = re.compile(
        r'\b(critical|high|medium|low)\s+(?:severity|vulnerability|vuln|risk)',
        re.IGNORECASE
    )

    def extract_cves(self, text: str) -> list[str]:
        return list(set(self.CVE_RE.findall(text.upper())))

    def extract_severity(self, text: str) -> Optional[str]:
        match = self.SEVERITY_RE.search(text)
        if match:
            return match.group(1).lower()
        return None

    def extract_cvss_score(self, text: str) -> Optional[float]:
        match = self.CVSS_RE.search(text)
        if match:
            try:
                score = float(match.group(1))
                if 0.0 <= score <= 10.0:
                    return score
            except ValueError:
                pass
        return None


# Singleton instances
_extractor = ContentExtractor()
_cve_extractor = CVEExtractor()
_paste_extractor = PasteExtractor()

def extract_content(raw: RawContent) -> Optional[CleanContent]:
    return _extractor.extract(raw)

def extract_cves(text: str) -> list[str]:
    return _cve_extractor.extract_cves(text)

def extract_commands(text: str) -> list[str]:
    return _paste_extractor.extract_commands(text)
