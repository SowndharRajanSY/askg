"""
Tests for ASKG content extraction.
Run with: pytest tests/test_extractors.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.extractors.content import (
    RawContent, ContentExtractor, CVEExtractor, PasteExtractor,
)


SAMPLE_HTML = """
<html>
<head><title>Critical SSRF Vulnerability in Cloud Metadata Service | SecBlog</title></head>
<body>
<nav>Home | About | Contact</nav>
<article>
<h1>Critical SSRF Vulnerability in Cloud Metadata Service</h1>
<p>Researchers discovered a Server-Side Request Forgery (SSRF) vulnerability
that allows attackers to access internal cloud metadata endpoints. The
vulnerability, tracked as CVE-2024-12345, has a CVSS score of 9.1 and is
rated critical severity.</p>
<p>To exploit this, an attacker can send a request like:</p>
<pre>curl -X GET http://169.254.169.254/latest/meta-data/iam/security-credentials/</pre>
<p>This was tested using Burp Suite and confirmed across multiple cloud providers.</p>
</article>
<footer>Copyright 2026 SecBlog. All rights reserved.</footer>
</body>
</html>
"""


class TestContentExtractor:
    def setup_method(self):
        self.extractor = ContentExtractor()

    def test_extract_basic_html(self):
        raw = RawContent(
            url="https://example.com/ssrf-vuln",
            html=SAMPLE_HTML,
            title="",
            source_name="SecBlog",
            category="web",
        )
        result = self.extractor.extract(raw)
        assert result is not None
        assert "SSRF" in result.clean_text
        assert result.word_count > 20

    def test_extract_returns_none_for_empty_html(self):
        raw = RawContent(url="https://example.com/empty", html="")
        result = self.extractor.extract(raw)
        assert result is None

    def test_title_cleaning_removes_site_suffix(self):
        title = self.extractor._clean_title("Article Title | SecBlog")
        assert title == "Article Title"

    def test_is_valid_rejects_short_content(self):
        raw = RawContent(
            url="https://example.com/short",
            html="<html><body><p>Too short.</p></body></html>",
            title="Short",
        )
        result = self.extractor.extract(raw)
        # Either None or invalid due to length
        if result is not None:
            assert not result.is_valid()

    def test_noise_removal(self):
        text = "Real content here.\n\nSubscribe to our newsletter for updates!"
        cleaned = self.extractor._post_process(text)
        assert "Real content here" in cleaned


class TestCVEExtractor:
    def setup_method(self):
        self.extractor = CVEExtractor()

    def test_extract_single_cve(self):
        text = "This vulnerability is tracked as CVE-2024-12345."
        cves = self.extractor.extract_cves(text)
        assert "CVE-2024-12345" in cves

    def test_extract_multiple_cves(self):
        text = "Affects CVE-2024-1111 and CVE-2023-22222 both critical."
        cves = self.extractor.extract_cves(text)
        assert len(cves) == 2

    def test_no_cve_found(self):
        text = "This text has no vulnerability identifiers."
        cves = self.extractor.extract_cves(text)
        assert cves == []

    def test_extract_severity(self):
        text = "This is rated as critical severity vulnerability."
        severity = self.extractor.extract_severity(text)
        assert severity == "critical"

    def test_extract_cvss_score(self):
        text = "CVSS score: 9.1 indicates critical impact."
        score = self.extractor.extract_cvss_score(text)
        assert score == 9.1

    def test_cvss_score_out_of_range_rejected(self):
        text = "CVSS score: 15.0 is invalid."
        score = self.extractor.extract_cvss_score(text)
        assert score is None


class TestPasteExtractor:
    def setup_method(self):
        self.extractor = PasteExtractor()

    def test_extract_code_blocks(self):
        text = """
Here's how to exploit it:

```bash
nmap -sV -p- target.com
```

That's the basic scan.
"""
        blocks = self.extractor.extract_code_blocks(text)
        assert len(blocks) == 1
        assert "nmap" in blocks[0]["content"]

    def test_extract_commands(self):
        text = """
Run this:
$ nmap -sV target.com
# sqlmap -u http://target.com --dbs
"""
        commands = self.extractor.extract_commands(text)
        assert any("nmap" in c for c in commands)
        assert any("sqlmap" in c for c in commands)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
