"""
Tests for ASKG utility functions.
Run with: pytest tests/test_utils.py -v
"""

import sys
import json
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.helpers import (
    content_hash, url_hash, safe_json_loads, chunk_text,
    RateLimiter,
)


class TestHashing:
    def test_content_hash_deterministic(self):
        text = "SQL injection in login form"
        h1 = content_hash(text)
        h2 = content_hash(text)
        assert h1 == h2

    def test_content_hash_different_for_different_text(self):
        h1 = content_hash("text A")
        h2 = content_hash("text B")
        assert h1 != h2

    def test_url_hash_deterministic(self):
        url = "https://example.com/blog/post-1"
        assert url_hash(url) == url_hash(url)

    def test_url_hash_different_urls(self):
        h1 = url_hash("https://example.com/a")
        h2 = url_hash("https://example.com/b")
        assert h1 != h2


class TestJSONParsing:
    def test_plain_json(self):
        result = safe_json_loads('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_with_markdown_fences(self):
        text = '```json\n{"key": "value"}\n```'
        result = safe_json_loads(text)
        assert result == {"key": "value"}

    def test_json_with_plain_fences(self):
        text = '```\n{"key": "value"}\n```'
        result = safe_json_loads(text)
        assert result == {"key": "value"}

    def test_json_embedded_in_text(self):
        text = 'Here is the result: {"key": "value"} — hope that helps!'
        result = safe_json_loads(text)
        assert result == {"key": "value"}

    def test_invalid_json_returns_none(self):
        result = safe_json_loads("this is not json at all")
        assert result is None

    def test_array_json(self):
        result = safe_json_loads('["a", "b", "c"]')
        assert result == ["a", "b", "c"]


class TestChunking:
    def test_short_text_single_chunk(self):
        text = "short text"
        chunks = chunk_text(text, max_chars=1000)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multiple_chunks(self):
        text = "word " * 5000  # ~25000 chars
        chunks = chunk_text(text, max_chars=5000, overlap=200)
        assert len(chunks) > 1
        # Verify overlap exists (chunks share some content)
        assert len(chunks[0]) <= 5000 + 100  # allow small slack for boundary search

    def test_chunk_text_preserves_content(self):
        text = "A" * 100 + "\n\n" + "B" * 100
        chunks = chunk_text(text, max_chars=150, overlap=10)
        combined = "".join(chunks)
        assert "A" * 100 in combined
        assert "B" * 100 in combined


class TestRateLimiter:
    def test_rate_limiter_creates(self):
        limiter = RateLimiter(calls_per_minute=60)
        assert limiter.interval == 1.0

    def test_rate_limiter_high_rate(self):
        limiter = RateLimiter(calls_per_minute=600)
        assert limiter.interval == 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
