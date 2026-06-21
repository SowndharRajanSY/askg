"""
ASKG Knowledge Extractor
─────────────────────────
Uses LLM to extract structured knowledge from clean text:
- Entities: techniques, tools, CVEs, commands, concepts
- Triples: semantic relationships (knowledge graph edges)
- Summaries: dense structured summaries
- Uses chunking for long articles
- Merges and deduplicates across chunks
"""

from pathlib import Path
from typing import Optional
from collections import defaultdict

from src.utils.helpers import get_logger, load_config
from src.extractors.content import CleanContent, extract_cves, extract_commands
from src.llm.router import get_router

log = get_logger("askg.llm.extractor")

CONFIG_DIR = Path(__file__).parent.parent.parent / "config" / "prompts"


def _load_prompt(name: str) -> str:
    p = CONFIG_DIR / name
    if p.exists():
        return p.read_text()
    return ""


class KnowledgeExtractor:
    """
    Extracts structured knowledge from CleanContent using LLM.
    Handles chunking, merging, deduplication.
    """

    def __init__(self):
        self.router = get_router()
        self.entity_prompt = _load_prompt("extract_entities.txt")
        self.triple_prompt = _load_prompt("extract_triples.txt")
        self.summary_prompt = _load_prompt("summarize.txt")

    def extract(self, content: CleanContent) -> Optional[dict]:
        """
        Full extraction pipeline for one CleanContent item.
        Returns a structured knowledge dict or None on failure.
        """
        if not content.is_valid():
            log.warning("Skipping invalid content: %s", content.url)
            return None

        log.info("Extracting: %s (words: %d)", content.title[:60], content.word_count)

        # Step 1: Summarize
        summary_data = self._extract_summary(content)

        # Step 2: Extract entities (chunked for long articles)
        entity_data = self._extract_entities_chunked(content)

        # Step 3: Extract knowledge triples
        triple_data = self._extract_triples(content)

        # Step 4: Simple pattern-based extraction (regex, always works)
        pattern_data = self._extract_patterns(content)

        if not entity_data and not triple_data:
            log.warning("Both entity and triple extraction failed for %s", content.url)
            return None

        return self._merge_results(
            content=content,
            summary=summary_data,
            entities=entity_data,
            triples=triple_data,
            patterns=pattern_data,
        )

    def _extract_summary(self, content: CleanContent) -> Optional[dict]:
        """Generate structured summary."""
        system = self.summary_prompt.format(
            content_type=content.content_type,
            source_name=content.source_name,
            date=content.published_date,
        ) if "{content_type}" in self.summary_prompt else self.summary_prompt

        user_prompt = f"Title: {content.title}\n\nContent:\n{content.clean_text[:8000]}"

        result = self.router.complete_with_json(
            system_prompt=system,
            user_prompt=user_prompt,
            task="summarize_article",
        )
        if result:
            log.debug("Summary extracted for %s", content.url)
        return result

    def _extract_entities_chunked(self, content: CleanContent) -> Optional[dict]:
        """Extract entities, handling long content via chunking."""
        text = f"Title: {content.title}\nSource: {content.source_name}\n\n{content.clean_text}"

        if len(text) <= 10000:
            # Single call
            return self.router.complete_with_json(
                system_prompt=self.entity_prompt,
                user_prompt=text,
                task="extract_entities",
            )

        # Chunked: process and merge
        chunk_results = self.router.complete_chunked(
            system_prompt=self.entity_prompt,
            text=text,
            task="extract_entities",
            max_chars=9000,
        )
        if not chunk_results:
            return None
        return self._merge_entity_results(chunk_results)

    def _merge_entity_results(self, results: list[dict]) -> dict:
        """Merge entity extraction results from multiple chunks."""
        merged: dict = defaultdict(list)
        seen_names: dict = defaultdict(set)

        for r in results:
            for field in ("techniques", "tools", "vulnerabilities", "commands",
                          "concepts", "products_affected", "target_types", "threat_actors"):
                items = r.get(field, [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, str):
                        if item not in seen_names[field]:
                            merged[field].append(item)
                            seen_names[field].add(item)
                    elif isinstance(item, dict):
                        name = item.get("name", "") or item.get("command", "")
                        if name and name not in seen_names[field]:
                            merged[field].append(item)
                            seen_names[field].add(name)

        # Merge content_quality (use first)
        for r in results:
            if "content_quality" in r:
                merged["content_quality"] = r["content_quality"]
                break

        return dict(merged)

    def _extract_triples(self, content: CleanContent) -> Optional[dict]:
        """Extract knowledge graph triples."""
        # Use summary/first part for triples (not chunked — keep coherent)
        text = content.clean_text[:6000]
        user_prompt = f"Title: {content.title}\nSource: {content.source_name}\n\n{text}"

        return self.router.complete_with_json(
            system_prompt=self.triple_prompt,
            user_prompt=user_prompt,
            task="extract_triples",
        )

    def _extract_patterns(self, content: CleanContent) -> dict:
        """
        Regex-based extraction that ALWAYS works (no LLM needed).
        Catches CVEs, commands, URLs, tool names.
        """
        text = content.clean_text
        cves = extract_cves(text)
        commands = extract_commands(text)

        # Extract URLs from content (potential references)
        import re
        url_re = re.compile(r'https?://[^\s<>"\']{10,}', re.IGNORECASE)
        urls = list(set(url_re.findall(text)))[:20]

        # Extract tool names (common security tools)
        tool_keywords = [
            "nmap", "burpsuite", "burp suite", "metasploit", "sqlmap", "nikto",
            "nessus", "openvas", "wireshark", "gobuster", "ffuf", "dirbuster",
            "hydra", "hashcat", "john the ripper", "mimikatz", "bloodhound",
            "cobalt strike", "nuclei", "subfinder", "amass", "assetfinder",
            "waybackurls", "gau", "httpx", "naabu", "katana", "dalfox",
            "xsstrike", "commix", "wfuzz", "feroxbuster", "rustscan",
        ]
        found_tools = []
        text_lower = text.lower()
        for tool in tool_keywords:
            if tool in text_lower:
                found_tools.append(tool)

        return {
            "cves_found": cves,
            "commands_found": commands[:20],
            "urls_found": [u for u in urls if not u.startswith(content.url[:30])],
            "tools_found": found_tools,
        }

    def _merge_results(
        self,
        content: CleanContent,
        summary: Optional[dict],
        entities: Optional[dict],
        triples: Optional[dict],
        patterns: dict,
    ) -> dict:
        """Combine all extraction results into final knowledge record."""
        # Ensure CVEs from pattern matching are included in entities
        if entities and patterns.get("cves_found"):
            existing_cves = {
                v.get("cve_id", "") for v in entities.get("vulnerabilities", [])
                if isinstance(v, dict)
            }
            for cve in patterns["cves_found"]:
                if cve not in existing_cves:
                    entities.setdefault("vulnerabilities", []).append({
                        "name": cve,
                        "class": "unknown",
                        "severity": "unknown",
                        "cve_id": cve,
                        "description": "Extracted via pattern matching",
                    })

        return {
            "source": {
                "url": content.url,
                "url_hash": content.url_hash,
                "title": content.title,
                "author": content.author,
                "published_date": content.published_date,
                "source_name": content.source_name,
                "tags": content.tags,
                "category": content.category,
                "content_type": content.content_type,
                "word_count": content.word_count,
                "content_hash": content.content_hash,
                "summary_text": content.summary,
            },
            "summary": summary or {},
            "entities": entities or {},
            "triples": triples.get("triples", []) if triples else [],
            "source_summary": triples.get("source_summary", "") if triples else "",
            "patterns": patterns,
            "extraction_metadata": {
                "has_summary": summary is not None,
                "has_entities": entities is not None,
                "has_triples": triples is not None,
                "entity_counts": {
                    k: len(v) for k, v in (entities or {}).items()
                    if isinstance(v, list)
                },
                "triple_count": len(triples.get("triples", [])) if triples else 0,
            }
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
_extractor: Optional[KnowledgeExtractor] = None

def get_extractor() -> KnowledgeExtractor:
    global _extractor
    if _extractor is None:
        _extractor = KnowledgeExtractor()
    return _extractor

def extract_knowledge(content: CleanContent) -> Optional[dict]:
    return get_extractor().extract(content)
