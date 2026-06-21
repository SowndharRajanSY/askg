"""
ASKG Cross-Verification Engine
────────────────────────────────
Verifies extracted claims against independent sources:
- Generates targeted search queries per claim
- Fetches 2-3 independent sources
- LLM judges consensus
- Assigns confidence scores
- Tags nodes as verified/unverified/contradicted
"""

import time
import json
from typing import Optional
from pathlib import Path

from src.utils.helpers import get_logger, load_config, get_env
from src.utils.fetcher import get_fetcher
from src.llm.router import get_router

log = get_logger("askg.verification")

PROMPT_DIR = Path(__file__).parent.parent.parent / "config" / "prompts"


def _load_prompt(name: str) -> str:
    p = PROMPT_DIR / name
    return p.read_text() if p.exists() else ""


class SearchBackend:
    """Handles web search for verification using multiple free backends."""

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.search_cfg = cfg.get("search_engines", {})
        self.fetcher = get_fetcher()
        self.brave_key = get_env("BRAVE_SEARCH_API_KEY")

    def search(self, query: str, num_results: int = 5) -> list[dict]:
        """
        Search for query using best available backend.
        Returns list of {title, url, snippet} dicts.
        """
        results = []

        # Try Brave Search first (most reliable, 2000/month free)
        if self.brave_key and self.search_cfg.get("brave_search", {}).get("enabled", True):
            results = self._search_brave(query, num_results)
            if results:
                return results

        # Fallback: DuckDuckGo (unlimited, no key needed)
        if self.search_cfg.get("duckduckgo", {}).get("enabled", True):
            results = self._search_ddg(query, num_results)
            if results:
                return results

        log.warning("All search backends returned no results for: %s", query)
        return []

    def _search_brave(self, query: str, count: int) -> list[dict]:
        try:
            resp = self.fetcher.fetch(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"Accept": "application/json", "X-Subscription-Token": self.brave_key},
                params={"q": query, "count": count, "search_lang": "en"},
            )
            if not resp or resp.status_code != 200:
                return []
            data = resp.json()
            results = []
            for item in data.get("web", {}).get("results", [])[:count]:
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("description", ""),
                    "source": "brave"
                })
            return results
        except Exception as e:
            log.debug("Brave search error: %s", e)
            return []

    def _search_ddg(self, query: str, count: int) -> list[dict]:
        try:
            from duckduckgo_search import DDGS
            delay = self.search_cfg.get("duckduckgo", {}).get("rate_limit_delay", 2.5)
            time.sleep(delay)
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=count):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                        "source": "duckduckgo"
                    })
            return results
        except ImportError:
            log.warning("duckduckgo-search not installed")
            return []
        except Exception as e:
            log.debug("DuckDuckGo search error: %s", e)
            time.sleep(5)  # Back off on error
            return []

    def fetch_snippet(self, url: str, max_chars: int = 2000) -> str:
        """Fetch a small content snippet from a URL."""
        try:
            html = self.fetcher.fetch_text(url)
            if not html:
                return ""
            # Simple text extraction
            import re
            text = re.sub(r'<[^>]+>', ' ', html)
            text = re.sub(r'\s+', ' ', text).strip()
            return text[:max_chars]
        except Exception:
            return ""


class VerificationEngine:
    """
    LLM-powered cross-verification for extracted knowledge.
    """

    # Minimum confidence thresholds
    MIN_CONFIDENCE_ACCEPT = 0.65
    MIN_SOURCES_VERIFIED = 2

    def __init__(self):
        self.router = get_router()
        self.search = SearchBackend()
        self.verify_prompt = _load_prompt("cross_verify.txt")

    def verify_knowledge_record(self, knowledge: dict) -> dict:
        """
        Run verification on a full knowledge record.
        Adds confidence scores and verification status to entities/triples.
        """
        entities = knowledge.get("entities", {})
        triples = knowledge.get("triples", [])
        source_url = knowledge.get("source", {}).get("url", "")
        source_name = knowledge.get("source", {}).get("source_name", "")

        log.info("Verifying knowledge from: %s", source_name)

        # Generate verification claims from entities
        claims = self._build_claims(entities, triples, source_url)
        log.info("Generated %d claims to verify", len(claims))

        if not claims:
            knowledge["verification"] = {
                "status": "no_claims",
                "overall_confidence": 0.5,
                "verified_claims": 0,
                "total_claims": 0,
            }
            return knowledge

        # Verify claims (limit to top N to save API calls)
        max_to_verify = 5  # Verify most important claims
        priority_claims = self._prioritize_claims(claims)[:max_to_verify]

        verified_results = []
        for claim in priority_claims:
            result = self._verify_claim(claim)
            if result:
                verified_results.append(result)
            time.sleep(1)  # Rate limiting

        # Compute overall confidence
        if verified_results:
            avg_confidence = sum(r["confidence_score"] for r in verified_results) / len(verified_results)
            verified_count = sum(1 for r in verified_results if r["verdict"] in ("verified", "partially_verified"))
        else:
            avg_confidence = 0.5  # Unknown
            verified_count = 0

        knowledge["verification"] = {
            "status": "completed",
            "overall_confidence": round(avg_confidence, 3),
            "verified_claims": verified_count,
            "total_claims_checked": len(verified_results),
            "results": verified_results,
            "accepted": avg_confidence >= self.MIN_CONFIDENCE_ACCEPT,
        }

        log.info("Verification complete: confidence=%.2f, accepted=%s",
                 avg_confidence, knowledge["verification"]["accepted"])
        return knowledge

    def _build_claims(self, entities: dict, triples: list, source_url: str) -> list[dict]:
        """Build verifiable claims from extracted knowledge."""
        claims = []

        # High-value claim types for verification
        # 1. Technique claims
        for tech in entities.get("techniques", [])[:5]:
            if isinstance(tech, dict) and tech.get("name"):
                claims.append({
                    "type": "technique",
                    "claim": f"Security technique '{tech['name']}' is used for {tech.get('description', 'security testing')}",
                    "entity": tech["name"],
                    "priority": 3 if tech.get("category") in ("web", "api") else 2,
                })

        # 2. CVE claims (high priority)
        for vuln in entities.get("vulnerabilities", [])[:5]:
            if isinstance(vuln, dict) and vuln.get("cve_id"):
                claims.append({
                    "type": "cve",
                    "claim": f"{vuln['cve_id']} is a {vuln.get('severity', 'unknown')} severity vulnerability: {vuln.get('description', '')}",
                    "entity": vuln["cve_id"],
                    "priority": 5,  # CVEs are very important to verify
                })

        # 3. Tool claims
        for tool in entities.get("tools", [])[:3]:
            if isinstance(tool, dict) and tool.get("name"):
                claims.append({
                    "type": "tool",
                    "claim": f"Security tool '{tool['name']}' is used for {tool.get('purpose', 'security testing')}",
                    "entity": tool["name"],
                    "priority": 2,
                })

        # 4. Key triples
        for triple in triples[:5]:
            if isinstance(triple, dict):
                subj = triple.get("subject", {}).get("name", "")
                rel = triple.get("relationship", "")
                obj = triple.get("object", {}).get("name", "")
                if subj and rel and obj:
                    claims.append({
                        "type": "triple",
                        "claim": f"{subj} {rel.lower().replace('_', ' ')} {obj}",
                        "entity": f"{subj} → {obj}",
                        "priority": 1,
                    })

        return claims

    def _prioritize_claims(self, claims: list[dict]) -> list[dict]:
        """Sort claims by priority (CVEs first, then techniques, etc.)."""
        return sorted(claims, key=lambda x: x.get("priority", 0), reverse=True)

    def _verify_claim(self, claim_obj: dict) -> Optional[dict]:
        """Verify a single claim by searching for corroborating evidence."""
        claim_text = claim_obj["claim"]
        entity = claim_obj["entity"]
        claim_type = claim_obj["type"]

        log.info("Verifying claim: %s", claim_text[:80])

        # Generate targeted search queries using LLM
        queries = self._generate_search_queries(claim_text, entity, claim_type)
        if not queries:
            # Fallback: simple query
            queries = [entity, f"{entity} security vulnerability", f"{entity} cybersecurity"]

        # Gather evidence from multiple searches
        evidence_pieces = []
        seen_urls = set()

        for query in queries[:3]:  # Max 3 search queries per claim
            results = self.search.search(query, num_results=3)
            for result in results:
                url = result.get("url", "")
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                snippet = result.get("snippet", "")
                # Optionally fetch more content from high-value URLs
                if len(snippet) < 200 and url:
                    fetched = self.search.fetch_snippet(url, max_chars=1500)
                    if fetched:
                        snippet = fetched

                if snippet:
                    evidence_pieces.append({
                        "source_title": result.get("title", ""),
                        "source_url": url,
                        "content": snippet[:1000],
                    })

            time.sleep(1.5)  # Rate limit between searches

        if not evidence_pieces:
            return {
                "claim": claim_text,
                "verdict": "inconclusive",
                "confidence_score": 0.3,
                "reason": "No evidence found",
                "sources_checked": 0,
            }

        # Judge consensus using LLM
        verdict = self._judge_consensus(claim_text, evidence_pieces)
        if not verdict:
            return {
                "claim": claim_text,
                "verdict": "inconclusive",
                "confidence_score": 0.4,
                "reason": "LLM judgment failed",
                "sources_checked": len(evidence_pieces),
            }

        verdict["claim"] = claim_text
        verdict["entity"] = entity
        verdict["claim_type"] = claim_type
        verdict["sources_checked"] = len(evidence_pieces)
        return verdict

    def _generate_search_queries(self, claim: str, entity: str, claim_type: str) -> list[str]:
        """Use LLM to generate optimal search queries for verifying a claim."""
        system = """You are a cybersecurity researcher generating precise web search queries 
to verify a security claim. Generate 3 diverse, specific search queries that would help 
find authoritative sources to confirm or deny this claim.

Return ONLY a JSON array of 3 query strings. Example:
["CVE-2024-1234 vulnerability details", "Apache log4j remote code execution", "log4shell exploit analysis"]"""

        user = f"Claim to verify: {claim}\nEntity: {entity}\nType: {claim_type}"

        result = self.router.complete_with_json(
            system_prompt=system,
            user_prompt=user,
            task="generate_search_queries",
        )
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            # Sometimes LLM wraps in dict
            for key in ("queries", "search_queries", "results"):
                if key in result and isinstance(result[key], list):
                    return result[key]
        # Fallback queries
        return [entity, f"{entity} security", f"{entity} vulnerability exploit"]

    def _judge_consensus(self, claim: str, evidence: list[dict]) -> Optional[dict]:
        """Use LLM as judge to evaluate evidence and produce verdict."""
        evidence_text = "\n\n".join(
            f"Source {i+1}: {e['source_title']}\nURL: {e['source_url']}\nContent: {e['content']}"
            for i, e in enumerate(evidence)
        )

        system = self.verify_prompt
        user = f"CLAIM TO VERIFY:\n{claim}\n\nEVIDENCE FROM MULTIPLE SOURCES:\n{evidence_text}"

        return self.router.complete_with_json(
            system_prompt=system,
            user_prompt=user,
            task="judge_consensus",
        )

    def quick_verify_cve(self, cve_id: str) -> Optional[dict]:
        """Fast CVE verification using NVD API (no LLM needed)."""
        try:
            from src.utils.fetcher import get_fetcher
            fetcher = get_fetcher()
            resp = fetcher.fetch(
                f"https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={cve_id}"
            )
            if resp and resp.status_code == 200:
                data = resp.json()
                vulns = data.get("vulnerabilities", [])
                if vulns:
                    return {
                        "verdict": "verified",
                        "confidence_score": 0.99,
                        "source": "NVD",
                        "claim": f"{cve_id} exists in NVD",
                    }
        except Exception as e:
            log.debug("CVE quick verify failed: %s", e)
        return None


# ── Singleton ─────────────────────────────────────────────────────────────────
_engine: Optional[VerificationEngine] = None

def get_verification_engine() -> VerificationEngine:
    global _engine
    if _engine is None:
        _engine = VerificationEngine()
    return _engine

def verify_knowledge(knowledge: dict) -> dict:
    return get_verification_engine().verify_knowledge_record(knowledge)
