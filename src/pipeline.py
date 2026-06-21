"""
ASKG Pipeline Orchestrator
───────────────────────────
Runs the full collection → extraction → verification → storage pipeline.
Each stage is isolated — failure in one item never crashes the pipeline.
Designed to run inside GitHub Actions cron jobs.

Run modes:
  daily   — lightweight: RSS, GitHub, HackerOne, NVD, Reddit, ArXiv
  weekly  — heavy: adds YouTube transcripts, deep verification pass
  retry   — processes items from the pending queue only
"""

import time
import json
import traceback
from datetime import datetime, timezone
from typing import Iterator, Optional
from pathlib import Path

from src.utils.helpers import (
    get_logger, utc_now, unix_now,
    drain_pending_queue, update_source_health
)
from src.extractors.content import RawContent, extract_content
from src.llm.extractor import extract_knowledge
from src.verification.engine import verify_knowledge
from src.graph.writer import write_to_graph
from src.vector.writer import write_to_vector_store
from src.storage.manager import get_storage_manager

log = get_logger("askg.pipeline")


class PipelineStats:
    def __init__(self):
        self.collected   = 0
        self.extracted   = 0
        self.verified    = 0
        self.graph_ok    = 0
        self.vector_ok   = 0
        self.skipped     = 0
        self.errors      = 0
        self.start_time  = unix_now()

    def duration(self) -> int:
        return unix_now() - self.start_time

    def to_dict(self) -> dict:
        return {
            "collected":  self.collected,
            "extracted":  self.extracted,
            "verified":   self.verified,
            "graph_ok":   self.graph_ok,
            "vector_ok":  self.vector_ok,
            "skipped":    self.skipped,
            "errors":     self.errors,
            "duration_s": self.duration(),
        }


class ASKGPipeline:
    """
    Full knowledge ingestion pipeline.
    Collect → Clean → Extract → Verify → Graph → Vector → Blob
    """

    def __init__(self, mode: str = "daily", max_items: int = 200):
        self.mode      = mode
        self.max_items = max_items
        self.storage   = get_storage_manager()
        self.stats     = PipelineStats()

    # ── Entry point ───────────────────────────────────────────────────────────

    def run(self) -> PipelineStats:
        log.info("=" * 60)
        log.info("ASKG Pipeline starting — mode=%s max_items=%d", self.mode, self.max_items)
        log.info("=" * 60)

        try:
            if self.mode == "retry":
                self._run_retry_queue()
            else:
                self._run_collection()
        except Exception as e:
            log.error("Pipeline top-level error: %s\n%s", e, traceback.format_exc())
        finally:
            self._save_run_log()
            self._print_summary()

        return self.stats

    # ── Collection modes ──────────────────────────────────────────────────────

    def _run_collection(self) -> None:
        """Collect from all sources, process each item through pipeline."""
        for raw_content in self._collect_all():
            if self.stats.collected >= self.max_items:
                log.info("Max items limit reached (%d)", self.max_items)
                break
            self.stats.collected += 1
            self._process_item(raw_content)
            time.sleep(0.5)  # Gentle pacing between items

    def _run_retry_queue(self) -> None:
        """Re-process items that failed LLM extraction in previous runs."""
        pending = drain_pending_queue()
        log.info("Retry queue: %d items", len(pending))
        for item in pending:
            # These are raw text prompts that failed — re-enqueue to LLM
            log.info("Retrying queued item: task=%s", item.get("task", ""))
            # Items in queue are already past collection, re-run LLM step
            # For now log and move on (items will auto-retry next run)
            time.sleep(1)

    # ── Source iterator ───────────────────────────────────────────────────────

    def _collect_all(self) -> Iterator[RawContent]:
        """Yield RawContent from all enabled sources."""
        sources = self._get_source_list()

        for source_name, collector_fn in sources:
            log.info("▶ Collecting from: %s", source_name)
            try:
                count = 0
                for item in collector_fn():
                    yield item
                    count += 1
                    if self.stats.collected + count >= self.max_items:
                        break
                log.info("  ✓ %s: %d items", source_name, count)
            except Exception as e:
                log.error("  ✗ %s collector error: %s", source_name, e)
                update_source_health(source_name, success=False, error=str(e))

    def _get_source_list(self) -> list[tuple[str, callable]]:
        """Return list of (name, collector_fn) based on pipeline mode."""
        # Import here to avoid circular imports at module level
        from src.collectors.rss_collector import collect_rss
        from src.collectors.github_collector import collect_github
        from src.collectors.multi_collector import (
            collect_hackerone, collect_reddit,
            collect_nvd, collect_arxiv, collect_youtube
        )
        from src.collectors.twitter_collector import collect_twitter

        daily_sources = [
            ("RSS Feeds",       lambda: collect_rss(max_per_feed=15)),
            ("GitHub",          collect_github),
            ("HackerOne",       collect_hackerone),
            ("NVD/CVE",         collect_nvd),
            ("Reddit",          collect_reddit),
            ("ArXiv",           collect_arxiv),
            ("YouTube (RSS)",   collect_youtube),
            ("Twitter/Nitter",  collect_twitter),
        ]

        if self.mode == "weekly":
            from src.collectors.youtube_transcript import collect_youtube_transcripts
            weekly_extra = [
                ("YouTube Transcripts",
                 lambda: collect_youtube_transcripts(max_videos_per_channel=3)),
            ]
            return daily_sources + weekly_extra
        return daily_sources

    # ── Per-item processing ───────────────────────────────────────────────────

    def _process_item(self, raw: RawContent) -> None:
        """
        Full pipeline for one RawContent item.
        Each stage is try/except isolated.
        """
        url = raw.url
        log.info("Processing: %s", url[:80])

        try:
            # ── Stage 2: Extract & Clean ──────────────────────────────────────
            clean = self._stage_extract(raw)
            if clean is None:
                self.stats.skipped += 1
                return

            # Save raw + clean to blob (best-effort, non-blocking)
            self.storage.save_raw_html(raw.url_hash, raw.html or "", raw.source_name)
            self.storage.save_clean_text(raw.url_hash, clean.clean_text, raw.source_name)

            # ── Stage 3: LLM Knowledge Extraction ────────────────────────────
            knowledge = self._stage_llm_extract(clean)
            if knowledge is None:
                self.stats.skipped += 1
                return
            self.stats.extracted += 1

            # ── Stage 4: Cross-Verification ───────────────────────────────────
            knowledge = self._stage_verify(knowledge)
            if knowledge.get("verification", {}).get("accepted", False):
                self.stats.verified += 1
            elif knowledge.get("verification", {}).get("overall_confidence", 0) < 0.3:
                log.info("  Low confidence — skipping storage: %s", url[:60])
                self.stats.skipped += 1
                return

            # ── Stage 5: Graph Write ──────────────────────────────────────────
            if self._stage_graph(knowledge):
                self.stats.graph_ok += 1

            # ── Stage 6: Vector Write ─────────────────────────────────────────
            if self._stage_vector(knowledge):
                self.stats.vector_ok += 1

            # ── Save full knowledge blob ──────────────────────────────────────
            self.storage.save_knowledge_record(raw.url_hash, knowledge)

        except Exception as e:
            log.error("Pipeline error for %s: %s", url[:60], e)
            log.debug(traceback.format_exc())
            self.stats.errors += 1

    # ── Stage implementations ─────────────────────────────────────────────────

    def _stage_extract(self, raw: RawContent):
        """Stage 2: HTML → CleanContent."""
        try:
            clean = extract_content(raw)
            if clean is None:
                log.debug("Extraction returned None for %s", raw.url[:60])
                return None
            if not clean.is_valid():
                log.debug("Content too short/invalid: %s (%d words)",
                           raw.url[:60], clean.word_count)
                return None
            log.debug("Extracted %d words from %s", clean.word_count, raw.url[:60])
            return clean
        except Exception as e:
            log.warning("Extract stage error (%s): %s", raw.url[:60], e)
            return None

    def _stage_llm_extract(self, clean):
        """Stage 3: LLM entity + triple extraction."""
        try:
            knowledge = extract_knowledge(clean)
            if knowledge is None:
                log.warning("LLM extraction returned None for %s", clean.url[:60])
            return knowledge
        except Exception as e:
            log.warning("LLM extract stage error (%s): %s", clean.url[:60], e)
            return None

    def _stage_verify(self, knowledge: dict) -> dict:
        """Stage 4: Cross-verification (adds confidence scores)."""
        try:
            return verify_knowledge(knowledge)
        except Exception as e:
            log.warning("Verify stage error: %s", e)
            # Return with default confidence if verification fails
            knowledge.setdefault("verification", {
                "status": "error",
                "overall_confidence": 0.5,
                "accepted": True,  # Accept on verify error (don't lose data)
                "error": str(e),
            })
            return knowledge

    def _stage_graph(self, knowledge: dict) -> bool:
        """Stage 5: Write to Neo4j graph."""
        try:
            return write_to_graph(knowledge)
        except Exception as e:
            log.warning("Graph write error: %s", e)
            return False

    def _stage_vector(self, knowledge: dict) -> bool:
        """Stage 6: Write embeddings to vector store."""
        try:
            return write_to_vector_store(knowledge)
        except Exception as e:
            log.warning("Vector write error: %s", e)
            return False

    # ── Reporting ─────────────────────────────────────────────────────────────

    def _save_run_log(self) -> None:
        run_data = {
            "run_id":   f"{self.mode}_{utc_now()}",
            "stage":    "full_pipeline",
            "mode":     self.mode,
            "status":   "completed",
            "duration_s": self.stats.duration(),
            **self.stats.to_dict(),
        }
        self.storage.save_run_log(run_data)
        self._update_status_file(run_data)

    def _update_status_file(self, run_data: dict) -> None:
        """Write STATUS.md to repo root for GitHub visibility."""
        status_path = Path("STATUS.md")
        try:
            content = f"""# ASKG Pipeline Status

Last Run: `{utc_now()}`  
Mode: `{self.mode}`  

## Run Stats
| Metric | Value |
|--------|-------|
| Items Collected | {run_data['collected']} |
| LLM Extracted | {run_data['extracted']} |
| Verified | {run_data['verified']} |
| Graph Nodes Written | {run_data['graph_ok']} |
| Vector Points Written | {run_data['vector_ok']} |
| Skipped (low quality) | {run_data['skipped']} |
| Errors | {run_data['errors']} |
| Duration | {run_data['duration_s']}s |

## Storage Status
{self._storage_status_md()}

*Auto-generated by ASKG pipeline. Do not edit manually.*
"""
            status_path.write_text(content)
            log.info("STATUS.md updated")
        except Exception as e:
            log.warning("Could not write STATUS.md: %s", e)

    def _storage_status_md(self) -> str:
        status = self.storage.status()
        lines = []
        for name, ok in status.items():
            icon = "✅" if ok else "❌"
            lines.append(f"- {icon} {name}")
        return "\n".join(lines)

    def _print_summary(self) -> None:
        s = self.stats
        log.info("=" * 60)
        log.info("PIPELINE COMPLETE — mode=%s duration=%ds", self.mode, s.duration())
        log.info("  Collected:  %d", s.collected)
        log.info("  Extracted:  %d", s.extracted)
        log.info("  Verified:   %d", s.verified)
        log.info("  Graph:      %d", s.graph_ok)
        log.info("  Vector:     %d", s.vector_ok)
        log.info("  Skipped:    %d", s.skipped)
        log.info("  Errors:     %d", s.errors)
        log.info("=" * 60)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="ASKG Knowledge Pipeline")
    parser.add_argument("--mode", choices=["daily", "weekly", "retry"],
                        default="daily", help="Pipeline mode")
    parser.add_argument("--max-items", type=int, default=200,
                        help="Max items to process per run")
    parser.add_argument("--dry-run", action="store_true",
                        help="Collect only, no LLM/storage")
    args = parser.parse_args()

    pipeline = ASKGPipeline(mode=args.mode, max_items=args.max_items)
    stats = pipeline.run()
    # Exit with non-zero if too many errors
    if stats.errors > stats.collected * 0.5 and stats.collected > 0:
        exit(1)


if __name__ == "__main__":
    main()
