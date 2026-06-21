"""
ASKG YouTube Transcript Pipeline
───────────────────────────────────
Heavier processing used in the WEEKLY deep scan only.
- Pulls transcripts via youtube-transcript-api (free, no download needed)
- Falls back to yt-dlp + faster-whisper for videos without captions
- Skips videos beyond max_duration_minutes (compute cost control)
- Produces RawContent ready for the normal extraction pipeline
"""

import re
import time
import tempfile
from pathlib import Path
from typing import Optional, Iterator
from datetime import datetime, timezone, timedelta

from src.utils.helpers import (
    get_logger, load_config, is_seen, mark_seen_batch,
    update_source_health, url_hash
)
from src.utils.fetcher import get_fetcher
from src.extractors.content import RawContent

log = get_logger("askg.collectors.youtube_transcript")


def _video_id_from_url(url: str) -> Optional[str]:
    patterns = [
        r"(?:v=|/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be/([0-9A-Za-z_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


class YouTubeTranscriptPipeline:
    """
    Fetches transcripts for recent videos from configured channels.
    Designed to run in the weekly workflow (heavier compute).
    """

    def __init__(self):
        cfg = load_config("sources.yaml")
        self.yt_cfg = cfg.get("youtube", {})
        self.fetcher = get_fetcher()
        self.channels = self.yt_cfg.get("channels", [])
        self.max_duration_min = self.yt_cfg.get("max_duration_minutes", 90)
        self.max_age_days = self.yt_cfg.get("max_age_days", 30)

    # ── Discover recent videos per channel (RSS — no API key) ────────────────

    def _recent_video_urls(self, channel_id: str, limit: int = 5) -> list[dict]:
        template = self.yt_cfg.get(
            "channel_rss_template",
            "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}",
        )
        feed_url = template.format(channel_id=channel_id)
        raw = self.fetcher.fetch_rss(feed_url)
        if not raw:
            return []

        try:
            import feedparser
        except ImportError:
            log.error("feedparser required")
            return []

        feed = feedparser.parse(raw)
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.max_age_days)
        out = []
        for entry in feed.entries[:limit]:
            link = getattr(entry, "link", "")
            if not link:
                continue
            pub_parsed = getattr(entry, "published_parsed", None)
            pub_date = ""
            if pub_parsed:
                pub_dt = datetime(*pub_parsed[:6], tzinfo=timezone.utc)
                if pub_dt < cutoff:
                    continue
                pub_date = pub_dt.isoformat()
            out.append({
                "url": link,
                "title": getattr(entry, "title", ""),
                "published": pub_date,
            })
        return out

    # ── Transcript fetching ───────────────────────────────────────────────────

    def _get_transcript_api(self, video_id: str) -> Optional[str]:
        """Try youtube-transcript-api first (fast, free, no download)."""
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            from youtube_transcript_api._errors import (
                TranscriptsDisabled, NoTranscriptFound
            )
            try:
                transcript = YouTubeTranscriptApi.get_transcript(
                    video_id, languages=["en", "en-US", "en-GB"]
                )
            except NoTranscriptFound:
                # Try auto-generated in any language, will be mixed quality
                transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
                transcript = transcript_list.find_generated_transcript(
                    ["en"]
                ).fetch()

            text = " ".join(seg["text"] for seg in transcript)
            return text
        except ImportError:
            log.warning("youtube-transcript-api not installed")
            return None
        except Exception as e:
            log.debug("Transcript API failed for %s: %s", video_id, e)
            return None

    def _get_video_duration_minutes(self, video_id: str) -> Optional[float]:
        """Get video duration using yt-dlp metadata only (no download)."""
        try:
            import yt_dlp
            opts = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "extract_flat": False,
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(
                    f"https://www.youtube.com/watch?v={video_id}",
                    download=False,
                )
                duration_s = info.get("duration", 0)
                return duration_s / 60.0 if duration_s else None
        except ImportError:
            log.warning("yt-dlp not installed")
            return None
        except Exception as e:
            log.debug("Duration check failed for %s: %s", video_id, e)
            return None

    def _get_transcript_whisper(self, video_id: str) -> Optional[str]:
        """
        Fallback: download audio + transcribe with faster-whisper.
        Only used when no captions exist. Compute-heavy — used sparingly.
        """
        try:
            import yt_dlp
        except ImportError:
            log.warning("yt-dlp not installed — cannot fall back to whisper")
            return None

        try:
            from faster_whisper import WhisperModel
        except ImportError:
            log.warning("faster-whisper not installed — skipping audio transcription")
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = Path(tmpdir) / f"{video_id}.mp3"
            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": str(audio_path.with_suffix("")),
                "postprocessors": [{
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "64",
                }],
                "quiet": True,
                "no_warnings": True,
            }
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([f"https://www.youtube.com/watch?v={video_id}"])

                if not audio_path.exists():
                    # yt-dlp may have used a different extension momentarily
                    candidates = list(Path(tmpdir).glob(f"{video_id}*"))
                    if not candidates:
                        return None
                    audio_path = candidates[0]

                log.info("Transcribing audio with faster-whisper: %s", video_id)
                model = WhisperModel("base", device="cpu", compute_type="int8")
                segments, _ = model.transcribe(str(audio_path), language="en")
                text = " ".join(seg.text for seg in segments)
                return text.strip()

            except Exception as e:
                log.warning("Whisper transcription failed for %s: %s", video_id, e)
                return None

    # ── Main collection ────────────────────────────────────────────────────────

    def collect(self, max_videos_per_channel: int = 3) -> Iterator[RawContent]:
        """
        Yield RawContent for transcribed videos.
        Used only in weekly deep scan due to compute cost.
        """
        log.info("YouTube transcript pipeline: %d channels", len(self.channels))

        for ch in self.channels:
            ch_id = ch["channel_id"]
            ch_name = ch["name"]
            tags = ch.get("tags", [])

            try:
                videos = self._recent_video_urls(ch_id, limit=max_videos_per_channel)
                log.info("Channel %s: %d recent videos to check", ch_name, len(videos))

                for video in videos:
                    url = video["url"]
                    u_hash = url_hash(url + "#transcript")  # different hash than RSS-only pass
                    if is_seen(u_hash):
                        continue

                    video_id = _video_id_from_url(url)
                    if not video_id:
                        continue

                    # Duration check (skip very long videos)
                    duration = self._get_video_duration_minutes(video_id)
                    if duration and duration > self.max_duration_min:
                        log.info("Skipping long video (%.0f min): %s", duration, video["title"])
                        continue

                    # Try captions first, then whisper fallback
                    transcript = self._get_transcript_api(video_id)
                    method = "captions"
                    if not transcript:
                        transcript = self._get_transcript_whisper(video_id)
                        method = "whisper"

                    if not transcript or len(transcript) < 200:
                        log.debug("No usable transcript for %s", url)
                        continue

                    content = f"""YouTube Video Transcript: {video['title']}
Channel: {ch_name}
URL: {url}
Published: {video.get('published', '')}
Transcript Method: {method}

Transcript:
{transcript[:15000]}
"""
                    raw = RawContent(
                        url=url,
                        html=content,
                        title=f"[YouTube/{ch_name}] {video['title']}",
                        published_date=video.get("published", ""),
                        source_name=f"YouTube/{ch_name}",
                        tags=tags + ["youtube", "video", "transcript"],
                        category="video",
                        content_type="conference-talk" if "conf" in " ".join(tags).lower() else "tutorial",
                    )
                    mark_seen_batch([(u_hash, {"url": url, "method": method})])
                    yield raw
                    time.sleep(2)

                update_source_health(f"YouTube-Transcript/{ch_name}", success=True)

            except Exception as e:
                log.error("YouTube transcript error for %s: %s", ch_name, e)
                update_source_health(f"YouTube-Transcript/{ch_name}", success=False, error=str(e))


def collect_youtube_transcripts(max_videos_per_channel: int = 3) -> Iterator[RawContent]:
    pipeline = YouTubeTranscriptPipeline()
    return pipeline.collect(max_videos_per_channel=max_videos_per_channel)
