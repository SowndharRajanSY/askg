"""
ASKG Storage Manager
─────────────────────
Multi-tier blob and metadata storage.
Primary: Cloudflare R2 (10GB free, no egress fees)
Fallback: Backblaze B2 → Supabase Storage → GitHub Releases
Metadata: Supabase Postgres
"""

import json
import gzip
import hashlib
from typing import Optional
from pathlib import Path

from src.utils.helpers import get_logger, load_config, get_env, utc_now

log = get_logger("askg.storage")


# ── Cloudflare R2 ─────────────────────────────────────────────────────────────

class R2Storage:
    """Cloudflare R2 blob storage (S3-compatible API)."""

    def __init__(self):
        cfg = load_config("storage.yaml")
        r2_cfg = cfg["storage"]["blob"]["cloudflare_r2"]
        account_id = get_env(r2_cfg["account_id_env"], "")
        self.access_key = get_env(r2_cfg["access_key_id_env"], "")
        self.secret_key = get_env(r2_cfg["secret_access_key_env"], "")
        self.bucket     = r2_cfg.get("bucket_name", "askg-knowledge-base")
        self.endpoint   = r2_cfg.get("endpoint_url", "").format(account_id=account_id)
        self._client    = None
        self._available = False

        if self.access_key and self.secret_key and account_id:
            self._connect()

    def _connect(self) -> None:
        try:
            import boto3
            from botocore.config import Config
            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=self.access_key,
                aws_secret_access_key=self.secret_key,
                config=Config(signature_version="s3v4"),
            )
            # Verify connection
            self._client.head_bucket(Bucket=self.bucket)
            self._available = True
            log.info("Cloudflare R2 connected: bucket=%s", self.bucket)
        except ImportError:
            log.error("boto3 not installed: pip install boto3")
        except Exception as e:
            log.warning("R2 connection issue: %s", e)
            # Try to create bucket
            try:
                self._client.create_bucket(Bucket=self.bucket)
                self._available = True
                log.info("R2 bucket created: %s", self.bucket)
            except Exception:
                pass

    def is_available(self) -> bool:
        return self._available

    def put(self, key: str, data: bytes, content_type: str = "application/json") -> bool:
        if not self._available:
            return False
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
            return True
        except Exception as e:
            log.error("R2 put error (%s): %s", key, e)
            return False

    def get(self, key: str) -> Optional[bytes]:
        if not self._available:
            return None
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
            return resp["Body"].read()
        except Exception:
            return None

    def exists(self, key: str) -> bool:
        if not self._available:
            return False
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False


# ── Backblaze B2 fallback ─────────────────────────────────────────────────────

class B2Storage:
    """Backblaze B2 blob storage (10GB free)."""

    def __init__(self):
        cfg = load_config("storage.yaml")
        b2_cfg = cfg["storage"]["blob"]["backblaze_b2"]
        self.key_id  = get_env(b2_cfg["application_key_id_env"], "")
        self.key     = get_env(b2_cfg["application_key_env"], "")
        self.bucket  = b2_cfg.get("bucket_name", "askg-knowledge")
        self._available = False
        self._auth   = None
        self._bucket_id = None

        if self.key_id and self.key:
            self._connect()

    def _connect(self) -> None:
        try:
            import requests
            resp = requests.get(
                "https://api.backblazeb2.com/b2api/v2/b2_authorize_account",
                auth=(self.key_id, self.key),
                timeout=15,
            )
            if resp.status_code == 200:
                self._auth = resp.json()
                self._available = True
                log.info("Backblaze B2 connected")
            else:
                log.warning("B2 auth failed: %s", resp.status_code)
        except Exception as e:
            log.warning("B2 connection failed: %s", e)

    def is_available(self) -> bool:
        return self._available

    def put(self, key: str, data: bytes, content_type: str = "application/json") -> bool:
        if not self._available or not self._auth:
            return False
        try:
            import requests
            import hashlib
            # Get upload URL
            upload_url_resp = requests.post(
                f"{self._auth['apiUrl']}/b2api/v2/b2_get_upload_url",
                headers={"Authorization": self._auth["authorizationToken"]},
                json={"bucketId": self._bucket_id or self.bucket},
                timeout=15,
            )
            if upload_url_resp.status_code != 200:
                return False
            up = upload_url_resp.json()
            sha1 = hashlib.sha1(data).hexdigest()
            upload_resp = requests.post(
                up["uploadUrl"],
                headers={
                    "Authorization": up["authorizationToken"],
                    "X-Bz-File-Name": key.replace("/", "%2F"),
                    "Content-Type": content_type,
                    "Content-Length": str(len(data)),
                    "X-Bz-Content-Sha1": sha1,
                },
                data=data,
                timeout=60,
            )
            return upload_resp.status_code == 200
        except Exception as e:
            log.error("B2 put error: %s", e)
            return False


# ── Supabase Metadata Store ───────────────────────────────────────────────────

class SupabaseMetadata:
    """Stores run logs, article metadata, dedup state in Supabase Postgres."""

    def __init__(self):
        cfg = load_config("storage.yaml")
        sb_cfg = cfg["storage"]["metadata"]["supabase"]
        self.url = get_env(sb_cfg["url_env"], "")
        self.key = get_env(sb_cfg["service_key_env"], "")
        self._available = bool(self.url and self.key)
        if self._available:
            log.info("Supabase metadata store ready")

    def is_available(self) -> bool:
        return self._available

    def _headers(self) -> dict:
        return {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        }

    def upsert(self, table: str, rows: list[dict]) -> bool:
        if not self._available or not rows:
            return False
        try:
            import requests
            resp = requests.post(
                f"{self.url}/rest/v1/{table}",
                headers=self._headers(),
                json=rows,
                timeout=30,
            )
            return resp.status_code in (200, 201)
        except Exception as e:
            log.error("Supabase upsert (%s): %s", table, e)
            return False

    def log_run(self, run_data: dict) -> bool:
        return self.upsert("pipeline_runs", [{
            "run_id":       run_data.get("run_id", utc_now()),
            "stage":        run_data.get("stage", ""),
            "items_in":     run_data.get("items_in", 0),
            "items_out":    run_data.get("items_out", 0),
            "errors":       run_data.get("errors", 0),
            "duration_s":   run_data.get("duration_s", 0),
            "status":       run_data.get("status", "completed"),
            "notes":        run_data.get("notes", ""),
            "created_at":   utc_now(),
        }])

    def save_article_meta(self, article_meta: dict) -> bool:
        return self.upsert("articles", [article_meta])


# ── Unified StorageManager ────────────────────────────────────────────────────

class StorageManager:
    """
    Single interface for all storage operations.
    Handles routing, compression, fallback automatically.
    """

    def __init__(self):
        self._r2       = R2Storage()
        self._b2       = B2Storage()
        self._supabase = SupabaseMetadata()

    def save_raw_html(self, url_hash: str, html: str, source_name: str) -> bool:
        """Save raw HTML to blob store (compressed)."""
        key  = f"raw/{source_name[:30]}/{url_hash}.html.gz"
        data = gzip.compress(html.encode("utf-8", errors="replace"))
        return self._put_blob(key, data, "application/gzip")

    def save_clean_text(self, url_hash: str, text: str, source_name: str) -> bool:
        """Save cleaned text to blob store."""
        key  = f"clean/{source_name[:30]}/{url_hash}.txt.gz"
        data = gzip.compress(text.encode("utf-8", errors="replace"))
        return self._put_blob(key, data, "application/gzip")

    def save_knowledge_record(self, url_hash: str, knowledge: dict) -> bool:
        """Save full knowledge JSON to blob store."""
        key  = f"knowledge/{url_hash}.json.gz"
        data = gzip.compress(json.dumps(knowledge, ensure_ascii=False).encode())
        return self._put_blob(key, data, "application/gzip")

    def save_run_log(self, run_data: dict) -> bool:
        """Persist pipeline run log."""
        if self._supabase.is_available():
            return self._supabase.log_run(run_data)
        # Fallback: append to local JSON
        log_file = Path("data/state/run_log.json")
        try:
            logs = json.loads(log_file.read_text()) if log_file.exists() else []
            logs.append({**run_data, "logged_at": utc_now()})
            logs = logs[-500:]  # Keep last 500 runs
            log_file.write_text(json.dumps(logs, indent=2))
            return True
        except Exception as e:
            log.error("Run log save failed: %s", e)
            return False

    def _put_blob(self, key: str, data: bytes, content_type: str) -> bool:
        """Try R2 → B2 → log failure."""
        if self._r2.is_available():
            if self._r2.put(key, data, content_type):
                return True
        if self._b2.is_available():
            if self._b2.put(key, data, content_type):
                return True
        log.warning("All blob stores unavailable for key: %s", key)
        return False

    def status(self) -> dict:
        return {
            "r2":           self._r2.is_available(),
            "b2":           self._b2.is_available(),
            "supabase_meta": self._supabase.is_available(),
        }


_manager: Optional[StorageManager] = None

def get_storage_manager() -> StorageManager:
    global _manager
    if _manager is None:
        _manager = StorageManager()
    return _manager
