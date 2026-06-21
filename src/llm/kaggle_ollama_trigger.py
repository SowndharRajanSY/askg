"""
ASKG Kaggle/Ollama Trigger
─────────────────────────────
Last-resort LLM provider: triggers a Kaggle notebook that starts
Ollama + a Cloudflare Tunnel, then points the LLM router at the
resulting public URL.

Why this exists: Kaggle gives ~30 GPU hours/week per account, free.
With multiple accounts rotated, this becomes a free, fairly capable
LLM backend when ALL API-based providers (Groq, Gemini, OpenRouter,
G4F, etc.) are exhausted or rate-limited.

Flow:
  1. Pick next available Kaggle account (round-robin, skip exhausted)
  2. Push/trigger the notebook (notebooks/ollama_cloudflare_server.ipynb)
     via the Kaggle API ("kaggle kernels push" + poll status)
  3. Notebook starts Ollama, pulls a model, opens a Cloudflare quick
     tunnel, and writes the resulting https://xxx.trycloudflare.com
     URL to its own output (kernel-metadata output log)
  4. This module polls the kernel output, extracts the URL, and
     exports it as OLLAMA_CLOUDFLARE_URL for the LLM router to use
  5. On 429 / failure from that URL, mark the account cool-down and
     rotate to the next Kaggle account, repeating step 2

NOTE: This is the LAST provider in the chain (lowest priority) — it's
slow to spin up (~2-5 min) so it should only be invoked when faster
providers are unavailable. Enable explicitly in llm_providers.yaml.
"""

import os
import re
import time
import json
import subprocess
from pathlib import Path
from typing import Optional

from src.utils.helpers import get_logger, load_config, get_env, utc_now

log = get_logger("askg.llm.kaggle_ollama")

NOTEBOOK_PATH = "notebooks/ollama_cloudflare_server.ipynb"
STATE_FILE = Path("data/state/kaggle_ollama_state.json")
URL_PATTERN = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


class KaggleAccount:
    def __init__(self, username: str, key: str):
        self.username = username
        self.key = key
        self.cooldown_until = 0.0
        self.consecutive_failures = 0


class KaggleOllamaTrigger:
    """
    Manages Kaggle account rotation and notebook lifecycle for the
    Ollama-via-Cloudflare-tunnel fallback LLM provider.
    """

    def __init__(self):
        cfg = load_config("llm_providers.yaml")
        ollama_cfg = next(
            (p for p in cfg.get("providers", []) if p["name"] == "ollama_kaggle"),
            {}
        )
        self.enabled = ollama_cfg.get("enabled", False)
        self.notebook_path = ollama_cfg.get("notebook_path", NOTEBOOK_PATH)
        self.url_env = ollama_cfg.get("api_base_env", "OLLAMA_CLOUDFLARE_URL")
        # If you already have a saved Kaggle kernel (as in this setup —
        # "ollama-server-cors-disabled"), set existing_kernel_ref to
        # "username/kernel-slug" and we'll just re-trigger that kernel
        # instead of pushing a local notebook file every run.
        self.existing_kernel_ref = ollama_cfg.get("existing_kernel_ref", "")

        self.accounts: list[KaggleAccount] = []
        for acc_cfg in ollama_cfg.get("kaggle_accounts", []):
            username = get_env(acc_cfg["username_env"])
            key = get_env(acc_cfg["key_env"])
            if username and key:
                self.accounts.append(KaggleAccount(username, key))

        self._active_url: Optional[str] = None
        self._active_account: Optional[KaggleAccount] = None
        self._last_pull_dir: Optional[Path] = None

        if self.enabled and not self.accounts:
            log.warning("ollama_kaggle enabled but no Kaggle credentials found")

    # ── Account rotation ──────────────────────────────────────────────────────

    def _next_account(self) -> Optional[KaggleAccount]:
        now = time.time()
        candidates = [a for a in self.accounts if a.cooldown_until <= now]
        if not candidates:
            log.warning("All Kaggle accounts are cooling down")
            return None
        # Prefer account with fewest consecutive failures
        candidates.sort(key=lambda a: a.consecutive_failures)
        return candidates[0]

    def _cooldown_account(self, account: KaggleAccount, seconds: int = 3600) -> None:
        account.cooldown_until = time.time() + seconds
        account.consecutive_failures += 1
        log.warning("Kaggle account %s cooling down %ds (failures=%d)",
                    account.username, seconds, account.consecutive_failures)

    # ── Kaggle CLI wrapper ────────────────────────────────────────────────────

    def _kaggle_env(self, account: KaggleAccount) -> dict:
        env = os.environ.copy()
        env["KAGGLE_USERNAME"] = account.username
        env["KAGGLE_KEY"] = account.key
        return env

    def _push_notebook(self, account: KaggleAccount) -> bool:
        """
        Trigger a fresh run of the Ollama kernel.

        If `existing_kernel_ref` is set (your saved Kaggle notebook,
        e.g. "sowndharrajant/ollama-server-cors-disabled"), we pull its
        current source with `kaggle kernels pull`, then push it back
        unmodified — this re-triggers a new execution under the given
        account's quota without requiring you to maintain a local copy
        of the .ipynb in this repo.

        Falls back to pushing the local notebook_path if no existing
        kernel ref is configured (e.g. for additional Kaggle accounts
        that don't have their own copy of the kernel yet).
        """
        if self.existing_kernel_ref:
            return self._retrigger_existing_kernel(account)
        return self._push_local_notebook(account)

    def _retrigger_existing_kernel(self, account: KaggleAccount) -> bool:
        # A private kernel can only be pulled/pushed by its owner (or
        # accounts explicitly added as collaborators on kaggle.com).
        # If you've added KAGGLE_USERNAME_2/_3 as collaborators on
        # "ollama-server-cors-disabled", this works for them too.
        owner = self.existing_kernel_ref.split("/", 1)[0]
        if account.username != owner:
            log.info("Account %s is not the owner of %s — skipping "
                     "(add as collaborator on Kaggle to enable rotation)",
                     account.username, self.existing_kernel_ref)
            return False

        pull_dir = Path(f"/tmp/kaggle_kernel_{account.username}")
        pull_dir.mkdir(parents=True, exist_ok=True)
        try:
            pull_result = subprocess.run(
                ["kaggle", "kernels", "pull", self.existing_kernel_ref,
                 "-p", str(pull_dir), "-m"],   # -m also pulls metadata
                env=self._kaggle_env(account),
                capture_output=True, text=True, timeout=60,
            )
            if pull_result.returncode != 0:
                log.warning("Kaggle pull failed for %s: %s",
                            self.existing_kernel_ref, pull_result.stderr[:300])
                return False

            # Re-push (with no changes) to start a fresh execution
            push_result = subprocess.run(
                ["kaggle", "kernels", "push", "-p", str(pull_dir)],
                env=self._kaggle_env(account),
                capture_output=True, text=True, timeout=120,
            )
            if push_result.returncode != 0:
                log.warning("Kaggle re-push failed: %s", push_result.stderr[:300])
                return False

            log.info("Re-triggered existing kernel %s via account %s",
                     self.existing_kernel_ref, account.username)
            # Remember where we pulled it, so polling can find kernel-metadata.json
            self._last_pull_dir = pull_dir
            return True

        except FileNotFoundError:
            log.error("Kaggle CLI not installed: pip install kaggle")
            return False
        except Exception as e:
            log.error("Kernel re-trigger error: %s", e)
            return False

    def _push_local_notebook(self, account: KaggleAccount) -> bool:
        """Push the local notebook to Kaggle and start execution."""
        notebook_dir = Path(self.notebook_path).parent
        if not Path(self.notebook_path).exists():
            log.error("Notebook not found: %s — add it before enabling ollama_kaggle", self.notebook_path)
            return False

        try:
            result = subprocess.run(
                ["kaggle", "kernels", "push", "-p", str(notebook_dir)],
                env=self._kaggle_env(account),
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                log.warning("Kaggle push failed (%s): %s", account.username, result.stderr[:300])
                return False
            log.info("Kaggle notebook pushed for account %s", account.username)
            self._last_pull_dir = notebook_dir
            return True
        except FileNotFoundError:
            log.error("Kaggle CLI not installed: pip install kaggle")
            return False
        except subprocess.TimeoutExpired:
            log.warning("Kaggle push timed out for %s", account.username)
            return False
        except Exception as e:
            log.error("Kaggle push error: %s", e)
            return False

    def _get_kernel_slug(self, account: KaggleAccount) -> Optional[str]:
        """Determine the kernel slug to poll."""
        if self.existing_kernel_ref:
            # "username/slug" -> just the slug part
            parts = self.existing_kernel_ref.split("/", 1)
            return parts[1] if len(parts) == 2 else parts[0]

        meta_dir = self._last_pull_dir or Path(self.notebook_path).parent
        meta_path = meta_dir / "kernel-metadata.json"
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text())
            return meta.get("id", "").split("/", 1)[-1]
        except Exception:
            return None

    def _poll_kernel_output(self, account: KaggleAccount, max_wait_s: int = 300) -> Optional[str]:
        """
        Poll the kernel's status and log output until the Cloudflare
        tunnel URL appears, or timeout.
        """
        slug = self._get_kernel_slug(account)
        if not slug:
            log.warning("Could not determine kernel slug for %s", account.username)
            return None

        kernel_ref = f"{account.username}/{slug}"
        start = time.time()
        poll_interval = 15

        while time.time() - start < max_wait_s:
            try:
                status_result = subprocess.run(
                    ["kaggle", "kernels", "status", kernel_ref],
                    env=self._kaggle_env(account),
                    capture_output=True, text=True, timeout=30,
                )
                status_out = status_result.stdout.lower()

                if "error" in status_out or "cancelacceptableled" in status_out:
                    log.warning("Kaggle kernel errored: %s", status_out[:200])
                    return None

                # Pull the kernel's log output looking for the tunnel URL
                output_result = subprocess.run(
                    ["kaggle", "kernels", "output", kernel_ref, "-p", "/tmp/kaggle_out"],
                    env=self._kaggle_env(account),
                    capture_output=True, text=True, timeout=60,
                )
                combined_log = (output_result.stdout or "") + (output_result.stderr or "")
                match = URL_PATTERN.search(combined_log)
                if match:
                    url = match.group(0)
                    log.info("Ollama Cloudflare tunnel URL found: %s", url)
                    return url

                # Also check any log files dumped locally
                log_dir = Path("/tmp/kaggle_out")
                if log_dir.exists():
                    for f in log_dir.glob("**/*.log"):
                        try:
                            text = f.read_text(errors="ignore")
                            match = URL_PATTERN.search(text)
                            if match:
                                return match.group(0)
                        except Exception:
                            continue

            except Exception as e:
                log.debug("Poll error: %s", e)

            time.sleep(poll_interval)

        log.warning("Timed out waiting for Ollama tunnel URL (%ds)", max_wait_s)
        return None

    # ── Public interface ──────────────────────────────────────────────────────

    def ensure_ollama_running(self, force_restart: bool = False) -> Optional[str]:
        """
        Ensure an Ollama+Cloudflare tunnel is running and reachable.
        Returns the base URL, or None if startup failed on all accounts.
        Sets OLLAMA_CLOUDFLARE_URL env var on success so the LLM router
        picks it up automatically.
        """
        if not self.enabled:
            return None

        if self._active_url and not force_restart:
            if self._check_alive(self._active_url):
                return self._active_url
            log.info("Active Ollama tunnel no longer alive — restarting")
            self._active_url = None

        tried = 0
        while tried < len(self.accounts):
            account = self._next_account()
            if account is None:
                break
            tried += 1

            log.info("Attempting Ollama startup via Kaggle account: %s", account.username)
            if not self._push_notebook(account):
                self._cooldown_account(account, seconds=600)
                continue

            url = self._poll_kernel_output(account, max_wait_s=300)
            if url and self._check_alive(url):
                self._active_url = url
                self._active_account = account
                account.consecutive_failures = 0
                os.environ[self.url_env] = url
                self._save_state(url, account.username)
                log.info("Ollama ready: %s (account=%s)", url, account.username)
                return url

            self._cooldown_account(account, seconds=1800)

        log.error("Could not start Ollama on any Kaggle account")
        return None

    def rotate_on_failure(self) -> Optional[str]:
        """Call this when the active Ollama URL starts returning 429/errors."""
        if self._active_account:
            self._cooldown_account(self._active_account, seconds=1800)
        self._active_url = None
        log.info("Rotating to next Kaggle account for Ollama")
        return self.ensure_ollama_running(force_restart=True)

    def _check_alive(self, url: str) -> bool:
        try:
            import requests
            resp = requests.get(f"{url}/api/tags", timeout=10)
            return resp.status_code == 200
        except Exception:
            return False

    def _save_state(self, url: str, username: str) -> None:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps({
            "url": url,
            "account": username,
            "started_at": utc_now(),
        }, indent=2))


_trigger: Optional[KaggleOllamaTrigger] = None

def get_kaggle_trigger() -> KaggleOllamaTrigger:
    global _trigger
    if _trigger is None:
        _trigger = KaggleOllamaTrigger()
    return _trigger
